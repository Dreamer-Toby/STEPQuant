"""Dual-axis fitting (Eq. 11-14, App. C) and compressed persistent storage."""
from dataclasses import dataclass
import torch
from .packing import pack, unpack


def column_groups_for(architecture, nominal_bits):
    """Column-scale vectors per head: STEPQuant@4 mixes four bit-widths inside a KDA head and gives each its own."""
    return 4 if architecture == "kda" and nominal_bits == 4 else 1


def check_column_groups(artifact):
    """Refuse a calibration artifact made for another column layout, e.g. KDA STEPQuant@4 with one shared column scale."""
    nominal = artifact.get("settings", {}).get("nominal_bits")
    for name, plan in artifact["plans"].items():
        if plan.get("column_groups", 1) != column_groups_for(plan["architecture"], nominal):
            raise ValueError(f"{name}: this KDA STEPQuant@{nominal} plan was calibrated for a different column-scale layout; recalibrate it")


@dataclass
class QuantizationPlan:
    architecture: str
    bits: torch.Tensor  # [H,K], 16 denotes pivots
    impact: torch.Tensor  # [H,K], normalized w, NOT omega
    value_group_size: int = 32  # Qwen INT2: implementation choice, not specified in PDF
    column_groups: int = 1  # KDA STEPQuant@4: 4, one FP16 column scale per bit-width (2/4/6/8)

    def __post_init__(self):
        if self.architecture not in ("gdn", "kda"):
            raise ValueError("architecture must be gdn or kda")
        if self.bits.ndim != 2 or self.bits.shape != self.impact.shape:
            raise ValueError("bits and impact must have shape [heads, key_dim]")
        if not torch.isin(self.bits, torch.tensor([2, 4, 6, 8, 16], device=self.bits.device)).all():
            raise ValueError("precision must be 2, 4, 6, 8 or 16")
        if self.architecture == "gdn" and not (self.bits == self.bits[:, :1]).all():
            raise ValueError("GDN allocation is per whole head")
        if not torch.isfinite(self.impact).all() or (self.impact <= 0).any():
            raise ValueError("impact factors must be finite and positive")
        if self.value_group_size < 1:
            raise ValueError("value_group_size must be positive")
        if self.column_groups not in ((1, 4) if self.architecture == "kda" else (1,)):
            raise ValueError("column_groups must be 1, or 4 for kda")

    def to(self, device):
        return QuantizationPlan(self.architecture, self.bits.to(device), self.impact.to(device),
                                self.value_group_size, self.column_groups)


@dataclass
class PackedState:
    # Layout and row indices belong to the shared codec, not to each request.
    codes: dict
    rows: torch.Tensor
    columns: torch.Tensor
    pivots: torch.Tensor
    two_bit_rows: torch.Tensor | None
    shape: tuple

    @property
    def nbytes(self):
        values = [*self.codes.values(), self.rows, self.columns, self.pivots, self.two_bit_rows]
        return sum(x.numel() * x.element_size() for x in values if x is not None)


def _fp16_scale(x):
    # Fit using the scales actually stored, avoiding a calibration/inference discrepancy.
    return x.clamp(2**-24, 65504).half().float()


def _fit_column_groups(x, bits, w):
    """KDA with one column vector per bit-width. 2-bit rows use the signed levels {-3,-1,1,3}; without a zero level
    small rows would be written too large, so their row scale is the mean magnitude itself."""
    b = bits[None, :, :, None]
    two = b == 2
    qmax = torch.where(two, 3.0, 2.0 ** (b.clamp_max(8).float() - 1) - 1)
    mean = x.abs().mean(-1, keepdim=True).clamp_min(1e-20)
    r = _fp16_scale(torch.where(two, mean, (mean / w).sqrt()))
    scaled = x / r

    def levels(c):
        y = scaled / c
        signed = torch.where(y >= 0, 1.0, -1.0) * torch.where(y.abs() >= 2, 3.0, 1.0)
        return torch.where(two, signed, torch.round(y).maximum(-qmax).minimum(qmax))

    z, reconstructed, columns = torch.zeros_like(x), x.half().float(), []
    for width in (2, 4, 6, 8):
        group = b == width
        c = _fp16_scale(torch.where(group, scaled.abs() / qmax, 0).amax(-2, keepdim=True))
        v = r * levels(c)
        weight = w.square() * group
        num = (weight * v * x).sum(-2, keepdim=True)
        den = (weight * v.square()).sum(-2, keepdim=True)
        c = _fp16_scale(torch.where(den > 0, num / den.clamp_min(1e-30), c))
        q = levels(c)
        z = torch.where(group, q, z)
        reconstructed = torch.where(group, r * c * q, reconstructed)
        columns.append(c.squeeze(-2).half())
    return z.to(torch.int16), r.squeeze(-1).half(), torch.stack(columns, dim=2), None, reconstructed


def fit_state(x, plan):
    """Return integer levels, stored row/column factors and reconstruction.

    One weighted fit per update, followed by final nearest-level selection.
    KDA fits one column vector per head across ALL non-pivot rows (STEPQuant@6),
    or one per bit-width (STEPQuant@4, column_groups=4).
    Qwen INT2 uses signed levels {-3,-1,1,3} and per-value-group row factors.
    """
    x = x.float()
    bits = plan.bits.to(x.device)
    w = plan.impact.to(x.device)[None, :, :, None]
    if plan.column_groups == 4:
        return _fit_column_groups(x, bits, w)
    integer = (bits != 16)[None, :, :, None]
    qmax = ((2.0 ** (bits.clamp_max(8).float() - 1)) - 1)[None, :, :, None]
    norm = (2.0 ** (8 - bits.clamp_max(8).float()))[None, :, :, None] if plan.architecture == "kda" else torch.ones_like(qmax)
    r = _fp16_scale((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / w).sqrt())
    r_full = r.expand_as(x).clone()
    two_rows = None
    two_heads = (bits[:, 0] == 2) if plan.architecture == "gdn" else torch.zeros(bits.shape[0], dtype=torch.bool, device=x.device)
    if two_heads.any():
        if x.shape[-1] % plan.value_group_size:
            raise ValueError("Qwen INT2 value dimension must be divisible by value_group_size")
        grouped = x[:, two_heads].reshape(*x[:, two_heads].shape[:-1], -1, plan.value_group_size)
        two_rows = _fp16_scale((grouped.abs().mean(-1).clamp_min(1e-20) / w[:, two_heads]).sqrt())
        r_full[:, two_heads] = two_rows.repeat_interleave(plan.value_group_size, -1)
        qmax[:, two_heads] = 3
    scaled = x / r_full
    c = _fp16_scale(torch.where(integer, scaled.abs() / (qmax * norm), 0).amax(-2, keepdim=True))

    def encode(columns):
        y = scaled / columns / norm
        z = torch.round(y).maximum(-qmax).minimum(qmax)
        if two_heads.any():
            y2 = y[:, two_heads]
            z[:, two_heads] = torch.where(y2 >= 0, 1., -1.) * torch.where(y2.abs() >= 2, 3., 1.)
        return z

    z = encode(c)
    v = r_full * norm * z
    weights = w.square() * integer
    num = (weights * v * x).sum(-2, keepdim=True)
    den = (weights * v.square()).sum(-2, keepdim=True)
    c = _fp16_scale(torch.where(den > 0, num / den.clamp_min(1e-30), c))
    z = encode(c)
    reconstructed = r_full * c * norm * z
    reconstructed = torch.where(integer, reconstructed, x.half().float())
    return z.to(torch.int16), r.squeeze(-1).half(), c.squeeze(-2).half(), two_rows.half() if two_rows is not None else None, reconstructed


class StateCodec:
    def __init__(self, plan):
        self.plan = plan
        self.indices = {b: (plan.bits.flatten() == b).nonzero().flatten() for b in (2, 4, 6, 8, 16)}
        self.integer_rows = (plan.bits.flatten() != 16).nonzero().flatten()
        # Column vector of each row among the heads * column_groups, and the vectors that some integer row uses.
        group = plan.bits.clamp_max(8) // 2 - 1 if plan.column_groups == 4 else torch.zeros_like(plan.bits)
        self.row_column = (torch.arange(len(group), device=group.device)[:, None] * plan.column_groups + group).long().flatten()
        self.integer_columns = self.row_column[self.integer_rows].unique()
        self.signed_two = plan.architecture == "gdn" or plan.column_groups == 4  # 2-bit levels {-3,-1,1,3}
        self.two_heads = (plan.bits[:, 0] == 2).nonzero().flatten() if plan.architecture == "gdn" else None

    def encode(self, state):
        if tuple(state.shape[1:3]) != tuple(self.plan.bits.shape):
            raise ValueError("state/precision-map shape mismatch")
        z, r, c, r2, _ = fit_state(state, self.plan)
        batch, heads, keys, values = state.shape
        z = z.reshape(batch, heads * keys, values)
        packed = {}
        for bits in (2, 4, 6, 8):
            idx = self.indices[bits]
            codes = z[:, idx]
            if bits == 2 and self.signed_two:
                codes = (codes + 3) // 2
            else:
                codes = codes + (2 ** (bits - 1) - 1)
            packed[bits] = pack(codes, bits)
        pivots = state.reshape(batch, heads * keys, values)[:, self.indices[16]].half()
        return PackedState(packed, r.reshape(batch, -1)[:, self.integer_rows],
                           c.reshape(batch, -1, values)[:, self.integer_columns], pivots, r2, tuple(state.shape))

    def decode(self, packed):
        batch, heads, keys, values = packed.shape
        device = packed.rows.device
        z = torch.zeros((batch, heads * keys, values), device=device)
        for bits in (2, 4, 6, 8):
            idx = self.indices[bits]
            codes = unpack(packed.codes[bits], bits, batch * idx.numel() * values).reshape(batch, -1, values).float()
            if bits == 2 and self.signed_two:
                codes = 2 * codes - 3
            else:
                codes -= 2 ** (bits - 1) - 1
            if self.plan.architecture == "kda" and self.plan.column_groups == 1:
                codes *= 2 ** (8 - bits)
            z[:, idx] = codes
        r = torch.ones((batch, heads * keys), device=device)
        r[:, self.integer_rows] = packed.rows.float()
        c = torch.ones((batch, heads * self.plan.column_groups, values), device=device)
        c[:, self.integer_columns] = packed.columns.float()
        result = (z * r[..., None] * c[:, self.row_column]).reshape(batch, heads, keys, values)
        if packed.two_bit_rows is not None:
            result[:, self.two_heads] = (z.reshape(batch, heads, keys, values)[:, self.two_heads]
                * packed.two_bit_rows.float().repeat_interleave(self.plan.value_group_size, -1)
                * c[:, self.two_heads, None, :])
        result.reshape(batch, heads * keys, values)[:, self.indices[16]] = packed.pivots.float()
        return result
