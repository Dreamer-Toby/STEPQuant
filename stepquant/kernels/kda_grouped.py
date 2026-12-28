"""KDA state pool with one column-scale vector per bit-width, on CUDA kernels compiled at run time (NVRTC).

Rows of a head are stored sorted by bit-width, so every kernel loop handles a single width; the codes of a value column
form one tight bit stream along the key axis. See kda_grouped.cu for the page layout and the kernels. Numerics are those
of ``quantization.fit_state`` with ``column_groups=4``.
"""
import ctypes
import functools
from pathlib import Path
import torch
from .pool import PackedStatePool, packed_layout
from .resources import stream_sms

ORDER = (8, 4, 2, 6, 16)  # storage order of the bit-widths; the first four index Meta.n and Meta.col
SOURCE = Path(__file__).with_name('kda_grouped.cu')
KERNELS = ('kda_read', 'kda_writeback', 'kda_encode', 'kda_decode')
CTYPE = {torch.float32: 'float', torch.bfloat16: 'bf16', torch.float16: 'fp16', torch.int64: 'long long', torch.int32: 'int'}


def supported(plan, value_dim, storage='packed'):
    return plan.column_groups == 4 and storage == 'packed' and plan.bits.shape[1] == 128 and value_dim == 128


def grouped_layout(plan):
    """Return per-head Meta records, the stored-row table [H][128] (struct Row), and the page size in bytes."""
    metas, table, cursor = [], [], 0
    align = lambda x, a=16: (x + a - 1) // a * a
    for head in plan.bits.cpu().tolist():
        entries, slot = [], 0
        for b in ORDER:
            keys = [i for i, x in enumerate(head) if x == b]
            entries += [key | (slot + p) << 8 | b << 16 | (p % 4) << 24 for p, key in enumerate(keys)]
            slot = align(slot + len(keys), 4)
        table.append(entries)
        n = [head.count(b) for b in ORDER[:4]]
        bits = sum(c * b for c, b in zip(n, ORDER))
        code = cursor
        tail = code + bits // 32 * 512
        cursor = tail + (bits % 32 + 7) // 8 * 128
        rows = cursor
        cursor = align(cursor + 2 * sum(n))
        cols = []
        for c in n:
            cols.append(cursor if c else -1)
            cursor += 256 * bool(c)
        pivots = cursor
        cursor += 256 * head.count(16)
        metas.append([code, tail, *n, head.count(16), rows, *cols, pivots, bits, 0, 0])
    return metas, table, cursor


def state_pool(plan, value_dim, storage='packed'):
    """Pool class serving a STEPQuant plan."""
    return GroupedStatePool if supported(plan, value_dim, storage) else PackedStatePool


def page_bytes(plan, value_dim, storage='packed'):
    return (grouped_layout(plan) if supported(plan, value_dim, storage) else packed_layout(plan, value_dim, storage))[-1]


def _checked(call):
    status, *values = call
    if int(status):
        raise RuntimeError(f'CUDA call failed: {status!r}')
    return values[0] if len(values) == 1 else values


@functools.lru_cache(maxsize=None)
def _module(device, defines):
    from cuda.bindings import driver, nvrtc
    major, minor = torch.cuda.get_device_capability(device)
    options = [f'--gpu-architecture=sm_{major}{minor}', '--std=c++17', '--use_fast_math', '--extra-device-vectorization',
               *(f'-D{k}={v}' for k, v in defines)]
    options = [o.encode() for o in options]
    program = _checked(nvrtc.nvrtcCreateProgram(SOURCE.read_bytes(), SOURCE.name.encode(), 0, None, None))
    status, = nvrtc.nvrtcCompileProgram(program, len(options), options)
    if int(status):
        log = b' ' * _checked(nvrtc.nvrtcGetProgramLogSize(program))
        _checked(nvrtc.nvrtcGetProgramLog(program, log))
        raise RuntimeError('kda_grouped.cu failed to compile:\n' + log.decode())
    binary = b' ' * _checked(nvrtc.nvrtcGetCUBINSize(program))
    _checked(nvrtc.nvrtcGetCUBIN(program, binary))
    with torch.cuda.device(device):
        return _checked(driver.cuModuleLoadData(binary))


@functools.lru_cache(maxsize=None)
def _function(device, name, warps, defines):
    from cuda.bindings import driver
    types = dict(Q_T='float', V_T='float', G_T='float', B_T='float', A_T='float', D_T='float', S_T='int',
                 NORMALIZE=0, RAW_GATES=0, EAGER=0, NW=warps, KERNEL=KERNELS.index(name))
    types.update(defines)
    return _checked(driver.cuModuleGetFunction(_module(device, tuple(sorted(types.items()))), name.encode()))


def launch(name, blocks, warps, args, **defines):
    """Enqueue one kernel on the current stream (also inside a CUDA graph capture). Integers are 32 bit; sizes use ctypes."""
    from cuda.bindings import driver
    if not blocks:
        return
    values, types = [], []
    for a in args:
        if isinstance(a, torch.Tensor):
            values.append(a.data_ptr()); types.append(ctypes.c_void_p)
        elif a is None:
            values.append(0); types.append(ctypes.c_void_p)
        elif isinstance(a, float):
            values.append(a); types.append(ctypes.c_float)
        elif isinstance(a, ctypes.c_int64):
            values.append(a.value); types.append(ctypes.c_int64)
        else:
            values.append(int(a)); types.append(ctypes.c_int)
    function = _function(torch.cuda.current_device(), name, warps, tuple(sorted(defines.items())))
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    _checked(driver.cuLaunchKernel(function, blocks, 1, 1, 32 * warps, 1, 1, 0, stream, (tuple(values), tuple(types)), 0))


class GroupedStatePool(PackedStatePool):
    """``PackedStatePool`` for K = V = 128 KDA plans with ``column_groups=4``; synchronous pools write back in line."""

    def __init__(self, plan, slots, value_dim=128, writeback_stream=None, writeback_workspace=None, writeback_chunk=64, storage='packed'):
        if plan.bits.device.type != 'cuda':
            raise ValueError('CUDA state pool requires CUDA')
        if not supported(plan, value_dim, storage):
            raise ValueError('grouped KDA kernels require K = V = 128, packed storage and column_groups=4')
        self.storage, self.early_writeback, self.plan = storage, True, plan
        self.heads, self.keys = plan.bits.shape
        self.values, self.device = value_dim, plan.bits.device
        metas, table, self.page_bytes = grouped_layout(plan)
        self.metas = torch.tensor(metas, dtype=torch.int32, device=self.device)
        self.table = torch.tensor(table, dtype=torch.int32, device=self.device)
        self.impact = plan.impact.float().gather(1, (self.table & 255).long()).contiguous()  # storage order
        self.data = torch.zeros(slots, self.page_bytes, device=self.device, dtype=torch.uint8)
        self._init_writeback(writeback_stream, writeback_chunk)
        # Writer inputs live outside CUDA Graph's private allocator (see PackedStatePool._init_workspace).
        self.coefficients = torch.empty(0, device=self.device)
        self.scratch = (torch.empty((slots, self.heads, self.keys, 2), device=self.device),   # normalised key, decay * row scale
                        torch.empty((slots, self.heads, self.values), device=self.device),    # beta * (value - key @ state)
                        torch.empty(slots, device=self.device, dtype=torch.int64))
        if writeback_stream is not None:
            for tensor in self.scratch:
                tensor.record_stream(writeback_stream)

    def _warps(self, blocks):
        """Warps sharing the rows of a head: several while SMs have warp slots to spare (latency), one otherwise (throughput)."""
        load = self._load(blocks)
        return 4 if load <= 4 else 2 if load <= 8 else 1

    def _load(self, blocks):
        return blocks / stream_sms(torch.cuda.current_stream(self.device), self.device)

    def _head(self):
        return self.data, ctypes.c_int64(self.page_bytes), self.heads, self.metas

    def encode(self, state, slots):
        self.wait()
        if state.shape != (slots.numel(), self.heads, self.keys, self.values):
            raise ValueError('state must be [active slots, heads, key, value]')
        blocks = slots.numel() * self.heads
        launch('kda_encode', blocks, self._warps(blocks), (*self._head(), self.impact, self.table, slots, state.float().contiguous()),
               S_T=CTYPE[slots.dtype])

    def decode(self, slots):
        self.wait()
        state = torch.empty((slots.numel(), self.heads, self.keys, self.values), device=self.device, dtype=torch.float32)
        launch('kda_decode', slots.numel() * self.heads, 1, (*self._head(), self.table, slots, state), S_T=CTYPE[slots.dtype])
        return state

    def step(self, q, k, v, g, beta, slots, *, normalize=False, scale=1., a_log=None, dt_bias=None):
        self.wait()
        if self.deferred is not None and not self.deferred.attention_windows:
            self.deferred.release_window()
        batch = slots.numel()
        if not batch:
            return torch.empty((0, self.heads, self.values), device=q.device, dtype=q.dtype)
        q, k = q.reshape(batch, -1, self.keys), k.reshape(batch, -1, self.keys)
        v = v.reshape(batch, self.heads, self.values)
        if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
            raise ValueError('head coordinates must be contiguous')
        if self.heads % q.shape[1] or q.dtype != k.dtype:
            raise ValueError('value heads must be divisible by query heads, and Q/K must share a dtype')
        if batch > self.scratch[0].shape[0]:
            raise ValueError('active batch exceeds the state pool workspace capacity')
        out = torch.empty((batch, self.heads, self.values), device=q.device, dtype=q.dtype)
        rows, delta, stable_slots = (tensor[:batch] for tensor in self.scratch)
        g, beta = g.reshape(batch, -1), beta.reshape(batch, -1)  # usually slices of one projection: read in place
        if g.stride(-1) != 1 or beta.stride(-1) != 1:
            g, beta = g.contiguous(), beta.contiguous()
        types = dict(Q_T=q, V_T=v, G_T=g, B_T=beta, S_T=slots)
        if a_log is not None:
            a_log, dt_bias = a_log.contiguous(), dt_bias.contiguous()
            types.update(A_T=a_log, D_T=dt_bias)
        blocks = batch * self.heads
        warps = self._warps(blocks)
        launch('kda_read', blocks, warps,
               (*self._head(), self.table, slots, q, k, v, g, beta, a_log, dt_bias, q.stride(0), k.stride(0), v.stride(0), g.stride(0), beta.stride(0),
                self.heads // q.shape[1], float(scale), out, rows, delta, stable_slots),
               NORMALIZE=int(normalize), RAW_GATES=int(a_log is not None), EAGER=int(warps == 4 and self._load(blocks) <= 2), **{key: CTYPE[t.dtype] for key, t in types.items()})
        if self.writeback_stream is None:
            self._finish_update(rows, delta, stable_slots)
        else:
            self._schedule_writeback(rows, delta, stable_slots)
        return out

    def _finish_update(self, rows, delta, slots):
        blocks = slots.numel() * self.heads
        launch('kda_writeback', blocks, self._warps(blocks), (*self._head(), self.impact, self.table, slots, rows, delta))
