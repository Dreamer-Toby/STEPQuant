"""KDA STEPQuant@4 with one column scale per bit-width: codec, calibration and plan loading (kernels: test_kda_grouped)."""
from unittest.mock import patch
import pytest
import torch

from stepquant.core import delta_step
from stepquant.quantization import QuantizationPlan, StateCodec, check_column_groups, fit_state
from stepquant.calibration import LayerStatistics, calibrate

LAYER = 'model.layers.0.self_attn'


def mixed_bits(keys):
    """All widths, no 2 bit, only 2/6 bit, 2 bit with pivots, all pivots, all 8 bit: 11 column vectors."""
    patterns = [[2, 4, 6, 8, 16], [4, 6, 8, 16], [2, 6], [2, 2, 16, 2], [16], [8]]
    return torch.tensor([(p * keys)[:keys] for p in patterns])


def test_plan_validation():
    bits = mixed_bits(16)
    w = torch.rand(bits.shape) + 0.2
    assert QuantizationPlan('kda', bits, w).column_groups == 1
    assert QuantizationPlan('kda', bits, w, column_groups=4).to('cpu').column_groups == 4
    with pytest.raises(ValueError, match='column_groups'):
        QuantizationPlan('kda', bits, w, column_groups=2)
    with pytest.raises(ValueError, match='column_groups'):
        QuantizationPlan('gdn', torch.full((4, 16), 4), torch.ones(4, 16), column_groups=4)


def test_codec_roundtrip_and_independent_widths():
    torch.manual_seed(123)
    bits = mixed_bits(64)
    plan = QuantizationPlan('kda', bits, torch.rand(bits.shape) * 1.5 + 0.25, column_groups=4)
    x = torch.randn(3, *bits.shape, 128) * torch.linspace(0.2, 3.0, 64)[None, None, :, None]
    z, _, c, _, expected = fit_state(x, plan)
    assert c.shape == (3, 6, 4, 128) and z[:, bits == 2].abs().unique().tolist() == [1, 3]
    codec = StateCodec(plan)
    packed = codec.encode(x)
    assert packed.columns.shape == (3, 11, 128)
    decoded = codec.decode(packed)
    torch.testing.assert_close(decoded, expected, atol=1e-6, rtol=1e-6)
    assert torch.equal(decoded[:, bits == 16], x[:, bits == 16].half().float())
    assert codec.decode(codec.encode(torch.zeros_like(x))).abs().max() < 1e-10
    # Rows of one width do not affect the others.
    y = torch.where((bits == 8)[None, :, :, None], 10 * x, x)
    assert torch.equal(fit_state(y, plan)[-1][:, bits != 8], expected[:, bits != 8])


def statistics(architecture):
    torch.manual_seed(5)
    observer = LayerStatistics(architecture, sample_every=2, max_snapshots=4)
    state = torch.zeros(1, 4, 8, 8)
    for _ in range(12):
        q, k = torch.randn(1, 4, 8), torch.nn.functional.normalize(torch.randn(1, 4, 8), dim=-1)
        v, beta = torch.randn(1, 4, 8), torch.rand(1, 4)
        g = -torch.rand(1, 4, 8) if architecture == 'kda' else -torch.rand(1, 4)
        _, state = delta_step(state, q, k, v, g, beta)
        observer.observe(q, k, v, g, beta, state)
    return {LAYER: observer.export()}


@pytest.mark.parametrize('architecture,bits,groups', [('kda', 4, 4), ('kda', 6, 1), ('gdn', 4, 1), ('gdn', 6, 1)])
def test_calibration_picks_the_layout(architecture, bits, groups):
    artifact = calibrate(statistics(architecture), nominal_bits=bits, pivots=1, value_group_size=8)
    check_column_groups(artifact)
    assert artifact['plans'][LAYER].pop('column_groups') == groups  # now a plan from before this field
    if groups == 1:
        check_column_groups(artifact)
    else:
        with pytest.raises(ValueError, match='recalibrate'):
            check_column_groups(artifact)


def test_kernels_cover_only_the_kimi_layout():
    pytest.importorskip('triton')
    from stepquant.kernels.kda_grouped import supported
    from stepquant.kernels.pool import packed_layout
    bits = mixed_bits(128)
    plan = QuantizationPlan('kda', bits, torch.ones(bits.shape), column_groups=4)
    assert supported(plan, 128) and not supported(plan, 64) and not supported(plan, 128, 'byte')
    with pytest.raises(ValueError, match='column_groups=4'):
        packed_layout(plan, 128)


def test_serving_shards_the_plan_and_refuses_an_old_one(tmp_path, monkeypatch):
    pytest.importorskip('triton')
    pytest.importorskip('sglang')
    from stepquant.sglang import runtime
    bits = mixed_bits(16)
    entry = dict(architecture='kda', bits=bits, impact=torch.rand(bits.shape) + 0.2, value_group_size=32, column_groups=4)
    path = tmp_path / 'plan.pt'
    monkeypatch.setenv('STEPQUANT_PLAN', str(path))
    monkeypatch.setenv('STEPQUANT_STATE_FORMAT', 'stepquant4')

    def load():
        torch.save(dict(format_version=2, state_format='stepquant', settings=dict(nominal_bits=4), plans={LAYER: entry}), path)
        runtime.artifact.cache_clear()
        with patch('sglang.srt.distributed.get_tensor_model_parallel_rank', return_value=1), \
             patch('sglang.srt.distributed.get_tensor_model_parallel_world_size', return_value=2):
            return runtime.local_plans([0], heads=3, device='cpu', keys=16)
    plan, = load()
    assert plan.column_groups == 4 and torch.equal(plan.bits, bits[3:])
    del entry['column_groups']
    with pytest.raises(ValueError, match='recalibrate'):
        load()
    runtime.artifact.cache_clear()
