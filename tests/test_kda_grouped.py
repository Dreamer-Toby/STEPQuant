"""Grouped KDA kernels (CUDA/NVRTC) against the reference codec, and against exact arithmetic for the readout."""
import pytest
import torch
from stepquant.core import delta_step
from stepquant.quantization import QuantizationPlan, fit_state

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
pytest.importorskip('cuda.bindings')
WARPS = (1, 2, 4)


def make_plan(seed=0):
    """Eight heads: random mixes with uneven group sizes, absent widths, single rows, one all-pivot and one all-8-bit head."""
    gen = torch.Generator().manual_seed(seed)
    weights = torch.tensor([[1, 5, 1, 1, .2], [0, 8, 0, 1, .1], [4, 1, 2, 0, 0], [1, 0, 0, 0, 1], [2, 1, 3, 2, .1], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [9, 1, 0, 0, 0]])
    widths = torch.tensor([2, 4, 6, 8, 16])
    bits = torch.stack([widths[torch.multinomial(w, 128, True, generator=gen)] for w in weights])
    bits[7] = 2; bits[7, 5] = 6; bits[7, 77] = 4; bits[7, 127] = 8  # groups of one row
    impact = torch.rand(8, 128, generator=gen) * 1.5 + .25
    return QuantizationPlan('kda', bits, impact, column_groups=4).to('cuda')


def make_pool(plan, slots, warps, stream=None):
    from stepquant.kernels.kda_grouped import GroupedStatePool
    pool = GroupedStatePool(plan, slots, writeback_stream=stream)
    if warps:
        pool._warps = lambda blocks: warps
    return pool


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-20)).item()


def levels_match(actual, z, r, c, bits):
    """Fraction of integer levels that equal the reference, recovered from the reconstruction."""
    group = (bits.clamp_max(8) // 2 - 1)[None, :, :, None].expand_as(z)
    scale = r.float()[..., None] * c.float().gather(2, group)
    mask = (bits != 16)[None, :, :, None].expand_as(z) & (scale > 1e-12)
    return ((actual / scale).round() == z)[mask].float().mean().item()


def inputs(batch, dtype=torch.bfloat16):
    """Q, K, V, gates and beta as slices of one tensor, the way the fused projection returns them."""
    mixed = torch.randn(batch, 4 * 1024 + 8, device='cuda', dtype=dtype)
    q, k, v, g = (t.unflatten(-1, (8, 128)) for t in mixed[:, :4096].split(1024, -1))
    return q, k, v, g, mixed[:, 4096:], torch.randn(8, device='cuda') * .5 - 2, torch.randn(8 * 128, device='cuda')


def reference_step(state, q, k, v, g, beta, a_log, bias):
    q, k, v, g = (t.float() for t in (q, k, v, g))
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * 128 ** -.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    decay = -a_log.exp()[None, :, None] * torch.nn.functional.softplus(g + bias.view(1, 8, 128))
    return delta_step(state, q, k, v, decay, beta.float().sigmoid())


@pytest.mark.parametrize('warps', WARPS)
def test_encode_decode(warps):
    torch.manual_seed(1)
    plan = make_plan()
    pool = make_pool(plan, 6, warps)
    slots = torch.tensor([3, 1, 5, 0], device='cuda')
    x = torch.randn(4, 8, 128, 128, device='cuda') * torch.logspace(-2, 1, 128, device='cuda')[None, None, :, None]
    x[2] = 0
    pool.encode(x, slots)
    actual = pool.decode(slots)
    z, r, c, _, expected = fit_state(x, plan)
    assert rel(actual[:2], expected[:2]) < 1e-3
    assert levels_match(actual[:2], z[:2], r[:2], c[:2], plan.bits) > .99995
    torch.testing.assert_close(actual[:3, plan.bits == 16], x[:3, plan.bits == 16].half().float(), atol=0, rtol=0)
    assert actual[2].abs().max() < 1e-10 and actual[3].count_nonzero() == 0
    assert pool.data[[0, 2, 4]].count_nonzero() == 0  # neighbours untouched


@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('warps', WARPS)
def test_steps_match_reference(warps, asynchronous):
    torch.manual_seed(2)
    plan = make_plan(3)
    pool = make_pool(plan, 9, warps, torch.cuda.Stream() if asynchronous else None)
    slots = torch.tensor([7, 2, 0, 8, 1], device='cuda', dtype=torch.int32)
    live = slots > 0
    pool.encode(torch.randn(5, 8, 128, 128, device='cuda') * .2, slots)
    for _ in range(6):
        before = pool.decode(slots)
        q, k, v, g, beta, a_log, bias = inputs(5)
        expected, updated = reference_step(before, q, k, v, g, beta, a_log, bias)
        out = pool.step(q.view(5, -1), k.view(5, -1), v.view(5, -1), g, beta, slots, normalize=True, scale=128 ** -.5, a_log=a_log, dt_bias=bias)
        assert out.dtype == torch.bfloat16 and out[~live].count_nonzero() == 0
        assert (out[live].float() - expected[live]).abs().max() < expected[live].abs().max() * 2 ** -8
        after = pool.decode(slots)
        z, r, c, _, reference = fit_state(updated, plan)
        assert rel(after[live], reference[live]) < 1e-2
        assert levels_match(after[live], z[live], r[live], c[live], plan.bits) > .99995
    assert pool.data[[0, 3, 4, 5, 6]].count_nonzero() == 0


def test_fp32_readout_and_graph_replay():
    torch.manual_seed(4)
    plan = make_plan(5)
    pool = make_pool(plan, 34, 1, torch.cuda.Stream())
    slots = torch.randperm(33, device='cuda')[:32] + 1
    pool.encode(torch.randn(32, 8, 128, 128, device='cuda') * .2, slots)
    q, k, v, g, beta, a_log, bias = inputs(32, torch.float32)
    options = dict(normalize=True, scale=128 ** -.5, a_log=a_log, dt_bias=bias)
    pool.step(q, k, v, g, beta, slots, **options)
    pool.wait()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = pool.step(q, k, v, g, beta, slots, **options)
        pool.wait()
    for _ in range(3):
        before = pool.decode(slots)
        for t in (q, k, v, g):
            t.normal_()
        expected, updated = reference_step(before, q, k, v, g, beta, a_log, bias)
        graph.replay()
        torch.testing.assert_close(out, expected, atol=2e-5, rtol=1e-4)
        assert rel(pool.decode(slots), fit_state(updated, plan)[-1]) < 1e-2


def test_plain_gates_copy_and_clear():
    """Step with ready-made log decay and gates, as the unnormalised HF path passes them."""
    torch.manual_seed(6)
    plan = make_plan(7)
    pool = make_pool(plan, 5, 1)
    slots = torch.tensor([4, 1, 2], device='cuda')
    x = torch.randn(3, 8, 128, 128, device='cuda') * .2
    pool.encode(x, slots)
    before = pool.decode(slots)
    assert rel(before, fit_state(x, plan)[-1]) < 1e-3
    q, k, v = (torch.randn(3, 8, 128, device='cuda') for _ in range(3))
    k = torch.nn.functional.normalize(k, dim=-1)
    g, beta = -torch.rand(3, 8, 128, device='cuda'), torch.rand(3, 8, device='cuda')
    expected, updated = delta_step(before, q, k, v, g, beta)
    # Codes are read as 1 + code/2^k, which costs a few bits: up to 1e-4 on outputs of order 1, far below BF16 resolution.
    torch.testing.assert_close(pool.step(q, k, v, g, beta, slots), expected, atol=2e-4, rtol=1e-4)
    assert rel(pool.decode(slots), fit_state(updated, plan)[-1]) < 1e-2
    pool.copy(slots[:1], slots[1:2])
    torch.testing.assert_close(pool.decode(slots[:1]), pool.decode(slots[1:2]), atol=0, rtol=0)
    pool.clear(slots)
    assert pool.data.count_nonzero() == 0


@pytest.mark.parametrize('attention_windows,joined', [(False, False), (True, False), (True, True)])
def test_deferred_chunked_writeback(attention_windows, joined):
    """The serving path: writeback split into chunks on a bounded-SM stream, replayed across graphs of different batch."""
    from stepquant.kernels.kda_grouped import GroupedStatePool
    from stepquant.kernels.resources import writeback_resources
    from stepquant.kernels.writeback import WritebackGraph, attention_window, defer_writeback
    torch.manual_seed(8)
    stream = writeback_resources('cuda:0', 32).stream
    plans = [make_plan(9), make_plan(10)]
    pools = [GroupedStatePool(plan, 41, writeback_stream=stream, writeback_chunk=16) for plan in plans]
    graphs, cases, outputs = {}, {}, {}
    for batch in (40, 3):
        q, k, v, g, beta, a_log, bias = inputs(batch, torch.float32)
        slots = torch.arange(batch, 0, -1, device='cuda')
        cases[batch] = (q, k, v, g, beta, a_log, bias, slots)
        step = lambda pool: pool.step(q, k, v, g, beta, slots, normalize=True, scale=128 ** -.5, a_log=a_log, dt_bias=bias)
        for pool in pools:
            step(pool)
        torch.cuda.synchronize()
        forward = torch.cuda.CUDAGraph()
        with torch.cuda.graph(forward):
            with defer_writeback(pools, attention_windows=attention_windows, joined=joined) as tasks:
                outputs[batch] = []
                for pool in pools:
                    attention_window()
                    outputs[batch].append(step(pool))
                    attention_window()
        graphs[batch] = WritebackGraph(forward, tasks, joined=joined)
    slots = torch.arange(1, 41, device='cuda')
    for pool in pools:
        pool.encode(torch.randn(40, 8, 128, 128, device='cuda') * .2, slots)
    for batch in (40, 3, 40, 40, 3):
        *args, active = cases[batch]
        before = [pool.decode(active) for pool in pools]
        graphs[batch].replay()
        for pool, plan, state, out in zip(pools, plans, before, outputs[batch]):
            expected, updated = reference_step(state, *args)
            torch.testing.assert_close(out, expected, atol=2e-5, rtol=1e-4)
            assert rel(pool.decode(active), fit_state(updated, plan)[-1]) < 1e-2
            assert pool.data[0].count_nonzero() == 0


@pytest.mark.parametrize('per_sm', [.5, 2, 4, 8, 12])
def test_automatic_variants_match_reference(per_sm):
    """The warp count and up-front reads follow the blocks per SM; every choice computes the same step."""
    from stepquant.kernels.resources import stream_sms
    torch.manual_seed(11)
    plan = make_plan(12)
    batch = int(per_sm * stream_sms(torch.cuda.current_stream('cuda'), 'cuda')) // 8
    pool = make_pool(plan, batch + 1, None)
    slots = torch.randperm(batch, device='cuda') + 1
    pool.encode(torch.randn(batch, 8, 128, 128, device='cuda') * .2, slots)
    for _ in range(2):
        before = pool.decode(slots)
        *args, a_log, bias = inputs(batch)
        expected, updated = reference_step(before, *args, a_log, bias)
        out = pool.step(*args, slots, normalize=True, scale=128 ** -.5, a_log=a_log, dt_bias=bias)
        assert (out.float() - expected).abs().max() < expected.abs().max() * 2 ** -8
        assert rel(pool.decode(slots), fit_state(updated, plan)[-1]) < 1e-2


def test_layout_is_tight():
    from stepquant.kernels.kda_grouped import grouped_layout
    plan = make_plan()
    metas, table, size = grouped_layout(plan)
    assert all(sorted(x & 255 for x in rows) == list(range(128)) for rows in table)
    assert all(len({x >> 8 & 255 for x in rows}) == 128 and max(x >> 8 & 255 for x in rows) < 144 for rows in table)
    bits = plan.bits
    exact = bits.sum().item() * 128 // 8 + 2 * (bits != 16).sum().item() + 256 * sum(len(set(h) - {16}) for h in bits.tolist())
    assert exact <= size <= exact + 8 * (128 + 16)
