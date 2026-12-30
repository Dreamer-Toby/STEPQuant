"""Unit tests for Qwen4 model-type dispatch and SGLang >= 1.0 compatibility."""
import json
import sys
from types import SimpleNamespace as NS
import pytest
import torch
from stepquant.sglang import admission, compat


@pytest.mark.parametrize('model_type', ['qwen4', 'qwen4_text', 'qwen4_moe', 'qwen4_moe_text', 'qwen4_exp', 'qwen4_exp_text'])
def test_qwen4_architecture_and_decoder_hooks(model_type):
    assert compat.model_architecture(model_type) == 'gdn'
    assert compat.decoder_layer_hooks(model_type, 'gdn') == (
        'models.qwen4_exp.Qwen4ExpLinearDecoderLayer.forward',
        'models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.forward',
    )


def test_legacy_and_kimi_decoder_hooks():
    for model_type in ('qwen3_5', 'qwen3_5_text', 'qwen3_5_moe', 'qwen3_5_moe_text'):
        assert compat.model_architecture(model_type) == 'gdn'
        assert compat.decoder_layer_hooks(model_type, 'gdn') == (
            'models.qwen3_5.Qwen3_5LinearDecoderLayer.forward',
            'models.qwen3_5.Qwen3_5AttentionDecoderLayer.forward',
        )
    assert compat.model_architecture('kimi_linear') == 'kda'
    assert compat.decoder_layer_hooks('kimi_linear', 'kda') == (
        'models.kimi_linear.KimiDecoderLayer.forward',
    )


def test_model_type_from_qwen4_multimodal_and_text_configs(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps({
        'model_type': 'qwen4_moe',
        'text_config': {'model_type': 'qwen4_moe_text'},
    }))
    assert compat.model_type_from_path(tmp_path) == 'qwen4_moe_text'
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'qwen4_moe'}))
    assert compat.model_type_from_path(tmp_path) == 'qwen4_moe'


def test_v1_flag_translation_and_defaults(monkeypatch):
    monkeypatch.setattr(compat, 'is_v1', lambda: True)
    defaults, remaining = compat.default_launch_flags(
        64,
        ['--model-path', '/m', '--disable-piecewise-cuda-graph', '--cuda-graph-bs', '32', '64', '--cuda-graph-max-bs', '64'],
        'auto',
    )
    assert '--mamba-radix-cache-strategy' in defaults
    assert '--mamba-scheduler-strategy' not in defaults
    assert '--disable-prefill-cuda-graph' in remaining
    assert '--cuda-graph-bs-decode' in remaining
    assert '--cuda-graph-max-bs-decode' in remaining
    # Explicit decode graph flags suppress adding duplicate default graph sizes.
    assert '--cuda-graph-bs-decode' not in defaults

    defaults2, remaining2 = compat.default_launch_flags(64, ['--model-path', '/m', '--disable-cuda-graph'], 'native')
    assert '--mamba-ssm-dtype' in defaults2 and 'float32' in defaults2
    assert '--disable-decode-cuda-graph' in remaining2 and '--disable-prefill-cuda-graph' in remaining2


def test_qwen4_rejected_on_sglang_0512(monkeypatch):
    monkeypatch.setattr(compat, 'is_v1', lambda: False)
    monkeypatch.setattr(compat, 'version', lambda pkg: '0.5.12')
    compat.check_sglang_version('qwen3_5_text')
    with pytest.raises(RuntimeError, match='Qwen4 serving requires SGLang >= 1.0'):
        compat.check_sglang_version('qwen4_moe_text')


def test_v1_admission_memory_budget_and_tuple_return(monkeypatch):
    result = NS(OTHER='pause', CONTINUE='continue', NO_TOKEN='full')
    monkeypatch.setitem(sys.modules, 'sglang.srt.managers.schedule_policy', None)
    monkeypatch.setitem(
        sys.modules,
        'sglang.srt.managers.scheduler_components.prefill_admission',
        NS(AddReqResult=result),
    )
    allocator = NS(size=100, available_size=lambda: 41)
    adder = NS(
        token_to_kv_pool_allocator=allocator,
        memory_budget=NS(total_offset=0),
        page_size=64,
        can_run_list=[],
    )
    req = NS(sampling_params=NS(max_new_tokens=65536, ignore_eos=True), output_ids=[])
    assert admission.add_one(lambda self, r, *a: 'continue', adder, req, False, None) == 'continue'
    adder.memory_budget.total_offset = 1
    assert admission.add_one(lambda self, r, *a: 'continue', adder, req, False, None) == 'pause'

    # v1 _update_prefill_budget forwards extra keyword arguments.
    seen = {}
    def orig_budget(self, p, e, m, retracted_stain=False, state_slots=0):
        seen.update(m=m, retracted_stain=retracted_stain, state_slots=state_slots)
        return m
    assert admission.update_budget(orig_budget, adder, 0, 10, 4096, retracted_stain=True, state_slots=2) == 1
    assert seen == {'m': 1, 'retracted_stain': True, 'state_slots': 2}

    # v1 _get_new_batch_prefill_raw returns (None, running_batch) when paused.
    running = object()
    scheduler = NS(
        chunked_req=None,
        waiting_queue=[object()],
        token_to_kv_pool_allocator=NS(size=100, available_size=lambda: 40),
    )
    out = admission.prefill_pass(lambda *a, **k: (_ for _ in ()).throw(AssertionError()), scheduler, None, running)
    assert out == (None, running)

    # v1 retract_decode is a module-level function rather than a bound method.
    before = admission.METRICS.get('retracted_requests', 0)
    admission.retract(lambda *, batch, request_retirer: ([1, 2], 0.5, [3]), batch=None, request_retirer=None)
    assert admission.METRICS['retracted_requests'] == before + 2


def test_pool_slot_siblings_lifecycle(monkeypatch):
    pytest.importorskip('triton')
    from stepquant.sglang import runtime

    class FakePage:
        def __init__(self, slots):
            self.data = torch.arange(slots * 4, dtype=torch.uint8).reshape(slots, 4)
            self.device = self.data.device
            self.cleared = []
            self.copied = []
        def wait(self):
            pass
        def clear(self, slots):
            self.cleared.append(slots.tolist())
            self.data[slots] = 0
        def copy(self, src, dst):
            self.copied.append((src.tolist(), dst.tolist()))
            self.data[dst] = self.data[src]

    class FakeSibling:
        def __init__(self, slots):
            self.buf = torch.arange(slots * 2, dtype=torch.int64).reshape(slots, 2)
        def reset_slots(self, indices):
            self.buf[indices] = 0
        def copy_slots(self, src, dst):
            self.buf[dst] = self.buf[src]
        def get_cpu_slots(self, indices):
            return self.buf[indices].clone()
        def load_cpu_slots(self, data, indices):
            self.buf[indices] = data

    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    page = FakePage(4)
    sib = FakeSibling(4)
    conv = torch.ones(1, 4, 3, dtype=torch.float32)
    pool = NS(
        mamba_cache=NS(conv=[conv], temporal=runtime.TemporalPages([page])),
        _slot_siblings=[sib],
    )
    assert pool.mamba_cache.temporal.is_contiguous() is False

    idx1 = torch.tensor([1])
    idx2 = torch.tensor([2])
    runtime.pool_clear_slots(None, pool, idx1)
    assert sib.buf[1].tolist() == [0, 0]
    assert conv[0, 1].count_nonzero().item() == 0
    assert page.data[1].count_nonzero().item() == 0

    runtime.pool_copy_from(None, pool, src_indices=idx2, dst_indices=idx1)
    assert sib.buf[1].tolist() == sib.buf[2].tolist()
    assert page.data[1].tolist() == page.data[2].tolist()

    saved = runtime.pool_get_cpu_copy(None, pool, idx2)
    assert len(saved) == 3
    runtime.pool_clear_slots(None, pool, idx2)
    assert sib.buf[2].tolist() == [0, 0]
    runtime.pool_load_cpu_copy(None, pool, saved, idx2)
    assert sib.buf[2].tolist() == sib.buf[1].tolist()
    assert page.data[2].tolist() == page.data[1].tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('v_heads,k_heads', [(32, 16), (16, 8), (8, 4)])
def test_qwen4_gva_packed_decode_cuda(v_heads, k_heads):
    pytest.importorskip('triton')
    from stepquant.adapters import RecurrentKernel
    from stepquant.kernels.pool import PackedStatePool
    from stepquant.quantization import QuantizationPlan
    from stepquant.sglang.runtime import kernel_packed_decode

    torch.manual_seed(17)
    k_dim, v_dim, batch = 128, 128, 4
    widths = torch.tensor([4, 6, 8, 16], device='cuda', dtype=torch.long)
    head_bits = widths[torch.arange(v_heads, device='cuda') % len(widths)]
    bits = head_bits[:, None].expand(v_heads, k_dim).contiguous()
    impact = (torch.rand(v_heads, k_dim, device='cuda') + 0.5).float()
    plan = QuantizationPlan('gdn', bits, impact, value_group_size=32)
    stream = torch.cuda.Stream()
    pool = PackedStatePool(plan, batch + 2, v_dim, writeback_stream=stream)
    assert pool.is_contiguous() is True

    slots = torch.arange(1, batch + 1, device='cuda')
    init_state = torch.randn(batch, v_heads, k_dim, v_dim, device='cuda') * 0.1
    pool.encode(init_state, slots)
    decoded_init = pool.decode(slots)

    q = torch.randn(batch, k_heads * k_dim, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(batch, k_heads * k_dim, device='cuda', dtype=torch.bfloat16)
    v = torch.randn(batch, v_heads * v_dim, device='cuda', dtype=torch.bfloat16)
    mixed_qkv = torch.cat([q, k, v], dim=-1)
    a = torch.randn(batch, v_heads, device='cuda', dtype=torch.bfloat16)
    b = torch.randn(batch, v_heads, device='cuda', dtype=torch.bfloat16)
    a_log = torch.randn(v_heads, device='cuda', dtype=torch.float32) * 0.2
    dt_bias = torch.randn(v_heads, device='cuda', dtype=torch.float32) * 0.2
    scale = k_dim ** -0.5

    actual = kernel_packed_decode(
        None,
        None,
        mixed_qkv,
        a,
        b,
        A_log=a_log,
        dt_bias=dt_bias,
        scale=scale,
        ssm_states=pool,
        cache_indices=slots,
        num_v_heads=v_heads,
        head_v_dim=v_dim,
    )
    pool.wait()

    g = -a_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
    beta = b.float().sigmoid()
    ref_outputs = []
    for i in range(batch):
        y_i, _ = RecurrentKernel('gdn')(
            q=q[i : i + 1, None].view(1, 1, k_heads, k_dim),
            k=k[i : i + 1, None].view(1, 1, k_heads, k_dim),
            v=v[i : i + 1, None].view(1, 1, v_heads, v_dim),
            g=g[i : i + 1, None],
            beta=beta[i : i + 1, None],
            initial_state=decoded_init[i : i + 1],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            scale=scale,
        )
        ref_outputs.append(y_i)
    expected = torch.cat(ref_outputs, dim=0).transpose(0, 1)
    torch.testing.assert_close(actual.float(), expected.float(), atol=5e-3, rtol=2e-2)

