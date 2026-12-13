"""Optional integration checks against Transformers Qwen4 implementations."""
import torch
import pytest

transformers = pytest.importorskip('transformers')
if not hasattr(transformers, 'Qwen4MoeForCausalLM'):
    pytest.skip('requires a Qwen4-capable Transformers environment', allow_module_level=True)

from transformers import (
    Qwen4ExpForCausalLM,
    Qwen4ExpTextConfig,
    Qwen4ForCausalLM,
    Qwen4MoeForCausalLM,
    Qwen4MoeTextConfig,
    Qwen4TextConfig,
)
from transformers.models.qwen4_moe import modeling_qwen4_moe as native
from stepquant.adapters import ModelAdapter, RecurrentKernel
from stepquant.calibration import calibrate
from stepquant.models import _qwen4_device_map, generate
from stepquant.quantization import PackedState


def _tiny_qwen4_moe_config():
    return Qwen4MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        eos_token_id=0,
        layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
        rope_parameters={
            'rope_type': 'default',
            'rope_theta': 10000.0,
            'partial_rotary_factor': 0.5,
            'mrope_section': [2, 1, 1],
            'mrope_interleaved': True,
        },
    )


@pytest.mark.parametrize('k_heads,v_heads', [(2, 2), (2, 4)])
def test_qwen4_native_recurrence_agreement(k_heads, v_heads):
    torch.manual_seed(12)
    q = torch.randn(1, 9, k_heads, 8)
    k = torch.randn(1, 9, k_heads, 8)
    v = torch.randn(1, 9, v_heads, 6)
    g = -torch.rand(1, 9, v_heads)
    b = torch.rand(1, 9, v_heads)
    state = torch.randn(1, v_heads, 8, 6)
    y, s = native.torch_recurrent_gated_delta_rule(q, k, v, g, b, state, True, True)
    y2, s2 = RecurrentKernel('gdn')(q, k, v, g, b, state, True, True)
    torch.testing.assert_close(y, y2, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(s, s2, atol=1e-6, rtol=1e-5)


def test_qwen4_moe_calibrate_decode_and_ple_state_isolation():
    torch.manual_seed(4)
    model = Qwen4MoeForCausalLM(_tiny_qwen4_moe_config()).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    orig_funcs = {
        name: dict(mod._kernel_funcs)
        for name, mod in model.named_modules()
        if type(mod).__name__ == 'Qwen4MoeTextGatedDeltaNet'
    }
    with torch.inference_mode():
        adapter = ModelAdapter(model, collect=True, sample_every=2, max_snapshots=4)
        assert len(adapter.layer_names) == 3
        fp = model(ids, use_cache=True)
        for layer_idx in (0, 1, 2):
            assert fp.cache.layers[layer_idx].recurrent_states[0].dtype == torch.float32
        artifact = calibrate(adapter.export_statistics(), pivots=1, value_group_size=4)
        adapter.close()

        # Closing restores per-instance kernel wrappers untouched.
        for name, mod in model.named_modules():
            if name in orig_funcs:
                assert mod._kernel_funcs == orig_funcs[name]

        adapter = ModelAdapter(model, artifact)
        quant = model(ids, use_cache=True)
        torch.testing.assert_close(fp.logits, quant.logits)  # prefill readouts aren't quantized
        for layer_idx in (0, 1, 2):
            assert isinstance(quant.cache.layers[layer_idx].recurrent_states[0], PackedState)
        # Layer 1 (0-based for ple_layer_ids=[2]) carries PLE side states alongside GDN state_idx=0.
        ple_layer_cache = quant.cache.layers[1]
        assert set(ple_layer_cache.recurrent_states.keys()) == {0, 1, 2}
        assert isinstance(ple_layer_cache.recurrent_states[0], PackedState)
        assert not isinstance(ple_layer_cache.recurrent_states[1], PackedState)
        assert not isinstance(ple_layer_cache.recurrent_states[2], PackedState)
        assert ple_layer_cache.conv_states[0] is not None
        assert ple_layer_cache.conv_states[1] is not None
        assert ple_layer_cache.conv_states[2] is not None

        for _ in range(3):
            quant = model(torch.tensor([[9]]), cache=quant.cache, use_cache=True)
            assert torch.isfinite(quant.logits).all()
            for layer_idx in (0, 1, 2):
                assert isinstance(quant.cache.layers[layer_idx].recurrent_states[0], PackedState)
        again = model(ids, use_cache=True)
        torch.testing.assert_close(fp.logits, again.logits)
        adapter.close()


@pytest.mark.parametrize('variant', ['qwen4', 'qwen4_exp'])
def test_qwen4_dense_and_exp_calibrate_decode(variant):
    torch.manual_seed(7)
    shared = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        hc_count=4,
        hc_lowrank=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        layer_types=['linear_attention', 'full_attention'],
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.5, 'mrope_section': [2, 1, 1]},
    )
    if variant == 'qwen4':
        model = Qwen4ForCausalLM(Qwen4TextConfig(intermediate_size=64, **shared)).eval()
    else:
        model = Qwen4ExpForCausalLM(
            Qwen4ExpTextConfig(
                moe_intermediate_size=32,
                shared_expert_intermediate_size=32,
                num_experts=4,
                num_experts_per_tok=2,
                **shared,
            )
        ).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        adapter = ModelAdapter(model, collect=True, sample_every=2, max_snapshots=4)
        fp = model(ids, use_cache=True)
        artifact = calibrate(adapter.export_statistics(), pivots=1, value_group_size=4)
        adapter.close()
        adapter = ModelAdapter(model, artifact)
        quant = model(ids, use_cache=True)
        torch.testing.assert_close(fp.logits, quant.logits)
        assert isinstance(quant.cache.layers[0].recurrent_states[0], PackedState)
        step = model(torch.tensor([[9]]), cache=quant.cache, use_cache=True)
        assert torch.isfinite(step.logits).all()
        assert isinstance(step.cache.layers[0].recurrent_states[0], PackedState)
        adapter.close()


def test_qwen4_generate_helper():
    class TinyTokenizer:
        eos_token_id = 0

        def __call__(self, prompt, return_tensors='pt'):
            return type('Batch', (), {'input_ids': torch.tensor([[1, 2, 3, 4]])})()

        def decode(self, ids, skip_special_tokens=True):
            return ' '.join(str(i) for i in ids)

    torch.manual_seed(9)
    model = Qwen4MoeForCausalLM(_tiny_qwen4_moe_config()).eval()
    with torch.inference_mode():
        adapter = ModelAdapter(model, collect=True, sample_every=2, max_snapshots=4)
        model(torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]), use_cache=True)
        artifact = calibrate(adapter.export_statistics(), pivots=1, value_group_size=4)
        adapter.close()
        adapter = ModelAdapter(model, artifact)
        text, tokens = generate(model, TinyTokenizer(), 'hi', max_new_tokens=4)
        assert len(tokens) >= 1 and isinstance(text, str)
        assert sum(adapter.last_bytes.values()) > 0
        adapter.close()


def test_qwen4_device_map_balances_layers_and_keeps_ngram_on_cpu():
    cfg = _tiny_qwen4_moe_config()
    dmap3 = _qwen4_device_map(Qwen4MoeForCausalLM, cfg, devices=3)
    assert dmap3['model.embed_tokens'] == 0
    assert dmap3['model.rotary_emb'] == 0
    assert dmap3['model.layers.0'] == 0
    # Layer 1 (ple_layer_ids=[2]) is split across non-ngram submodules on GPU 0;
    # ngram_embedding stays omitted so Transformers leaves it on CPU directly.
    assert 'model.layers.1' not in dmap3
    assert dmap3['model.layers.1.linear_attn'] == 0
    assert dmap3['model.layers.1.mlp'] == 0
    assert not any('ngram_embedding' in key for key in dmap3)
    assert dmap3['model.layers.2'] == 1
    assert dmap3['model.layers.3'] == 2
    assert dmap3['model.hyper_connection_mixer'] == 2
    assert dmap3['lm_head'] == 2

    dmap1 = _qwen4_device_map(Qwen4MoeForCausalLM, cfg, devices=1)
    assert all(dev == 0 for dev in dmap1.values())
    assert not any('ngram_embedding' in key for key in dmap1)
