"""Qwen3.6-35B-A3B support: the GDN Qwen model with MoE feed-forward layers."""
import json
from types import SimpleNamespace
import pytest
import torch
transformers = pytest.importorskip('transformers')
if not hasattr(transformers, 'Qwen3_5MoeForCausalLM'):
    pytest.skip('requires the Qwen environment', allow_module_level=True)
from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as native
from stepquant.adapters import ModelAdapter
from stepquant.calibration import calibrate
from stepquant.models import load_model
from stepquant.quantization import PackedState


@pytest.mark.parametrize('nested', [True, False])
def test_moe_checkpoint_loads_calibrates_and_decodes(tmp_path, monkeypatch, nested):
    monkeypatch.setattr(native, 'FusedRMSNormGated', None)
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 0)
    torch.manual_seed(4)
    config = Qwen3_5MoeTextConfig(vocab_size=64, hidden_size=32, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_experts=4, num_experts_per_tok=2, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=['linear_attention', 'full_attention'],
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000., 'partial_rotary_factor': 1.0, 'mrope_section': [2, 3, 3]})
    Qwen3_5MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    text = json.loads((tmp_path/'config.json').read_text())
    assert text['model_type'] == 'qwen3_5_moe_text'
    if nested:
        (tmp_path/'config.json').write_text(json.dumps(dict(model_type='qwen3_5_moe', text_config=text)))
    model, _ = load_model(tmp_path)
    assert type(model).__name__ == 'Qwen3_5MoeForCausalLM'
    assert type(model.model.layers[0].mlp).__name__ == 'Qwen3_5MoeSparseMoeBlock'
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        adapter = ModelAdapter(model, collect=True, sample_every=2, max_snapshots=4)
        assert adapter.layer_names == ['model.layers.0.linear_attn']
        fp = model(ids, use_cache=True)
        artifact = calibrate(adapter.export_statistics(), pivots=1, value_group_size=4)
        adapter.close()
        adapter = ModelAdapter(model, artifact)
        quant = model(ids, use_cache=True)
        torch.testing.assert_close(fp.logits, quant.logits)  # prefill readouts aren't quantized
        for _ in range(3):
            quant = model(torch.tensor([[9]]), past_key_values=quant.past_key_values, use_cache=True)
            assert torch.isfinite(quant.logits).all()
            assert isinstance(quant.past_key_values.layers[0].recurrent_states, PackedState)
        adapter.close()
