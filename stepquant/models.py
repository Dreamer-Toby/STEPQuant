"""Checkpoint loading stays optional; the mathematical core only needs PyTorch."""
import inspect
import json
from pathlib import Path
import torch
from unittest.mock import patch


_QWEN_TEXT_MODELS = {
    'qwen3_5': ('Qwen3_5ForCausalLM', 'Qwen3_5TextConfig', True),
    'qwen3_5_text': ('Qwen3_5ForCausalLM', 'Qwen3_5TextConfig', False),
    'qwen3_5_moe': ('Qwen3_5MoeForCausalLM', 'Qwen3_5MoeTextConfig', True),
    'qwen3_5_moe_text': ('Qwen3_5MoeForCausalLM', 'Qwen3_5MoeTextConfig', False),
    'qwen4': ('Qwen4ForCausalLM', 'Qwen4TextConfig', True),
    'qwen4_text': ('Qwen4ForCausalLM', 'Qwen4TextConfig', False),
    'qwen4_moe': ('Qwen4MoeForCausalLM', 'Qwen4MoeTextConfig', True),
    'qwen4_moe_text': ('Qwen4MoeForCausalLM', 'Qwen4MoeTextConfig', False),
    'qwen4_exp': ('Qwen4ExpForCausalLM', 'Qwen4ExpTextConfig', True),
    'qwen4_exp_text': ('Qwen4ExpForCausalLM', 'Qwen4ExpTextConfig', False),
}


def _qwen4_device_map(model_cls, text_config, devices):
    """Balance Qwen4 layers across visible GPUs and leave giant PLE n-gram tables on CPU."""
    from accelerate import init_empty_weights
    with init_empty_weights():
        skeleton = model_cls(text_config)
    num_layers = len(skeleton.model.layers)
    device_map = {}
    for name, _ in skeleton.model.named_children():
        if name in ('embed_tokens', 'rotary_emb'):
            device_map[f'model.{name}'] = 0
        elif name != 'layers':
            device_map[f'model.{name}'] = devices - 1
    prev_device = 0
    for idx, layer in enumerate(skeleton.model.layers):
        target = min(devices - 1, idx * devices // num_layers)
        if getattr(layer, 'ple', None) is None:
            device_map[f'model.layers.{idx}'] = target
            prev_device = target
            continue
        # Splitting a PLE layer omits decoder-layer-level input hooks, so keep it
        # on the previous layer's GPU while leaving ngram_embedding unplaced on CPU.
        target = prev_device
        for child_name, child in layer.named_children():
            if child_name != 'ple':
                device_map[f'model.layers.{idx}.{child_name}'] = target
                continue
            for ple_name, ple_child in child.named_children():
                if ple_name != 'ple_embedding':
                    device_map[f'model.layers.{idx}.ple.{ple_name}'] = target
                    continue
                for emb_name, _ in ple_child.named_children():
                    if emb_name != 'ngram_embedding':
                        device_map[f'model.layers.{idx}.ple.ple_embedding.{emb_name}'] = target
                for buf_name, _ in ple_child.named_buffers(recurse=False):
                    device_map[f'model.layers.{idx}.ple.ple_embedding.{buf_name}'] = target
        prev_device = target
    device_map['lm_head'] = devices - 1
    return device_map


def load_model(path, max_memory_gib=None):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    config = json.loads((Path(path) / 'config.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    kwargs = dict(local_files_only=True, torch_dtype=torch.bfloat16,
                  attn_implementation='eager')
    devices = torch.cuda.device_count()
    if devices:
        kwargs['device_map'] = 'auto'
        if max_memory_gib is not None:
            kwargs['max_memory'] = {i: f'{max_memory_gib}GiB' for i in range(devices)}
    model_type = config['model_type']
    if model_type in _QWEN_TEXT_MODELS:
        model_cls_name, config_cls_name, nested = _QWEN_TEXT_MODELS[model_type]
        if not hasattr(transformers, model_cls_name):
            raise ValueError(f"{model_type} requires a Transformers build providing {model_cls_name}")
        model_cls = getattr(transformers, model_cls_name)
        config_cls = getattr(transformers, config_cls_name)
        text_config = config_cls(**(config['text_config'] if nested else config))
        if model_type.startswith('qwen4'):
            kwargs['dtype'] = kwargs.pop('torch_dtype')
            kwargs['use_kernels'] = False
            if devices and max_memory_gib is None and getattr(text_config, 'ple_layer_ids', None):
                kwargs['device_map'] = _qwen4_device_map(model_cls, text_config, devices)
        model = model_cls.from_pretrained(path, config=text_config, **kwargs)
    elif model_type == 'kimi_linear':
        # Transformers 4.57.1's documentation decorator mishandles PEP-604 unions
        # in this checkpoint. Skip doc generation only during import, then restore it.
        with patch('transformers.utils.auto_docstring', lambda fn: fn):
            model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, **kwargs)
        # The checkpoint constructor forces FlashAttention even when eager was
        # requested. Its own eager attention is sufficient for this reference path.
        model.config._attn_implementation = 'eager'
        model.model._use_flash_attention_2 = False
    else:
        raise ValueError(f"unsupported model_type: {config['model_type']}")
    return model.eval(), tokenizer


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens=32):
    if max_new_tokens < 1:
        raise ValueError('max_new_tokens must be positive')
    device = model.get_input_embeddings().weight.device
    ids = tokenizer(prompt, return_tensors='pt').input_ids.to(device)
    cache, generated = None, []
    stop = tokenizer.eos_token_id
    stops = set(stop if isinstance(stop, list) else [stop])
    forward = getattr(model, '_old_forward', model.forward)
    cache_arg = 'cache' if 'cache' in inspect.signature(forward).parameters else 'past_key_values'
    for _ in range(max_new_tokens):
        output = model(input_ids=ids, **{cache_arg: cache}, use_cache=True, **last_logits_kwargs(model))
        cache = output.cache if hasattr(output, 'cache') else output.past_key_values
        ids = output.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(int(ids.item()))
        if generated[-1] in stops:
            break
    return tokenizer.decode(generated, skip_special_tokens=True), generated


def last_logits_kwargs(model):
    return {'generation_mode': True} if model.config.model_type == 'kimi_linear' else {'logits_to_keep': 1}
