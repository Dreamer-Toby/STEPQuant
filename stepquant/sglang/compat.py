"""SGLang 0.5.12 and >=1.0 compatibility helpers and model-type dispatch."""
import importlib.util
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from .config import graph_batches


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        if name == 'sglang':
            try:
                import sglang
                return getattr(sglang, '__version__', 'source')
            except Exception:
                return 'source'
        return 'unknown'


MODEL_ARCHITECTURES = {
    'qwen3_5': 'gdn',
    'qwen3_5_text': 'gdn',
    'qwen3_5_moe': 'gdn',
    'qwen3_5_moe_text': 'gdn',
    'qwen4': 'gdn',
    'qwen4_text': 'gdn',
    'qwen4_moe': 'gdn',
    'qwen4_moe_text': 'gdn',
    'qwen4_exp': 'gdn',
    'qwen4_exp_text': 'gdn',
    'kimi_linear': 'kda',
}

QWEN4_MODEL_TYPES = frozenset({
    'qwen4',
    'qwen4_text',
    'qwen4_moe',
    'qwen4_moe_text',
    'qwen4_exp',
    'qwen4_exp_text',
})


def is_v1():
    """Return True for SGLang 1.0+ / Qwen4-capable modular layouts."""
    return importlib.util.find_spec('sglang.srt.mem_cache.kv_cache_configurator') is not None


def check_sglang_version(model_type=None):
    v1 = is_v1()
    if not v1 and version('sglang') != '0.5.12':
        raise RuntimeError('STEPQuant supports sglang==0.5.12 or sglang>=1.0 (with Qwen4 support)')
    if model_type in QWEN4_MODEL_TYPES and not v1:
        raise RuntimeError('Qwen4 serving requires SGLang >= 1.0 with Qwen4 support')


def model_type_from_path(model_path):
    config = json.loads((Path(model_path) / 'config.json').read_text())
    return config.get('text_config', config).get('model_type', config.get('model_type'))


def model_architecture(model_type):
    if model_type not in MODEL_ARCHITECTURES:
        raise ValueError(f'unsupported architecture {model_type}')
    return MODEL_ARCHITECTURES[model_type]


def decoder_layer_hooks(model_type, architecture):
    if architecture == 'kda':
        return ('models.kimi_linear.KimiDecoderLayer.forward',)
    if model_type in QWEN4_MODEL_TYPES:
        return (
            'models.qwen4_exp.Qwen4ExpLinearDecoderLayer.forward',
            'models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.forward',
        )
    return (
        'models.qwen3_5.Qwen3_5LinearDecoderLayer.forward',
        'models.qwen3_5.Qwen3_5AttentionDecoderLayer.forward',
    )


def extract_model_path(args):
    for i, token in enumerate(args):
        if token == '--model-path' and i + 1 < len(args):
            return args[i + 1]
        if token.startswith('--model-path='):
            return token.split('=', 1)[1]
    return None


def translate_legacy_flags(remaining):
    """Translate 0.5.12 CLI flags to SGLang 1.0+ equivalents when running on v1."""
    if not is_v1():
        return list(remaining)
    translated = []
    for token in remaining:
        if token == '--disable-piecewise-cuda-graph':
            translated.append('--disable-prefill-cuda-graph')
        elif token == '--disable-cuda-graph':
            translated.extend(['--disable-decode-cuda-graph', '--disable-prefill-cuda-graph'])
        elif token == '--cuda-graph-bs':
            translated.append('--cuda-graph-bs-decode')
        elif token.startswith('--cuda-graph-bs='):
            translated.append('--cuda-graph-bs-decode=' + token.split('=', 1)[1])
        elif token == '--cuda-graph-max-bs':
            translated.append('--cuda-graph-max-bs-decode')
        elif token.startswith('--cuda-graph-max-bs='):
            translated.append('--cuda-graph-max-bs-decode=' + token.split('=', 1)[1])
        elif token == '--mamba-scheduler-strategy':
            translated.append('--mamba-radix-cache-strategy')
        elif token.startswith('--mamba-scheduler-strategy='):
            translated.append('--mamba-radix-cache-strategy=' + token.split('=', 1)[1])
        else:
            translated.append(token)
    return translated


def default_launch_flags(limit, remaining, kernel_backend):
    remaining = translate_legacy_flags(remaining)
    options = {arg.split('=', 1)[0] for arg in remaining}
    defaults = [
        '--disable-radix-cache',
        '--linear-attn-backend', 'triton',
        '--linear-attn-decode-backend', 'triton',
        '--linear-attn-prefill-backend', 'triton',
        '--max-running-requests', str(limit),
    ]
    if is_v1():
        defaults += ['--mamba-radix-cache-strategy', 'no_buffer']
        graph_flags = {
            '--cuda-graph-config', '--cuda-graph-bs-decode', '--cuda-graph-max-bs-decode',
            '--disable-decode-cuda-graph', '--cuda-graph-backend-decode',
        }
        if not options.intersection(graph_flags):
            defaults += [
                '--cuda-graph-bs-decode', *[str(n) for n in graph_batches(limit)],
                '--cuda-graph-max-bs-decode', str(limit),
            ]
    else:
        defaults += ['--mamba-scheduler-strategy', 'no_buffer']
        if not options.intersection({'--cuda-graph-bs', '--cuda-graph-max-bs', '--disable-cuda-graph'}):
            defaults += [
                '--cuda-graph-bs', *[str(n) for n in graph_batches(limit)],
                '--cuda-graph-max-bs', str(limit),
            ]
    if kernel_backend == 'native':
        defaults += ['--mamba-ssm-dtype', 'float32']
    return defaults, remaining


def mamba_extra_buffer_enabled(server_args):
    attr = getattr(server_args, 'enable_mamba_extra_buffer', None)
    if callable(attr):
        return bool(attr())
    if is_v1():
        try:
            from sglang.srt.runtime_context import get_exec
            return bool(get_exec().mamba.enable_mamba_extra_buffer)
        except Exception:
            pass
        strategy = getattr(server_args, 'mamba_radix_cache_strategy', 'no_buffer')
        return not getattr(server_args, 'disable_radix_cache', False) and strategy not in ('auto', 'no_buffer')
    return bool(attr)


def dp_attention_enabled(server_args):
    return bool(
        getattr(server_args, 'enable_dp_attention', False)
        or getattr(server_args, 'attn_dp_size', 1) > 1
    )


def add_req_result_enum():
    try:
        from sglang.srt.managers.schedule_policy import AddReqResult
        return AddReqResult
    except ImportError:
        from sglang.srt.managers.scheduler_components.prefill_admission import AddReqResult
        return AddReqResult


def prefill_occupancy_offset(adder):
    budget = getattr(adder, 'memory_budget', None)
    if budget is not None:
        return budget.total_offset
    return adder.cur_rem_token_offset


def pp_max_micro_batch_size(scheduler):
    try:
        from sglang.srt.server_args import get_global_server_args
        return get_global_server_args().pp_max_micro_batch_size
    except (ImportError, RuntimeError):
        pass
    try:
        from sglang.srt.runtime_context import get_parallel
        return get_parallel().pp_max_micro_batch_size
    except Exception:
        return getattr(scheduler.server_args, 'pp_max_micro_batch_size', 1)
