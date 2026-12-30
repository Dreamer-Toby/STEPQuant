import json
from pathlib import Path
import pytest
from stepquant.evaluation.data import model_protocol, protocol_identity
from stepquant.evaluation.prepare import render

ROOT = Path(__file__).resolve().parents[1]
MAIN = json.loads((ROOT/'configs/models.json').read_text())
EXTENDED = json.loads((ROOT/'configs/models_extended.json').read_text())
MODELS = {**MAIN, **EXTENDED}
CONFIGS = {c['name']: c for p in (ROOT/'configs/evaluation').glob('*.json')
           if p.name != 'upstream.lock.json' for c in [json.loads(p.read_text())]}
STEP_BY_STEP = 'Please reason step by step, and put your final answer within \\boxed{}.'
# Samples per question in the paper, and the frozen thinking-off protocol identities.
LONG = {
    'lcb_v6': (5, '84afcab030bc0140'),
    'humaneval_plus': (5, 'df2272383f5af574'),
    'mbpp_plus': (5, '91422387c99554e5'),
    'aime2026': (64, 'b0941972eaaed24d'),
    'math500': (4, '2d412bf366a3ab34'),
    'hmmt_feb2026': (64, 'e8cddfcbb7a790d5'),
    'gpqa_diamond': (8, 'b6c722c28c516996'),
    'ifbench': (4, '74547190b8e6f035'),
}


def test_extended_models_share_the_main_config_format():
    assert set(EXTENDED) == {'qwen36_35b', 'qwen36_27b', 'qwen35_9b'} and not set(MAIN) & set(EXTENDED)
    for model in EXTENDED.values():
        assert set(model) == set(MAIN['qwen']) | {'thinking'}


@pytest.mark.parametrize('model', EXTENDED)
def test_extended_models_use_the_paper_protocol(model):
    assert MODELS[model]['thinking'] is False
    assert {n for n, c in CONFIGS.items() if c['workload'] == 'long'} == set(LONG)
    for name, config in CONFIGS.items():
        protocol = model_protocol(config, MODELS[model])
        assert protocol['chat_template_kwargs']['enable_thinking'] is False
        assert protocol['samples'] == config['samples'] and protocol['sampling'] == config['sampling']
        if name in LONG:
            assert (protocol['samples'], protocol_identity(protocol)) == LONG[name]
        else:
            assert protocol == config


@pytest.mark.parametrize('model', MAIN)
def test_main_models_keep_the_released_protocol(model):
    for config in CONFIGS.values():
        assert model_protocol(config, MODELS[model]) == config


def test_thinking_off_changes_only_the_math_instruction():
    row = dict(id=1, problem='1+1?', answer=2)
    off = model_protocol(CONFIGS['aime2026'], MODELS['qwen36_27b'])
    assert render('aime2026', row, 0, 0, off['prompt_instruction'])['messages'][0]['content'] == '1+1?\n\n'+STEP_BY_STEP
    assert render('aime2026', row, 0)['messages'][0]['content'] == '1+1?\n\nSolve the problem and put your final answer in \\boxed{}.'
    assert {n for n, c in CONFIGS.items() if 'prompt_instruction' in model_protocol(c, MODELS['qwen36_27b'])} \
        == {'aime2026', 'hmmt_feb2026', 'math500'}


def test_suite_prepares_and_runs_each_model_with_its_own_protocol(tmp_path, monkeypatch):
    from stepquant.evaluation import suite
    prepared, graded = [], []
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(suite, 'prepare_protocol', lambda c, path, upstream: prepared.append(c) or path)
    monkeypatch.setattr(suite, 'FrozenTasks', lambda path, c: [protocol_identity(c)])
    monkeypatch.setattr(suite, 'grade', lambda c, tasks, out, *a: graded.append((out, c, tasks)))
    base = CONFIGS['aime2026']
    protocols = {m: model_protocol(base, MODELS[m]) for m in ('qwen', 'qwen36_27b', 'qwen35_9b')}
    for model, c in protocols.items():
        out = tmp_path/'run'/model/'fp32/long/aime2026'/protocol_identity(c)
        out.mkdir(parents=True)
        (out/'manifest.json').write_text(json.dumps(dict(config=c)))
    config = tmp_path/'models.json'
    config.write_text(json.dumps(MODELS))
    monkeypatch.setattr('sys.argv', ['suite', '--models-config', str(config), '--models', *protocols, '--formats', 'fp32', '--benchmarks', 'aime2026',
                                     '--grade-only', '--output', str(tmp_path/'run'), '--data-dir', str(tmp_path/'data')])
    suite.main()
    # The two thinking-off models share one frozen task file.
    assert [c['chat_template_kwargs']['enable_thinking'] for c in prepared] == [True, False]
    assert [(out.parents[3].name, c, tasks) for out, c, tasks in graded] \
        == [(m, c, [protocol_identity(c)]) for m, c in protocols.items()]
