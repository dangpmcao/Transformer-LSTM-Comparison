"""The shared-manifest copy adapter feeds [BOS]+A+A / [BOS]+A+B and writes the LSTM layout."""
import json

import numpy as np
import pytest
import torch

from comparison.copy_task import NATURAL, RANDOM, build_manifest, load_manifest, span_gain
from comparison.tests.test_copy_task import split_tokens
from transformer.evaluation.scoring import Scorer
from transformer.evaluation.shared_copy import evaluate_copy, load_checkpoint, run_label
from transformer.model import TransformerConfig, TransformerLM


@pytest.fixture(scope='module')
def manifest_root(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('copy')
    tokens, offsets = split_tokens(articles=40)
    root = tmp / 'tokens'
    root.mkdir()
    np.save(root / 'test.tokens.npy', tokens)
    np.save(root / 'test.offsets.npy', offsets)
    (root / 'manifest.json').write_text(json.dumps({'tokenizer_sha256': 'x'}))
    build_manifest(tmp / 'manifest', token_root=root)
    return tmp / 'manifest'


def tiny_model():
    torch.manual_seed(0)
    return TransformerLM(TransformerConfig(layers=1, width=16, heads=2, dropout=0.0)).eval()


def test_scores_shared_spans_and_matches_direct_scoring(manifest_root, tmp_path):
    model = tiny_model()
    scorer = Scorer(model, 'cpu', batch_size=256)
    result = evaluate_copy(scorer, {'model': {}}, {'view': 'best_validation'}, 'x', tmp_path / 'copy',
                           manifest_root=manifest_root)
    assert result['status'] == 'PASS' and set(result['results']) == {NATURAL, RANDOM}
    _, spans = load_manifest(manifest_root)
    a, b = spans[NATURAL, 25]['a'][:3], spans[NATURAL, 25]['b'][:3]
    with np.load(tmp_path / 'copy' / 'per_target_nll.npz') as data:
        repeat, control = data[f'{NATURAL}_L25_repeat'], data[f'{NATURAL}_L25_control']
    assert repeat.shape == control.shape == (1000, 50)
    direct = np.stack(scorer.windows(np.concatenate([a, a], 1).tolist()))
    np.testing.assert_allclose(repeat[:3], direct, rtol=0, atol=1e-5)
    np.testing.assert_allclose(control[:3], np.stack(scorer.windows(np.concatenate([a, b], 1).tolist())),
                               rtol=0, atol=1e-5)
    assert result['results'][NATURAL]['25']['all_positions']['copy_gain'] == pytest.approx(span_gain(repeat))
    with pytest.raises(FileExistsError):
        evaluate_copy(scorer, {}, {'view': 'best_validation'}, 'x', tmp_path / 'copy', manifest_root=manifest_root)


def test_checkpoint_gate_rejects_a_non_selected_checkpoint(tmp_path):
    run = tmp_path / 'campaign' / 's' / 'seed13'
    run.mkdir(parents=True)
    model = tiny_model()
    identity = {'model': {'layers': 1, 'width': 16, 'heads': 2, 'dropout': 0.0}}
    torch.save({'model': model.state_dict(), 'identity': identity, 'consumed_tokens': 10,
                'validation': {'nll': 3.0}}, run / 'best.pt')
    summary = {'status': 'complete', 'best_checkpoint_tokens': 10, 'best_validation_nll': 3.0, 'consumed_tokens': 20}
    (run / 'summary.json').write_text(json.dumps(summary))
    assert run_label(run) == 'transformer_campaign_s_seed13'
    _, _, checkpoint = load_checkpoint(run, 'best_validation', 'cpu')
    assert checkpoint['consumed_tokens'] == 10
    (run / 'summary.json').write_text(json.dumps(summary | {'best_validation_nll': 2.9}))
    with pytest.raises(ValueError):
        load_checkpoint(run, 'best_validation', 'cpu')
