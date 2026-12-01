"""Copy(L) for the Transformer checkpoints on the shared manifest (comparison/copy_task.py).

The Transformer evaluation sampled its own copy spans (copy_*.npz, its own RNG). The
LSTM and the 5-gram were scored on the shared manifest built by comparison.copy_task
(protocol evaluation.copy, seed 2718). This adapter scores the Transformer on that same
manifest, so all three model families see identical [BOS]+A+A / [BOS]+A+B inputs and
per-example comparisons are paired.

Scoring reuses transformer.evaluation.scoring.Scorer (BOS input, never scored; fresh
state per input; right padding) under the same numerics as the runner: fp32, TF32 off,
deterministic algorithms, eval mode. Outputs match lstm.evaluate.evaluate_copy, under

    <results>/<label>/<view>/copy/summary.json          comparison.copy_task.summarize
    <results>/<label>/<view>/copy/per_target_nll.npz    <source>_L<length>_<repeat|control>

where label = transformer_<campaign>_<size>_seed<N>. Checkpoints are read from a run
tree laid out as <runs>/<size>/seed<N>/{best.pt,final.pt,summary.json} (the Hugging
Face release keeps that layout). Existing outputs are never overwritten.

    python -m transformer.evaluation.shared_copy --runs <hf>/transformer/transformer_only_250M_3seed_mb16_acc4 \\
        --views best_validation final_budget --device cuda
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # required by deterministic algorithms

import numpy as np
import torch

from comparison.copy_task import DEFAULT_OUTPUT as COPY_MANIFEST, load_manifest, summarize
from comparison.protocol import DEFAULT_PROTOCOL
from dataset.common import DEFAULT_DATA_ROOT, file_record, read_json, sha256_file, utc_now, write_json
from lstm.evaluate import publish
from transformer.model import TransformerConfig, TransformerLM
from .scoring import Scorer

VIEWS = {'best_validation': 'best.pt', 'final_budget': 'final.pt'}
DEFAULT_RESULTS = DEFAULT_DATA_ROOT.parent / 'results' / 'transformer'
CODE_SHA256 = sha256_file(Path(__file__))
SCORER_SHA256 = sha256_file(Path(__file__).with_name('scoring.py'))


def strict_numerics() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def run_label(run_dir: Path) -> str:
    """transformer_<campaign>_<size>_seed<N>, e.g. transformer_transformer_only_250M_3seed_mb16_acc4_l_seed13."""
    run_dir = Path(run_dir)
    return f'transformer_{run_dir.parents[1].name}_{run_dir.parent.name}_{run_dir.name}'


def load_checkpoint(run_dir: Path, view: str, device: str) -> tuple[TransformerLM, dict, dict]:
    """Load one view and check it is the run's selected/final model (as runner.load_model does)."""
    run_dir = Path(run_dir)
    path = run_dir / VIEWS[view]
    summary = read_json(run_dir / 'summary.json')
    if summary.get('status') != 'complete':
        raise ValueError(f'Run is not complete: {run_dir}')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    expected_tokens = summary['best_checkpoint_tokens'] if view == 'best_validation' else summary['consumed_tokens']
    if saved['consumed_tokens'] != expected_tokens:
        raise ValueError(f'{path}: {saved["consumed_tokens"]} tokens, expected {expected_tokens}')
    if view == 'best_validation' and saved['validation']['nll'] != summary['best_validation_nll']:
        raise ValueError(f'{path} is not the validation-selected checkpoint')
    model = TransformerLM(TransformerConfig(**saved['identity']['model']))
    model.load_state_dict(saved['model'], strict=True)
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):
        raise ValueError(f'{path} contains nonfinite weights')
    checkpoint = {'view': view, 'path': str(path), 'sha256': sha256_file(path),
                  'consumed_tokens': int(saved['consumed_tokens']),
                  'validation_nll': float(saved['validation']['nll']) if saved.get('validation') else None}
    return model.to(device).eval(), saved['identity'], checkpoint


def evaluate_copy(scorer: Scorer, identity: dict, checkpoint: dict, label: str, output: Path, *,
                  manifest_root: Path = COPY_MANIFEST, protocol: Path = DEFAULT_PROTOCOL) -> dict:
    manifest, spans = load_manifest(manifest_root, protocol)
    results, arrays = {}, {}
    for (source, length), span in sorted(spans.items()):
        a, b = span['a'].astype(np.int64), span['b'].astype(np.int64)
        nll = {'repeat': np.stack(scorer.windows(np.concatenate([a, a], 1).tolist())),
               'control': np.stack(scorer.windows(np.concatenate([a, b], 1).tolist()))}
        if not all(np.isfinite(v).all() for v in nll.values()):
            raise FloatingPointError(f'Nonfinite copy NLL: {source} L={length}')
        results.setdefault(source, {})[str(length)] = summarize(nll)
        arrays.update({f'{source}_L{length}_{condition}': values for condition, values in nll.items()})
        print(label, checkpoint['view'], source, length,
              f"copy_gain={results[source][str(length)]['all_positions']['copy_gain']:.4f}", flush=True)
    primary = manifest['primary_length']

    def write(staging: Path) -> dict:
        np.savez_compressed(staging / 'per_target_nll.npz', **arrays)
        result = {'schema_version': 1, 'status': 'PASS', 'created_at': utc_now(), 'split': manifest['split'],
                  'start_symbol': 'bos',
                  f'natural_copy_{primary}': results['test_natural_text'][str(primary)]['all_positions']['copy_gain'],
                  'results': results, 'manifest_sha256': sha256_file(Path(manifest_root) / 'manifest.json'),
                  'manifest_provenance': manifest['provenance'], 'model_label': label,
                  'checkpoint': checkpoint, 'run_identity': identity,
                  'adapter_code_sha256': CODE_SHA256, 'scorer_code_sha256': SCORER_SHA256,
                  'torch_version': torch.__version__,
                  'numerics': 'fp32_tf32_disabled_deterministic_eval_mode_fresh_state_per_input',
                  'scores_file': file_record(staging / 'per_target_nll.npz', staging)}
        write_json(staging / 'summary.json', result)
        return result

    return publish(output, write)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, required=True, help='campaign root: <size>/seed<N>/{best,final}.pt')
    parser.add_argument('--views', nargs='+', choices=sorted(VIEWS), default=['best_validation'])
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--manifest', type=Path, default=COPY_MANIFEST)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    strict_numerics()
    runs = sorted(p for p in args.runs.glob('*/seed*') if (p / 'summary.json').is_file())
    if not runs:
        raise FileNotFoundError(f'No runs under {args.runs}')
    for run_dir in runs:
        label = run_label(run_dir)
        for view in args.views:
            output = args.results / label / view / 'copy'
            if output.exists():
                print(label, view, 'already done', flush=True)
                continue
            model, identity, checkpoint = load_checkpoint(run_dir, view, args.device)
            result = evaluate_copy(Scorer(model, args.device, args.batch_size), identity, checkpoint, label,
                                   output, manifest_root=args.manifest)
            print(label, view, 'natural_copy_100', f"{result['natural_copy_100']:.4f}", flush=True)
            del model
            if args.device.startswith('cuda'):
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
