"""Parameter diagnostics with fixed-full GMM, per-seed artifacts and safe IDs.

    python run_sensitivity.py --seeds 42,123,456,789,999
    python run_sensitivity.py --seed 42
    python run_sensitivity.py --dataset 10x_DLPFC --sample 151507 --seeds 42

This is the previous diagnostic training path, now with fixed covariance.
Legacy root sensitivity_results.csv is never used as a skip cache.
"""
import argparse
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
CODE_DIR = BASE / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
DATA_ROOT = BASE / 'datasets'
SAMPLE = 'GSM5924030_ffpe_c_2_filtered_feature_bc_matrix_processed'
DEFAULT_OUTPUT = BASE / 'spacon_fixed_full_results' / 'sensitivity'
OUT = DEFAULT_OUTPUT / 'sensitivity_results.csv'

GRID = {
    'k_spatial': [4, 6, 8, 10],
    'n_orders': [1, 2, 3],
    'hidden_dim': [64, 128, 256],
    'embed_dim': [32, 64, 128],
    'lr': [0.001, 0.005, 0.01],
    'n_top_genes': [1000, 2000, 3000],
}
_pp_cache = {}


def get_pp(n_top_genes, data_dir=DATA_ROOT, sample=SAMPLE, label_col=None, n_pcs=50):
    from utils_multi import load_sample, preprocess

    key = (str(Path(data_dir).resolve()), str(sample), label_col,
           int(n_top_genes), int(n_pcs))
    if key not in _pp_cache:
        data = load_sample(str(data_dir), sample, label_col)
        data.var_names_make_unique()
        _pp_cache[key] = preprocess(data, n_top_genes=n_top_genes, n_pcs=n_pcs)
    return _pp_cache[key]


def main(argv=None):
    from run_ablation import DATASETS, parse_seeds, sample_input

    parser = argparse.ArgumentParser(description='Fixed-full GMM parameter diagnostics')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--seeds', nargs='+', default=None,
                           help='42,123 or 42 123; use all five seeds for final plots')
    selection.add_argument('--seed', type=int, default=None,
                           help='Backward-compatible single seed (default 42)')
    parser.add_argument('--phase1', type=int)
    parser.add_argument('--phase2', type=int)
    parser.add_argument('--phase3', type=int)
    parser.add_argument('--dataset', choices=list(DATASETS), default='h5ad')
    parser.add_argument('--sample', default=None)
    parser.add_argument('--data-dir', default=str(DATA_ROOT))
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--list-samples', action='store_true')
    args = parser.parse_args(argv)
    seeds = parse_seeds(args.seeds if args.seeds is not None else
                        [str(args.seed if args.seed is not None else 42)], parser)
    for key in ['phase1', 'phase2', 'phase3']:
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error('Explicit epoch counts must be positive.')
    data_dir, label_col, sample = sample_input(args, parser)
    if args.list_samples:
        return 0

    from ablation_core import run_once, DEFAULT_ARGS, update_experiment_index
    from gmm_protocol import GMM_PROTOCOL_ID, get_protocol_metadata
    from train import training_input_signature
    from benchmark_publication_io import (
        run_sample_seeds, record_sample_failure, write_dataset_summary,
    )

    source_files = [__file__, BASE / 'ablation_core.py', BASE / 'run_ablation.py',
                    *(CODE_DIR / name for name in ['gmm_protocol.py', 'train.py',
                       'model.py', 'utils.py', 'utils_multi.py'])]
    summaries = []
    print(f'Fixed GMM: full; K: known reference classes; seeds={seeds}')
    for parameter, values in GRID.items():
        for value in values:
            cfg = dict(DEFAULT_ARGS)
            cfg[parameter] = value
            if parameter == 'n_orders':
                cfg['graph_orders'] = list(range(1, int(value) + 1))
            for phase in [1, 2, 3]:
                override = getattr(args, f'phase{phase}')
                if override is not None:
                    cfg[f'phase{phase}_epochs'] = override
            config = {
                'experiment': 'sensitivity', 'param': parameter, 'value': value,
                'training': cfg, 'gmm_protocol': get_protocol_metadata(),
                'input_dir': str(data_dir),
                'preprocessing_protocol': 'legacy_wrapper_order_preserved',
                'diagnostic_path_notes': 'AE without cosine schedule; smoothed pseudo-label initialization retained',
            }
            try:
                prepared = get_pp(cfg['n_top_genes'], data_dir=data_dir,
                                  sample=sample, label_col=label_col, n_pcs=cfg['n_pcs'])
                config['training_input_signature'] = training_input_signature(prepared)

                def execute_seed(data, known_k, seed):
                    result = run_once(data, cfg, {}, seed=seed)
                    if result['n_clusters'] != known_k:
                        raise ValueError('Known-K count differs from valid reference evaluation labels; inspect missing labels.')
                    return {'pred': result['labels'], 'embedding': result['embedding'],
                            'backend': 'SpaConClust_diagnostic_fixed_full_GMM',
                            'details': {'param': parameter, 'value': value,
                                        'protocol': result['protocol']}}

                summary = run_sample_seeds(
                    'SpaConClust_sensitivity', args.dataset, sample, prepared, seeds,
                    config, execute_seed, args.output_dir, source_files=source_files)
            except Exception as error:
                summary = record_sample_failure(
                    args.output_dir, 'SpaConClust_sensitivity', args.dataset,
                    sample, seeds, config, error)
                print(f'FAILED {parameter}={value}: {type(error).__name__}: {error}', file=sys.stderr)
            update_experiment_index(
                args.output_dir, 'sensitivity_results.csv', summary,
                {'param': parameter, 'value': value, 'experiment': 'sensitivity'})
            summary['gmm_protocol_id'] = GMM_PROTOCOL_ID
            summaries.append(summary)
            write_dataset_summary(
                args.output_dir, 'SpaConClust_sensitivity', args.dataset, summaries)
            print(f'{parameter}={value}: {summary["status"]} | {summary["run_dir"]}')
    return 0 if all(s['status'] == 'complete' for s in summaries) else 1


if __name__ == '__main__':
    raise SystemExit(main())
