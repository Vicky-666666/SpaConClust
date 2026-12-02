"""Run diagnostic ablations using fixed-full GMM and complete seed exports.

No covariance is selected using reference ARI. K remains the reference class
count. Old ablation_results.csv is not read or overwritten.

    python run_ablation.py --seeds 42,123,456,789,999
    python run_ablation.py --dataset 10x_DLPFC --sample 151507 --seeds 42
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
DEFAULT_OUTPUT = BASE / 'spacon_fixed_full_results' / 'ablation'
OUT = DEFAULT_OUTPUT / 'ablation_results.csv'

ABLATIONS = [
    ('Full', {}),
    ('w/o multi-scale features', {'no_multiscale': True}),
    ('w/o GCN branch', {'no_gcn': True}),
    ('w/o gate (fixed 0.5)', {'no_gate': True}),
    ('w/o contrastive learning', {'no_contrastive': True}),
    ('w/o spatial smoothness', {'no_smoothness': True}),
    ('w/o cluster refinement', {'no_refine': True}),
]
DATASETS = {
    'h5ad': ('', None, 'h5ad_flat'),
    '10x_DLPFC': ('10x_DLPFC', None, 'sample_dirs'),
    'Human_breast_cancer': ('Human_breast_cancer', 'ground_truth', 'sample_dirs'),
    'Mouse_anterior_brain': ('Mouse_anterior_brain', 'ground_truth', 'sample_dirs'),
}


def parse_seeds(tokens, parser):
    try:
        seeds = [int(s) for token in tokens for s in str(token).split(',') if s.strip()]
    except ValueError:
        parser.error('Seeds must be integers separated by commas or spaces.')
    if not seeds or len(seeds) != len(set(seeds)) or any(s < 0 or s >= 2 ** 32 for s in seeds):
        parser.error('Provide distinct seeds in [0, 2**32).')
    return seeds


def sample_input(args, parser):
    relative, label_col, layout = DATASETS[args.dataset]
    data_dir = Path(args.data_dir).expanduser().resolve() / relative
    if not data_dir.is_dir():
        parser.error('Data directory not found: ' + str(data_dir))
    if layout == 'h5ad_flat':
        available = sorted(p.stem for p in data_dir.glob('*.h5ad'))
    else:
        available = sorted(p.name for p in data_dir.iterdir()
                           if p.is_dir() and not p.name.startswith(('.', '__')))
    if args.list_samples:
        for name in available:
            print(name)
        return data_dir, label_col, None
    sample = args.sample or (SAMPLE if args.dataset == 'h5ad' else None)
    if sample and layout == 'h5ad_flat' and sample.endswith('.h5ad'):
        sample = sample[:-5]
    if sample not in available:
        parser.error('Select an existing sample with --sample; use --list-samples to inspect inputs.')
    return data_dir, label_col, sample


def main(argv=None):
    parser = argparse.ArgumentParser(description='Fixed-full GMM diagnostic ablations')
    parser.add_argument('--seeds', nargs='+', default=['42'], help='42,123 or 42 123; use all five seeds for the final comparison')
    parser.add_argument('--phase1', type=int)
    parser.add_argument('--phase2', type=int)
    parser.add_argument('--phase3', type=int)
    parser.add_argument('--dataset', choices=list(DATASETS), default='h5ad')
    parser.add_argument('--sample', default=None)
    parser.add_argument('--data-dir', default=str(DATA_ROOT))
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--list-samples', action='store_true')
    args = parser.parse_args(argv)
    seeds = parse_seeds(args.seeds, parser)
    for key in ['phase1', 'phase2', 'phase3']:
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error('Explicit epoch counts must be positive.')
    data_dir, label_col, sample = sample_input(args, parser)
    if args.list_samples:
        return 0

    from ablation_core import run_once, DEFAULT_ARGS, update_experiment_index
    from gmm_protocol import GMM_PROTOCOL_ID, get_protocol_metadata
    from train import training_input_signature
    from utils_multi import load_sample, preprocess
    from benchmark_publication_io import (
        run_sample_seeds, record_sample_failure, write_dataset_summary,
    )

    cfg = dict(DEFAULT_ARGS)
    for phase in [1, 2, 3]:
        override = getattr(args, f'phase{phase}')
        if override is not None:
            cfg[f'phase{phase}_epochs'] = override
    source_files = [__file__, BASE / 'ablation_core.py',
                    *(CODE_DIR / name for name in ['gmm_protocol.py', 'train.py',
                       'model.py', 'utils.py', 'utils_multi.py'])]
    prepared = None
    preprocessing_error = None
    try:
        prepared = load_sample(str(data_dir), sample, label_col)
        prepared.var_names_make_unique()
        prepared = preprocess(prepared, n_top_genes=cfg['n_top_genes'], n_pcs=cfg['n_pcs'])
    except Exception as error:
        preprocessing_error = error
    summaries = []
    print(f'Fixed GMM: full; K: known reference classes; seeds={seeds}')
    print('Diagnostic AE schedule and smoothed pseudo initialization are retained.')
    for name, ablation in ABLATIONS:
        config = {
            'experiment': 'ablation', 'config': name, 'training': cfg,
            'ablation_flags': ablation, 'gmm_protocol': get_protocol_metadata(),
            'input_dir': str(data_dir),
            'preprocessing_protocol': 'legacy_wrapper_order_preserved',
            'diagnostic_path_notes': 'AE without cosine schedule; smoothed pseudo-label initialization retained',
        }
        try:
            if preprocessing_error is not None:
                raise preprocessing_error
            config['training_input_signature'] = training_input_signature(prepared)

            def execute_seed(data, known_k, seed):
                result = run_once(data, cfg, ablation, seed=seed)
                if result['n_clusters'] != known_k:
                    raise ValueError('Known-K count differs from valid reference evaluation labels; inspect missing labels.')
                return {'pred': result['labels'], 'embedding': result['embedding'],
                        'backend': 'SpaConClust_diagnostic_fixed_full_GMM',
                        'details': {'ablation': name, 'flags': ablation,
                                    'protocol': result['protocol']}}

            summary = run_sample_seeds(
                'SpaConClust_ablation', args.dataset, sample, prepared, seeds,
                config, execute_seed, args.output_dir, source_files=source_files)
        except Exception as error:
            summary = record_sample_failure(
                args.output_dir, 'SpaConClust_ablation', args.dataset,
                sample, seeds, config, error)
            print(f'FAILED {name}: {type(error).__name__}: {error}', file=sys.stderr)
        update_experiment_index(args.output_dir, 'ablation_results.csv', summary,
                                {'config': name, 'experiment': 'ablation'})
        summary['gmm_protocol_id'] = GMM_PROTOCOL_ID
        summaries.append(summary)
        write_dataset_summary(args.output_dir, 'SpaConClust_ablation', args.dataset, summaries)
        print(f'{name}: {summary["status"]} | {summary["run_dir"]}')
    return 0 if all(s['status'] == 'complete' for s in summaries) else 1


if __name__ == '__main__':
    raise SystemExit(main())
