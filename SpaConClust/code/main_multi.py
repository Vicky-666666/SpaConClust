"""SpaConClust fixed-full covariance and known-K entry point.

The default remains the RCC sample. Use --all-samples for all flat h5ad
inputs. Completed samples require matching protocol, input and seed plan.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import traceback
import uuid

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_ROOT = PROJECT_ROOT / 'datasets'
OUTPUT_ROOT = PROJECT_ROOT / 'spacon_fixed_full_results' / 'main'
DATASET = 'h5ad'
RUN_SAMPLE = 'GSM5924030_ffpe_c_2_filtered_feature_bc_matrix_processed'
DATASET_CONFIGS = {
    '10x_DLPFC': {'data_dir': '10x_DLPFC', 'label_col': None, 'layout': 'sample_dirs'},
    'human_breast_cancer': {'data_dir': 'Human_breast_cancer', 'label_col': 'ground_truth', 'layout': 'sample_dirs'},
    'mouse_anterior_brain': {'data_dir': 'Mouse_anterior_brain', 'label_col': 'ground_truth', 'layout': 'sample_dirs'},
    'h5ad': {'data_dir': '', 'label_col': None, 'layout': 'h5ad_flat'},
}
ARGS = {
    'n_top_genes': 3000, 'n_pcs': 50, 'k_spatial': 6, 'graph_orders': [1, 2, 3],
    'hidden_dim': 128, 'embed_dim': 64, 'dropout': .1, 'n_orders': 3,
    'lr': .005, 'phase1_epochs': 400, 'phase2_epochs': 200, 'phase3_epochs': 500,
    'seeds': [42, 123, 456, 789, 999], 'device': 'auto',
    'gmm_covariance_type': 'full', 'gmm_protocol_id': 'fixed_full_known_k_v1',
}


def discover_samples(data_dir, layout):
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f'Data directory not found: {data_dir}')
    if layout == 'h5ad_flat':
        return sorted(path.stem for path in data_dir.glob('*.h5ad') if path.is_file())
    return sorted(path.name for path in data_dir.iterdir()
                  if path.is_dir() and not path.name.startswith(('.', '__')))


def parse_seeds(values):
    if isinstance(values, str):
        values = [values]
    seeds = [int(item) for value in values for item in str(value).split(',') if item.strip()]
    if not seeds or len(seeds) != len(set(seeds)) or any(seed < 0 or seed >= 2 ** 32 for seed in seeds):
        raise ValueError('Seeds must be distinct integers in [0, 2**32).')
    return seeds


def seed_plan_tag(seeds):
    return 'seeds_' + '_'.join(str(seed) for seed in seeds)


def retain_labeled_spots(adata):
    """Do not count textual missing labels as additional reference classes."""
    import pandas as pd
    if 'ground_truth' not in adata.obs:
        raise ValueError('Input has no ground_truth reference labels.')
    labels = pd.Series(adata.obs['ground_truth'], index=adata.obs_names)
    text = labels.astype(str).str.strip()
    valid = labels.notna() & ~text.str.lower().isin(['', 'nan', 'none', 'null', '<na>'])
    if not valid.any():
        raise ValueError('No non-missing reference labels are available.')
    if not valid.all():
        print(f'Excluded {int((~valid).sum())} unlabeled spots before known-K evaluation.')
    return adata[valid.to_numpy()].copy()


def fresh_output_root(path):
    """Fresh creates a new directory and never removes historical results."""
    return Path(path) / ('fresh_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8])


def sample_output_paths(output_root, dataset, sample, adata, cfg):
    from train import checkpoint_signature
    from gmm_protocol import GMM_PROTOCOL_ID
    safe_sample = Path(str(sample)).name
    if safe_sample != str(sample) or safe_sample in {'.', '..'}:
        raise ValueError('Sample must be a basename, not a path.')
    signature = checkpoint_signature(adata, cfg)
    run_root = Path(output_root).resolve() / GMM_PROTOCOL_ID / dataset / safe_sample / ('run_' + signature)
    return run_root, run_root / seed_plan_tag(cfg['seeds'])


def _json_ready(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return str(value) if isinstance(value, Path) else value


def export_training_artifacts(adata, artifacts, cfg, output_dir, ari, nmi):
    """Export each deep seed, keeping averaged-coordinate metrics separate."""
    import numpy as np
    import pandas as pd
    from train import config_signature, training_input_signature, checkpoint_signature
    from gmm_protocol import GMM_PROTOCOL_ID, GMM_COVARIANCE_TYPE
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spots = np.asarray(adata.obs_names).astype(str)
    if len(set(spots)) != len(spots):
        raise ValueError('Spot/barcode identifiers must be unique.')
    saved_spots = np.asarray(artifacts.get('obs_names', spots)).astype(str)
    if not np.array_equal(saved_spots, spots):
        raise ValueError('Returned artifacts are not aligned with the input barcodes.')
    per_seed = artifacts.get('per_seed') or {}
    if {int(seed) for seed in per_seed} != set(cfg['seeds']):
        raise ValueError('Deep results do not cover the exact requested seed plan.')
    truth = np.asarray(adata.obs['ground_truth']).astype(str)
    coords = np.asarray(adata.obsm['spatial'])
    rows = []
    for seed in cfg['seeds']:
        item = per_seed.get(seed, per_seed.get(str(seed)))
        prediction, embedding = np.asarray(item['labels']), np.asarray(item['embedding'])
        if prediction.shape != (len(spots),) or embedding.ndim != 2 or embedding.shape[0] != len(spots):
            raise ValueError(f'Misaligned deep artifacts for seed {seed}.')
        seed_dir = output_dir / 'deep_seeds' / f'seed_{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'spot': spots, 'pred': prediction, 'truth': truth,
                      'spatial_x': coords[:, 0], 'spatial_y': coords[:, 1]}).to_csv(seed_dir / 'labels.csv', index=False)
        np.savez_compressed(seed_dir / 'embedding.npz', embedding=embedding, obs_names=spots)
        row = {'seed': int(seed), 'status': 'complete', 'ARI': float(item['ari']),
               'NMI': float(item['nmi']), 'Purity': float(item.get('purity', np.nan))}
        rows.append(row)
        (seed_dir / 'metrics.json').write_text(json.dumps(_json_ready(row), indent=2), encoding='utf-8')
    pd.DataFrame(rows).to_csv(output_dir / 'per_seed_metrics.csv', index=False)
    representative, embedding = np.asarray(artifacts['labels']), np.asarray(artifacts['embedding'])
    if representative.shape != (len(spots),) or embedding.shape[0] != len(spots):
        raise ValueError('Representative labels/embedding are misaligned.')
    pd.DataFrame({'spot': spots, 'pred': representative, 'truth': truth,
                  'spatial_x': coords[:, 0], 'spatial_y': coords[:, 1]}).to_csv(output_dir / 'labels.csv', index=False)
    np.savez_compressed(output_dir / 'embedding.npz', embedding=embedding, obs_names=spots)
    summary = {
        'status': 'complete', 'protocol_id': GMM_PROTOCOL_ID, 'covariance_type': GMM_COVARIANCE_TYPE,
        'K_source': 'number_of_reference_classes', 'known_K': int(adata.obs['ground_truth'].nunique()),
        'sample': str(cfg.get('sample_id', '')), 'n_spots': len(spots), 'seeds': list(cfg['seeds']),
        'config_signature': config_signature(cfg), 'input_signature': training_input_signature(adata),
        'checkpoint_signature': checkpoint_signature(adata, cfg),
        'ARI': float(ari), 'NMI': float(nmi), 'Purity': artifacts.get('mean_Purity'),
        'ARI_sd': artifacts.get('std_ARI'), 'NMI_sd': artifacts.get('std_NMI'),
        'Purity_sd': artifacts.get('std_Purity'), 'representative_seed': artifacts.get('seed'),
        'ensemble_ARI': artifacts.get('ensemble_ARI'), 'ensemble_NMI': artifacts.get('ensemble_NMI'),
        'baseline_ARI': artifacts.get('baseline_ARI'), 'baseline_NMI': artifacts.get('baseline_NMI'),
        'baseline_used_as_main_result': False,
        'representative_partition': 'clustering_of_averaged_embedding_coordinates', 'config': cfg,
    }
    temporary = output_dir / 'summary.json.tmp'
    temporary.write_text(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(output_dir / 'summary.json')
    return _json_ready(summary)


def completed_summary(output_dir, adata, cfg):
    import numpy as np
    from train import checkpoint_signature
    from gmm_protocol import GMM_PROTOCOL_ID, GMM_COVARIANCE_TYPE
    output_dir = Path(output_dir)
    try:
        summary = json.loads((output_dir / 'summary.json').read_text(encoding='utf-8'))
        if (summary.get('status') != 'complete' or summary.get('protocol_id') != GMM_PROTOCOL_ID
                or summary.get('covariance_type') != GMM_COVARIANCE_TYPE
                or summary.get('checkpoint_signature') != checkpoint_signature(adata, cfg)
                or summary.get('seeds') != list(cfg['seeds'])):
            return None
        with np.load(output_dir / 'embedding.npz', allow_pickle=False) as data:
            if not np.array_equal(data['obs_names'].astype(str), np.asarray(adata.obs_names).astype(str)):
                return None
        for seed in cfg['seeds']:
            if not (output_dir / 'deep_seeds' / f'seed_{seed}' / 'labels.csv').is_file():
                return None
        return summary
    except (OSError, ValueError, KeyError):
        return None


def _parser():
    parser = argparse.ArgumentParser(description='SpaConClust fixed full covariance, known-K evaluation')
    parser.add_argument('-d', '--dataset', choices=list(DATASET_CONFIGS), default=DATASET)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('-s', '--sample', default=None)
    selection.add_argument('--all-samples', action='store_true', help='Select all samples, including all flat h5ad inputs')
    parser.add_argument('--data-dir', default=str(DATA_ROOT))
    parser.add_argument('--output-dir', default=str(OUTPUT_ROOT))
    parser.add_argument('--seeds', nargs='+', default=ARGS['seeds'], help='Space or comma separated actual seeds')
    parser.add_argument('--learning-rate', type=float, default=ARGS['lr'],
                        help='Base learning rate (default: %(default)s)')
    parser.add_argument('--phase1', type=int, default=ARGS['phase1_epochs'])
    parser.add_argument('--phase2', type=int, default=ARGS['phase2_epochs'])
    parser.add_argument('--phase3', type=int, default=ARGS['phase3_epochs'])
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--fresh', action='store_true', help='Use new output directory; preserve old files')
    parser.add_argument('--list-samples', action='store_true', help='List inputs without loading/training')
    return parser


def main(argv=None):
    parser, args = _parser(), None
    args = parser.parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds)
        if min(args.phase1, args.phase2, args.phase3) < 1:
            raise ValueError('All phases must have positive epoch counts.')
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError('The base learning rate must be positive and finite.')
        dataset_cfg = DATASET_CONFIGS[args.dataset]
        data_dir = Path(args.data_dir).resolve() / dataset_cfg['data_dir']
        available = discover_samples(data_dir, dataset_cfg['layout'])
        requested = args.sample
        if requested is None and args.dataset == 'h5ad' and not args.all_samples:
            requested = RUN_SAMPLE
        if requested and requested.endswith('.h5ad'):
            requested = requested[:-5]
        samples = [requested] if requested else available
        if not samples or any(sample not in available for sample in samples):
            raise ValueError('Unknown/empty selection; inspect --list-samples with --all-samples.')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.list_samples:
        print('\n'.join(available if args.all_samples else samples))
        return 0
    import pandas as pd
    import torch
    from utils_multi import load_sample, preprocess, build_spatial_knn_graph, normalize_adjacency, compute_multi_order_adj
    from train import run_pipeline
    from gmm_protocol import get_protocol_metadata
    cfg = dict(ARGS, seeds=seeds, lr=args.learning_rate, phase1_epochs=args.phase1, phase2_epochs=args.phase2,
               phase3_epochs=args.phase3, device=('cuda' if torch.cuda.is_available() else 'cpu')
               if args.device == 'auto' else args.device)
    output_root = fresh_output_root(args.output_dir) if args.fresh else Path(args.output_dir)
    invocation = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    rows = []
    for sid in samples:
        try:
            adata = load_sample(str(data_dir), sid, dataset_cfg['label_col'])
            adata = retain_labeled_spots(adata)
            adata.var_names_make_unique()
            adata = preprocess(adata, n_top_genes=cfg['n_top_genes'], n_pcs=cfg['n_pcs'])
            run_root, output_dir = sample_output_paths(output_root, args.dataset, sid, adata, cfg)
            sample_cfg = dict(cfg, sample_id=sid, checkpoint_dir=str(run_root / 'checkpoints'))
            summary = completed_summary(output_dir, adata, sample_cfg)
            if summary is None:
                coords = adata.obsm['spatial']
                graph = normalize_adjacency(build_spatial_knn_graph(coords, k=cfg['k_spatial']))
                orders = compute_multi_order_adj(graph, orders=cfg['graph_orders'])
                artifacts, ari, nmi = run_pipeline(adata, orders, graph, sample_cfg)
                summary = export_training_artifacts(adata, artifacts, sample_cfg, output_dir, ari, nmi)
            else:
                print(f'[reuse] {sid}: exact protocol/config/input/seed plan matched')
            rows.append({'sample': sid, **{key: summary.get(key) for key in ['status', 'ARI', 'NMI', 'Purity', 'ARI_sd', 'NMI_sd', 'Purity_sd', 'n_spots', 'checkpoint_signature']}, 'output_dir': str(output_dir)})
        except Exception as error:
            traceback.print_exc()
            rows.append({'sample': sid, 'status': 'failed', 'ARI': None, 'NMI': None,
                         'Purity': None, 'error': f'{type(error).__name__}: {error}'})
        table_dir = Path(output_root) / get_protocol_metadata()['protocol_id'] / args.dataset
        table_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(table_dir / ('results_' + invocation + '.csv'), index=False)
    good = pd.DataFrame([row for row in rows if row['status'] == 'complete'])
    if len(good) == len(rows) and len(good):
        print('Unweighted sample means, including valid negative ARI:')
        print(good[['ARI', 'NMI', 'Purity']].mean().to_string())
    else:
        print('Incomplete sample set: no combined mean reported; inspect failed rows.')
    print('Invocation summary: ' + str(table_dir / ('results_' + invocation + '.csv')))
    return 0 if all(row['status'] == 'complete' for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
