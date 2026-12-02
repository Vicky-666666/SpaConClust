"""
ablation_core.py
================
SpaConClust 的可开关训练核心，供消融实验与参数敏感性分析复用。
不修改原算法代码；只复用 model/utils。

run_once returns metrics, native labels/embedding, and fixed-GMM metadata.
ablate 支持: no_multiscale, no_gcn, no_gate, no_contrastive, no_smoothness, no_refine

The diagnostic training path retains its previous AE optimizer schedule and
smoothed pseudo-label initialization. Fixing GMM selection does not claim that
this path has otherwise been made identical to the main training routine.
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

BASE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = None
for _n in os.listdir(BASE):
    _p = os.path.join(BASE, _n)
    if os.path.isdir(_p) and os.path.isfile(os.path.join(_p, "utils_multi.py")):
        CODE_DIR = _p
        break
if CODE_DIR:
    sys.path.insert(0, CODE_DIR)

from utils_multi import (build_spatial_knn_graph, normalize_adjacency,
                         compute_multi_order_adj, spatial_smoothing,
                         purity_score, compute_metrics)
from model import SpaConClust, barlow_twins_loss, spatial_smoothness_loss
from train import build_multiscale_features
from gmm_protocol import (fit_fixed_gmm, get_protocol_metadata,
                          GMM_COVARIANCE_TYPE, GMM_PROTOCOL_ID,
                          validate_protocol_config)


def _augment_adj(A_t, drop_ratio=0.1):
    A_aug = A_t.clone()
    N = A_aug.shape[0]
    edge_mask = torch.rand(N, N, device=A_t.device) < drop_ratio
    edge_mask = edge_mask & (A_aug > 0)
    edge_mask.fill_diagonal_(False)
    A_aug[edge_mask] = 0
    degrees = A_aug.sum(dim=1, keepdim=True)
    degrees[degrees == 0] = 1.0
    d_inv_sqrt = torch.pow(degrees, -0.5)
    return d_inv_sqrt * A_aug * d_inv_sqrt.T


def _cluster(Z, n_clusters, coords, labels_true, seed):
    """Predict with fixed full covariance, then evaluate without selection."""
    lbl = spatial_smoothing(
        fit_fixed_gmm(Z, n_clusters, seed=seed, n_init=20),
        coords, k=10, n_iter=5)
    ari, nmi = compute_metrics(labels_true, lbl)
    return ari, nmi, lbl


def run_once(adata, args, ablate=None, seed=42, verbose=False):
    validate_protocol_config(args)
    ablate = ablate or {}
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = args.get('device', 'cpu')
    coords = np.asarray(adata.obsm['spatial'])
    labels_true = adata.obs['ground_truth'].values
    n_clusters = int(adata.obs['ground_truth'].nunique())
    lr = args['lr']

    A_norm = normalize_adjacency(build_spatial_knn_graph(coords, k=args['k_spatial']))
    A_np = A_norm.toarray() if hasattr(A_norm, 'toarray') else np.asarray(A_norm)
    multi = compute_multi_order_adj(A_norm, orders=args['graph_orders'])
    n_orders = args['n_orders']
    use_graph = not ablate.get('no_gcn')

    pca = adata.obsm['X_pca'].astype(np.float32)
    X_multi = pca.astype(np.float32) if ablate.get('no_multiscale') \
        else build_multiscale_features(pca, A_np)

    X_t = torch.FloatTensor(X_multi).to(device)
    A_t = torch.FloatTensor(A_np).to(device)
    multi_A_t = None
    if use_graph:
        multi_A_t = [torch.FloatTensor(multi[o].toarray()).to(device)
                     for o in range(1, n_orders + 1) if o in multi]
        if not multi_A_t:
            multi_A_t = None

    model = SpaConClust(in_dim=X_multi.shape[1], hidden_dim=args['hidden_dim'],
                        embed_dim=args['embed_dim'], n_clusters=n_clusters,
                        dropout=args['dropout'],
                        n_orders=len(multi_A_t) if multi_A_t else 1).to(device)

    if ablate.get('no_gate'):
        with torch.no_grad():
            model.gate.fill_(0.0)
        model.gate.requires_grad_(False)

    def enc(x, aug_adj=None):
        if not use_graph:
            return model.encode(x)
        if aug_adj is not None:
            return model.encode(x, A_norm=aug_adj)
        return model.encode(x, multi_A=multi_A_t)

    smooth = (lambda z: spatial_smoothness_loss(z, A_t)) if not ablate.get('no_smoothness') \
        else (lambda z: torch.zeros((), device=device))

    # ---- Phase 1: autoencoder ----
    opt1 = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    for _ in range(args['phase1_epochs']):
        model.train(); opt1.zero_grad()
        Z = enc(X_t)
        loss = 10 * F.mse_loss(model.reconstruct(Z), X_t) + 0.5 * smooth(Z)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt1.step()
    if verbose:
        print("    P1 done")

    # ---- Phase 2: Barlow Twins ----
    if not ablate.get('no_contrastive'):
        opt2 = optim.Adam(model.parameters(), lr=lr * 0.5, weight_decay=1e-5)
        for _ in range(args['phase2_epochs']):
            model.train(); opt2.zero_grad()
            m1 = (torch.rand_like(X_t) > 0.2).float()
            m2 = (torch.rand_like(X_t) > 0.3).float()
            noise = torch.randn_like(X_t) * 0.15
            if use_graph:
                Z1 = model.encode(X_t * m1, A_norm=_augment_adj(A_t, 0.1))
                Z2 = model.encode(X_t * m2 + noise, A_norm=_augment_adj(A_t, 0.15))
            else:
                Z1 = model.encode(X_t * m1)
                Z2 = model.encode(X_t * m2 + noise)
            loss = barlow_twins_loss(model.project(Z1), model.project(Z2)) + 0.1 * smooth(Z1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
        if verbose:
            print("    P2 done")

    # ---- Phase 3: GMM pseudo-label refinement ----
    if not ablate.get('no_refine'):
        model.eval()
        with torch.no_grad():
            Z_np = enc(X_t).cpu().numpy()
        # Preserve this diagnostic path's smoothed initialization, while labels
        # and reference ARI no longer participate in the GMM fitting choice.
        pseudo = spatial_smoothing(
            fit_fixed_gmm(Z_np, n_clusters, seed=seed, n_init=20),
            coords, k=10, n_iter=5)
        opt3 = optim.Adam(model.parameters(), lr=lr * 0.3, weight_decay=1e-5)
        for ep in range(args['phase3_epochs']):
            model.train(); opt3.zero_grad()
            Z = enc(X_t)
            loss = (F.cross_entropy(model.cluster_logits(Z),
                                    torch.LongTensor(pseudo).to(device))
                    + 0.05 * F.mse_loss(model.reconstruct(Z), X_t)
                    + 0.1 * smooth(Z))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt3.step()
            if (ep + 1) % 100 == 0:
                with torch.no_grad():
                    pseudo = model.cluster_logits(enc(X_t)).argmax(1).cpu().numpy()
        if verbose:
            print("    P3 done")

    # ---- final clustering ----
    model.eval()
    with torch.no_grad():
        Zf = enc(X_t).cpu().numpy()
    ari, nmi, lbl = _cluster(Zf, n_clusters, coords, labels_true, seed)
    return {'ARI': float(ari), 'NMI': float(nmi),
            'Purity': float(purity_score(labels_true, lbl)),
            'labels': np.asarray(lbl), 'embedding': np.asarray(Zf),
            'n_clusters': n_clusters, 'protocol': get_protocol_metadata()}


DEFAULT_ARGS = {
    'n_top_genes': 3000, 'n_pcs': 50, 'k_spatial': 6, 'graph_orders': [1, 2, 3],
    'hidden_dim': 128, 'embed_dim': 64, 'dropout': 0.1, 'n_orders': 3, 'lr': 0.005,
    'phase1_epochs': 400, 'phase2_epochs': 200, 'phase3_epochs': 500,
    'gmm_covariance_type': GMM_COVARIANCE_TYPE,
    'gmm_protocol_id': GMM_PROTOCOL_ID,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}


def update_experiment_index(output_dir, filename, summary, dimensions):
    """Maintain a per-seed index without mixing configurations or old outputs.

    Individual run directories remain the authoritative artifacts. The index
    includes failed rows with unavailable metrics and retains other run IDs.
    """
    from pathlib import Path
    import pandas as pd
    from benchmark_publication_io import _file_lock, _write_csv, _write_json

    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    identity_types = {'method': str, 'dataset': str, 'sample': str, 'run_id': str,
                      'seed': str}
    current = pd.read_csv(Path(summary['run_dir']) / 'per_seed_metrics.csv',
                          encoding='utf-8-sig', dtype=identity_types)
    for key, value in dimensions.items():
        current[key] = value
    current['gmm_protocol_id'] = GMM_PROTOCOL_ID
    current['gmm_covariance_type'] = GMM_COVARIANCE_TYPE
    current['run_dir'] = summary['run_dir']
    current['run_id'] = summary['run_id']
    target = directory / filename
    with _file_lock(directory / ('.' + filename + '.lock')):
        previous = (pd.read_csv(target, encoding='utf-8-sig', dtype=identity_types)
                    if target.exists() else pd.DataFrame())
        combined = pd.concat([previous, current], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=['method', 'dataset', 'sample', 'run_id', 'seed'], keep='last')
        _write_csv(target, combined)
    summary.update(dimensions)
    summary['gmm_protocol_id'] = GMM_PROTOCOL_ID
    summary['gmm_covariance_type'] = GMM_COVARIANCE_TYPE
    _write_json(Path(summary['run_dir']) / 'summary.json', summary)
    return target
