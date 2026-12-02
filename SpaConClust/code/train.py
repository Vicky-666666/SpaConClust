
import os
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.decomposition import PCA

from model import SpaConClust, barlow_twins_loss, spatial_smoothness_loss
from utils import compute_metrics, purity_score, spatial_smoothing, sparse_to_tensor
from gmm_protocol import (GMM_PROTOCOL_ID, GMM_COVARIANCE_TYPE,
                          fit_fixed_gmm, get_protocol_metadata,
                          validate_protocol_config)


_SIG_KEYS = [
    'n_top_genes', 'n_pcs', 'k_spatial', 'hidden_dim', 'embed_dim',
    'dropout', 'lr', 'phase1_epochs', 'phase2_epochs', 'phase3_epochs',
    'graph_orders', 'n_orders', 'device',
]


def config_signature(args):
    """Hash model settings, fixed GMM rule, dependencies and actual source files."""
    validate_protocol_config(args)
    directory = Path(__file__).resolve().parent
    sources = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ['train.py', 'model.py', 'utils.py', 'utils_multi.py', 'gmm_protocol.py']
    }
    identity = {
        'settings': {key: args.get(key) for key in _SIG_KEYS},
        'gmm_protocol': get_protocol_metadata(), 'source_sha256': sources,
        'dependencies': {'numpy': np.__version__, 'torch': torch.__version__,
                         'scikit_learn': sklearn.__version__},
    }
    data = json.dumps(identity, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()[:16]


def _hash_array(digest, array):
    array = np.asarray(array)
    digest.update(str((array.shape, str(array.dtype))).encode('utf-8'))
    if array.dtype.kind in 'OUS':
        digest.update(json.dumps(array.astype(str).tolist(), ensure_ascii=False).encode('utf-8'))
    else:
        digest.update(np.ascontiguousarray(array).tobytes())


def training_input_signature(adata):
    """Identify the actual ordered PCA, coordinates, barcodes and evaluation labels."""
    digest = hashlib.sha256()
    for array in [np.asarray(adata.obs_names).astype(str),
                  np.asarray(adata.var_names).astype(str),
                  adata.obsm['X_pca'], adata.obsm['spatial'],
                  np.asarray(adata.obs['ground_truth']).astype(str)]:
        _hash_array(digest, array)
    return digest.hexdigest()


def checkpoint_signature(adata, args):
    """Sample-specific cache signature, independent of the requested seed subset."""
    return config_signature(args) + '_' + training_input_signature(adata)[:16]


def _cache_metadata(adata, args, n_clusters):
    conf = config_signature(args)
    data = training_input_signature(adata)
    return {
        **get_protocol_metadata(), 'config_signature': conf,
        'input_signature': data, 'checkpoint_signature': conf + '_' + data[:16],
        'known_K': int(n_clusters), 'obs_names': np.asarray(adata.obs_names).astype(str),
    }


def _json_metadata(metadata):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in metadata.items()}


def _save_checkpoint(path, metadata, kind, embedding, labels, ari, nmi, purity, seed):
    temporary = str(path) + '.tmp'
    payload = {key: np.asarray(value) for key, value in metadata.items()}
    with open(temporary, 'wb') as file:
        np.savez_compressed(file, **payload, checkpoint_kind=kind, seed=int(seed),
                            embedding=np.asarray(embedding), labels=np.asarray(labels),
                            ari=float(ari), nmi=float(nmi), purity=float(purity))
    os.replace(temporary, path)


def _load_checkpoint(path, expected, kind, seed, labels_true):
    """Refuse legacy or mismatched caches and verify metrics against saved labels."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            for key in ['protocol_id', 'covariance_type', 'config_signature',
                        'input_signature', 'checkpoint_signature']:
                if str(saved[key].item()) != str(expected[key]):
                    raise ValueError('cache metadata mismatch: ' + key)
            if str(saved['checkpoint_kind'].item()) != kind or int(saved['seed']) != int(seed):
                raise ValueError('cache kind or seed mismatch')
            if int(saved['known_K']) != expected['known_K'] or not np.array_equal(saved['obs_names'], expected['obs_names']):
                raise ValueError('cache known K or barcode order mismatch')
            embedding, labels = saved['embedding'].copy(), saved['labels'].copy()
            if embedding.ndim != 2 or embedding.shape[0] != len(labels_true) or not np.isfinite(embedding).all():
                raise ValueError('invalid cached embedding')
            if labels.ndim != 1 or len(labels) != len(labels_true):
                raise ValueError('invalid cached labels')
            ari, nmi = compute_metrics(labels_true, labels)
            purity = float(purity_score(labels_true, labels))
            recorded = [float(saved['ari']), float(saved['nmi']), float(saved['purity'])]
            if not np.allclose(recorded, [ari, nmi, purity], rtol=1e-10, atol=1e-12):
                raise ValueError('cached metrics do not match cached labels')
        return {'embedding': embedding, 'labels': labels, 'ari': float(ari),
                'nmi': float(nmi), 'purity': purity, 'seed': int(seed)}
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(f'  [cache ignored] {path}: {error}')
        return None


def _save_progress(ckpt_dir, sig, seeds, per_seed, mean_ari, mean_nmi, metadata=None):
    """把每个 seed 的进度写入 progress_<sig>.json，便于中断后续跑。"""
    path = os.path.join(ckpt_dir, f'progress_{sig}.json')
    os.makedirs(ckpt_dir, exist_ok=True)
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as file:
        json.dump({
            'seeds_all': [int(seed) for seed in seeds], 'per_seed': per_seed,
            'mean_ARI': float(mean_ari), 'mean_NMI': float(mean_nmi),
            'protocol': _json_metadata(metadata or get_protocol_metadata()),
        }, file, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def _cluster_embedding(Z, n_clusters, coords, labels_true, seed=42):
    """Predict with the fixed-full rule; reference labels enter only evaluation."""
    labels = fit_fixed_gmm(Z, n_clusters, seed=seed, n_init=20)
    labels = spatial_smoothing(labels, coords, k=10, n_iter=5)
    ari, nmi = compute_metrics(labels_true, labels)
    return float(ari), float(nmi), labels


def build_multiscale_features(pca_features, A_dense):

    A = A_dense.astype(np.float64) if A_dense.dtype != np.float64 else A_dense
    X = pca_features.astype(np.float64) if pca_features.dtype != np.float64 else pca_features
    A2 = A @ A

    # 拼接原始特征、一阶聚合、二阶聚合
    X_multi = np.hstack([X, A @ X, A2 @ X])

    # PCA降维到原始维度，去除冗余，防止梯度爆炸
    n_comp = min(X.shape[1], X_multi.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    return pca.fit_transform(X_multi).astype(np.float32)


def _augment_adj(A_t, drop_ratio=0.1):

    A_aug = A_t.clone()
    N = A_aug.shape[0]

    # 随机选择要丢弃的边
    edge_mask = torch.rand(N, N, device=A_t.device) < drop_ratio
    edge_mask = edge_mask & (A_aug > 0)
    edge_mask.fill_diagonal_(False)
    A_aug[edge_mask] = 0

    # 重新对称归一化
    degrees = A_aug.sum(dim=1, keepdim=True)
    degrees[degrees == 0] = 1.0
    d_inv_sqrt = torch.pow(degrees, -0.5)
    A_aug = d_inv_sqrt * A_aug * d_inv_sqrt.T
    return A_aug


def _print_progress(phase, ep, total, loss=None, extra=""):

    pct = (ep + 1) / total
    bar_len = 20
    filled = int(bar_len * pct)
    bar = "█" * filled + "░" * (bar_len - filled)
    loss_str = f" loss={loss:.4f}" if loss is not None else ""
    msg = f"\r    [{phase}] |{bar}| {ep+1}/{total} ({pct*100:.0f}%){loss_str}{extra}"
    sys.stdout.write(msg)
    sys.stdout.flush()
    if ep + 1 == total:
        print()


def _train_single(model, X, A_t, multi_A_t, n_clusters, coords, labels_true, cfg):
    validate_protocol_config(cfg)
    device = next(model.parameters()).device
    lr = cfg['lr']
    X_t = X.to(device)
    p1_epochs = cfg['phase1_epochs']
    p2_epochs = cfg['phase2_epochs']
    p3_epochs = cfg['phase3_epochs']

    # 自编码器预训练
    # 目标：学习一个良好的初始特征表示
    # 损失 = 重建误差 + 空间平滑损失
    opt1 = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched1 = optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=p1_epochs)
    for ep in range(p1_epochs):
        model.train(); opt1.zero_grad()
        Z = model.encode(X_t, multi_A=multi_A_t)
        # 重建损失(权重10) + 空间平滑损失(权重0.5)
        loss = 10 * F.mse_loss(model.reconstruct(Z), X_t) + 0.5 * spatial_smoothness_loss(Z, A_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt1.step(); sched1.step()
        _print_progress("P1 AE  ", ep, p1_epochs, loss.item())

    # Barlow Twins对比学习
    # 目标：学习鲁棒、不冗余的嵌入表示
    # 为同一样本生成两个不同的增强视角，通过对比损失使表示具有不变性和去冗余
    opt2 = optim.Adam(model.parameters(), lr=lr * 0.5, weight_decay=1e-5)
    for ep in range(p2_epochs):
        model.train(); opt2.zero_grad()

        # 视角1：随机遮掩20%的特征 + 随机丢弃10%的图边
        m1 = (torch.rand_like(X_t) > 0.2).float()
        A_aug1 = _augment_adj(A_t, drop_ratio=0.1)
        Z1 = model.encode(X_t * m1, A_norm=A_aug1)

        # 视角2：随机遮掩30%的特征 + 高斯噪声(σ=0.15) + 随机丢弃15%的图边
        m2 = (torch.rand_like(X_t) > 0.3).float()
        noise = torch.randn_like(X_t) * 0.15
        A_aug2 = _augment_adj(A_t, drop_ratio=0.15)
        Z2 = model.encode(X_t * m2 + noise, A_norm=A_aug2)

        # Barlow Twins对比损失 + 空间平滑约束
        loss = barlow_twins_loss(model.project(Z1), model.project(Z2)) + 0.1 * spatial_smoothness_loss(Z1, A_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt2.step()
        _print_progress("P2 CL  ", ep, p2_epochs, loss.item())

    # 自监督聚类精调
    # 目标：在嵌入空间上细化聚类边界
    model.eval()
    with torch.no_grad():
        Z_np = model.encode(X_t, multi_A=multi_A_t).cpu().numpy()

    # 固定 full 协方差生成伪标签；此处不读取参考标签或评价指标。
    initial_labels = fit_fixed_gmm(Z_np, n_clusters, seed=cfg['seed'], n_init=20)
    pseudo = torch.LongTensor(initial_labels).to(X_t.device)
    opt3 = optim.Adam(model.parameters(), lr=lr * 0.3, weight_decay=1e-5)  # 更小的学习率

    for ep in range(p3_epochs):
        model.train(); opt3.zero_grad()
        Z = model.encode(X_t, multi_A=multi_A_t)
        logits = model.cluster_logits(Z)

        # 三项损失的加权和：
        # 交叉熵(主): 让聚类头预测与伪标签一致
        # 重建损失(0.05): 防止嵌入空间被伪标签过度扭曲
        # 空间平滑(0.1): 保证空间连续性
        loss = (F.cross_entropy(logits, pseudo)
                + 0.05 * F.mse_loss(model.reconstruct(Z), X_t)
                + 0.1 * spatial_smoothness_loss(Z, A_t))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt3.step()


        if (ep + 1) % 100 == 0:
            with torch.no_grad():
                new_p = model.cluster_logits(model.encode(X_t, multi_A=multi_A_t)).argmax(1).cpu().numpy()
                pseudo = torch.LongTensor(new_p).to(X_t.device)
            _print_progress("P3 Ref ", ep, p3_epochs, loss.item(), extra=' pseudo-labels updated')
        else:
            _print_progress("P3 Ref ", ep, p3_epochs, loss.item())

    # ---- 导出最终嵌入与聚类标签（供下游分析使用） ----
    # 用训练结束时的嵌入重新执行 GMM + 空间平滑，保证标签与嵌入来自同一状态
    model.eval()
    with torch.no_grad():
        Z_final = model.encode(X_t, multi_A=multi_A_t).cpu().numpy()

    final_ari, final_nmi, final_labels = _cluster_embedding(
        Z_final, n_clusters, coords, labels_true, seed=cfg['seed'])

    # 导出的 ARI/NMI/Purity 与导出的标签/嵌入保持一致（用于多 seed 平均）
    artifacts = {
        'embedding': Z_final,
        'labels': np.asarray(final_labels),
        'ari': float(final_ari),
        'nmi': float(final_nmi),
        'purity': float(purity_score(labels_true, final_labels)),
        **get_protocol_metadata(),
    }
    return float(final_ari), float(final_nmi), artifacts


def run_pipeline(adata, multi_A_dict, adj_dense, args):
    from utils import set_seed
    validate_protocol_config(args)
    seeds = [int(seed) for seed in args.get('seeds', [42, 123, 456])]
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2 ** 32 for seed in seeds):
        raise ValueError('Provide distinct seeds in [0, 2**32); an empty plan must not return a baseline result.')
    device = args['device']
    coords = adata.obsm['spatial']
    pca_features = adata.obsm['X_pca'].astype(np.float32)

    if "ground_truth" not in adata.obs.columns:
        raise ValueError(
            "adata.obs has no ground_truth"
        )

    labels = adata.obs["ground_truth"].dropna()

    if len(labels) == 0:
        raise ValueError(
            "ground_truth contains no valid labels"
        )

    n_clusters = labels.nunique()

    labels_true = adata.obs['ground_truth'].values

    # ---- 构建多尺度特征 ----
    # 将PCA特征与一阶、二阶邻居聚合特征拼接，再PCA降维
    A_np = adj_dense.toarray() if hasattr(adj_dense, 'toarray') else adj_dense
    X_multi = build_multiscale_features(pca_features, A_np)
    in_dim = X_multi.shape[1]

    X = torch.FloatTensor(X_multi)
    A_t = sparse_to_tensor(adj_dense).to(device)


    n_orders = args.get('n_orders', 3)
    multi_A_t = []
    for order in range(1, n_orders + 1):
        if multi_A_dict and order in multi_A_dict:
            multi_A_t.append(sparse_to_tensor(multi_A_dict[order]).to(device))
    if not multi_A_t:
        multi_A_t = None

    # ---- 断点续跑目录（可选）：每个 seed 单独缓存，进程中断后可直接续跑 ----
    ckpt_dir = args.get('checkpoint_dir')
    metadata = _cache_metadata(adata, args, n_clusters)
    sig = metadata['checkpoint_signature']
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        manifest_path = os.path.join(ckpt_dir, f'protocol_{sig}.json')
        with open(manifest_path, 'w', encoding='utf-8') as file:
            json.dump({'protocol': _json_metadata(metadata), 'settings': args,
                       'seeds_requested': seeds}, file, ensure_ascii=False,
                      indent=2, default=str)

    # ===== 独立诊断基线：多尺度特征 + 固定 full GMM =====
    # 只作为单独对照记录，不替换深度模型结果；失败也不阻断深度训练。
    baseline_ckpt = os.path.join(ckpt_dir, f'baseline_{sig}.npz') if ckpt_dir else None
    baseline_cached = _load_checkpoint(baseline_ckpt, metadata, 'feature_baseline', 42, labels_true)
    baseline_error = None
    if baseline_cached:
        baseline_ari, baseline_nmi = baseline_cached['ari'], baseline_cached['nmi']
        baseline_purity = baseline_cached['purity']
        print(f"  Baseline: ARI={baseline_ari:.4f} NMI={baseline_nmi:.4f} (cached)")
    else:
        try:
            baseline_labels = fit_fixed_gmm(X_multi, n_clusters, seed=42, n_init=30)
            baseline_labels = spatial_smoothing(baseline_labels, coords, k=10, n_iter=5)
            baseline_ari, baseline_nmi = compute_metrics(labels_true, baseline_labels)
            baseline_purity = float(purity_score(labels_true, baseline_labels))
            _n_comp = min(50, X_multi.shape[0], X_multi.shape[1])
            baseline_embedding = PCA(n_components=_n_comp, random_state=42).fit_transform(X_multi)
            if baseline_ckpt:
                _save_checkpoint(baseline_ckpt, metadata, 'feature_baseline', baseline_embedding,
                                 baseline_labels, baseline_ari, baseline_nmi, baseline_purity, 42)
            print(f"  Baseline: ARI={baseline_ari:.4f} NMI={baseline_nmi:.4f} | K={n_clusters} D={in_dim}")
        except Exception as error:
            baseline_ari = baseline_nmi = baseline_purity = float('nan')
            baseline_error = f'{type(error).__name__}: {error}'
            print(f'  [diagnostic baseline failed] {baseline_error}; deep training continues')

    #多随机种子集成
    # 不同种子的结果取【平均值】（不再挑选最大值），并把每个 deep 结果单独保存
    per_seed = {}
    deep = {}   # seed -> {'embedding', 'labels', 'ari', 'nmi'}

    for si, seed in enumerate(seeds):
        print(f"  --- Seed {seed} ({si+1}/{len(seeds)}) ---")
        set_seed(seed)
        cfg = {**args, 'seed': seed}

        seed_ckpt = os.path.join(ckpt_dir, f'seed_{seed}_{sig}.npz') if ckpt_dir else None
        cached = _load_checkpoint(seed_ckpt, metadata, 'deep_seed', seed, labels_true)
        if cached:
            # 仅复用协议、代码、输入、条形码及指标全部一致的完整缓存。
            artifacts = cached
            ari, nmi = artifacts['ari'], artifacts['nmi']
            print(f"    [resume] 已完成，复用缓存: ARI={ari:.4f} NMI={nmi:.4f}")
        else:
            model = SpaConClust(
                in_dim=in_dim,
                hidden_dim=args['hidden_dim'],
                embed_dim=args['embed_dim'],
                n_clusters=n_clusters,
                dropout=args['dropout'],
                n_orders=len(multi_A_t) if multi_A_t else 1,
            ).to(device)

            ari, nmi, artifacts = _train_single(model, X, A_t, multi_A_t, n_clusters, coords, labels_true, cfg)
            artifacts['seed'] = seed

            if seed_ckpt:
                _save_checkpoint(seed_ckpt, metadata, 'deep_seed', artifacts['embedding'],
                                 artifacts['labels'], ari, nmi,
                                 purity_score(labels_true, artifacts['labels']), seed)
                print(f"    [checkpoint] 已保存 -> {seed_ckpt}")

            del model
            torch.cuda.empty_cache()

        pur = float(artifacts.get('purity', purity_score(labels_true, artifacts['labels'])))
        deep[int(seed)] = {'embedding': np.asarray(artifacts['embedding']),
                           'labels': np.asarray(artifacts['labels']),
                           'ari': float(ari), 'nmi': float(nmi), 'purity': pur}
        per_seed[str(seed)] = {'ARI': float(ari), 'NMI': float(nmi), 'Purity': pur}

        run_aris = [deep[s]['ari'] for s in deep]
        print(f"    => Seed {seed}: ARI={ari:.4f} NMI={nmi:.4f} Pur={pur:.4f} | "
              f"mean so far: ARI={np.mean(run_aris):.4f}")

        if ckpt_dir:
            _save_progress(ckpt_dir, sig, seeds, per_seed,
                           float(np.mean(run_aris)),
                           float(np.mean([deep[s]['nmi'] for s in deep])), metadata=metadata)

    # ===== 多 seed 聚合：平均值 + 平均嵌入集成 =====
    if deep:
        order = [int(s) for s in seeds if int(s) in deep]
        seed_aris = np.array([deep[s]['ari'] for s in order], dtype=float)
        seed_nmis = np.array([deep[s]['nmi'] for s in order], dtype=float)
        seed_purs = np.array([deep[s]['purity'] for s in order], dtype=float)
        mean_ari, mean_nmi = float(seed_aris.mean()), float(seed_nmis.mean())
        mean_pur = float(seed_purs.mean())
        std_ari = float(seed_aris.std(ddof=1)) if len(order) > 1 else float('nan')
        std_nmi = float(seed_nmis.std(ddof=1)) if len(order) > 1 else float('nan')
        std_pur = float(seed_purs.std(ddof=1)) if len(order) > 1 else float('nan')

        # 平均嵌入 -> 重新聚类，作为下游分析的代表性结果
        emb_stack = np.mean([deep[s]['embedding'] for s in order], axis=0)
        ens_ari, ens_nmi, ens_labels = _cluster_embedding(
            emb_stack, n_clusters, coords, labels_true, seed=42)
        ens_pur = float(purity_score(labels_true, ens_labels))
        rep_seed = order[int(np.argmin(np.abs(seed_aris - mean_ari)))]

        final_artifacts = {
            'embedding': emb_stack,
            'labels': np.asarray(ens_labels),
            'seed': rep_seed,
            'per_seed': deep,
            'order': order,
            'mean_ARI': mean_ari, 'mean_NMI': mean_nmi, 'mean_Purity': mean_pur,
            'std_ARI': std_ari, 'std_NMI': std_nmi, 'std_Purity': std_pur,
            'ensemble_ARI': ens_ari, 'ensemble_NMI': ens_nmi, 'ensemble_Purity': ens_pur,
            'baseline_ARI': float(baseline_ari), 'baseline_NMI': float(baseline_nmi),
            'baseline_Purity': float(baseline_purity),
            'baseline_status': 'failed' if baseline_error else 'complete',
            'baseline_error': baseline_error,
            **metadata,
        }
        print(f"  Final(mean over {len(order)} seeds): "
              f"ARI={mean_ari:.4f}±{std_ari:.4f}  NMI={mean_nmi:.4f}±{std_nmi:.4f}  "
              f"Pur={mean_pur:.4f}±{std_pur:.4f}")
        print(f"  Ensemble(平均嵌入): ARI={ens_ari:.4f} NMI={ens_nmi:.4f} Pur={ens_pur:.4f} | "
              f"Baseline: ARI={baseline_ari:.4f}")
        return final_artifacts, mean_ari, mean_nmi

    raise RuntimeError('No deep seed completed. A diagnostic GMM baseline cannot substitute for SpaConClust results.')
