"""
utils_multi.py - 数据加载、预处理、图构建、评估指标与后处理工具函数
（兼容多种空间转录组数据格式的版本，其余逻辑与原 utils.py 一致）
"""

import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


# ==================== 数据加载 ====================

# 空间坐标列的候选组（列名归一化后匹配，小写、空格转下划线）
_COORD_COLUMN_GROUPS = [
    (['imagerow', 'imagecol'], 'pixel'),
    (['pxl_row_in_fullres', 'pxl_col_in_fullres'], 'pixel'),
    (['pxl_row', 'pxl_col'], 'pixel'),
    (['scaled_x', 'scaled_y'], 'pixel'),
    (['x', 'y'], 'pixel'),
    (['spatial_0', 'spatial_1'], 'pixel'),
    (['array_row', 'array_col'], 'array'),
    (['row', 'col'], 'array'),
]

# 标签列的候选名（自动识别时的兜底顺序）
_LABEL_COLUMN_CANDIDATES = [
    'ground_truth', 'groundtruth',
    'cell_type', 'celltype', 'celltypes',
    'label', 'labels', 'region', 'domain', 'annotation',
    'layer', 'annot', 'fine_annot',
    'cluster', 'clusters',   # 放到最后兜底
]


def _normalize_name(col):
    return str(col).strip().lower().replace(' ', '_')


def _extract_coords(df):
    """从 DataFrame 中按候选列名组提取二维坐标"""
    mapping = {_normalize_name(c): c for c in df.columns}
    for group, _kind in _COORD_COLUMN_GROUPS:
        if all(g in mapping for g in group):
            return df[[mapping[g] for g in group]].values.astype(np.float32)
    return None


def _resolve_label_col(df, label_col=None):
    """确定标签列名：优先使用指定列名，否则按候选名自动匹配"""
    if label_col is not None:
        wanted = str(label_col).strip().lower()
        for c in df.columns:
            if _normalize_name(c) == wanted:
                return c
        return None
    mapping = {_normalize_name(c): c for c in df.columns}
    for cand in _LABEL_COLUMN_CANDIDATES:
        if cand in mapping:
            return mapping[cand]
    return None


def _align_index(adata, df):
    """按 barcode 对齐，若直接相交为空则尝试去掉 -1 后缀"""
    common = adata.obs.index.intersection(df.index)
    if len(common) > 0:
        return adata[common].copy(), df.loc[common]

    df_clean = df.copy()
    df_clean.index = df_clean.index.astype(str).str.replace(r'-1$', '', regex=True)
    common = adata.obs.index.intersection(df_clean.index)
    if len(common) > 0:
        return adata[common].copy(), df_clean.loc[common]

    return adata.copy(), df


def _load_expression(sample_dir):
    """加载表达矩阵：优先 10x .h5，其次 .h5ad"""
    h5_files = [f for f in os.listdir(sample_dir)
                if f.endswith('.h5') and not f.endswith('.h5ad')]
    if h5_files:
        return sc.read_10x_h5(os.path.join(sample_dir, h5_files[0]))

    h5ad_files = [f for f in os.listdir(sample_dir) if f.endswith('.h5ad')]
    if h5ad_files:
        return sc.read_h5ad(os.path.join(sample_dir, h5ad_files[0]))

    raise FileNotFoundError(f"No expression file (.h5/.h5ad) in {sample_dir}")


def _load_metadata(sample_dir):
    """加载 metadata.tsv（barcode 作为 index）"""
    meta_path = os.path.join(sample_dir, 'metadata.tsv')
    if os.path.isfile(meta_path):
        return pd.read_csv(meta_path, sep='\t', index_col=0)
    return None


def _load_tissue_positions(sample_dir):
    """加载 10x Visium 的 spatial/tissue_positions_list.csv 作为坐标回退"""
    tp_path = os.path.join(sample_dir, 'spatial', 'tissue_positions_list.csv')
    if os.path.isfile(tp_path):
        df = pd.read_csv(tp_path, header=None)
        df.columns = ['barcode', 'in_tissue', 'array_row', 'array_col',
                      'pxl_row_in_fullres', 'pxl_col_in_fullres']
        return df.set_index('barcode')
    return None


def _attach_spatial(adata, coords_df):
    """对齐 barcode 并把二维坐标写入 obsm['spatial']"""
    adata, df = _align_index(adata, coords_df)
    coords = _extract_coords(df)
    if coords is None:
        raise ValueError(
            f"Cannot find spatial coordinate columns among {list(df.columns)}"
        )
    adata.obsm['spatial'] = coords
    return adata


def _attach_labels(adata, sample_dir, meta, label_col=None):
    """写入标签到 obs['ground_truth']：优先 truth.txt，其次 metadata 标签列"""
    truth_files = [f for f in os.listdir(sample_dir) if 'truth' in f.lower()]
    if truth_files:
        truth_path = os.path.join(sample_dir, truth_files[0])
        truth = pd.read_csv(truth_path, sep='\t', header=None, index_col=0)
        truth.columns = ['layer']
        truth = truth[truth['layer'].notna() & (truth['layer'].str.strip() != '')]

        common = adata.obs.index.intersection(truth.index)
        adata = adata[common].copy()
        adata.obs['ground_truth'] = truth.loc[common, 'layer'].values
        return adata

    if meta is not None:
        col = _resolve_label_col(meta, label_col)
        if col is not None:
            labels = meta.loc[adata.obs.index, col].astype(str)
            labels = labels[labels.str.strip() != '']
            adata = adata[labels.index].copy()
            adata.obs['ground_truth'] = labels.values

    return adata


def _load_from_dir(sample_dir, label_col=None):
    """目录型布局（DLPFC / breast cancer / mouse brain）"""
    adata = _load_expression(sample_dir)

    coords_df = _load_metadata(sample_dir)
    if coords_df is None:
        coords_df = _load_tissue_positions(sample_dir)
    if coords_df is not None:
        adata = _attach_spatial(adata, coords_df)

    adata = _attach_labels(adata, sample_dir, coords_df, label_col)
    return adata


def _load_h5ad(path, label_col=None):
    """h5ad 单文件布局（表达/坐标/标签都在一个文件内）"""
    adata = sc.read_h5ad(path)

    if 'spatial' in adata.obsm:
        sp = np.asarray(adata.obsm['spatial'], dtype=np.float32)
        if sp.ndim == 2 and sp.shape[1] >= 2:
            adata.obsm['spatial'] = sp[:, :2]
    else:
        coords = _extract_coords(adata.obs)
        if coords is not None:
            adata.obsm['spatial'] = coords
        else:
            raise ValueError(f"No spatial coordinates in {path}")

    col = _resolve_label_col(adata.obs, label_col)
    if col is not None:
        adata.obs['ground_truth'] = adata.obs[col].astype(str).values
    else:
        raise ValueError(f"No label column found in obs of {path}")

    return adata


def load_sample(data_dir, sample_id, label_col=None):
    """统一入口：自动识别子目录布局或 h5ad 平铺布局"""
    sample_dir = os.path.join(data_dir, sample_id)

    if os.path.isdir(sample_dir):
        return _load_from_dir(sample_dir, label_col)

    for cand in (os.path.join(data_dir, sample_id + '.h5ad'),
                 os.path.join(data_dir, sample_id)):
        if os.path.isfile(cand):
            return _load_h5ad(cand, label_col)

    raise FileNotFoundError(f"Cannot locate sample '{sample_id}' under {data_dir}")


def preprocess(adata, n_top_genes=3000, n_pcs=50):

    sc.pp.filter_genes(adata, min_cells=1)                          # 过滤在0个cell中表达为0的基因
    sc.pp.normalize_total(adata, target_sum=1e4)                    # 库归一化
    sc.pp.log1p(adata)                                              # 对数变换
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes,    # 选高变基因
                                flavor='seurat_v3')
    adata = adata[:, adata.var['highly_variable']].copy()           # 只保留高变基因
    sc.pp.scale(adata, max_value=10)                                # Z-score标准化，截断极值
    sc.tl.pca(adata, n_comps=n_pcs, svd_solver='arpack')           # PCA降维
    return adata


# ==================== 图构建 ====================

def build_spatial_knn_graph(coords, k=6):

    nbrs = NearestNeighbors(n_neighbors=k + 1, metric='euclidean').fit(coords)
    distances, indices = nbrs.kneighbors(coords)
    N = coords.shape[0]
    rows = np.repeat(np.arange(N), k)
    cols = indices[:, 1:].flatten()

    # 高斯核：σ取所有近邻距离的均值
    sigma = distances[:, 1:].flatten().mean()
    weights = np.exp(-distances[:, 1:].flatten() ** 2 / (2 * sigma ** 2))

    # 构建稀疏矩阵并对称化
    A = sp.csr_matrix((weights, (rows, cols)), shape=(N, N))
    A = A + A.T    # A + A^T 使其对称
    A = A.tocsr()
    return A


def build_expression_knn_graph(features, k=15):

    from sklearn.metrics.pairwise import cosine_similarity
    N = features.shape[0]
    sim = cosine_similarity(features)
    np.fill_diagonal(sim, 0)
    rows, cols, weights = [], [], []
    for i in range(N):
        top_k_idx = np.argsort(sim[i])[-k:]  # 取相似度最高的k个
        for j in top_k_idx:
            rows.append(i)
            cols.append(j)
            weights.append(max(sim[i, j], 0))  # 负相似度置零

    A = sp.csr_matrix((weights, (rows, cols)), shape=(N, N))
    A = A + A.T
    A = A.tocsr()
    return A


def fuse_graphs(A_spatial, A_expr, alpha=0.5):
    """
    融合空间图与表达图
    """
    A_s = A_spatial.copy()
    A_e = A_expr.copy()
    # 归一化到[0,1]范围
    if A_s.max() > 0:
        A_s = A_s / A_s.max()
    if A_e.max() > 0:
        A_e = A_e / A_e.max()
    A = alpha * A_s + (1 - alpha) * A_e
    A = A.tocsr()
    A[A > 0] = 1  # 二值化
    return A


def normalize_adjacency(A):
    """
    邻接矩阵对称归一化：Ã = D^{-1/2} Ã D^{-1/2}
    """
    A = A.astype(np.float32).tolil()
    A.setdiag(1.0)  # 添加自环：每个节点连接到自身
    A = A.tocsr()

    # 计算D^{-1/2}
    degrees = np.array(A.sum(axis=1)).flatten()
    d_inv_sqrt = np.zeros_like(degrees, dtype=np.float32)
    nonzero = degrees > 0
    d_inv_sqrt[nonzero] = np.power(degrees[nonzero], -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0

    D_inv_sqrt = sp.diags(d_inv_sqrt)
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    return A_norm


def compute_multi_order_adj(A_norm, orders=[1, 2, 3]):
    """
    计算多阶归一化邻接矩阵

    A¹ = A（直接邻居）
    A² = A × A（2跳邻居）
    A³ = A × A × A（3跳邻居）
    """
    result = {}
    current = A_norm.copy().astype(np.float32)
    max_order = max(orders)
    for order in range(1, max_order + 1):
        if order in orders:
            result[order] = current.copy()
        if order < max_order:
            current = current.dot(A_norm)
    return result


def sparse_to_tensor(A_sparse):
    return torch.FloatTensor(A_sparse.toarray())


# ==================== 数据增强 ====================

def augment_features(X, mask_ratio=0.2):
    """
    特征级数据增强：随机遮掩特征
    """
    mask = torch.rand_like(X) > mask_ratio
    return X * mask.float().to(X.device)


def augment_graph(adj_dict, drop_ratio=0.2):
    """
    图结构级数据增强：随机丢弃图中的边

    """
    aug_dict = {}
    for order, A in adj_dict.items():
        device = A.device
        A_dense = A.clone()
        N = A_dense.shape[0]
        mask = torch.rand(N, N, device=device) < drop_ratio
        mask = mask & (A_dense > 0)
        mask.fill_diagonal_(False)
        A_aug = A_dense.clone()
        A_aug[mask] = 0
        degrees = A_aug.sum(dim=1, keepdim=True)
        degrees[degrees == 0] = 1.0
        d_inv_sqrt = torch.pow(degrees, -0.5)
        A_aug = d_inv_sqrt * A_aug * d_inv_sqrt.T
        aug_dict[order] = A_aug
    return aug_dict


# ==================== 评估指标 ====================

def compute_metrics(labels_true, labels_pred):
    """
    计算聚类评估指标
    """
    ari = adjusted_rand_score(labels_true, labels_pred)
    nmi = normalized_mutual_info_score(labels_true, labels_pred, average_method='arithmetic')
    return ari, nmi


def purity_score(labels_true, labels_pred):
    """
    纯度 (Purity) = (1/N) * sum_l max_t |u_l ∩ v_t|
    其中 u_l 为预测的第 l 个域，v_t 为真值的第 t 个域。
    """
    labels_true = np.asarray(labels_true).astype(str)
    labels_pred = np.asarray(labels_pred).astype(str)
    if len(labels_true) == 0:
        return 0.0
    correct = 0
    for c in np.unique(labels_pred):
        mask = labels_pred == c
        _, counts = np.unique(labels_true[mask], return_counts=True)
        correct += int(counts.max())
    return correct / len(labels_true)


def compute_metrics_full(labels_true, labels_pred):
    """同时返回 ARI / NMI / Purity。"""
    ari = adjusted_rand_score(labels_true, labels_pred)
    nmi = normalized_mutual_info_score(labels_true, labels_pred, average_method='arithmetic')
    pur = purity_score(labels_true, labels_pred)
    return ari, nmi, pur


def save_pred_labels(out_dir, sample, seed, obs_names, pred_labels, true_labels):
    """
    保存每个 spot 的预测标签与真值，便于后续离线计算 ARI/NMI/Purity。
    文件：<out_dir>/<sample>__seed<seed>.csv  (列: spot, pred, truth)
    """
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame({
        'spot': np.asarray(obs_names).astype(str),
        'pred': np.asarray(pred_labels).astype(str),
        'truth': np.asarray(true_labels).astype(str),
    })
    path = os.path.join(out_dir, f'{sample}__seed{seed}.csv')
    df.to_csv(path, index=False)
    return path


# ==================== 后处理 ====================

def spatial_smoothing(labels, coords, k=10, n_iter=3):
    """
    空间平滑后处理：通过空间近邻的多数投票消除孤立噪声点
    """
    labels = labels.copy()
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, indices = nbrs.kneighbors(coords)
    neighbors = indices[:, 1:]

    for _ in range(n_iter):
        new_labels = labels.copy()
        for i in range(len(labels)):
            neighbor_labels = labels[neighbors[i]]
            unique, counts = np.unique(neighbor_labels, return_counts=True)

            if counts.max() / len(neighbor_labels) > 0.5:
                new_labels[i] = unique[np.argmax(counts)]
        changed = np.sum(new_labels != labels)
        labels = new_labels
        if changed == 0:
            break
    return labels


# ==================== 随机种子 ====================

def set_seed(seed=42):
    """
    设置所有随机种子，确保实验可复现
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
