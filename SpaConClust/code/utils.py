"""
utils.py - 数据加载、预处理、图构建、评估指标与后处理工具函数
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

def load_sample(data_dir, sample_id):

    sample_dir = os.path.join(data_dir, sample_id)

    # 1. 加载基因表达矩阵（.h5格式）
    h5_files = [f for f in os.listdir(sample_dir) if f.endswith('.h5')]
    h5_path = os.path.join(sample_dir, h5_files[0])
    adata = sc.read_10x_h5(h5_path)  # [spots × genes] 稀疏矩阵

    # 2. 加载空间坐标信息
    meta_path = os.path.join(sample_dir, 'metadata.tsv')
    metadata = pd.read_csv(meta_path, sep='\t', index_col=0)

    # 通过barcode对齐表达矩阵和空间坐标
    common = adata.obs.index.intersection(metadata.index)
    adata = adata[common].copy()
    meta = metadata.loc[common]

    # 存储空间坐标
    if 'row' in meta.columns:

        adata.obs['array_row'] = meta['row'].values
        adata.obs['array_col'] = meta['col'].values

        adata.obsm['spatial'] = (
            meta[['imagerow', 'imagecol']]
            .values
            .astype(np.float32)
        )

    elif 'scaled_x' in meta.columns:

        adata.obs['array_row'] = meta['scaled_y'].values
        adata.obs['array_col'] = meta['scaled_x'].values

        adata.obsm['spatial'] = (
            meta[['scaled_x', 'scaled_y']]
            .values
            .astype(np.float32)
        )

    elif 'array_row' in meta.columns:

        adata.obs['array_row'] = meta['array_row'].values
        adata.obs['array_col'] = meta['array_col'].values

        adata.obsm['spatial'] = (
            meta[['array_row', 'array_col']]
            .values
            .astype(np.float32)
        )

    else:
        raise ValueError(
            f"未找到空间坐标列: {meta.columns.tolist()}"
        )

    # 3. 加载真实标签
    if 'ground_truth' in metadata.columns:
        adata.obs['ground_truth'] = (metadata.loc[adata.obs.index, 'ground_truth'].values)
        print("Loaded ground_truth:", adata.obs['ground_truth'].nunique(), "clusters")

    print("Final obs:")
    print(adata.obs.columns)
    if 'ground_truth' in adata.obs.columns:
        print(adata.obs['ground_truth'].value_counts())
    else:
        print("No ground truth")

    return adata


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
