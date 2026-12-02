
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SpaConClust(nn.Module):


    def __init__(self, in_dim, hidden_dim, embed_dim, n_clusters, dropout=0.1, n_orders=3):

        super().__init__()
        self.embed_dim = embed_dim
        self.n_orders = n_orders

        #MLP通路
        self.mlp_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

        # 多阶GCN通路
        self.gcn_W = nn.ParameterList([
            nn.Parameter(torch.randn(embed_dim, embed_dim) * 0.01)
            for _ in range(n_orders)
        ])
        self.gcn_b = nn.Parameter(torch.zeros(embed_dim))


        self.order_weights = nn.Parameter(torch.ones(n_orders) / n_orders)

        # 可学习的门控参数
        # sigmoid(gate) → g，最终: Z = g × Z_mlp + (1-g) × Z_gcn
        self.gate = nn.Parameter(torch.tensor(0.5))

        # 将嵌入向量还原为原始输入特征，用于自编码器预训练
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, in_dim),
        )

        # 用于Barlow Twins对比学习，将嵌入映射到对比空间
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, embed_dim),
        )


        # 输出每个spot属于各聚类的logits，用于自监督聚类精调
        self.cluster_head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, n_clusters),
        )

    def encode(self, X, A_norm=None, multi_A=None):


        Z_mlp = self.mlp_encoder(X)

        if multi_A is not None:

            weights = F.softmax(self.order_weights, dim=0)
            Z_gcn = torch.zeros_like(Z_mlp)
            for i, A in enumerate(multi_A):

                Z_gcn = Z_gcn + weights[i] * F.elu(A @ Z_mlp @ self.gcn_W[i] + self.gcn_b)

            # 门控融合：g × MLP + (1-g) × GCN
            g = torch.sigmoid(self.gate)
            Z = g * Z_mlp + (1 - g) * Z_gcn

        elif A_norm is not None:

            Z_gcn = F.elu(A_norm @ Z_mlp @ self.gcn_W[0] + self.gcn_b)
            g = torch.sigmoid(self.gate)
            Z = g * Z_mlp + (1 - g) * Z_gcn
        else:

            Z = Z_mlp

        return Z

    def project(self, Z):
        return self.projector(Z)

    def reconstruct(self, Z):
        return self.decoder(Z)

    def cluster_logits(self, Z):
        return self.cluster_head(Z)


def barlow_twins_loss(z1, z2, lambda_bt=0.005):

    N, d = z1.shape

    # 标准化：零均值、单位方差
    z1_norm = (z1 - z1.mean(0)) / (z1.std(0) + 1e-8)
    z2_norm = (z2 - z2.mean(0)) / (z2.std(0) + 1e-8)

    # 计算交叉相关矩阵
    c = z1_norm.T @ z2_norm / N  # [d, d]

    # 不变性损失：对角线元素应趋近1
    on_diag = ((torch.diag(c) - 1) ** 2).sum()

    # 去冗余损失：非对角线元素应趋近0
    off_diag_mask = ~torch.eye(d, dtype=torch.bool, device=c.device)
    off_diag = (c[off_diag_mask] ** 2).sum()

    return on_diag + lambda_bt * off_diag


def spatial_smoothness_loss(Z, adj_dense):

    # 构建边掩码
    edge_mask = (adj_dense > 0).float()
    edge_mask.fill_diagonal_(0)

    # 构建图拉普拉斯矩阵 L = D - A
    D_diag = edge_mask.sum(dim=1)
    L = torch.diag(D_diag) - edge_mask

    # 计算 trace(Z^T L Z) / |E|
    LZ = L @ Z
    loss = (Z * LZ).sum()
    n_edges = max(edge_mask.sum().item(), 1)
    return loss / n_edges
