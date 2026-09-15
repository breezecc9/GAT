import math

import torch
from torch import nn
from torch_geometric.nn.aggr import AttentionalAggregation
from torch_geometric.nn.conv import GATv2Conv
from torch_geometric.utils import scatter, softmax


class FFN(nn.Module):
    def __init__(self, d_model: int = 64, d_ff: int | None = None, dp_r: float = 0.1):
        super().__init__()
        self.d_model = d_model
        if d_ff is None:
            d_ff = d_model * 4
        self.d_ff = d_ff
        self.up1 = nn.Linear(d_model, d_ff)
        self.up2 = nn.Linear(d_model, d_ff)
        self.down = nn.Linear(d_ff, d_model)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dp_r)

    def forward(self, x):
        x = self.act(self.up1(x)) * self.up2(x)
        x = self.dropout(x)
        return self.down(x)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dims=None, dp_r=0.1):
        if hidden_dims is None:
            hidden_dims = []
        super().__init__()
        dims = [in_dim] + hidden_dims + [out_dim]
        layers = []
        num_layers = len(dims) - 1
        for i in range(num_layers):
            in_d = dims[i]
            out_d = dims[i + 1]
            # 非输出层：Pre‑Norm，norm放linear前面
            if i < num_layers - 1:
                layers.append(nn.LayerNorm(in_d))
                layers.append(nn.Linear(in_d, out_d))
                layers.append(nn.SiLU())
                layers.append(nn.Dropout(dp_r))
            else:
                # 输出层：只留Linear，不加norm/act/dropout
                layers.append(nn.Linear(in_d, out_d))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GATv2Layer(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int = 1,
        dp_r: float = 0.1,
    ):
        super().__init__()
        # self.gat = GATv2(d_model=d_model, heads=heads, dropout=dropout)
        self.gat = GATv2Conv(
            in_channels=d_model,
            out_channels=d_model // heads,
            edge_dim=d_model,
            heads=heads,
            concat=True,
            dropout=dp_r,
        )
        self.ffn = FFN(d_model=d_model, dp_r=dp_r)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, edge_index, edge_attr):
        x = x + self.gat(self.norm1(x), edge_index, edge_attr)
        x = x + self.ffn(self.norm2(x))
        return x


class GATEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        block_num: int,
        dp_r: float,
        heads: int = 4,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [GATv2Layer(d_model, heads=heads, dp_r=dp_r) for _ in range(block_num)]
        )

    def forward(self, node, edge_index, edge_attr):
        for layer in self.layers:
            node = layer(node, edge_index, edge_attr)
        return node


class SubstructureTokenizer(nn.Module):
    """
    把原子表示聚合成 K 个子结构 token。

    每个子结构 token 有自己的一组 value 映射 v_w[k]（而不是 K 个 token 共享
    同一组 v），否则 token_k = Σ_j α_kj v_j 会被限制在同一个凸包里：当 α 接近
    均匀时（实测归一化熵 0.9997），所有 token 都退化到同一个均值向量，L2 归一化
    后 pairwise cosine ~0.9999、有效秩只有 1/K。per-token V 让 token 之间真正
    可分（实测 cosine ~-0.01、有效秩 ~0.83）。
    """

    def __init__(
        self,
        d_model: int = 64,
        num_substructures: int = 8,
        dp_r: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_substructures = num_substructures

        self.q_proj = nn.Linear(d_model, d_model)

        self.k_proj = nn.Linear(d_model, d_model)

        self.norm = nn.LayerNorm(d_model)

        # 子结构 query 做 L2 归一化，使注意力尺度与 q_proj 的范数解耦
        self.sub_queries = nn.Parameter(torch.empty(num_substructures, d_model))
        nn.init.xavier_uniform_(self.sub_queries)

        # 每个 token 独立的 value 映射 [K, D, D]
        self.v_w = nn.Parameter(torch.empty(num_substructures, d_model, d_model))
        nn.init.normal_(self.v_w, std=d_model**-0.5)

        # 可学习温度：logits = (k @ q^T) / exp(log_temp)，初始 τ = sqrt(D)。
        #
        # q 已被 L2 归一化，此时内积尺度只由 ‖k‖ 决定，"除以 sqrt(D)" 不再具有
        # 标准注意力的含义：实测 raw logits 图内 std≈0.147，τ=8 时图内 σ≈0.018，
        # 注意力归一化熵 0.977、K 个 query 的 α 列间余弦 0.89（几乎挑同一批原子）。
        #
        # 但这**不是**缺陷：10 epoch 单变量对照（同 seed，只改 τ 初始化）显示近
        # 均匀版本在 val/test 的 ap/auc/f1 上全面领先 τ=0.2 版本 0.4~0.9 个点
        # （val ap 0.9670 vs 0.9631，test ap 0.9645 vs 0.9586）。分子内的原子经
        # LayerNorm 后本就同质，硬挑少数原子只会加大方差；"子结构"在这里更像是
        # K 个独立的分子摘要投影。所以保持 sqrt(D)，不要为了"让注意力更尖"而调小它。
        self.log_temp = nn.Parameter(torch.tensor(math.log(d_model**0.5)))

        self.dropout = nn.Dropout(dp_r)

    def _normed_and_alpha(self, x, batch):
        """返回 (归一化后的原子特征 [N,D], 原子->子结构注意力权重 [N,K])。

        单独抽出来是为了让 train.py 的探针复用同一套计算，统计量与真实前向一致。
        """
        x = self.norm(x)
        B = int(batch.max()) + 1

        q = self.q_proj(self.sub_queries)  # [K, D]
        q = nn.functional.normalize(q, dim=-1)

        # 下限从 0.5 放宽到 0.02：原下限让 τ 无法降到与图内离散度匹配的量级，
        # 等于把这个可学习参数结构性冻住（对照实验里 τ 始终在 7.7~7.9 摆动）。
        # 放宽后 τ 可以自由移动，train.py 会把每 epoch 的 τ 记进 metric.csv；
        # 若哪天真需要尖锐的注意力，把 init 调小即可，不会被下限卡住。
        scale = torch.exp(self.log_temp).clamp(0.02, 20.0)

        score = (self.k_proj(x) @ q.transpose(0, 1)) / scale  # [N, K]

        return x, softmax(score, batch, num_nodes=B)

    def forward(self, x, batch):
        x, alpha = self._normed_and_alpha(x, batch)
        B = int(batch.max()) + 1

        # 每个 token 用自己的 value 映射 [N, K, D]
        vk = torch.einsum("nd,kde->nke", x, self.v_w)

        weighted = alpha.unsqueeze(-1) * vk
        weighted = self.dropout(weighted)
        out = scatter(weighted, batch, dim=0, dim_size=B, reduce="sum")  # [B, K, D]

        return out


class InnerSubstructureItc(nn.Module):
    def __init__(
        self,
        d_model=64,
        heads=4,
        dp_r=0.1,
    ):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=heads,
            dropout=dp_r,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = FFN(
            d_model=d_model,
            dp_r=dp_r,
        )

    def forward(self, x):
        # x: [B, K, D]
        x_norm = self.norm1(x)
        y, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
        )

        x = x + y

        x = x + self.ffn(self.norm2(x))

        return x


class AttentionReadout(nn.Module):
    def __init__(self, d_model: int = 64, dp_r: float = 0.1):
        super().__init__()
        # gate_nn：把节点特征映射成注意力分数 [N,1]
        gate_nn = MLP(d_model, 1, [d_model], dp_r)
        self.pool = AttentionalAggregation(gate_nn=gate_nn)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x, batch):
        out = self.pool(x, batch)  # [B, d_model]
        out = self.out_norm(out)
        return out


class SubstructureReadout(nn.Module):
    def __init__(
        self,
        d_model=64,
        dp_r=0.1,
    ):
        super().__init__()

        # 每个 substructure 的重要性打分

        self.score = MLP(d_model, 1, [d_model], dp_r)
        self.dropout = nn.Dropout(dp_r)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        score = self.score(x).squeeze(-1)

        # 对 K 个 substructure 做 softmax
        alpha = torch.softmax(score, dim=-1)

        # [B, D]
        out = torch.sum(alpha.unsqueeze(-1) * self.dropout(x), dim=1)
        return self.out_norm(out)


class DDIHead(nn.Module):
    def __init__(
        self,
        d_model=64,
        dp_r=0.1,
    ):
        super().__init__()

        self.mlp = MLP(
            in_dim=5 * d_model,
            out_dim=d_model,
            hidden_dims=[2 * d_model],
            dp_r=dp_r,
        )

    def forward(
        self,
        g1,
        g2,
        interaction,
    ):
        """按 d1/d2 顺序拼接，**刻意不做对称化**。

        本数据集是有向三元组建模：(drug1, relation, drug2) 中两个药物的角色不可
        互换——86 个关系里 head/tail 实体集合的平均 Jaccard 只有 0.144（中位
        0.008，87.2% 的关系 <0.5；很多关系是"一个药对多个药"的星形，例如 label 0
        是 11 个 head 对 1 个 tail），负采样也按关系统计 head/tail 基数做伯努利
        破坏（见 process_data._build_sampler_context）。实测强行对称化（两趟前向
        取平均、或只喂 g1+g2/|差|/积 等对称特征）在 3 epoch 内一致落后 2~3 个
        val AP 点，所以这里保留有向拼接。
        """
        pair_global = torch.cat(
            [
                g1,
                g2,
                torch.abs(g1 - g2),
                g1 * g2,
                interaction,
            ],
            dim=-1,
        )

        return self.mlp(pair_global)


class DDIModel(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        n_rel: int,
        d_model: int = 64,
        gat_layers: int = 3,
        dp_r: float = 0.1,
        heads: int = 4,
        num_substructures: int = 8,
    ):
        super().__init__()
        self.node_proj = (
            nn.Linear(node_dim, d_model) if node_dim != d_model else nn.Identity()
        )

        self.edge_proj = (
            nn.Linear(edge_dim, d_model) if edge_dim != d_model else nn.Identity()
        )

        self.rel_emb = nn.Embedding(n_rel, d_model)

        self.gat_encoder = GATEncoder(d_model, gat_layers, dp_r, heads)
        self.st = SubstructureTokenizer(d_model, num_substructures, dp_r)
        self.isi = InnerSubstructureItc(d_model, heads, dp_r)

        self.ssmi = SubstructureMatchingInteraction(d_model, heads, dp_r)
        self.atom_readout = AttentionReadout(d_model, dp_r)
        self.sub_readout = SubstructureReadout(d_model, dp_r)

        self.gate = nn.Sequential(MLP(d_model * 2, 1, [d_model], dp_r), nn.Sigmoid())
        self.head = DDIHead(d_model, dp_r)

    def forward(self, drug1, drug2, label):
        node1, edge_index1, edge_attr1, batch1 = (
            drug1.x,
            drug1.edge_index,
            drug1.edge_attr,
            drug1.batch,
        )
        node2, edge_index2, edge_attr2, batch2 = (
            drug2.x,
            drug2.edge_index,
            drug2.edge_attr,
            drug2.batch,
        )
        node1 = self.node_proj(node1)
        node2 = self.node_proj(node2)
        edge_attr1 = self.edge_proj(edge_attr1)
        edge_attr2 = self.edge_proj(edge_attr2)

        h1 = self.gat_encoder(node1, edge_index1, edge_attr1)
        h2 = self.gat_encoder(node2, edge_index2, edge_attr2)

        g1_atom = self.atom_readout(h1, batch1)
        g2_atom = self.atom_readout(h2, batch2)

        s1 = self.st(h1, batch1)
        s2 = self.st(h2, batch2)

        # s1_isi = self.isi(s1)
        # s2_isi = self.isi(s2)

        # g1_sub = self.sub_readout(s1_isi)
        # g2_sub = self.sub_readout(s2_isi)
        g1_sub = self.sub_readout(s1)
        g2_sub = self.sub_readout(s2)

        # I_12 = self.ssmi(s1_isi, s2_isi)
        I_12 = self.ssmi(s1, s2)
        gate_weight1 = self.gate(torch.cat([g1_atom, g1_sub], dim=-1))
        c1 = gate_weight1 * g1_atom + (1 - gate_weight1) * g1_sub

        gate_weight2 = self.gate(torch.cat([g2_atom, g2_sub], dim=-1))
        c2 = gate_weight2 * g2_atom + (1 - gate_weight2) * g2_sub
        return (self.head(c1, c2, I_12) * self.rel_emb(label)).sum(dim=-1)

        # return (self.head(c1, c2, 1) * self.rel_emb(label)).sum(dim=-1)


class SubstructureMatchingInteraction(nn.Module):
    """
    跨药物子结构匹配交互。

    流程: 多头 QK^T matching matrix -> 双向 soft alignment(投影空间)
          -> 原始子结构与对齐表示构造 pairwise feature -> shared Pair MLP
          -> interaction tokens -> attention pooling。

    输入:
        s1: [B, K, D]  drug1 子结构表示
        s2: [B, K, D]  drug2 子结构表示
    输出:
        I_12: [B, D]   pair-level 交互向量
    """

    def __init__(
        self,
        d_model: int = 64,
        heads: int = 4,
        dp_r: float = 0.1,
    ):
        super().__init__()
        assert d_model % heads == 0, "d_model 必须能被 heads 整除"

        self.d_model = d_model
        self.heads = heads
        self.d_head = d_model // heads

        # norm1/norm2 分别对应 drug1/drug2 两个方向：三元组是有向的，
        # I(d1,d2) 与 I(d2,d1) 允许不同（见 DDIHead.forward 的说明）
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dp_r)

        # 共享 Pair MLP：把 [自身, 对齐对方, |差|, 点积] 学成 interaction token
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dp_r),
            nn.Linear(d_model * 2, d_model),
        )

        # interaction token 的重要性打分，用于 attention pooling
        self.interaction_score = MLP(d_model, 1, [d_model], dp_r)

        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, s1, s2):
        # s1, s2: [B, K, D]
        B, K, D = s1.shape
        H, dh = self.heads, self.d_head

        s1n = self.norm1(s1)
        s2n = self.norm2(s2)

        # 多头空间映射 [B,H,K,dh]
        q1 = self.q_proj(s1n).view(B, K, H, dh).transpose(1, 2)
        k2 = self.k_proj(s2n).view(B, K, H, dh).transpose(1, 2)
        v2 = self.v_proj(s2n).view(B, K, H, dh).transpose(1, 2)

        q2 = self.q_proj(s2n).view(B, K, H, dh).transpose(1, 2)
        k1 = self.k_proj(s1n).view(B, K, H, dh).transpose(1, 2)
        v1 = self.v_proj(s1n).view(B, K, H, dh).transpose(1, 2)

        # 双向匹配矩阵 [B,H,K,K]
        logits12 = torch.matmul(q1, k2.transpose(-2, -1)) / (dh**0.5)
        logits21 = torch.matmul(q2, k1.transpose(-2, -1)) / (dh**0.5)

        attn12 = torch.softmax(logits12, dim=-1)
        attn21 = torch.softmax(logits21, dim=-1)

        # soft alignment：用匹配矩阵从对方聚合出对齐子结构
        matched_v2 = torch.matmul(attn12, v2)  # [B,H,K,dh]
        matched_v1 = torch.matmul(attn21, v1)

        # 映射回原空间 [B,K,D]
        matched_v2 = self.out_proj(matched_v2.transpose(1, 2).reshape(B, K, D))
        matched_v1 = self.out_proj(matched_v1.transpose(1, 2).reshape(B, K, D))

        # pairwise interaction：原始子结构表示 vs 对齐表示 [B,K,4D]
        pair1 = torch.cat(
            [s1, matched_v2, torch.abs(s1 - matched_v2), s1 * matched_v2], dim=-1
        )
        pair2 = torch.cat(
            [s2, matched_v1, torch.abs(s2 - matched_v1), s2 * matched_v1], dim=-1
        )

        # 共享 Pair MLP + 双向融合 [B,K,D]
        tokens = self.pair_mlp(pair1) + self.pair_mlp(pair2)
        tokens = self.dropout(tokens)

        # attention pooling 取代 mean，突出对 DDI 更重要的 substructure pair
        logits_pool = self.interaction_score(tokens).squeeze(-1)  # [B,K]
        alpha = torch.softmax(logits_pool, dim=1)

        I_12 = torch.sum(alpha.unsqueeze(-1) * tokens, dim=1)

        return self.out_norm(I_12)


__all__ = ["DDIModel"]
