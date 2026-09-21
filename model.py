import torch
import torch.nn.functional as F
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
            if i < num_layers - 1:
                layers.append(nn.LayerNorm(in_d))
                layers.append(nn.Linear(in_d, out_d))
                layers.append(nn.SiLU())
                layers.append(nn.Dropout(dp_r))
            else:
                layers.append(nn.Linear(in_d, out_d))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GATv2Layer(nn.Module):
    def __init__(
        self,
        d_model: int,
        edge_dim: int,
        heads: int,
        dp_r: float,
    ):
        super().__init__()
        self.gat = GATv2Conv(
            in_channels=d_model,
            out_channels=d_model // heads,
            edge_dim=edge_dim,
            heads=heads,
            concat=True,
            dropout=dp_r,
            add_self_loops=False,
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
        edge_dim: int,
        gat_layers: int,
        dp_r: float,
        heads: int = 4,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GATv2Layer(
                    d_model,
                    edge_dim,
                    heads=heads,
                    dp_r=dp_r,
                )
                for _ in range(gat_layers)
            ]
        )

    def forward(self, node, edge_index, edge_attr):
        for layer in self.layers:
            node = layer(node, edge_index, edge_attr)
        return node


class SubstructureTokenizer(nn.Module):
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

        self.v_proj = nn.Linear(d_model, d_model)

        self.norm = nn.LayerNorm(d_model)

        self.sub_queries = nn.Parameter(torch.empty(num_substructures, d_model))
        nn.init.orthogonal_(self.sub_queries)
        self.log_tau = nn.Parameter(torch.zeros(()))

        self.dropout = nn.Dropout(dp_r)
        self.register_buffer("last_alpha", None, persistent=False)

    def sub_diversity_penalty(self, alpha=None):
        if alpha is None:
            alpha = self.last_alpha
        if alpha is None:
            raise RuntimeError("先调用一次 forward 才有 last_alpha")
        a = nn.functional.normalize(alpha, dim=-1)  # [K, N]
        K = a.shape[0]
        if K < 2:
            return alpha.sum() * 0.0  # 单 token 时退化为 0，但仍保留梯度
        sim = a @ a.t()
        return (sim.sum() - sim.diagonal().sum()) / (K * (K - 1))

    def forward(self, x, batch):

        x = self.norm(x)
        B = int(batch.max()) + 1

        q = F.normalize(self.q_proj(self.sub_queries), dim=-1)
        k = F.normalize(self.k_proj(x), dim=-1)
        v = self.v_proj(x)

        tau = torch.exp(self.log_tau).clamp(0.05, 20.0)
        score = q @ k.transpose(0, 1) / tau  # [K, N]
        alpha = softmax(score, batch, num_nodes=B, dim=-1)  # [K, N]
        self.last_alpha = alpha
        weighted = alpha.unsqueeze(-1) * v.unsqueeze(0)
        weighted = self.dropout(weighted)
        out = scatter(
            weighted.transpose(0, 1), batch, dim=0, dim_size=B, reduce="sum"
        )  # [B, K, D]

        return out, alpha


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
        self.score = MLP(d_model, 1, [d_model], dp_r)
        self.dropout = nn.Dropout(dp_r)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        score = self.score(x)
        alpha = torch.softmax(score, dim=-2)
        out = torch.sum(alpha * self.dropout(x), dim=1)
        return self.out_norm(out)


class DDIHead(nn.Module):
    """把两侧的分子表示与两侧的 pair 表示拼成 pair-level 特征。

    in_dim = 4 * d_model (g1, g2, |g1-g2|, g1*g2) + 2 * (2 * d_model) (P1, P2)
           = 8 * d_model。P1/P2 各占一个槽位，d1/d2 的方向信息靠槽位顺序保留。
    """

    def __init__(
        self,
        d_model=64,
        dp_r=0.1,
    ):
        super().__init__()

        self.mlp = MLP(
            in_dim=4 * d_model + 2 * (2 * d_model),
            out_dim=d_model,
            hidden_dims=[2 * d_model],
            dp_r=dp_r,
        )

    def forward(
        self,
        g1,
        g2,
        p1,
        p2,
    ):
        pair_global = torch.cat(
            [
                g1,
                g2,
                torch.abs(g1 - g2),
                g1 * g2,
                p1,
                p2,
            ],
            dim=-1,
        )

        return self.mlp(pair_global)


class DDIModel(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        d_model: int,
        n_rel: int,
        gat_layers: int,
        dp_r: float,
        heads: int,
        num_substructures: int,
    ):
        super().__init__()

        self.rel_emb = nn.Embedding(n_rel, d_model)

        self.node_proj = nn.Linear(node_dim, d_model)

        self.gat_encoder = GATEncoder(d_model, edge_dim, gat_layers, dp_r, heads)
        self.st = SubstructureTokenizer(d_model, num_substructures, dp_r)
        self.isi = InnerSubstructureItc(d_model, heads, dp_r)

        self.ssmi = SubstructureMatchingInteraction(d_model, heads, dp_r)
        self.atom_readout = AttentionReadout(d_model, dp_r)
        self.sub_readout = SubstructureReadout(d_model, dp_r)

        self.gate = nn.Sequential(
            MLP(d_model * 2, d_model, [d_model], dp_r), nn.Sigmoid()
        )
        self.head = DDIHead(d_model, dp_r)

    def forward(self, drug1, drug2, label):
        B = drug1.num_graphs
        assert B == drug2.num_graphs, "两个药物 batch 的分子数必须相同"

        # ---- 合并两张图 ----
        x = torch.cat([drug1.x, drug2.x], dim=0)
        edge_index = torch.cat(
            [
                drug1.edge_index,
                drug2.edge_index + drug1.x.size(0),  # drug2 的节点索引整体偏移
            ],
            dim=1,
        )
        edge_attr = torch.cat([drug1.edge_attr, drug2.edge_attr], dim=0)
        batch = torch.cat([drug1.batch, drug2.batch + B], dim=0)  # 分子 id 也偏移

        # ---- 一次前向 ----
        x = self.node_proj(x)
        h = self.gat_encoder(x, edge_index, edge_attr)
        g_atom = self.atom_readout(h, batch)  # [2B, D]
        s, _ = self.st(h, batch)  # [2B, K, D]
        s_isi = self.isi(s)  # [2B, K, D]
        g_sub = self.sub_readout(s_isi)  # [2B, D]

        # ---- 门控：原子/子结构两个 readout 对 2B 个分子一次算完 ----
        w = self.gate(torch.cat([g_atom, g_sub], dim=-1))  # [2B, D]
        c = w * g_atom + (1 - w) * g_sub  # [2B, D]

        # ---- 匹配：两个方向拼成 2B 行一次算完 ----
        # roll(B) 等于把前 B 行(d1)与后 B 行(d2)对调：
        # 前 B 行 query=d1、kv=d2；后 B 行 query=d2、kv=d1。
        # 匹配只在每个样本自己的 K 个子结构之间做，2B 行之间不会互相串。
        P = self.ssmi(s_isi, torch.roll(s_isi, shifts=B, dims=0))  # [2B, 2 * d_model]

        # ---- 只在最后按 pair 切回两半（head 要求 c1/c2、P1/P2 槽位对齐）----
        c1, c2 = c[:B], c[B:]
        P1, P2 = P[:B], P[B:]

        return (self.head(c1, c2, P1, P2) * self.rel_emb(label)).sum(dim=-1)

    def sub_diversity_penalty(self):
        """子结构 tokenizer 的 alpha 多样性正则，需要先 forward 一次。

        drug1 与 drug2 在 forward 里被拼成一个 batch 一次前向，所以这里
        last_alpha 已经同时覆盖两个药物的全部原子，直接复用即可。

        train.py 用法：
            logits = model(d1, d2, label)
            loss = criterion(logits, y) + w * model.sub_diversity_penalty()
        w 建议从 0.01 起调；本项梯度比主任务大一个量级，别直接给 1.0。
        """
        return self.st.sub_diversity_penalty()


class SubstructureMatchingInteraction1(nn.Module):
    """单方向的子结构匹配交互：一次调用算出一个 pair 表示。

    流程: 用 s1 做 query、s2 做 key/value 得到多头匹配矩阵
          -> soft alignment：从 s2 聚合出与 s1 对齐的子结构
          -> 原始 s1 与对齐表示拼成 4D pairwise feature
          -> interaction_score 在 K 上做 attention pooling
          -> 共享 pair_proj 投到 2 * d_model

    输入: s1, s2: [B, K, D]（s1 是 query 侧，s2 是被对齐的一侧）
    输出: P: [B, 2 * d_model]，只表示 s1 相对 s2 的 pair

    两个方向各调一次、交换参数顺序即可（投影权重两侧共享，所以结果与
    「一次返回两个方向」的旧实现逐位一致）：
        P1 = self.ssmi(s1, s2)   # drug1 的子结构在 drug2 上的匹配
        P2 = self.ssmi(s2, s1)   # drug2 的子结构在 drug1 上的匹配

    融合交给 DDIHead：它按槽位拼 [g1, g2, |g1-g2|, g1*g2, P1, P2]，
    P1/P2 的槽位先后顺序即保留 d1/d2 的方向信息。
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

        self.norm1 = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # 直接对 4D pairwise feature 打分，用于两侧各自的 attention pooling
        self.interaction_score = MLP(
            4 * d_model,
            1,
            [2 * d_model],
            dp_r,
        )

        # 池化后的 pair 表示投到 2 * d_model（两侧共享权重）
        # MLP(4D -> [2D] -> 2D)：LayerNorm -> Linear -> SiLU -> Dropout -> Linear
        self.pair_proj = MLP(
            4 * d_model,
            2 * d_model,
            [2 * d_model],
            dp_r,
        )

    def forward(self, s1, s2):
        """算 s1 相对 s2 的 pair 表示；交换参数顺序即得到另一个方向。"""
        # s1, s2: [B, K, D]
        B, K, D = s1.shape
        H, dh = self.heads, self.d_head

        s1n = self.norm1(s1)  # query 侧
        s2n = self.norm1(s2)  # key/value 侧

        # 多头空间映射 [B,H,K,dh]
        q = self.q_proj(s1n).view(B, K, H, dh).transpose(1, 2)
        k = self.k_proj(s2n).view(B, K, H, dh).transpose(1, 2)
        v = self.v_proj(s2n).view(B, K, H, dh).transpose(1, 2)

        # 单方向匹配矩阵 [B,H,K,K]
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (dh**0.5), dim=-1)

        # soft alignment：用匹配矩阵从 s2 聚合出与 s1 对齐的子结构
        matched = torch.matmul(attn, v)  # [B,H,K,dh]
        matched = self.out_proj(matched.transpose(1, 2).reshape(B, K, D))  # [B,K,D]

        # pairwise interaction：原始子结构表示 vs 对齐表示 [B,K,4D]
        pair = torch.cat([s1, matched, torch.abs(s1 - matched), s1 * matched], dim=-1)

        # attention pooling：突出对 DDI 更重要的 substructure
        alpha = torch.softmax(self.interaction_score(pair).squeeze(-1), dim=1)  # [B,K]
        pooled = torch.sum(alpha.unsqueeze(-1) * pair, dim=1)  # [B,4D]

        return self.pair_proj(pooled)  # [B, 2 * d_model]


class SubstructureMatchingInteraction(nn.Module):
    """
    有向子结构匹配交互。

    输入:
        s1: [B, K, D]   query / source
        s2: [B, K, D]   key-value / target

    输出:
        P: [B, 2D]

    方向性:
        P1 = SSMI(s1, s2)   # drug1 -> drug2
        P2 = SSMI(s2, s1)   # drug2 -> drug1

    结构:
        Pre-Norm
            ↓
        Cross Attention
            ↓
        Residual + LayerNorm
            ↓
        [s1, matched, |s1-matched|, s1*matched]
            ↓
        K 维 attention pooling
            ↓
        4D -> 2D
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
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=heads,
            dropout=dp_r,
            batch_first=True,
        )
        self.match_norm = nn.LayerNorm(d_model)
        self.interaction_score = MLP(
            in_dim=4 * d_model,
            out_dim=1,
            hidden_dims=[2 * d_model],
            dp_r=dp_r,
        )
        self.pair_proj = MLP(
            in_dim=4 * d_model,
            out_dim=2 * d_model,
            hidden_dims=[2 * d_model],
            dp_r=dp_r,
        )

    def forward(self, s1, s2):
        """
        s1, s2: [B, K, D]
        """
        q = self.q_norm(s1)
        kv = self.kv_norm(s2)
        cross, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            need_weights=False,
        )
        matched = self.match_norm(q + cross)
        pair = torch.cat(
            [
                q,
                matched,
                torch.abs(q - matched),
                q * matched,
            ],
            dim=-1,
        )
        score = self.interaction_score(pair).squeeze(-1)
        alpha = torch.softmax(score, dim=1)
        pooled = torch.sum(
            alpha.unsqueeze(-1) * pair,
            dim=1,
        )  # [B, 4D]
        return self.pair_proj(pooled)


__all__ = ["DDIModel"]
