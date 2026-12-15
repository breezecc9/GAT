import math

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import global_add_pool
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
        self.dropout = nn.Dropout(dp_r)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, edge_index, edge_attr):
        h = self.gat(self.norm(x), edge_index, edge_attr)
        h = F.elu(h)
        h = self.dropout(h)
        x = x + h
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
        heads: int = 4,
        dp_r: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_substructures = num_substructures
        self.heads = heads

        assert d_model % heads == 0, "d_model 必须能被 heads 整除"
        self.head_dim = d_model // heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # 可选：多头的输出投影层（标准 Transformer 都有这一步）
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dp_r)
        self.sub_queries = nn.Parameter(torch.empty(num_substructures, d_model))
        nn.init.xavier_uniform_(self.sub_queries)

    def forward(self, x, batch):
        x = self.norm(x)
        B = int(batch.max()) + 1
        K = self.num_substructures
        H = self.heads
        Dh = self.head_dim
        N = x.size(0)

        # 1. 投影并拆分多头 (保持稀疏，不 pad)
        # q: [K, D] -> [K, H, Dh] -> [H, K, Dh]
        q = self.q_proj(self.sub_queries).view(K, H, Dh).transpose(0, 1)

        # k: [N, D] -> [N, H, Dh] -> [H, N, Dh]
        k = self.k_proj(x).view(N, H, Dh).transpose(0, 1)

        # v: [N, D] -> [N, H, Dh] -> [H, N, Dh]
        v = self.v_proj(x).view(N, H, Dh).transpose(0, 1)

        # 2. 计算分数 (注意除以 sqrt(head_dim) 缩放)
        # [H, K, Dh] @ [H, Dh, N] -> [H, K, N]
        score = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(Dh)

        # 3. 图级别的 Softmax
        # PyG 的 softmax 支持多维度，会自动对每个 batch 内的节点做归一化
        alpha = softmax(score, batch, num_nodes=B, dim=-1)  # [H, K, N]
        self.last_alpha = alpha

        # 4. 加权聚合
        # alpha: [H, K, N] -> [H, K, N, 1]
        # v: [H, N, Dh] -> [H, 1, N, Dh]
        weighted = alpha.unsqueeze(-1) * v.unsqueeze(1)  # [H, K, N, Dh]
        weighted = self.dropout(weighted)

        # 5. Scatter 聚合到 batch (需要把 N 维度放到最前面)
        # weighted.permute(2, 1, 0, 3) -> [N, K, H, Dh]
        out = scatter(
            weighted.permute(2, 1, 0, 3), batch, dim=0, dim_size=B, reduce="sum"
        )  # [B, K, H, Dh]

        # 6. 将多头拼接回去并通过输出投影
        # [B, K, H, Dh] -> [B, K, D]
        out = out.reshape(B, K, self.d_model)
        out = self.out_proj(out)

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


class SubstructureAddReadout(nn.Module):
    def __init__(self, d_model=64, dp_r=0.1):
        super().__init__()

    def forward(self, x):
        return torch.sum(x, dim=1)  # x: [B, N, d_model] -> [B, d_model]


class DDIHead(nn.Module):
    def __init__(self, d_model=64, dp_r=0.1, w_ssmi=True):
        super().__init__()
        self.w_ssmi = w_ssmi
        self.mlp = MLP(
            in_dim=2 * d_model + 2 * (2 * d_model) if self.w_ssmi else 2 * d_model,
            out_dim=d_model,
            hidden_dims=[2 * d_model],
            dp_r=dp_r,
        )

    def forward(
        self,
        g1,
        g2,
        p1=None,
        p2=None,
    ):
        if self.w_ssmi:
            assert p1 is not None and p2 is not None, "w_ssmi=True时，p1和p2不能为空"
            pair_global = torch.cat(
                [
                    g1,
                    g2,
                    p1,
                    p2,
                ],
                dim=-1,
            )
        else:
            pair_global = torch.cat(
                [
                    g1,
                    g2,
                ],
                dim=-1,
            )

        return self.mlp(pair_global)


class SubstructureMatchingInteraction(nn.Module):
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
        pair = torch.cat(
            [
                s1,
                cross,
                torch.abs(s1 - cross),
                s1 * cross,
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
        w_double_view: bool = False,
        w_ssmi: bool = False,
    ):
        super().__init__()
        self.w_double_view = w_double_view
        self.w_ssmi = w_ssmi
        self.rel_emb = nn.Embedding(n_rel, d_model)
        self.node_proj = nn.Linear(node_dim, d_model)
        self.gat_encoder = GATEncoder(d_model, edge_dim, gat_layers, dp_r, heads)

        if self.w_double_view:
            self.st = SubstructureTokenizer(d_model, num_substructures, heads, dp_r)
            self.isi = InnerSubstructureItc(d_model, heads, dp_r)
            self.sub_readout = SubstructureAddReadout(d_model, dp_r)
            self.mlp = MLP(d_model * 2, d_model, [d_model], dp_r)
            # self.mlp = MLP(d_model , d_model, [d_model], dp_r)
        if self.w_ssmi:
            self.ssmi = SubstructureMatchingInteraction(d_model, heads, dp_r)
        self.head = DDIHead(d_model, dp_r, w_ssmi)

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
        batch = torch.cat([drug1.batch, drug2.batch + B], dim=0)  # 分子 id 偏移

        x = self.node_proj(x)
        h = self.gat_encoder(x, edge_index, edge_attr)
        g_atom = global_add_pool(x, batch)  # 求和池化

        if self.w_double_view:
            s, _ = self.st(h, batch)  # [2B, K, D]
            s_isi = self.isi(s)  # [2B, K, D]
            g_sub = self.sub_readout(s_isi)  # [2B, D]
            g = self.mlp(torch.cat([g_atom, g_sub], dim=-1))  # [2B, D]
            # g = self.mlp(torch.cat([g_sub], dim=-1))  # [2B, D]
            g1, g2 = g[:B], g[B:]
        else:
            g1, g2 = g_atom[:B], g_atom[B:]
        P1, P2 = None, None
        if self.w_ssmi:
            P = self.ssmi(
                s_isi, torch.roll(s_isi, shifts=B, dims=0)
            )  # [2B, 2 * d_model]
            P1, P2 = P[:B], P[B:]
        return (self.head(g1, g2, P1, P2) * self.rel_emb(label)).sum(dim=-1)


__all__ = ["DDIModel"]
