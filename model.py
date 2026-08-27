from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import add_self_loops, scatter, softmax


class EdgeGATv2Conv(nn.Module):
    def __init__(
        self,
        d_model: int,
        dropout: float = 0.2,
        negative_slope: float = 0.2,
        add_self_loops: bool = True,
        fill_value: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.negative_slope = negative_slope
        self.add_self_loops = add_self_loops
        self.fill_value = fill_value

        self.lin_src = nn.Linear(d_model, d_model)
        self.lin_dst = nn.Linear(d_model, d_model)
        self.lin_edge = nn.Linear(d_model, d_model)

        self.cat_proj = nn.Linear(d_model * 3, 1, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_src.weight)
        nn.init.xavier_uniform_(self.lin_dst.weight)
        nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.xavier_uniform_(self.cat_proj.weight)

    def forward(self, x, edge_index, edge_attr):

        if self.add_self_loops:
            edge_index, edge_attr = add_self_loops(
                edge_index, edge_attr, fill_value=self.fill_value, num_nodes=x.size(0)
            )

        N = x.size(0)
        src_idx, dst_idx = edge_index[0], edge_index[1]

        h_src = self.lin_src(x[src_idx])  # (E, d_model)
        h_dst = self.lin_dst(x[dst_idx])  # (E, d_model)
        h_edge = self.lin_edge(edge_attr)  # (E, d_model)

        concat = torch.cat([h_src, h_dst, h_edge], dim=-1)
        concat = F.leaky_relu(concat, self.negative_slope)
        attn_score = self.cat_proj(concat)

        alpha = softmax(attn_score, dst_idx, num_nodes=N)
        alpha = self.dropout(alpha)

        out = h_src * alpha

        out = scatter(out, dst_idx, dim=0, dim_size=N, reduce="sum")

        return out


class GATv2Layer(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.gat = EdgeGATv2Conv(d_model=d_model, dropout=dropout)
        self.ffn = FFN(d_model=d_model, dp_r=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, edge_index, edge_attr):
        x = x + self.gat(self.norm1(x), edge_index, edge_attr)
        x = x + self.ffn(self.norm2(x))
        return x


class AttnGIN(nn.Module):
    def __init__(self, d_model, dp_r, heads):
        super().__init__()
        self.d_model = d_model
        self.dp_r = dp_r
        self.heads = heads

        assert d_model % heads == 0, (
            f"d_model {d_model} must be divisible by heads {heads}"
        )
        self.head_dim = d_model // heads

        self.msg_proj = nn.Linear(d_model * 2, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.node_proj = nn.Linear(d_model, d_model)
        self.eps = nn.Parameter(torch.zeros(1))
        self.dropout_a = nn.Dropout(dp_r)
        self.dropout_o = nn.Dropout(dp_r)

    def forward(self, x, edge_index, edge_attr):
        # E:edge num, M:model dim, H:head num, D:head dim, N:node num
        x_j = x[edge_index[0]]  # E,M
        x_i = x[edge_index[1]]  # E,M
        msg_input = self.msg_proj(torch.cat([x_j, edge_attr], dim=-1))  # E,2M -> E,M

        q: torch.Tensor = self.q_proj(x_i).reshape(
            -1, self.heads, self.head_dim
        )  # E,H,D
        k: torch.Tensor = self.k_proj(msg_input).reshape(
            -1, self.heads, self.head_dim
        )  # E,H,D
        v: torch.Tensor = self.v_proj(msg_input).reshape(
            -1, self.heads, self.head_dim
        )  # E,H,D
        attn_score = torch.einsum("ehd,ehd->eh", q, k) / (self.head_dim**0.5)  # E,H
        alpha = softmax(attn_score, edge_index[1], dim=0)
        alpha = self.dropout_a(alpha)
        weighted_v = torch.einsum("eh,ehd->ehd", alpha, v).reshape(
            -1, self.d_model
        )  # E,M
        agg = self.out_proj(
            scatter(weighted_v, edge_index[1], dim=0, dim_size=x.size(0), reduce="sum")
        )
        out = (1 + self.eps) * self.node_proj(x) + agg
        return self.dropout_o(out)


class FFN(nn.Module):
    def __init__(self, d_model: int = 64, d_ff: int | None = None, dp_r: float = 0.1):
        super().__init__()
        self.d_model = d_model
        if d_ff is None:
            d_ff = d_model * 4
        self.d_ff = d_ff
        self.up1 = nn.Linear(d_model, d_ff, False)
        self.up2 = nn.Linear(d_model, d_ff, False)
        self.down = nn.Linear(d_ff, d_model)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dp_r)

    def forward(self, x):
        x = self.act(self.up1(x)) * self.up2(x)
        x = self.down(x)
        return self.dropout(x)


class AttnGINTransformerLayer(nn.Module):
    def __init__(self, d_model, dp_r, heads):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.dp_r = dp_r

        self.LN_e = nn.LayerNorm(d_model)
        self.LN_n = nn.LayerNorm(d_model)
        self.attGIN = AttnGIN(d_model, dp_r, heads)

        self.LN_f = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, dp_r=dp_r)

        self.gamma_a = nn.Parameter(torch.tensor(0.0))
        self.gamma_f = nn.Parameter(torch.tensor(0.0))

    def forward(self, node, edge_index, edge_attr):
        h_n = self.LN_n(node)
        h_e = self.LN_e(edge_attr)
        h = self.attGIN(h_n, edge_index, h_e)
        node = node + self.gamma_a * h
        h = self.ffn(self.LN_f(node))
        return node + self.gamma_f * h


class AttnGINTFEncoder(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        graph_dim: int,
        d_model: int,
        block_num: int,
        dp_r: float,
        heads: int,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.graph_dim = graph_dim
        self.d_model = d_model
        self.block_num = block_num
        self.heads = heads
        self.dp_r = dp_r

        self.node_proj = (
            nn.Linear(node_dim, d_model) if node_dim != d_model else nn.Identity()
        )
        self.edge_proj = (
            nn.Linear(edge_dim, d_model) if edge_dim != d_model else nn.Identity()
        )
        self.graph_proj = (
            nn.Linear(graph_dim, d_model) if graph_dim != d_model else nn.Identity()
        )

        self.score_gcn_list = nn.ModuleList(
            [GCNConv(d_model, 1) for _ in range(block_num + 1)]
        )

        self.attn_gin_tfl_list = nn.ModuleList(
            [
                AttnGINTransformerLayer(d_model, dp_r=dp_r, heads=heads)
                for _ in range(block_num)
            ]
        )
        self.final_attn_gin = AttnGINTransformerLayer(d_model, dp_r=dp_r, heads=heads)
        self.dropout = nn.Dropout(dp_r)

    def forward(self, batch_data):
        node, edge_index, edge_attr, batch_index, graph_attr = (
            batch_data.x,
            batch_data.edge_index,
            batch_data.edge_attr,
            batch_data.batch,
            batch_data.graph_attr,
        )
        node = self.node_proj(node)
        edge_attr = self.edge_proj(edge_attr)
        graph_attr = self.graph_proj(graph_attr)

        g_node = [node]
        for layer in self.attn_gin_tfl_list:
            node = layer(node, edge_index, edge_attr)
            g_node.append(node)
        stack_nodes = torch.stack(g_node, dim=0)  # L+1, N, M
        scores = torch.stack(
            [
                gcn(stack_nodes[i], edge_index).squeeze(-1)
                for i, gcn in enumerate(self.score_gcn_list)
            ],
            dim=0,
        )  # L+1, N
        alpha = torch.softmax(scores, dim=0)  # L+1, N
        alpha = self.dropout(alpha)
        final_node = torch.sum(stack_nodes * alpha.unsqueeze(-1), dim=0)
        h = self.final_attn_gin(final_node, edge_index, edge_attr)

        return Data(x=h, edge_index=edge_index, edge_attr=edge_attr, batch=batch_index)


class PairClassifier(nn.Module):
    def __init__(self, d_model: int = 64, dp_r: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.dp_r = dp_r

        self.score_gcn = GCNConv(d_model, 1)
        self.o_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dp_r),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dp_r),
        )
        self.weight_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.LayerNorm(d_model * 2),
            FFN(d_model * 2, dp_r=dp_r),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            FFN(d_model, dp_r=dp_r),
            nn.Linear(d_model, 1),
        )

    def _gcn_readout(self, h, edge_index, batch_index):
        score = self.score_gcn(h, edge_index).squeeze(-1)  # N
        alpha = softmax(score, batch_index, num_nodes=h.size(0))  # N
        return scatter(
            h * alpha.unsqueeze(-1), batch_index, dim=0, reduce="sum"
        )  # B, M

    def forward(self, d1, d2):
        h1, edge_index1, batch1 = d1.x, d1.edge_index, d1.batch
        h2, edge_index2, batch2 = d2.x, d2.edge_index, d2.batch

        r1 = self._gcn_readout(h1, edge_index1, batch1)  # B, M
        r2 = self._gcn_readout(h2, edge_index2, batch2)  # B, M

        o = self.o_mlp(torch.cat([r1, r2], dim=-1))  # B, M

        m1 = self.fusion_mlp(torch.cat([r1, o], dim=-1))  # B, M
        m2 = self.fusion_mlp(torch.cat([r2, o], dim=-1))  # B, M

        w1 = self.weight_mlp(torch.cat([h1, m1[batch1]], dim=-1)).squeeze(-1)  # N
        w2 = self.weight_mlp(torch.cat([h2, m2[batch2]], dim=-1)).squeeze(-1)
        a1 = softmax(w1, batch1, num_nodes=h1.size(0))
        a2 = softmax(w2, batch2, num_nodes=h2.size(0))

        fr1 = self.final_norm(
            scatter(h1 * a1.unsqueeze(-1), batch1, dim=0, reduce="sum")
        )
        fr2 = self.final_norm(
            scatter(h2 * a2.unsqueeze(-1), batch2, dim=0, reduce="sum")
        )

        x = torch.cat([fr1, fr2, torch.abs(fr1 - fr2), fr1 * fr2], dim=-1)
        return self.head(x)  # B, 1


class EarlyStop:
    def __init__(
        self,
        patience: int = 5,
        mode: Literal["max", "min"] = "max",
        min_delta: float = 1e-4,
    ):
        self.patience = patience
        self.mode = mode

        self.min_delta = min_delta
        self.counter = 0
        self.best_metric_val = None
        self.early_stop = False

    def __call__(self, metric_value):
        if self.best_metric_val is None:
            is_improved = True
        else:
            if self.mode == "min":
                is_improved = metric_value < self.best_metric_val - self.min_delta
            else:
                is_improved = metric_value > self.best_metric_val + self.min_delta

        if is_improved:
            self.counter = 0
            self.best_metric_val = metric_value
            self.early_stop = False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return is_improved


__all__ = ["AttnGINTFEncoder", "PairClassifier", "EarlyStop"]
