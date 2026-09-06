import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import Set2Set
from torch_geometric.nn.conv import GATv2Conv
from torch_geometric.utils import add_self_loops, scatter, softmax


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
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dp_r))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GATv2(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int = 1,
        dropout: float = 0.2,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        assert d_model % heads == 0, (
            f"d_model {d_model} must be divisible by heads {heads}"
        )
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.negative_slope = negative_slope

        self.lin = nn.Linear(d_model, d_model)
        self.attn_weights = nn.Parameter(torch.Tensor(heads, self.head_dim * 2))
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain("leaky_relu", self.negative_slope)
        nn.init.xavier_normal_(self.lin.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_weights, gain=gain)
        if self.lin.bias is not None:
            nn.init.zeros_(self.lin.bias)

    def forward(self, x, edge_index):
        N = x.size(0)
        edge_index, _ = add_self_loops(edge_index, num_nodes=N)
        src_idx, dst_idx = edge_index[0], edge_index[1]
        x_proj = self.lin(x).reshape(N, self.heads, self.head_dim)
        x_src = x_proj[src_idx]
        x_dst = x_proj[dst_idx]
        concat = torch.cat([x_src, x_dst], dim=-1)
        concat_act = F.leaky_relu(concat, self.negative_slope)
        attn_score = torch.einsum("ehd,hd->eh", concat_act, self.attn_weights)
        alpha = softmax(attn_score, dst_idx, num_nodes=N)  # [E, heads]
        alpha = self.dropout(alpha)
        weighted = x_src * alpha.unsqueeze(-1)
        out = scatter(weighted, dst_idx, dim=0, dim_size=N, reduce="sum")
        return out.view(N, self.heads * self.head_dim)  # [N, d_model]


class GATv2Layer(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        # self.gat = GATv2(d_model=d_model, heads=heads, dropout=dropout)
        self.gat = GATv2Conv(
            in_channels=d_model,
            out_channels=d_model // heads,
            heads=heads,
            concat=True,
            dropout=dropout,
        )
        self.ffn = FFN(d_model=d_model, dp_r=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, edge_index):
        x = x + self.gat(self.norm1(x), edge_index)
        x = x + self.ffn(self.norm2(x))
        return x


class SubstructureExtraction(nn.Module):
    def __init__(
        self,
        d_model: int,
        block_num: int,
        dp_r: float,
        heads: int = 1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [GATv2Layer(d_model, heads=heads, dropout=dp_r) for _ in range(block_num)]
        )
        self.lin = nn.Linear(d_model, d_model)
        self.layer_attn = nn.Sequential(
            MLP(d_model, 1, [d_model // 2], dp_r=dp_r),
        )
        self.dropout = nn.Dropout(dp_r)

    def forward(self, node, edge_index):
        g_node = [node]
        for layer in self.layers:
            node = layer(node, edge_index)
            g_node.append(node)
        stack_nodes = torch.stack(g_node, dim=0)  # L+1, N, M
        stack_nodes = self.lin(stack_nodes)
        scores = self.layer_attn(stack_nodes).squeeze(-1)
        alpha = torch.softmax(scores, dim=0)  # L+1, N
        alpha = self.dropout(alpha)
        h = torch.sum(stack_nodes * alpha.unsqueeze(-1), dim=0)
        return h


class CrossGraphSubstrureInteraction(nn.Module):
    def __init__(self, d_model: int = 64, dp_r: float = 0.1):
        super().__init__()
        self.lin_h = nn.Linear(d_model, d_model)
        self.lin_g = nn.Linear(d_model, d_model)
        self.attn = MLP(d_model * 2, 1, [d_model], dp_r=dp_r)
        self.dropout = nn.Dropout(dp_r)

    def forward(self, g1, h2, batch2):
        g1_proj = self.lin_g(g1)
        h2_proj = self.lin_h(h2)
        concat = torch.cat([g1_proj[batch2], h2_proj], dim=-1)
        score = self.attn(concat)  # N D
        alpha = softmax(score, batch2)  # per-graph softmax over N
        alpha = self.dropout(alpha)
        weighted_h2 = alpha * h2_proj  # [N_total, d_model]
        out = scatter(weighted_h2, batch2, dim=0, reduce="sum")  # [B, d_model]
        return out


class Set2setReadout(nn.Module):
    def __init__(self, d_model: int = 64, dp_r: float = 0.1):
        super().__init__()
        self.set2set = Set2Set(d_model, processing_steps=3)
        self.lin = nn.Linear(2 * d_model, d_model)
        self.dropout = nn.Dropout(dp_r)

    def forward(self, x, batch):
        out = self.set2set(x, batch)  # [B, 2*d_model]
        out = self.dropout(out)
        out = self.lin(out)  # [B, d_model]
        return out


class InteractionClassifier(nn.Module):
    def __init__(self, d_model: int = 64, dp_r: float = 0.1):
        super().__init__()
        self.head = nn.Sequential(
            MLP(d_model * 4, d_model * 2, dp_r=dp_r),
            FFN(d_model * 2, dp_r=dp_r),
            MLP(d_model * 2, d_model, dp_r=dp_r),
            FFN(d_model, dp_r=dp_r),
            nn.Linear(d_model, 1),
        )

    def forward(self, d1, d2):
        x = torch.cat([d1, d2, torch.abs(d1 - d2), d1 * d2], dim=-1)
        return self.head(x)  # B, 1


class DDIModel(nn.Module):
    def __init__(
        self,
        node_dim: int,
        d_model: int = 64,
        block_num: int = 3,
        dp_r: float = 0.1,
        heads: int = 4,
    ):
        super().__init__()
        self.node_proj = (
            MLP(node_dim, d_model, [d_model], dp_r=dp_r)
            if node_dim != d_model
            else nn.Identity()
        )
        self.sse = SubstructureExtraction(d_model, block_num, dp_r, heads)
        self.readout = Set2setReadout(d_model, dp_r)
        self.cgsi = CrossGraphSubstrureInteraction(d_model, dp_r)
        self.compress = MLP(d_model * 2, d_model, [d_model * 2], dp_r=dp_r)
        self.gate = nn.Sequential(MLP(d_model * 2, d_model, [d_model]), nn.Sigmoid())
        self.head = InteractionClassifier(d_model, dp_r)

    def forward(self, drug1, drug2):
        node1, edge_index1, batch1 = drug1.x, drug1.edge_index, drug1.batch
        node2, edge_index2, batch2 = drug2.x, drug2.edge_index, drug2.batch

        h1 = self.sse(self.node_proj(node1), edge_index1)
        h2 = self.sse(self.node_proj(node2), edge_index2)

        g1 = self.readout(h1, batch1)
        g2 = self.readout(h2, batch2)

        g1_ = self.cgsi(g2, h1, batch1)
        g2_ = self.cgsi(g1, h2, batch2)

        c = self.compress(torch.cat([g1_, g2_], dim=-1))

        gate_weight1 = self.gate(torch.cat([g1, c], dim=-1))
        c1 = gate_weight1 * g1 + (1 - gate_weight1) * c

        gate_weight2 = self.gate(torch.cat([g2, c], dim=-1))
        c2 = gate_weight2 * g2 + (1 - gate_weight2) * c

        return self.head(c1, c2)  # B, 1


__all__ = ["DDIModel"]
