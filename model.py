import torch
from torch import nn
from torch_geometric.nn import GlobalAttention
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
        dropout: float = 0.1,
    ):
        super().__init__()
        # self.gat = GATv2(d_model=d_model, heads=heads, dropout=dropout)
        self.gat = GATv2Conv(
            in_channels=d_model,
            out_channels=d_model // heads,
            edge_dim=d_model,
            heads=heads,
            concat=True,
            dropout=dropout,
        )
        self.ffn = FFN(d_model=d_model, dp_r=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, edge_index, edge_attr):
        x = x + self.gat(self.norm1(x), edge_index, edge_attr)
        x = x + self.ffn(self.norm2(x))
        return x


class MultiScaleFusion(nn.Module):
    def __init__(
        self,
        d_model: int,
        block_num: int,
        dp_r: float,
        heads: int = 4,
    ):
        super().__init__()
        print(type(block_num),block_num)
        self.layers = nn.ModuleList(
            [GATv2Layer(d_model, heads=heads, dropout=dp_r) for _ in range(block_num)]
        )
        self.mlp = MLP(
            in_dim=(block_num + 1) * d_model,
            out_dim=d_model,
            hidden_dims=[d_model * 2],
            dp_r=dp_r,
        )

    def forward(self, node, edge_index, edge_attr):
        g_node = [node]
        for layer in self.layers:
            node = layer(node, edge_index, edge_attr)
            g_node.append(node)
        concat = torch.cat(g_node, dim=-1)
        return self.mlp(concat)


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

        self.sub_queries = nn.Parameter(torch.empty(num_substructures, d_model))
        nn.init.xavier_uniform_(self.sub_queries)

        self.norm = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dp_r)

    def forward(self, x, batch):

        x = self.norm(x)
        D = self.d_model
        B = int(batch.max()) + 1

        q = self.q_proj(self.sub_queries)  # [K, D]

        k = self.k_proj(x)  # [N, D]

        v = self.v_proj(x)  # [N, D]

        # [N, K]
        score = (k @ q.transpose(0, 1)) / (D**0.5)

        alpha = softmax(score, batch, num_nodes=B)  # [N, K]

        alpha = alpha.clamp(min=1e-6)

        weighted = alpha.unsqueeze(-1) * v.unsqueeze(1)
        weighted = self.dropout(weighted)
        out = scatter(weighted, batch, dim=0, dim_size=B, reduce="sum")  # [B, K, D]

        return out


class SelfAttentionSubstructureInteraction(nn.Module):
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


class CrossAttentionSubstructureInteraction(nn.Module):
    def __init__(
        self,
        d_model=64,
        heads=4,
        dp_r=0.1,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.attn_1to2 = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=heads,
            dropout=dp_r,
            batch_first=True,
        )

        # attn_2to1: drug2 的 substructures attend to drug1
        self.attn_2to1 = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=heads,
            dropout=dp_r,
            batch_first=True,
        )

        self.ffn1 = FFN(d_model=d_model, dp_r=dp_r)
        self.ffn2 = FFN(d_model=d_model, dp_r=dp_r)

    def forward(self, x1, x2):

        x1_norm = self.norm1(x1)
        x2_norm = self.norm1(x2)

        y1, _ = self.attn_1to2(
            query=x1_norm,
            key=x2_norm,
            value=x2_norm,
        )

        y2, _ = self.attn_2to1(
            query=x2_norm,
            key=x1_norm,
            value=x1_norm,
        )

        x1 = x1 + y1
        x2 = x2 + y2

        # =====================
        # FFN
        # =====================

        x1 = x1 + self.ffn1(self.norm2(x1))
        x2 = x2 + self.ffn2(self.norm2(x2))

        return x1, x2


class PairwiseSubstructureInteraction(nn.Module):
    def __init__(
        self,
        d_model=64,
        dp_r=0.1,
    ):
        super().__init__()

        # Pair feature:
        # [x1, x2, |x1-x2|, x1*x2]
        # 4D -> 2D -> D
        self.pair_mlp = MLP(
            in_dim=4 * d_model,
            out_dim=d_model,
            hidden_dims=[2 * d_model],
            dp_r=dp_r,
        )

        # Pair importance score:
        # D -> D -> 1
        self.score = MLP(
            in_dim=d_model,
            out_dim=1,
            hidden_dims=[d_model],
            dp_r=dp_r,
        )

    def forward(self, x1, x2):
        B, K, D = x1.shape
        x1_pair = x1.unsqueeze(2).expand(-1, -1, K, -1)  # [B, K, K, D]
        x2_pair = x2.unsqueeze(1).expand(-1, K, -1, -1)  # [B, K, K, D]
        diff = torch.abs(x1_pair - x2_pair)
        prod = x1_pair * x2_pair
        pair = torch.cat(
            [
                x1_pair,
                x2_pair,
                diff,
                prod,
            ],
            dim=-1,
        )
        pair = self.pair_mlp(pair)
        score = self.score(pair).squeeze(-1).reshape(B, K * K)
        weights = torch.softmax(
            score,
            dim=-1,
        )
        weights = weights.view(B, K, K).unsqueeze(-1)
        weighted_pair = pair * weights
        interaction = weighted_pair.sum(dim=(1, 2))
        return interaction


class AttentionReadout(nn.Module):
    def __init__(self, d_model: int = 64, dp_r: float = 0.1):
        super().__init__()
        # gate_nn：把节点特征映射成注意力分数 [N,1]
        gate_nn = MLP(d_model, 1, [d_model], dp_r)
        self.pool = GlobalAttention(gate_nn=gate_nn)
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

        self.out = nn.Linear(
            d_model,
            1,
        )

    def forward(
        self,
        g1,
        g2,
        interaction,
    ):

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

        hidden = self.mlp(pair_global)

        logit = self.out(hidden)

        return logit


class DDIModel(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        d_model: int = 64,
        block_num: int = 3,
        dp_r: float = 0.1,
        heads: int = 4,
    ):
        super().__init__()
        self.node_proj = (
            nn.Linear(node_dim, d_model) if node_dim != d_model else nn.Identity()
        )

        self.edge_proj = (
            nn.Linear(edge_dim, d_model) if edge_dim != d_model else nn.Identity()
        )
        print(type(block_num),block_num)
        self.msf = MultiScaleFusion(d_model, block_num, dp_r, heads)
        self.st = SubstructureTokenizer(d_model, 8, dp_r)
        self.sasi = SelfAttentionSubstructureInteraction(d_model, heads, dp_r)
        self.casi = CrossAttentionSubstructureInteraction(d_model, heads, dp_r)
        self.psi = PairwiseSubstructureInteraction(d_model, dp_r)

        self.atom_readout = AttentionReadout(d_model, dp_r)
        self.sub_readout = SubstructureReadout(d_model, dp_r)

        self.gate = nn.Sequential(
            MLP(d_model * 2, d_model, [d_model], dp_r), nn.Sigmoid()
        )
        self.head = DDIHead(d_model, dp_r)

    def forward(self, drug1, drug2):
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
        h1 = self.msf(node1, edge_index1, edge_attr1)
        h2 = self.msf(node2, edge_index2, edge_attr2)

        g1_atom = self.atom_readout(h1, batch1)
        g2_atom = self.atom_readout(h2, batch2)

        s1 = self.st(h1, batch1)
        s2 = self.st(h2, batch2)

        s1_sa = self.sasi(s1)
        s2_sa = self.sasi(s2)

        g1_sub = self.sub_readout(s1_sa)
        g2_sub = self.sub_readout(s2_sa)

        s1_ca, s2_ca = self.casi(s1_sa, s2_sa)

        I_12 = self.psi(s1_ca, s2_ca)

        gate_weight1 = self.gate(torch.cat([g1_atom, g1_sub], dim=-1))
        c1 = gate_weight1 * g1_atom + (1 - gate_weight1) * g1_sub

        gate_weight2 = self.gate(torch.cat([g2_atom, g2_sub], dim=-1))
        c2 = gate_weight2 * g2_atom + (1 - gate_weight2) * g2_sub

        return self.head(c1, c2, I_12)  # B, 1


__all__ = ["DDIModel"]
