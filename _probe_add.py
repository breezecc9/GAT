"""临时探针：pair1 + pair2 逐元素相加是否合适（块级语义 + 信息损失量化）。跑完可删。

pair1/pair2 都是 [B,K,4D]，相加是**逐块相加**（块内对齐，不跨块混合）。
要回答三件事：
  (1) 每个块相加后的语义是什么
  (2) 交换药物角色下，和是否对称（丢失了什么）
  (3) 信息损失有多少（有效秩对比）
"""

import os

import torch
from torch_geometric.data import Batch

from model import DDIModel
from process_data import DrugDataset


def eff_rank(mat):
    """mat: [n_samples, d] 去均值后的有效秩。"""
    m = mat - mat.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(m)
    return (sv.sum() ** 2 / (sv ** 2).sum()).item()


def main():
    torch.manual_seed(0)
    D, K, H = 64, 8, 4
    root = os.path.join("./split-data", "random-42")
    drug_set = DrugDataset(root)
    n_atoms = torch.tensor([d.x.shape[0] for d in drug_set])
    idx = torch.nonzero(n_atoms >= 20).flatten()[:16].tolist()
    b = Batch.from_data_list([drug_set[i] for i in idx])
    Bh = b.num_graphs // 2

    model = DDIModel(
        node_dim=69, edge_dim=6, n_rel=8, d_model=D, gat_layers=3,
        dp_r=0.0, heads=H, num_substructures=K,
    ).eval()
    with torch.no_grad():
        h = model.gat_encoder(model.node_proj(b.x), b.edge_index, b.edge_attr)
        s, _ = model.st(h, b.batch)
        s_isi = model.isi(s)
        s1_0, s2_0 = s_isi[:Bh].clone(), s_isi[Bh:].clone()
    B = Bh
    g = torch.Generator().manual_seed(0)
    s1 = s1_0 + torch.randn(B, K, D, generator=g) * 0.5
    s2 = s2_0 + torch.randn(B, K, D, generator=g) * 0.5

    m = model.ssmi

    def align(sa, sb):
        """从 sb 对齐给 sa（复刻 forward 的 mv 计算）。"""
        san, sbn = m.norm1(sa), m.norm2(sb)
        q = m.q_proj(san).view(B, K, H, -1).transpose(1, 2)
        k = m.k_proj(sbn).view(B, K, H, -1).transpose(1, 2)
        v = m.v_proj(sbn).view(B, K, H, -1).transpose(1, 2)
        a = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (D // H) ** 0.5, -1)
        return m.out_proj(torch.matmul(a, v).transpose(1, 2).reshape(B, K, D))

    with torch.no_grad():
        mv2, mv1 = align(s1, s2), align(s2, s1)
        blk1 = {"s": (s1, s2), "matched": (mv2, mv1),
                "|diff|": ((s1 - mv2).abs(), (s2 - mv1).abs()),
                "prod": (s1 * mv2, s2 * mv1)}
        pair1 = torch.cat([blk1[k][0] for k in blk1], dim=-1)
        pair2 = torch.cat([blk1[k][1] for k in blk1], dim=-1)
        names = list(blk1)

        # ---- (1) 块级：相加后的语义 & 交换药物角色下的对称性 ----
        print("=== 1. 逐块相加的语义与对称性 ===")
        print(f"{'块':10s} {'|甲|':>9s} {'|乙|':>9s} {'|甲+乙|':>9s} "
              f"{'交换后是否相同':>14s}")
        # 交换药物角色 = 把 (s1,s2) 换成 (s2,s1)，则 pair1 与 pair2 互换
        pair1_sw, pair2_sw = pair2, pair1          # 交换后两个 pair 互换
        for i, nm in enumerate(names):
            a = pair1[..., i*D:(i+1)*D]
            bb = pair2[..., i*D:(i+1)*D]
            s_sum = a + bb
            # 交换药物角色后，同一个"块位置"的和
            s_sum_sw = pair1_sw[..., i*D:(i+1)*D] + pair2_sw[..., i*D:(i+1)*D]
            same = (s_sum - s_sum_sw).abs().max().item()
            print(f"{nm:10s} {a.norm():9.2f} {bb.norm():9.2f} {s_sum.norm():9.2f} "
                  f"{same:14.3e}")
        print("  → 每块的'和'在交换药物角色下都完全相同 ⇒ 相加后**整体是药物角色对称的**")

        # ---- (2) 两趟 MLP 的融合里，反对称部分是否被丢掉 ----
        print("\n=== 2. 两趟 MLP 融合的对称/反对称分解 ===")
        t1, t2 = m.pair_mlp(pair1), m.pair_mlp(pair2)
        sym = 0.5 * (t1 + t2)
        asym = 0.5 * (t1 - t2)
        print(f"  |sym| = {sym.norm():.4f}")
        print(f"  |asym| = {asym.norm():.4f}")
        print(f"  反对称/对称 = {asym.norm()/sym.norm():.4f}")
        fused = t1 + t2
        print(f"  t1+t2 = 2*sym，所以融合结果 |= {fused.norm():.4f} = 2*{sym.norm():.4f}")
        print("  → 融合只看 sym，asym（两分支之差）被结构化丢弃")

        # ---- (3) 信息损失：和的秩 vs 直接拼接的秩 ----
        print("\n=== 3. 信息损失量化（有效秩）===")
        flat = lambda t: t.reshape(-1, t.shape[-1])
        r_sum = eff_rank(flat(pair1 + pair2))
        r_cat = eff_rank(torch.cat([flat(pair1), flat(pair2)], dim=-1))
        r_p1 = eff_rank(flat(pair1))
        print(f"  单独 pair1 的有效秩        = {r_p1:7.2f}")
        print(f"  pair1+pair2（现状融合）秩   = {r_sum:7.2f}")
        print(f"  [pair1 | pair2] 拼接的秩    = {r_cat:7.2f}")
        print(f"  → 相加保留了 {r_sum/r_cat*100:.1f}% 的信息维度")

        # ---- (4) 逐块方差：相加时会不会被大方差块主导 ----
        print("\n=== 4. 各块方差占比（相加时大方差块主导）===")
        tot = sum((pair1[..., i*D:(i+1)*D] + pair2[..., i*D:(i+1)*D]).var()
                  for i in range(4))
        for i, nm in enumerate(names):
            v = (pair1[..., i*D:(i+1)*D] + pair2[..., i*D:(i+1)*D]).var()
            print(f"  {nm:10s} 方差占比 {v/tot*100:5.1f}%")

        # ---- (5) 交换药物角色后 I 是否变化（已知=0，这里确认位置的来源）----
        print("\n=== 5. 端到端方向性来源确认 ===")
        I_f = m(s1, s2)
        I_r = m(s2, s1)
        print(f"  |I(s1,s2) - I(s2,s1)| = {(I_f-I_r).abs().max().item():.3e}")
        print("  → 模块整体药物角色对称；方向性完全由 head 的 g1/g2/|g1-g2|/g1*g2 提供")


if __name__ == "__main__":
    main()
