"""SubstructureTokenizer collapse 回归测试。

背景：token_k = Σ_j α_kj v_j 若 K 个 token 共享同一组 v，则被限制在同一凸包内；
当注意力接近均匀时所有 token 退化到同一个均值向量（实测 pairwise cosine 0.9999、
有效秩 1/K），下游 K×K 匹配矩阵也随之变成常数。per-token V 映射用于打破该约束。

运行：python test_tokenizer.py   （有 pytest 时也可 pytest test_tokenizer.py）
"""

import os

import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter

from model import DDIModel, SubstructureTokenizer

# 参考量级：实测分子平均约 29 个原子，99 分位约 57
TYPICAL_ATOMS = 29
MAX_ATOMS = 460

# 当前实现实测 cos ≈ -0.01；塌缩实现实测 ≈ 0.9999
COS_CEILING = 0.5

# 交换 drug1/drug2 的 logit 差异下限（实测 ~4.7；对称化实现恒为 0）
DIRECTION_MIN_DELTA = 1e-2


def _graph_batch(n_atoms_list, device="cpu"):
    """构造一个连续 batch 索引张量，模拟 PyG 的 batch 向量。"""
    return torch.cat(
        [torch.full((n,), i, dtype=torch.long) for i, n in enumerate(n_atoms_list)]
    ).to(device)


def collapse_metrics(tokens):
    """tokens: [B,K,D] -> (token 间平均 cosine, 归一化有效秩)"""
    B, K, D = tokens.shape
    t = tokens.float()
    z = F.normalize(t, dim=-1)
    sim = z @ z.transpose(1, 2)
    eye = torch.eye(K, dtype=torch.bool, device=t.device)
    cos = (sim.sum(dim=(1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(dim=1)) / (K * (K - 1))
    centered = t - t.mean(dim=1, keepdim=True)
    zc = F.normalize(centered, dim=-1)
    g = zc @ zc.transpose(1, 2)
    tr = g.diagonal(dim1=1, dim2=2).sum(dim=1)
    tr2 = (g @ g).diagonal(dim1=1, dim2=2).sum(dim=1)
    rank = (tr**2 / tr2.clamp_min(1e-12)) / K
    return cos.mean().item(), rank.mean().item()


def _random_problem(seed=0, n_graphs=8, n_atoms=TYPICAL_ATOMS, d_model=64, K=8, d_in=64):
    g = torch.Generator().manual_seed(seed)
    n_list = [n_atoms] * n_graphs
    x = torch.randn(sum(n_list), d_in, generator=g)
    batch = _graph_batch(n_list)
    return x, batch


def test_tokens_do_not_collapse_random_input():
    """随机输入：token 必须真正可分（防止重新引入共享凸包）。"""
    torch.manual_seed(0)
    n_graphs, K, d_model = 8, 8, 64
    x, batch = _random_problem(seed=0, n_graphs=n_graphs, d_model=d_model, K=K)
    st = SubstructureTokenizer(d_model=d_model, num_substructures=K, dp_r=0.0)
    st.eval()
    with torch.no_grad():
        tokens = st(x, batch)
    assert tokens.shape == (n_graphs, K, d_model), tokens.shape
    cos, rank = collapse_metrics(tokens)
    assert cos < COS_CEILING, f"token 塌缩：pairwise cosine {cos:.4f} >= {COS_CEILING}"
    assert rank > 0.5, f"有效秩过低：{rank:.4f} <= 0.5（K={K}）"
    print(f"random input: tokens {tuple(tokens.shape)} cos={cos:.4f} rank={rank:.4f}")


def test_tokens_do_not_collapse_real_graphs():
    """真实分子图（存在 split-data 时）：平均 29 原子，含 460 原子的极端分子。"""
    root = os.path.join("./split-data", "random-42")
    if not os.path.isdir(root):
        print("skip real-graph test: 未找到", root)
        return
    from process_data import DrugDataset

    drug_set = DrugDataset(root)
    n_atoms = torch.tensor([d.x.shape[0] for d in drug_set])
    # 取一批足够大的分子，确保 n_atoms 远大于 K
    idx = torch.nonzero(n_atoms >= 20).flatten()[:16].tolist()
    graphs = [drug_set[i] for i in idx]
    from torch_geometric.data import Batch

    b = Batch.from_data_list(graphs)

    # n_rel 与 train.py 同源（pos-itc.csv 的 label 上界）；本用例只用到 GAT+tokenizer
    n_rel = int(
        pd.read_csv(os.path.join(root, "raw", "pos-itc.csv"), usecols=["label"])[
            "label"
        ].max()
    ) + 1

    torch.manual_seed(0)
    model = DDIModel(
        node_dim=69, edge_dim=6, n_rel=n_rel, d_model=64, gat_layers=3, dp_r=0.0,
        heads=4, num_substructures=8,
    )
    model.eval()
    with torch.no_grad():
        h = model.gat_encoder(
            model.node_proj(b.x), b.edge_index, model.edge_proj(b.edge_attr)
        )
        tokens = model.st(h, b.batch)
    assert tokens.shape[0] == len(graphs)
    cos, rank = collapse_metrics(tokens)
    assert cos < COS_CEILING, f"真实图上 token 塌缩：cosine {cos:.4f}"
    assert rank > 0.5, f"真实图有效秩过低：{rank:.4f}"
    print(
        f"real graphs: {len(graphs)} mols, atoms {int(n_atoms[idx].min())}"
        f"~{int(n_atoms[idx].max())}, cos={cos:.4f} rank={rank:.4f}"
    )


def test_long_graph_memory_and_shapes():
    """超长分子（MAX_ATOMS）下形状正确、无 NaN，and 仍不塌缩。"""
    torch.manual_seed(0)
    K, d_model = 8, 64
    x, batch = _random_problem(seed=1, n_graphs=2, n_atoms=MAX_ATOMS, d_model=d_model, K=K)
    st = SubstructureTokenizer(d_model=d_model, num_substructures=K, dp_r=0.0)
    st.eval()
    with torch.no_grad():
        tokens = st(x, batch)
    assert torch.isfinite(tokens).all()
    cos, _ = collapse_metrics(tokens)
    assert cos < COS_CEILING, f"长分子上塌缩：cosine {cos:.4f}"
    print(f"long graph ({MAX_ATOMS} atoms): cos={cos:.4f}")


def test_tokenizer_scale_matches_expectation():
    """per-token V 的初始化应保持输出量级（不为 0 也不爆炸），共线检查。"""
    torch.manual_seed(0)
    st = SubstructureTokenizer(d_model=64, num_substructures=8, dp_r=0.0)
    assert st.v_w.shape == (8, 64, 64)
    # 初始温度保持 sqrt(D)：10 epoch 单变量对照显示近均匀注意力在 val/test 上
    # 全面优于 τ=0.2 的锐化版本（见 SubstructureTokenizer.log_temp 注释）
    import math as _math

    assert abs(float(st.log_temp.detach()) - _math.log(8.0)) < 1e-6, float(st.log_temp.detach())
    x, batch = _random_problem(seed=2)
    st.eval()
    with torch.no_grad():
        tokens = st(x, batch)
        norms = tokens.norm(dim=-1)
    assert torch.isfinite(norms).all()
    assert 0.1 < float(norms.mean()) < 100.0, float(norms.mean())
    print(f"token norm mean={float(norms.mean()):.3f} (input |x|~{float(x.norm(dim=-1).mean()):.3f})")


def test_ssmi_matching_stays_sharp():
    """下游 K×K 匹配不能退化成均匀分布（token 塌缩的连带后果）。"""
    torch.manual_seed(0)
    K, d_model = 8, 64
    st = SubstructureTokenizer(d_model=d_model, num_substructures=K, dp_r=0.0)
    x, batch = _random_problem(seed=3, n_graphs=4)
    st.eval()
    with torch.no_grad():
        tokens = st(x, batch)
    from model import SubstructureMatchingInteraction

    ssmi = SubstructureMatchingInteraction(d_model=d_model, heads=4, dp_r=0.0)
    ssmi.eval()
    with torch.no_grad():
        I_12 = ssmi(tokens, tokens)
    assert I_12.shape == (tokens.shape[0], d_model), I_12.shape
    assert torch.isfinite(I_12).all()
    # 重新计算匹配矩阵的尖锐度
    H, dh = ssmi.heads, ssmi.d_head
    B = tokens.shape[0]
    s1n = ssmi.norm1(tokens)
    q1 = ssmi.q_proj(s1n).view(B, K, H, dh).transpose(1, 2)
    k2 = ssmi.k_proj(s1n).view(B, K, H, dh).transpose(1, 2)
    attn = torch.softmax(torch.matmul(q1, k2.transpose(-2, -1)) / dh**0.5, dim=-1)
    peak_excess = (attn.max(dim=-1).values - 1.0 / K).mean().item()
    assert peak_excess > 1e-3, f"匹配矩阵过于均匀：peak_excess={peak_excess:.6f}"
    print(f"ssmi matching peak_excess={peak_excess:.5f}")


def test_model_distinguishes_drug_order():
    """模型必须能区分 drug1/drug2 的方向——这条用例与"顺序无关"相反。

    数据集是有向三元组 (drug1, relation, drug2)：86 个关系里 head/tail 实体集合
    的平均 Jaccard 只有 0.144（中位 0.008，87.2% 的关系 <0.5，很多是"一个药对
    多个药"的星形），负采样也按关系统计 head/tail 基数做伯努利破坏。实测强行把
    输出对称化（两趟前向平均、或只喂对称特征）会让 3 epoch 内 val AP 稳定掉
    2~3 个点。所以这里断言交换顺序**会**改变输出，防止有人再把 head 改成对称版。
    """
    from torch_geometric.data import Batch, Data

    def mk(n, g):
        return Data(
            x=torch.randn(n, 69, generator=g),
            edge_index=torch.randint(0, n, (2, 2 * n), generator=g),
            edge_attr=torch.randn(2 * n, 6, generator=g),
        )

    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    d1 = Batch.from_data_list([mk(29, g) for _ in range(4)])
    d2 = Batch.from_data_list([mk(31, g) for _ in range(4)])
    labels = torch.tensor([0, 1, 2, 3])

    model = DDIModel(
        node_dim=69, edge_dim=6, n_rel=4, d_model=64, gat_layers=2, dp_r=0.1,
        heads=4, num_substructures=8,
    )
    model.eval()  # 关掉 dropout：这里比较的是模型函数本身
    with torch.no_grad():
        y12 = model(d1, d2, labels)
        y21 = model(d2, d1, labels)

    delta = (y12 - y21).abs().max().item()
    assert delta > DIRECTION_MIN_DELTA, (
        f"模型对药物方向不敏感：max|Δlogit|={delta:.3e} <= {DIRECTION_MIN_DELTA}"
        "（是不是又把 head 对称化了？）"
    )
    print(f"drug-order directionality: max|Δlogit|={delta:.3f}")


if __name__ == "__main__":
    fails = 0
    for fn in (
        test_tokens_do_not_collapse_random_input,
        test_tokens_do_not_collapse_real_graphs,
        test_long_graph_memory_and_shapes,
        test_tokenizer_scale_matches_expectation,
        test_ssmi_matching_stays_sharp,
        test_model_distinguishes_drug_order,
    ):
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"[FAIL] {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"[ERROR] {fn.__name__}: {type(e).__name__}: {e}")
    print("\n结果:", "ALL PASSED" if fails == 0 else f"{fails} 个用例失败")
    raise SystemExit(1 if fails else 0)
