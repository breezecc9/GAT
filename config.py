from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    name: str = "default"

    # data / split
    split_type: str = "random"
    seed: int = 42

    # model
    node_dim: int = 69
    edge_dim: int = 6
    n_rel: int = 86
    d_model: int = 64
    heads: int = 4
    dp_r: float = 0.2
    gat_layers: int = 3
    num_substructures: int = 8

    # training
    epochs: int = 100
    neg_ratio: int = 1
    lr: float = 1e-3
    itc_batch_size: int = 512
    weight_decay: float = 5e-4
    patience: int = 10
    min_delta: float = 5e-4
    num_workers: int = 0
    double_view: bool = False
    ssmi: bool = False

    # 子结构 alpha 多样性正则权重（0 = 关闭）。
    # 实测该项梯度比主任务大约一个量级、夹角约 -0.22，建议 0.01~0.05 起步；
    # 拉到 1.0 会盖住主任务。每 epoch 的实测值会记进 metric.csv 的 sub_div 列。
    sub_div_w: float = 0.0


CONFIGS = {
    "EPO100_BN3_WNGAT": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=False,
        ssmi=False,
    ),
    "EPO100_BN3_GATN": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=False,
        ssmi=False,
    ),
    "EPO100_BN3_GATN_WTSA_WOCA": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=False,
    ),
    "EPO100_BN3_GATN_WTSA_WCA": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_L3_DM64": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_L4_DM64": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_L5_DM64": RunConfig(
        epochs=100,
        gat_layers=5,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_L6_DM64": RunConfig(
        epochs=100,
        gat_layers=6,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_L7_DM64": RunConfig(
        epochs=100,
        gat_layers=7,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_NS2": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=2,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_NS4": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=4,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_NS8": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_NS16": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_NS32": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=32,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_L3_DM128": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=128,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_L5_DM128": RunConfig(
        epochs=100,
        gat_layers=5,
        itc_batch_size=1024,
        d_model=128,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_L7_DM128": RunConfig(
        epochs=100,
        gat_layers=7,
        itc_batch_size=1024,
        d_model=128,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_BS256": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=256,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_BS512": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=512,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_BS1024": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_LR2": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-2,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_LR3": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_LR4": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-4,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_DIV0": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_DIV1": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.01,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_DIV2": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.02,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_DIV3": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.03,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_DIV4": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.04,
        double_view=True,
        ssmi=True,
    ),
    "EPO100_DIV5": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        sub_div_w=0.05,
        double_view=True,
        ssmi=True,
    ),
}

CONFIGS = {
    "GAT": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        sub_div_w=0.00,
        double_view=False,
        ssmi=False,
    ),
    "GAT_WDV": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        sub_div_w=0.02,
        double_view=True,
        ssmi=False,
    ),
    "GAT_WDV_WAR": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        sub_div_w=0.02,
        double_view=True,
        ssmi=False,
    ),
}

__all__ = ["CONFIGS", "RunConfig"]
