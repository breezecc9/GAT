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
    num_substructures: int = 1

    # training
    epochs: int = 100
    neg_ratio: int = 1
    lr: float = 1e-3
    itc_batch_size: int = 512
    weight_decay: float = 5e-4
    patience: int = 10
    min_delta: float = 5e-4
    num_workers: int = 0

    # 子结构 alpha 多样性正则权重（0 = 关闭）。
    # 实测该项梯度比主任务大约一个量级、夹角约 -0.22，建议 0.01~0.05 起步；
    # 拉到 1.0 会盖住主任务。每 epoch 的实测值会记进 metric.csv 的 sub_div 列。
    sub_div_w: float = 0.0


CONFIGS = {
    "EPO100_BN3_K8_RAW_WOMK": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024),
    "EPO100_BN3_K8_RAW": RunConfig(epochs=100, gat_layers=3, num_substructures=8),
    "EPO100_BN3_NS8_WOSA": RunConfig(epochs=100, gat_layers=3, num_substructures=8),
    "EPO100_BN3_NS8_WSA": RunConfig(epochs=100, gat_layers=3, num_substructures=8),
    "EPO100_BN3_NS8_WOSA_WCA": RunConfig(epochs=100, gat_layers=3, num_substructures=8),
    "EPO100_BN3_NS8_WOSA_WCA_WFG": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8
    ),
    "EPO100_BN3_NS8_WSA_WCA_WFG": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8
    ),
    "EPO100_BN3_NS8_WSA_WCA_WFG_WSAPLER": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8
    ),
    "EPO100_BN3_K8_WOLB": RunConfig(epochs=100, gat_layers=3, num_substructures=8),
    "EPO100_BN3_K16_WOMS_WNC_dif": RunConfig(
        epochs=100, gat_layers=3, num_substructures=16
    ),
    # 开子结构 alpha 多样性正则的对照配置（只多一个 sub_div_w）
    "EPO100_BN3_K8_ALPHADIV": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8, sub_div_w=0.02
    ),
}

CONFIGS = {
    "EPO100_BN3_K8_WSA_WCA_FG_WSD": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024,sub_div_w=0.02),
    "EPO100_BN3_K8_WSA_WCA_FG_WOSD": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024,sub_div_w=0.00),
    "EPO100_BN3_K1_WSA_WCA_FG_WOSD": RunConfig(epochs=100, gat_layers=3, num_substructures=1,itc_batch_size=1024,sub_div_w=0.00),
    "EPO100_BN3_K4_WSA_WCA_FG_WOSD": RunConfig(epochs=100, gat_layers=3, num_substructures=4,itc_batch_size=1024,sub_div_w=0.00),
    "EPO100_BN3_K4_WSA_WCA_FG_WSD": RunConfig(epochs=100, gat_layers=3, num_substructures=4,itc_batch_size=1024,sub_div_w=0.01),
}

CONFIGS = {
    "EPO100_BN3_K8_WSA_WCA_FG_WSD": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024,sub_div_w=0.02),
    "EPO100_BN3_K8_WSA_WCA_FG_WCSD": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024,sub_div_w=0.02),
    "EPO100_BN3_K8_WSA_WCA_FG_WCSD_WSSMIC": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024,sub_div_w=0.02),
}

CONFIGS = {
    "EPO100_BN3_K8_WSA_WCA_WSD": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024,sub_div_w=0.02),
    "EPO100_BN3_K8_WOSA_WCA_WSD": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024,sub_div_w=0.02),
    # "EPO100_BN3_K8_WSA_WCA_WSD": RunConfig(epochs=100, gat_layers=3, num_substructures=8,itc_batch_size=1024,sub_div_w=0.02),
}
__all__ = ["CONFIGS", "RunConfig"]
