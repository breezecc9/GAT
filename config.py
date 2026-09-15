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
    # DDI 类型（关系）总数，由 pos-itc.csv 的 label 决定：_train 从 ItcDataset.n_rel
    # 推导，_test 从 checkpoint 里保存的 config 读取。None 表示尚未推导，_build_model
    # 会直接报错而不是静默建出尺寸不对的 rel_emb。
    n_rel: int | None = None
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


# 配置名约定（按值 + git 历史确认：旧 config/ep100.py 里 BN4_EP100 就是 block_num=4）：
#   EPO100 -> epochs=100, BN<n> -> gat_layers=n, K<n> -> num_substructures=n
# 其余后缀（WOMS / WNC / dif）在仓库里没有任何定义，只能当自由文本。
# 名字里编码的项一律显式写出来：之前两个配置名写着 BN5，实际却走 gat_layers 默认值 3。
CONFIGS = {
    "EPO100_BN3_K8_RAW": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8
    ),
    "EPO100_BN3_NS8_WOSA": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8
    ),
    "EPO100_BN3_NS8_WSA": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8
    ),
    "EPO100_BN3_NS8_WOSA_WCA": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8
    ),
    "EPO100_BN3_K8_WOLB": RunConfig(
        epochs=100, gat_layers=3, num_substructures=8
    ),
    "EPO100_BN3_K16_WOMS_WNC_dif": RunConfig(
        epochs=100, gat_layers=3, num_substructures=16
    ),
}

__all__ = ["CONFIGS", "RunConfig"]
