from typing import ClassVar


class BaseConfig:
    # data / split
    split_type: ClassVar[str] = "random"
    seed: ClassVar[int] = 42

    # model
    node_dim: ClassVar[int] = 69
    edge_dim: ClassVar[int] = 6
    graph_dim: ClassVar[int] = 1024
    d_model: ClassVar[int] = 64
    heads: ClassVar[int] = 4
    dp_r: ClassVar[float] = 0.1
    block_num: ClassVar[int] = 3

    # training
    epochs: ClassVar[int]
    neg_ratio: ClassVar[int] = 1
    lr: ClassVar[float] = 1e-3
    itc_batch_size: ClassVar[int] = 512
    weight_decay: ClassVar[float] = 5e-4
    patience: ClassVar[int] = 10
    min_delta: ClassVar[float] = 5e-4
    num_workers: ClassVar[int] = 0

