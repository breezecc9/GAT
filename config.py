from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class RunConfig:
    name: str = "default"

    # data / split
    split_type: Literal["random", "cluster"] = "random"
    seed: int = 42
    cold: bool = False
    cold_split: Literal["s1", "s2"] = "s1"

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


CONFIGS = {
    "GAT": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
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
        double_view=True,
        ssmi=False,
    ),
    "GAT_WDV_WOSA": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=False,
    ),
    "GAT_WDV_WOGLb": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=False,
    ),
    "GAT_WDV_WOGLb_WOISI": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=False,
    ),
    "GAT_WDV_WSSMI": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "GAT_WDV_WSSMI_WCOLDS1": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
        split_type="cluster",
        cold=True,
        cold_split="s1",
    ),
    "GAT_WDV_WSSMI_WCOLDS2": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
        split_type="cluster",
        cold=True,
        cold_split="s2",
    ),
}


CONFIGS_ = {
    "HP_Layer1": RunConfig(
        epochs=100,
        gat_layers=1,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "HP_Layer2": RunConfig(
        epochs=100,
        gat_layers=2,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "HP_Layer3": RunConfig(
        epochs=100,
        gat_layers=3,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "HP_Layer5": RunConfig(
        epochs=100,
        gat_layers=5,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "HP_Batch_Size256": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=256,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "HP_Batch_Size512": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=512,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "HP_Num_Sub2": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=2,
        double_view=True,
        ssmi=True,
    ),
    "HP_Num_Sub4": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=4,
        double_view=True,
        ssmi=True,
    ),
    "HP_Num_Sub8": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=8,
        double_view=True,
        ssmi=True,
    ),
    "HP_Num_Sub32": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=32,
        double_view=True,
        ssmi=True,
    ),
    "HP_LR2": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-2,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "HP_LR4": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-4,
        num_substructures=16,
        double_view=True,
        ssmi=True,
    ),
    "HP_Num_Head2": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        heads=2,
        double_view=True,
        ssmi=True,
    ),
    "HP_Num_Head4": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        heads=4,
        double_view=True,
        ssmi=True,
    ),
    "HP_Num_Head8": RunConfig(
        epochs=100,
        gat_layers=4,
        itc_batch_size=1024,
        d_model=64,
        lr=1e-3,
        num_substructures=16,
        heads=8,
        double_view=True,
        ssmi=True,
    ),
}
__all__ = ["CONFIGS", "RunConfig"]
