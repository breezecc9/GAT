from .config import BaseConfig


class EP100(BaseConfig):
    epochs = 100


class BN4_EP100(EP100):
    block_num = 4
    itc_batch_size = 512
    num_workers = 0

class BN4_EP100_GAT(EP100):
    block_num = 4
    itc_batch_size = 512
    num_workers = 0

class BN4_EP100_GAT_(EP100):
    block_num = 4
    itc_batch_size = 512
    num_workers = 0

class BN4_EP100_GAT_Edge(EP100):
    block_num = 4
    itc_batch_size = 512
    num_workers = 0

class BN4_EP100_GAT_Edge_D128(EP100):
    block_num = 4
    itc_batch_size = 512
    num_workers = 0
    d_model = 128

# class BN4_EP100(EP100):
#     block_num = 4
#     itc_batch_size = 1024


__all__ = ["BN4_EP100_GAT_Edge_D128"]
