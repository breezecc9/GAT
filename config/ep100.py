from .config import BaseConfig


class EP100(BaseConfig):
    epochs = 100


class BN4_EP100(EP100):
    block_num = 4
    itc_batch_size = 512

class BN4_EP100__(EP100):
    block_num = 4
    itc_batch_size = 1024


class BN4_EP100_(EP100):
    block_num = 4
    itc_batch_size = 1024
    d_model = 128


__all__ = ["BN4_EP100"]
