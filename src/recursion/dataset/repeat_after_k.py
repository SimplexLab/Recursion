import torch
from torch import Tensor


def make_sequences(length: int, k: int, batch_size: int) -> tuple[Tensor, Tensor]:
    seq = torch.randint(low=0, high=2, size=[batch_size, length + k])
    input = seq[:, k:]

    if k == 0:
        target = seq
    else:
        target = seq[:, :-k]

    return input, target
