from collections import defaultdict

import torch
from torch import Tensor, nn
from torch.nn.functional import cosine_similarity
from torch.optim import SGD
from torchjd.aggregation import UPGrad, Weighting

# from torchjd.aggregation._aggregator_bases import GramianWeightedAggregator
from torchjd.aggregation._weighting_bases import PSDMatrix
from torchjd.autojac._transform import Accumulate, Aggregate, OrderedSet

from recursion.dataset.repeat_after_k import make_sequence


class TrivialMemoryModel(nn.Module):
    def __init__(self, memory_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(1 + memory_dim, memory_dim)

    def forward(self, x: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.cat([x, memory], dim=-1)
        x = self.fc1(x)

        return x


k = 10
input_sequence, target_sequence = make_sequence(1000000, k)
memory_dim = 32

model = TrivialMemoryModel(memory_dim)
head = nn.Linear(memory_dim, 1)
memory = torch.randn(memory_dim)
criterion = nn.BCEWithLogitsLoss()
optimizer = SGD(model.parameters(), lr=1e-2)
head_optimizer = SGD(head.parameters(), lr=1e-2)
memories = []
memories_wrt = []
param_to_gradients = defaultdict(list)
torch.set_printoptions(linewidth=200)
update_every = 11


class NormalizingWeighting(Weighting[PSDMatrix]):
    def forward(self, gramian: PSDMatrix) -> Tensor:
        square_norms = torch.diagonal(gramian)
        norms = torch.sqrt(square_norms)
        target_norm = norms[0]
        ones = torch.ones_like(norms)
        return (ones / norms) * target_norm


class AllLast(Weighting[PSDMatrix]):
    def forward(self, gramian: PSDMatrix) -> Tensor:
        weights = torch.zeros_like(gramian[0])
        weights[-1] = 1.0
        return weights


# aggregator = GramianWeightedAggregator(AllLast())
aggregator = UPGrad()


def print_gd_similarity(_, inputs: tuple[torch.Tensor, ...], aggregation: torch.Tensor) -> None:
    """Prints the cosine similarity between the aggregation and the average gradient."""
    matrix = inputs[0]
    gd_output = matrix.mean(dim=0)
    similarity = cosine_similarity(aggregation, gd_output, dim=0)
    print(f"Cosine similarity: {similarity.item():.4f}")


def print_gramian(_, inputs: tuple[torch.Tensor, ...], aggregation: torch.Tensor) -> None:
    """Prints the cosine similarity between the aggregation and the average gradient."""
    matrix = inputs[0]
    gramian = matrix @ matrix.T
    print(f"{gramian}")


def print_ratio(_, inputs: tuple[torch.Tensor, ...], aggregation: torch.Tensor) -> None:
    """Prints the cosine similarity between the aggregation and the average gradient."""
    matrix = inputs[0]
    gramian = matrix @ matrix.T
    print(f"Ratio: {(gramian[0, 0] / gramian[update_every - 1, update_every - 1]).item()}")


aggregator.register_forward_hook(print_gd_similarity)
# aggregator.register_forward_hook(print_gramian)
aggregator.register_forward_hook(print_ratio)

for i, (input, target) in enumerate(zip(input_sequence, target_sequence, strict=True)):
    memories_wrt.append(memory.detach().requires_grad_(True))
    memory = model(input.unsqueeze(0).to(dtype=torch.float32), memories_wrt[-1])
    output = head(memory)
    loss = criterion(output, target.unsqueeze(0).to(dtype=torch.float32))
    memories.append(memory)
    transform = Accumulate() << Aggregate(aggregator, OrderedSet(list(model.parameters())))

    print(f"{loss.item():.1e}")

    if (i + 1) % update_every == 0:
        grad_output = torch.autograd.grad(loss, [memories[-1]], retain_graph=True)

        for j in range(update_every):
            grads = torch.autograd.grad(
                memories[-j - 1],
                list(model.parameters()) + [memories_wrt[-j - 1]],
                grad_outputs=grad_output,
            )
            grads_wrt_params = grads[:-1]
            grad_output = grads[-1]

            for param, grad in zip(model.parameters(), grads_wrt_params, strict=True):
                param_to_gradients[param].append(grad)

        param_to_jacobian = {
            param: torch.stack(gradients, dim=0) for param, gradients in param_to_gradients.items()
        }

        optimizer.zero_grad()
        transform(param_to_jacobian)  # This stores the aggregated Jacobian in the .grad fields
        optimizer.step()

        memories = []
        memories_wrt = []
        param_to_gradients = defaultdict(list)

    head_optimizer.zero_grad()
    torch.autograd.backward(loss, inputs=list(head.parameters()))
    head_optimizer.step()
