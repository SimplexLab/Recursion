from collections import defaultdict

import torch
from torch import Tensor, nn
from torch.optim import SGD
from torchjd.aggregation import UPGrad
from torchjd.autojac._transform import Accumulate, Aggregate, OrderedSet

from recursion.dataset.repeat_after_k import make_sequence


class TrivialMemoryModel(nn.Module):
    def __init__(self, memory_dim: int):
        super().__init__()

        hidden_size = 2 * (1 + memory_dim)
        self.fc1 = nn.Linear(1 + memory_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, memory_dim)
        self.relu = nn.ReLU()

    def forward(self, input: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.cat([input, memory], dim=-1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        return x


input_sequence, target_sequence = make_sequence(50000, 3)

memory_dim = 8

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
update_every = 4

aggregator = UPGrad()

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
