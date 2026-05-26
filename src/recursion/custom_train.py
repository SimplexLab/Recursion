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
