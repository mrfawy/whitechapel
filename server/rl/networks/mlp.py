from torch import nn


def mlp(inputs: int, outputs: int, hidden: int, layers: int = 2) -> nn.Sequential:
    """`layers` hidden ReLU layers of width `hidden`."""
    sizes = [inputs] + [hidden] * layers
    steps: list[nn.Module] = []
    for size, nextSize in zip(sizes, sizes[1:], strict=False):
        steps += [nn.Linear(size, nextSize), nn.ReLU()]
    return nn.Sequential(*steps, nn.Linear(sizes[-1], outputs))
