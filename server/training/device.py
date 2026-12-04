"""Where a learner trains: the GPU when the machine has one, else the CPU.

Only the learner's networks and batches go there. The players in the env
workers (opponents, evaluation matches) stay on the CPU: each makes one small
decision at a time, which a GPU doesn't speed up."""

import torch


def trainingDevice() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
