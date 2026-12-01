from dataclasses import dataclass


@dataclass(frozen=True)
class PPOConfig:
    """PPO's settings (Tianshou 2.0), the same for every run so far. Each run
    records them in TensorBoard and in its checkpoints' meta."""

    learningRate: float = 3e-4  # Adam
    gaeLambda: float = 0.95  # generalised advantage estimation
    clip: float = 0.2  # how far one update may move the policy's probabilities
    entropy: float = 0.01  # weight of the entropy bonus (exploration)
    valueWeight: float = 0.5  # weight of the critic's loss
    maxGradNorm: float = 0.5  # gradients clipped to this norm
    buffer: int = 4096  # decisions the replay buffer holds, over all envs
    collectSteps: int = 2048  # decisions collected before each update
    repetitions: int = 4  # passes over the collected decisions per update
    batchSize: int = 256  # decisions per gradient step
