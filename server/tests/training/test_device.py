import pytest
import torch

pytest.importorskip("tianshou")  # needs the train group

from training.device import trainingDevice


def test_a_learner_trains_on_the_gpu_when_the_machine_has_one(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert trainingDevice() == torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert trainingDevice() == torch.device("cpu")
