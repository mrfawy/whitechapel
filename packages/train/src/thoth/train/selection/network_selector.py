import argparse
import json
from dataclasses import replace
from typing import Any

from thoth.agents.networks import NetworkSpec
from thoth.core.config_arguments import configArguments
from thoth.core.config_options import addOptions, optionsOf
from thoth.train.imitation.shared_demonstrations import SharedDemonstrations
from thoth.train.network_options import ROLES, networkOptions, networkSpec, rolePrefix
from thoth.train.objective import Objective
from thoth.train.selection.selector import Selector
from thoth.train.selection.selector_registry import SELECTORS
from thoth.train.train_config import TrainConfig
from thoth.train.train_request import TrainRequest
from thoth.train.trainer import Trainer

ACTOR, CRITIC = ROLES


@SELECTORS.register("network")
class NetworkSelector(Selector):
    """Which network shape the trained side learns best with: it varies
    `[<side>.actor]`, each value a table of its keys (net, layers, hidden,
    head-width, ...: `{net = "gnn", layers = 2, hidden = 64}`), the keys left
    out the kind's defaults; the critic follows the actor unless the shared
    run's `[<side>.critic]` says otherwise. A candidate's label is its
    network's name (NetworkSpec.name: gnn2x64h64).

    Every candidate, the baseline too, starts alike. When the shared run names
    a teacher (`[<side>.imitate] teacher`), each is warmed up first, since a
    new network can't be judged by PPO from random weights against strong
    opponents: an imitate run copying the teacher from its games against the
    shared run's training opponents, evaluated as the trial is, from one
    recording of the teacher for all of them (SharedDemonstrations); its trial
    then starts from the warm-up's network. Without a teacher, every trial
    starts from a new network of its shape. The shared run has no
    `[<side>] start`: a checkpoint fixes the shape."""

    preparationName = "warm-up"

    def variedKey(self) -> str:
        return f"[{self.shared.side.value}.{ACTOR}]"

    def isVariedSet(self, args: argparse.Namespace) -> bool:
        actor = optionsOf(networkOptions(), args, prefix=rolePrefix(self.shared.side.value, ACTOR))
        return any(value is not None for value in actor.values())

    def checkShared(self, args: argparse.Namespace) -> None:
        super().checkShared(args)
        if self.shared.start is not None:
            raise ValueError(
                f"a network selection's candidates start from networks of their own shape: give the shared run no "
                f"[{self.shared.side.value}] start (a checkpoint fixes the shape)"
            )

    def valueOf(self, args: argparse.Namespace, text: str) -> NetworkSpec:
        """The value's network: its actor keys, and the shared run's critic keys."""
        critic = optionsOf(networkOptions(), args, prefix=rolePrefix(self.shared.side.value, CRITIC))
        return networkSpec(self.actorOf(text), critic)

    def actorOf(self, text: str) -> dict[str, Any]:
        """The actor's options a value's table gives, read and checked as `[<side>.actor]`'s are."""
        table = tableOf(text)
        if table is None:
            raise ValueError(f"a network value is a table of {self.variedKey()} keys, not {text}")
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
        addOptions(parser, networkOptions(), prefix=ACTOR, whose="a candidate's", role=ACTOR)
        try:
            parsed, unknown = parser.parse_known_args(configArguments(table, prefix=f"{ACTOR}-"))
        except argparse.ArgumentError as e:
            raise ValueError(f"network value {text}: {e}") from e
        if unknown:
            keys = [argument.removeprefix(f"--{ACTOR}-").split("=")[0] for argument in unknown]
            raise ValueError(f"network value {text}: {self.variedKey()} has no {', '.join(keys)}")
        return optionsOf(networkOptions(), parsed, prefix=ACTOR)

    def labelOf(self, value: NetworkSpec) -> str:
        return value.name

    def runWith(self, args: argparse.Namespace, value: NetworkSpec) -> TrainConfig:
        return replace(self.shared, network=value)

    def preparationOf(self, run: TrainConfig) -> TrainConfig | None:
        """The candidate's warm-up, when the shared run names a teacher: its
        trial's run as an imitate run; None without one."""
        if run.imitate.teacher is None:
            return None
        return replace(run, objective=Objective.imitate)

    def preparerOf(self, trainer: Trainer[TrainRequest]) -> Trainer[TrainRequest]:
        """One recording of the teacher for every candidate's warm-up, each trained by `trainer`."""
        return SharedDemonstrations(trainer=trainer)


def tableOf(text: str) -> dict[str, Any] | None:
    """The table a value's JSON text is (core/config_arguments.py), or None if it is none."""
    try:
        table = json.loads(text)
    except json.JSONDecodeError:
        return None
    return table if isinstance(table, dict) else None
