# Player pipeline: modelling choices as registered adapters

The design for trying a different way of seeing, deciding or learning without changing the game or the framework. It builds on [Architecture](architecture.md) and [Telemetry](telemetry.md).

## Why

A hypothesis about how an agent should be modelled can sit in any layer: what it sees, what it remembers, how it chooses among actions, how it learns. Today some layers have a seam (networks, shapers, opponents: a registered name), and the others can be changed only by editing the game or the trainer:

| Layer | Seam today |
|---|---|
| what the network sees (derived features, history) | none outside the network: the game's encoding, or a network family computing features from the observation it is given |
| how a choice is structured (a choice split into steps: family, then option, then target) | none: one flat action space and one mask per decision; only the game's own rules can split a decision (Whitechapel's police decide officer by officer because the engine makes each a step) |
| how a move is chosen from the network (sampling, search) | none |
| how the network learns (ppo, imitate) | a fixed table in `train` (`train/train.py`, `Objective`) |
| the network, the reward, the opponents | registered names (`NETWORKS`, `SHAPERS`, `POLICIES`) |

A code agent in the research loop that wants to try one of the first four has to edit the framework. The pipeline makes each of them a registered class instead, so trying it is adding a file, naming it in a config and running a selection.

**Most games need none of it.** Whitechapel's observation, its flat actions and its decisions as the engine splits them are the default pipeline, and every config and checkpoint today keeps working unchanged.

## The idea

The game stays what it is: its rules, its legal actions as a flat list, its observation. A **player** is the network plus a short chain of adapters between it and the game, each chosen by name:

```
 game          rules, legal actions (flat), observation
   │
 observation   adapters in order: what the network sees           default: the game's observation
 action        how a game decision becomes the network's choices   default: flat (one choice per decision)
 reasoner      how a move is picked from the network's output      default: sample (greedy when playing)
 network       NETWORKS                                            exists
   ·
 objective     how a run changes the network (OBJECTIVES)          ppo, imitate
```

```toml
[police.pipeline]            # left out: the defaults, today's player
observation = ["history:2"]  # adapters in order, each a registered name (":" passes it one setting)
action = "flat"
reasoner = "sample"
```

## The kinds of adapter

| Kind | Registry | Takes | Gives | Examples |
|---|---|---|---|---|
| observation | `OBSERVATIONS` | the observation and its space | a new observation and space | derived features, the last k observations stacked (a simple memory), normalising |
| action | `ACTIONS` | the game's legal actions at a decision | the network's choices and masks, and back the one game action they make | `flat`; `factored`: a choice split into steps |
| reasoner | `REASONERS` | the network's output at a position | the move to play | `sample`, `greedy`; search later |
| objective | `OBJECTIVES` | a run's request | its result (`train.run` dispatches by name) | `ppo`, `imitate` |

Each is a small protocol in the framework and a class registered by name, as shapers and networks are. A selection can vary any of them by name (a selector kind per registry, as the `shaper` kind is).

## A factored action, end to end

A game whose decision is "play a card, choose its mode, choose a target" lists its legal actions flat (one per legal combination), as every game does, and gives one optional fact: an action's parts (`Game.actionParts(env, side, action) -> tuple`, here `(card, mode, target)`).

The `factored` adapter then turns one game decision into three steps for the network:

1. **The card:** the mask is the cards that appear in some legal action.
2. **The mode:** the mask is the modes legal with that card.
3. **The target:** the mask is the targets legal with that card and mode; the three parts make one legal action, which the game plays.

Between the steps the game doesn't move and the opponent doesn't play. The observation at each step carries the parts chosen so far (the adapter adds them). The decision's reward comes on its last step. The network sees small action spaces instead of one per combination, and each step's mask follows from the choices before it.

## The rules that keep it consistent

1. **A game provides optional facts, an adapter says which it needs.** `factored` needs `Game.actionParts`; a search would need a copy of the position (replay from the trace: [Telemetry](telemetry.md)). A config that names an adapter the game can't serve is refused when it loads.
2. **The checkpoint records the pipeline,** as it records the network's shape (`agents/checkpoint.py`). A saved player loads and plays with the adapters it trained with: in evaluations, as a league opponent, on the board (`makePolicy`).
3. **A pipeline belongs to a player, not to the game.** Players with different pipelines, and bots with none, play each other as today.
4. **Every player is judged in the game's terms:** its win rate against the eval opponents, by the same noise rule. An adapter can't change the yardstick.
5. **Traces record both levels:** the game's decision, and the player's steps and facts (`playerFacts`).

## Where it sits

In the framework (`core` for the protocols, `train` and `agents` for using them), after the framework's rename (THOTH) and telemetry, before the research loop, so the loop starts with every layer pluggable.

## Order of work

1. **Objectives as a registry:** `OBJECTIVES`, with `ppo` and `imitate` registered; `train.run` asks it.
2. **The pipeline with its defaults:** the protocols, the registries, `[<side>.pipeline]` in the run config, the checkpoint's record of it; the defaults reproduce today's players exactly (the golden games and every test unchanged, and old checkpoints load as the default pipeline).
3. **A first observation adapter** (`history:k`) and a **selector kind** over observation adapters, tried on the toy game.
4. **`factored`**, with `Game.actionParts`, tried on a toy game whose actions have parts.
5. **Search** as a reasoner, once telemetry's replay exists.
