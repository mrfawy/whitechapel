# Auxiliary heads: networks that also learn what they can't see

A side's network can have extra heads, used only in training, that predict hidden facts of the game from what the side observes (for Whitechapel's police: where Jack is), supervised by the truth the training data already holds. They give every decision a low-noise learning signal next to PPO's noisy one, and teach the network's shared representation what matters. The framework stays game-agnostic: a game declares what may be predicted, a network declares whether it has heads and what their loss is, and the trainer adds a training step when it finds a network with heads, without knowing what they are for.

## Why

The police stopped improving after their first generation, and the run diagnostics point at the learning signal ([When a side stops learning](stalled-learning.md)):
- **Each game teaches little.** Even a critic that knows where Jack is explains about 10% of how a game ends; the network's own explains 2%. When PPO judges a move, most of what it sees is luck.
- **They can't climb a fixed hill.** A main exploiter, training against one fixed Jack, ends no better than its start, though other police players beat that Jack more often.
- **They play like the heuristic bot,** which reads the same belief: the networks extract nothing from their inputs beyond it.

**The hidden-state check** (fast4's generation 6 police main against Jack's Nash mix, 500 games on srv, scored on 7,452 positions of 100 held-out games): how sure each predictor is of Jack's true spot, as if he were on one of N spots.

| Predictor | One of N spots | Top-1 | Top-5 |
|---|---|---|---|
| uniform | 195 | 0.5% | 2.6% |
| the belief (the particle filter) | 76 | 6.9% | 23.8% |
| the actor's node vectors, frozen, with a new head | 72 | 7.5% | 25.6% |
| the actor's graph network and a new head, trained together | **48** | **9.8%** | **30.9%** |

- **There is information to learn beyond the belief:** 76 spots down to 48 after six epochs on 400 games, still improving.
- **The actor doesn't have it:** its own vectors know barely more than the belief it reads.
- **The belief's rules are sound; its movement model isn't.** It is sharp after each murder (2–4 possible spots, Jack's among the top 2) and keeps the game's constraints: a clue means Jack passed there tonight, an empty search that he didn't, the moves since the murder how far he can be. But among the spots the constraints allow, it assumes Jack moves at random. Real Jacks head home and avoid officers, so late in a night the belief points away from him (his true spot ~100th of 195).

## What is built

### The idea

- **A head per declared target,** on the node vectors the actor already computes. For Whitechapel's police: per spot, is Jack here?
- **A correction on top of a prior, when the game names one.** A head's score for a node is the network's own score plus a learned multiple of the log of a prior feature: `score(n) = f(h_n) + α · log(max(prior_n, ε))`, f linear, α starting at 1 and ε 10⁻⁶ (`agents/networks/gnn/auxiliary_head.py`). For Jack's spot the prior is the belief, so the game's rules come built in (a spot the belief rules out stays unlikely unless the evidence clearly says otherwise) and the network learns only how real play departs from the belief's random walk. α lets it lean on the belief less where the belief misleads.
- **Trained by its own step,** after each PPO update, on the same decisions: cross-entropy of each head against the truth, through the head and the actor's graph network, with its own optimizer. PPO's loss and code stay as they are (Phasic Policy Gradient's pattern, Cobbe et al. 2021).
- **A guard on the policy:** the step adds KL(policy before the step ‖ policy now) on the same decisions, weighted, so shaping the representation doesn't move the moves it plays (as Phasic Policy Gradient's behaviour-cloning term).
- **Training only.** Playing never runs a head, and the policy never reads the truth.

### Who declares what

| Package | Declares or does | Whitechapel | The toy game |
|---|---|---|---|
| **core** | `AuxiliaryTarget(name, truth, nodeType, prior)` and `GraphSpec.auxiliary: tuple[AuxiliaryTarget, ...] = ()`: a target's name, the field of the observation's privileged part that holds the truth (one value per node, the true node 1), the node type it ranges over (the first, which the privileged fields are per node of), and optionally the column of that node type's features to use as the prior. Validated where the spec is made; the name is in the head's weights, so never renamed | | |
| **env, toy** (the games) | each side's targets in its graph spec; nothing else | the police: `jack_spot` (truth `jack_location`, over spots, prior the `location_belief` column). Jack: none | the chaser: `home` (truth `home`, over cells, no prior) |
| **agents** (the networks) | a graph network's shape gets `auxiliary` (on or off, off by default): on, the actor is an `AuxiliaryGraphActor`, with one head per declared target (`auxiliaryHeads.<target>` in its weights; a side with no targets gets a plain `GraphActor`). A network with heads is an `AuxiliaryLearner` (`agents/networks/auxiliary_learner.py`): it answers `auxiliaryLoss(obs) -> AuxiliaryLoss` (the total, each target's part by name and its "one of N", and the actor's logits from the same pass, so the guard needs no second one). Positions whose truth is all zeros (unknown) are left out | | |
| **train** (the trainer) | when the actor answers `auxiliaryLoss`, the learner's PPO is `PPOWithAuxiliary`: Tianshou's PPO, whose update runs PPO's own update unchanged, then the auxiliary step on the same batch. Without heads, Tianshou's `PPO` itself, as before | | |

The trainer never learns what a target means: it calls `auxiliaryLoss`, steps, and logs the parts by their names.

### The training step

After PPO's update of a batch of decisions:
1. **The policy before the step:** the actor's logits on those decisions, kept (no gradients).
2. **For `passes` passes over the batch, in minibatches** of PPO's size: `loss = weight · auxiliaryLoss(obs).total + cloneWeight · KL(before ‖ now)`, one optimizer step each, over the actor's parameters (its graph network, its heads and α), clipped as PPO's.
3. **Logged per update:** each target's loss, and its accuracy as "one of N" (exp of the mean −log p of the truth), and the guard's KL, the means over the step's minibatches, next to the PPO losses in TensorBoard: `update/auxiliary/<target>/loss`, `update/auxiliary/<target>/one_of_n`, `update/auxiliary/kl`.

Its settings are `AuxiliaryConfig` (`train/auxiliary_config.py`, beside PPO's, defaults in one place): each side's `[<side>.auxiliary]` table (`--police-auxiliary-passes`, ...), in a league's config and a run config alike ([Selectors](selectors.md), "The run config"):

| Key | Default | What it tunes, and why this default |
|---|---|---|
| `passes` | 2 | passes of the auxiliary step over each batch: half of PPO's 4, so it doesn't dominate; every update brings new games, so a 900k-decision police run still makes ~54 passes over fresh data |
| `learning-rate` | 3e-4 | its optimizer's (Adam, its own): PPO's default; the check's fine-tuning used 1e-3 and kept improving, but here the step shares the network with PPO, so gentler |
| `weight` | 1.0 | the targets' loss, as much as the guard |
| `clone-weight` | 1.0 | the guard keeping the policy where PPO left it: Phasic Policy Gradient's value |

Its minibatches are PPO's (`batch-size`, 256).

The heads are turned on by the network's spec (`[<side>.actor] auxiliary = true`, `--police-actor-auxiliary` on a command line), so a checkpoint records whether it has them. A league side with a `base` keeps its base's shape, but its actor table's `auxiliary` turns the base's heads on or off: the league's copy of the base (`base/<side>.pt`) is made with them.

### In the warm-up

A warm-up network whose shape has heads learns their targets while it copies its teacher ([Imitation learning](imitation-learning.md)): each batch of the teacher's recorded decisions trains

    the move loss (the teacher's moves) + the value loss + weight · the heads' loss

in one pass of the actor, the truth coming from the recording's privileged part, which the critic's warm-up already keeps. No guard is needed: the move loss itself holds the policy to the teacher. `weight` is the side's `[<side>.auxiliary] weight`, the same key as the league's step (`passes`, `learning-rate` and `clone-weight` are the league's only). The epoch's log line adds each head's "one of N". A warm-up network without heads trains exactly as before. So a league that warms up gets a network whose representation tracks the hidden facts from its first run; a league that starts from earlier picks (as fast5 does) learns them in its runs.

### Checkpoints

- **A checkpoint with heads** saves them in the actor's weights, and `"auxiliary": true` with its shape (a checkpoint without heads has no such key, as before); playing loads them and never runs them.
- **A checkpoint without heads** (every existing one, fast4's picks) loads into a network with heads: the heads and α start fresh, every other weight as saved. That is the one allowed difference between a checkpoint and the network it loads into, named in `agents/checkpoint.py`, so a league can start from fast4's picks with heads on; any other weight missing or left over is still an error.
- **A network without heads** loads a checkpoint with heads by dropping them, so a trained network can be played anywhere.

### Measuring it

- **During a run:** each target's "one of N". For Jack's spot it should fall from the belief's ~76 towards the check's 48 and below.
- **The league:** as for any change, the generation's verdict on the fixed pool, against the trend before it.

## Tests

- **core:** a spec with targets validates them (an unknown node type or a missing truth field is refused at load time).
- **agents** (on the toy game): a network with heads builds one per target and computes its loss; the prior's column enters the scores; a checkpoint without heads loads into a network with them (fresh heads, every other weight the same) and the reverse.
- **train** (on the toy game): a run with heads takes the auxiliary step (its loss falls on the chaser's `home`), and the guard holds the policy (the KL after the step stays small); a run without heads trains exactly as now. A warm-up student with heads learns its target alongside the teacher's moves; one without reports no heads; the league hands each side's warm-up its heads and its `[<side>.auxiliary]` settings.
- **env:** the police's targets name real fields and columns, and Jack declares none.
- **integration:** a short Whitechapel run with heads trains and saves.

## Decided

- **Jack's spot only.** The police keep reading the hideout belief as an input, from the rule-based model; a `hideout` target is the same mechanism (truth `hideout`, prior `hideout_belief`) for when that model proves too weak. Predicting the hideout could help the police guard it, or stand across Jack's way there.
- **The step's defaults** as in the table above.
- **The first league to use it:** `fast5` (`packages/train/config/league.toml`), from fast4's picks, the police's heads on, Jack unchanged, on `dev`'s code (with the reward fix).

## Later, not in this change

- **A probe in the run diagnostics:** the hidden-state check made generic, what a network's own vectors know about each declared target (frozen vectors, a new head), next to the prior's own score. It would show whether the actor's representation took the lesson in (the check's 72 against 48).
- **The hideout target**, as above.
- **Recency features:** per spot, how many turns ago a clue was found there, or the spot was searched empty. History the network needs, without a recurrent network; a change to the observation's layout, so its own change.
- **The belief's movement model:** improving the particle filter's assumption about how Jack moves would help every player that reads it, the heuristic bot included.
- **A recurrent network,** if the heads help and then level off.

