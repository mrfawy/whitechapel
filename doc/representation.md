# Representations: how a side sees and chooses, and what its critic knows

The design for making a game's modelling a hypothesis. A game is its rules; turning it into a learning problem means choosing what each side observes, how its actions are numbered for the network, and what training alone may know. Those choices are hard-wired in each game today. Here each is a registered class, chosen by name in a run's config, so trying another, one nobody has thought of yet included, is adding a file.

## Why

The choices made to model Whitechapel, and where they sit before this design:

| Choice | Today |
|---|---|
| what Jack and the police observe, the board's features, the belief over Jack's spot | hard-wired in `env/rl/observations/`; the belief only on or off (`reads`) |
| the board as a graph (its nodes, links, the actions scored per node) | hard-wired in `env/rl/graph.py` (`Game.graph`) |
| the actions as the network numbers them | hard-wired in `env/rl/actions/`, `env/rl/encoding.py` |
| memory beyond the belief | not possible |
| what the critic knows (Jack's true spot and hideout), what the auxiliary heads learn to predict | hard-wired in the police observation (`PRIVILEGED`) |
| shapers, network families and shapes, outcomes, opponents, teachers | already registered names and config keys |

The first five are the problem's modelling. They become two kinds: the **actor's representation** (what a side sees and how its choices are numbered) and the **critic's representation** (what training alone may know).

## The rule: what plays reads the side's view, what trains may read the engine

A representation may model anything the side could know under the rules, and nothing else, by construction:

- **What runs when a trained player plays** (in evaluations, as a league opponent, on the board) is its actor's representation. It reads only **the side's view**: the game as that side may know it, written by the game and citing the rulebook. The police's view has the officers, the public record (clues, searches, murders, the move track) and the belief built from it; it has no way to ask where Jack is. A representation that wants Jack's spot can't express it.
- **What runs only in training** reads the whole engine: the critic's representation (the critic's view is the engine itself), the auxiliary heads' targets, and the shapers (as today). A critic that knows more trains a better actor and is discarded with training, so a deployed player never depends on it.

The views are the one place a leak could come from; they are small, the game's own, written by a person and never by the crew.

## The pieces

```python
class ActorRepresentation(Protocol):          # one per side and game; deployed
    reads: frozenset[str]                     # the game's optional parts it needs running (the belief)
    def observationSpace(self) -> Space: ...
    def actionCount(self) -> int: ...
    def observation(self, view) -> dict: ...
    def actions(self, view, legal: list[int]) -> dict[int, int]: ...  # its index -> the game's action

class GraphActorRepresentation(ActorRepresentation, Protocol):  # for graph games (Whitechapel, the toy chase)
    def graph(self) -> GraphSpec: ...         # nodes, links, the actions scored per node

class CriticRepresentation(Protocol):         # training only
    def space(self, actorSpace: Space) -> Space: ...
    def observation(self, env, actorObservation: dict) -> dict: ...  # the critic's whole input, from the engine

class GraphCriticRepresentation(CriticRepresentation, Protocol):
    def graph(self, actorGraph: GraphSpec) -> GraphSpec: ...  # the actor's, extended, or its own; with the auxiliary targets
```

- **A view** is the game's, per side (`env.view(side)`): what the side may know, including the whole public record of the game so far. It makes plain what a representation can reach, so a crew is told to use views alone and never leak what the side can't know.
- **An actor's representation is a function of the view:** the same view gives the same observation. A history or a belief of its own is computed from the view's record (any caching is the representation's own), so a player that joins a game already under way, as on the board, sees what it would have seen from the start.
- **It gives the network's observation and numbers the side's choices:** `actions` maps its own indices onto the game's legal actions, and the mask follows from it. A derived feature (threats on a Connect Four board, a belief of its own) is computed here.
- **A graph representation also gives its graph.** Graph network families take only these; a config that pairs a graph network with a flat representation is refused when it loads.
- **A critic's representation gives the critic's whole input,** from the engine and the actor's observation, which it is handed already computed: it can pass that through and add to it (the police's default adds Jack's true spot and hideout), keep part of it, or make its own, so it is limited in nothing and recomputes nothing. For graph networks it gives the critic's graph too, and the auxiliary heads' targets (what `GraphSpec.privileged` and `auxiliary` hold today). The critic network is built from the critic's own space and graph, as its shape is already its own (`criticNet`).

## Where it sits

Between the game's environment and the network; the environment doesn't change:

```
 game's environment   its rules, its legal actions (the game's numbering), each side's view
        │
 actor's repr.        the side's view -> the network's observation; its index -> the game's action
 critic's repr.       training only: the engine and the actor's observation -> the critic's input
        │
 network              NETWORKS, sized from the representation's spaces
```

The game's own numbering of actions stays what bots return and what traces, replays and the golden games record, and the environment's own `observe` stays the game's two defaults together (today's observation), so all of them are unchanged. One side played through its representations (`core/represented_side.py`) is the one place every caller goes through: the trainer's environment, the warm-up's recorder, a trained player (`agents.makePolicy`) in matches, leagues and on the board, and the probes.

## Config and checkpoints

- **Registered per game and side, by name:** `ACTOR_REPRESENTATIONS` and `CRITIC_REPRESENTATIONS`, as shapers and bots are. A symmetric game's are registered for the side its player is kept as and play from both seats.
- **A run names them in the tables that hold each network's shape:** `[police.actor] representation = "history"`, `[police.critic] representation = "truth"`; left out, the game's `default`.
- **`Game.observationReads` and `Game.graph` go:** they are the actor's representation's `reads` and `graph()`.
- **A checkpoint records both names,** as it records its networks' shapes, and plays only through its actor's representation. A checkpoint without them is the game's defaults, so every checkpoint saved before this design (the benchmark's anchors among them) loads as it was trained.

## The defaults are today's players

- **Whitechapel:** the police's and Jack's views (`env/rl/views/`) hold what today's observations read, and no more; the `default` actor's representations (`env/rl/representations/`) are today's observations reading the views, today's actions and graph; the belief is in the police's view, built from public information as now. The police's `default` critic's representation is the actor's observation and today's hidden truth, in today's keys and order, so trained critics load as they were; Jack's passes his observation through.
- **Connect Four:** a full-information view, a flat `default` actor's representation of today's board, and a critic's representation that passes it through.
- **The toy games:** the same; the toy chase's critic's representation adds its hidden home.

Nothing a trained network sees changes: the golden games, the benchmark's anchors and every test hold, and each new representation is measured against today's.

## Checks

- **A view hides what it should:** per game, two games that differ only in what a side can't see (Jack's spot and hideout, for the police) give that side the same view.
- **The defaults are today's observations:** over the golden games, the defaults give exactly what the environment observes.
- **Every registered actor's representation plays a game from views alone,** and its actions are legal ones.
- **A config is checked when it loads:** a name the game has none of, or a graph network with a flat representation, is refused.

## Not in this design

- **Grouping commands into decisions:** one decision making several commands (the five officers' moves together) or several steps making one (a factored action). An actor's representation here maps one decision to one game action, as both games need; the officer split stays the engine's steps.
- **The police choosing the order of their officers** (rulebook p. 16: a player with several pawns chooses the order he moves them in): a change to the engine's rules, with its own decision and a new game version.
- **The objective and the reasoner** (how a network learns, how a move is picked from it).

## Order of work

1. **The representations, with today's as each game's defaults** (one change, since the police's default can only read their view once the hidden truth is the critic's): the protocols, registries, views, config keys and checkpoint names; no change in behaviour.
2. **A first new representation per game,** tried by hand: a derived feature on Connect Four, a history on Whitechapel.
