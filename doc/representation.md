# Representations: how a side sees and chooses

The design for making a game's modelling a hypothesis. A game is its rules; turning it into a learning problem means choosing what each side observes, how its actions are numbered for the network, and what training alone may know. Those choices are hard-wired in each game today. Here each is a registered class, chosen by name in a run's config, so trying another is adding a file.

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

The first five are the problem's modelling. They become two kinds: a **representation** (what a side sees and how its choices are numbered) and a **critic input** (what training alone may know).

## The rule: what plays reads the side's view, what trains may read the engine

A representation may model anything the side could know under the rules, and nothing else, by construction:

- **What runs when a trained player plays** (in evaluations, as a league opponent, on the board) is its representation. It reads only **the side's view**: the game as that side may know it, written by the game and citing the rulebook. The police's view has the officers, the public record (clues, searches, murders, the move track) and the belief built from it; it has no way to ask where Jack is. A representation that wants Jack's spot can't express it.
- **What runs only in training** reads the whole engine: the critic input, the auxiliary heads' targets, and the shapers (as today). A critic that knows more trains a better actor and is discarded with training, so a deployed player never depends on it.

The views are the one place a leak could come from; they are small, the game's own, written by a person and never by the crew.

## The pieces

```python
class Representation(Protocol):              # one per side and game; deployed
    def observationSpace(self) -> Space: ...
    def actionCount(self) -> int: ...
    def start(self, view) -> None: ...       # a new game
    def observation(self, view) -> dict: ...
    def actions(self, view, legal: list[int]) -> dict[int, int]: ...  # its index -> the game's action

class GraphRepresentation(Representation, Protocol):  # for graph games (Whitechapel, the toy chase)
    def graph(self) -> GraphSpec: ...        # nodes, links, the actions scored per node

class CriticInput(Protocol):                 # training only
    def space(self) -> Space: ...
    def features(self, env) -> dict: ...     # reads the game's environment, its engine included
```

- **A view** is the game's, per side (`env.view(side)`): what the side may know, including the whole public record of the game so far. A representation can keep state through a game (a history, its own belief), and one that joins a game already under way (on the board) reads the record from the start.
- **A representation** gives the network's observation and numbers the side's choices: `actions` maps its own indices onto the game's legal actions, and the mask follows from it. A derived feature (threats on a Connect Four board, a belief of its own) is computed here.
- **A graph representation** also gives its graph. Graph network families take only these; a config that pairs a graph network with a flat representation is refused when it loads.
- **A critic input** gives what only the critic reads, and for graph networks its fields per node and the auxiliary targets (what `GraphSpec.privileged` and `auxiliary` hold today).

## Where it sits

Between the game's environment and the network; the environment doesn't change:

```
 game's environment   its rules, its legal actions (the game's numbering), each side's view
        │
 representation       the view -> the network's observation; its index -> the game's action
 critic input         training only: the environment -> the critic's extra features
        │
 network              NETWORKS, sized from the representation's spaces
```

The game's own numbering of actions stays what bots return and what traces, replays and the golden games record, so all of them are unchanged. The trainer wraps a learner's environment with its representation and critic input; a trained player (`agents.makePolicy`) is its network and its representation, so every caller plays it the same way.

## Config and checkpoints

- **Registered per game and side, by name:** `REPRESENTATIONS` and `CRITIC_INPUTS`, as shapers and bots are. A symmetric game's are registered for the side its player is kept as and play from both seats.
- **A run names them:** `[police] representation = "history"`, `[police] critic-input = "truth"`; left out, the game's defaults.
- **A checkpoint records both names,** as it records its network's shape, and plays only through its representation. A checkpoint without them is the game's defaults, so every checkpoint saved before this design (the benchmark's anchors among them) loads as it was trained.

## The defaults are today's players

- **Whitechapel:** `default` representations of Jack and the police are today's observations, graph and actions; the belief moves into the police's view, built from public information as now (bots read it there too); `default` critic input is today's hidden truth.
- **Connect Four:** a flat `default` representation of today's board, and no critic input.
- **The toy games:** the same, as the framework's tests use them.

Nothing a trained network sees changes: the golden games, the benchmark's anchors and every test hold, and each new representation is measured against today's.

## Checks

- **A view hides what it should:** per game, two games that differ only in what a side can't see (Jack's spot and hideout, for the police) give that side the same view.
- **Every registered representation plays a game from views alone,** and its actions are legal ones.
- **A config is checked when it loads:** a name the game has none of, or a graph network with a flat representation, is refused.

## Not in this design

- **Grouping commands into decisions:** one decision making several commands (the five officers' moves together) or several steps making one (a factored action). A representation here maps one decision to one game action, as both games need; the officer split stays the engine's steps.
- **The police choosing the order of their officers** (rulebook p. 16: a player with several pawns chooses the order he moves them in): a change to the engine's rules, with its own decision and a new game version.
- **The objective and the reasoner** (how a network learns, how a move is picked from it).

## Order of work

1. **The protocols, registries, config keys and checkpoint names,** with each game's defaults wrapping today's encodings: no change in behaviour.
2. **The views:** Whitechapel's police and Jack's, and the hiding test; Connect Four's and the toy games' (full information).
3. **The critic input** moved out of the police observation into Whitechapel's default.
4. **A first new representation per game,** tried by hand: a derived feature on Connect Four, a history on Whitechapel.
