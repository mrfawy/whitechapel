# Representations: how a side sees and chooses, and what its critic knows

The design for making a game's modelling a hypothesis. A game is its rules; turning it into a learning problem means choosing what each side observes, how its actions are numbered for the network, and what training alone may know. Each is a registered class, chosen by name in a run's config, so trying another, one nobody has thought of yet included, is adding a file.

## Why

The choices made to model Whitechapel, and where each is made:

| Choice | Where |
|---|---|
| what Jack and the police observe, the board's features, the belief over Jack's spot | each side's actor's representation; the defaults' in `env/rl/observations/`, the belief on when a representation `reads` it |
| the board as a graph (its nodes, links, the actions scored per node) | a graph representation's `graph()`; the defaults' in `env/rl/graph.py` |
| the actions as the network numbers them | the actor's representation's `actions`, onto the game's numbering (`env/rl/actions/`, `env/rl/encoding.py`) |
| memory beyond the belief | an actor's representation's own, from the view's record |
| what the critic knows (Jack's true spot and hideout), what the auxiliary heads learn to predict | the critic's representation (`env/rl/representations/police_critic.py`) and its graph |
| shapers, network families and shapes, outcomes, opponents, teachers | registered names and config keys |

The first five are the problem's modelling, in two kinds: the **actor's representation** (what a side sees and how its choices are numbered) and the **critic's representation** (what training alone may know).

## The rule: what plays reads the side's view, what trains may read the engine

A representation may model anything the side could know under the rules, and nothing else, by construction:

- **What runs when a trained player plays** (in evaluations, as a league opponent, on the board) is its actor's representation. It reads only **the side's view**: the game as that side may know it, written by the game and citing the rulebook. The police's view has the officers, the public record (clues, searches, murders, the move track) and the belief built from it; it has no way to ask where Jack is. A representation that wants Jack's spot can't express it.
- **What runs only in training** reads the whole engine: the critic's representation (the critic's view is the engine itself), the auxiliary heads' targets, and the shapers (as today). A critic that knows more trains a better actor and is discarded with training, so a deployed player never depends on it.

The views are the one place a leak could come from; they are small, the game's own, written by a person and never by the research agent.

## The pieces

```python
class ActorRepresentation(Protocol):  # one per side and game; deployed
    reads: frozenset[str]  # the game's optional parts it needs running (the belief)

    def observationSpace(self) -> Space: ...
    def actionCount(self) -> int: ...
    def observation(self, view) -> dict: ...
    def actions(self, view, legal: list[int]) -> dict[int, int]: ...  # its index -> the game's action


class GraphActorRepresentation(ActorRepresentation, Protocol):  # for graph games (Whitechapel, the toy chase)
    def graph(self) -> GraphSpec: ...  # nodes, links, the actions scored per node


class CriticRepresentation(Protocol):  # training only
    def space(self, actorParts: Dict) -> Dict: ...  # the critic's whole input: the actor's parts it keeps, and its own
    def observation(self, env, actorObservation: dict) -> dict: ...  # its own parts, from the engine


class GraphCriticRepresentation(CriticRepresentation, Protocol):
    def graph(
        self, actorGraph: GraphSpec | None
    ) -> GraphSpec: ...  # the actor's, extended, or its own; with the auxiliary targets
```

- **A view** is the game's, per side (`env.sideView(side)`, and a play session's): what the side may know, including the whole public record of the game so far. It makes plain what a representation can reach, so the research agent is told to use views alone and never leak what the side can't know.
- **An actor's representation is a function of the view:** the same view gives the same observation. A history or a belief of its own is computed from the view's record (any caching is the representation's own), so a player that joins a game already under way, as on the board, sees what it would have seen from the start.
- **It gives the network's observation and numbers the side's choices:** `actions` maps its own indices onto the game's legal actions, and the mask follows from it. A derived feature (threats on a Connect Four board, a belief of its own) is computed here.
- **A graph representation also gives its graph.** Graph network families take only these; a graph network over a flat representation is refused when its networks are built, before the run trains.
- **A critic's representation gives the critic's whole input,** from the engine and the actor's observation, which it is handed already computed: it can pass that through and add to it (the police's default adds Jack's true spot and hideout), keep part of it, or make its own, so it is limited in nothing and recomputes nothing. A part it keeps is read from the actor's observation, never stored twice: training collects the actor's observation and the critic's own parts (`critic`) apart, and the critic network reads them together. For graph networks it gives the critic's graph too, and the auxiliary heads' targets (`GraphSpec.privileged` and `auxiliary`; the actor's graph takes the targets, and the fields they name, from it). The critic network is built from the critic's own space and graph, as its shape is already its own (`criticNet`).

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

- **Registered per game and side, by name:** `ACTOR_REPRESENTATIONS` and `CRITIC_REPRESENTATIONS`, as shapers and bots are, each in its game's entry points (`thoth.actor_representations`, `thoth.critic_representations`). A symmetric game registers its representations for both seats.
- **A run names them in the tables that hold each network's shape:** `[police.actor] representation = "history"`, `[police.critic] representation = "truth"` (`--police-actor-representation`); left out, the game's `default`. The critic doesn't take the actor's name, as each is a different kind.
- **What a side's play needs running and its graph are its actor's representation's** `reads` and `graph()`; a game has neither (`core/default_reads.py`: what its own representations read together).
- **A checkpoint records both names** (`representations`), as it records its networks' shapes, and plays only through its actor's representation. A checkpoint without them reads the game's defaults, so every checkpoint saved before representations were named (the benchmark's anchors among them) loads as it was trained.

## The defaults

- **Whitechapel:** the police's and Jack's views (`env/rl/views/`) hold what their observations read, and no more; the `default` actor's representations (`env/rl/representations/`) are those observations (`env/rl/observations/`) reading the views, the game's actions and its graph; the belief is in the police's view, built from public information. The police's `default` critic's representation is the actor's observation and the hidden truth (`privileged`), in the keys and order trained critics have, so they load as they were; Jack's passes his observation through.
- **Connect Four:** a full-information view, a flat `default` actor's representation of the board (PettingZoo's planes), and a critic's representation that passes it through.
- **The toy games:** the same; the toy chase's chaser critic's representation adds the runner's hidden home. The runner has a second actor's representation, `moves` (a flat choice per move, numbered unlike the game's actions), which the framework's tests train and play.

With the defaults the environment's `observe` is each side's actor's observation and its critic's own parts, so the golden games and the benchmark's anchors hold; each new representation is measured against the defaults.

## Checks

- **A view hides what it should:** per game, two games that differ only in what a side can't see (Jack's spot and hideout, for the police) give that side the same view.
- **The defaults are today's observations:** over the golden games, the defaults give exactly what the environment observes.
- **Every registered actor's representation plays a game from views alone,** and its actions are legal ones.
- **A run is checked before it trains:** a name the game has none of, or a graph network with a flat representation, is refused when its networks are built.

## Not in this design

- **Grouping commands into decisions:** one decision making several commands (the five officers' moves together) or several steps making one (a factored action). An actor's representation here maps one decision to one game action, as both games need; the officer split stays the engine's steps.
- **The police choosing the order of their officers** (rulebook p. 16: a player with several pawns chooses the order he moves them in): a change to the engine's rules, with its own decision and a new game version.
- **The objective and the reasoner** (how a network learns, how a move is picked from it).
