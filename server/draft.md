## Frameworks

- https://pettingzoo.farama.org/
- https://github.com/thu-ml/tianshou
- https://docs.ray.io/en/latest/rllib/index.html
- https://www.samplefactory.dev/
- https://maze-rl.readthedocs.io/en/latest/index.html#
- https://github.com/Stanford-ILIAD/PantheonRL/blob/master/examples/pettingzooex.py

## design

- Command patter :[ref](https://gameprogrammingpatterns.com/command.html)

  - command x accepts actor, args

- Component pattern on the Gameworld
  - board
  - night tracker
  - move tracker
  - entities ??...
- Avoid Singletons (or global vars)
- state machine
  - onEntry, onExit
  - state.handleCommand -> state
  - implement sub states as stack (push down automata)
    - e.g. search on entry create stack of 5 search states for each police actor
- Event bus
- logging

## items

- board
- police
- decoys
- jack
  - target (or belief)
  - position (or belief)
  - tracers (kills, spots)
- night tracker
- etc

# spaces

Defined in `rl/encoding.py`; full spec in `doc/rl-review.md` (R2).

- observation (per spot / per crossing / global features, all in [0, 1]):
  - Jack: what a Jack player sees: his location and hideout, crime scenes, clues, empty searches, failed arrests, officers, night, moves and tokens left
  - Police: the same public board plus the location and hideout beliefs, the active officer and the sub-phase; the critic also gets Jack's true location and hideout
- Action (one per node, illegal ones masked):
  - Jack: normal / alley / coach to each of 195 spots, then declare escape / stay silent
  - Police: move to each of 234 crossings (including staying put), search or arrest each of 195 spots

# states:

- Simplified HELL (randomised setup, rulebook otherwise):

  - Time of the Crime: random cell I–V on the move track (mostly I: 15 moves; V: 19)
  - jack placed on 1 out of reds; hideout any non-red spot, same all game
  - police placed on 5 out of 7 yellow squares
  - next nights: police pick +2 free yellow and place 5 out of 7
  - coach/alley tokens per night: 3/2, 2/2, 2/1, 1/1
  - night 3: double event (two kills, police act first)

# Done conditions (police pov)

- win :
  - jack have no valid moves
  - jack run out of time (square 15 used without declaring escape)
  - police arrest jack
- lose:
  - jack declares his escape on his hideout on all 4 nights

# State Diagrams

## Police Actor FSM

```mermaid
stateDiagram-v2
[*] -->placed
placed--> idle
idle-->moving
moving -->idle
idle -->investigating
investigating -->idle
investigating -->gameEnd
gameEnd-->[*]
```

## jack FSM

```mermaid
stateDiagram-v2
[*] -->placed
placed--> idle
idle-->moving
moving -->idle
moving --> gameEnd
moving -->gameEnd
gameEnd-->[*]
```

## GAME FSM

```mermaid
stateDiagram-v2
[*] --> level1
level1 --> level2
level1 --> gameEnd

level2 --> level3
level2 --> gameEnd

level3 --> level4
level3 --> gameEnd

level4 --> gameEnd
gameEnd -->[*]

```

## Level FSM

```mermaid
stateDiagram-v2

[*] --> PLACE_DECOYS
PLACE_DECOYS --> START_MOVE_STATE
START_MOVE_STATE --> CORPSE_ON_SIDE_WALK
 CORPSE_ON_SIDE_WALK  --> ALARM_WHISTLES
ALARM_WHISTLES --> ESCAPE_IN_THE_NIGHT
ESCAPE_IN_THE_NIGHT --> HUNTING_THE_MONSTER
HUNTING_THE_MONSTER --> CLUES_AND_SUSPICION
CLUES_AND_SUSPICION --> [*]
```

## Stack

```mermaid
flowchart TD
    game--> level
    level--> actor
```
