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

- observation:

  - current actor: 6 (jack, 5 police)
  - Jack loc: 195 circles
  - Jack Hideout: 195- 8 red circles ( not allowed for wrteched)
  - night : 4
  - move track: 20
  - police loc : 5x~300
  - target circle: 195 (for arrest/search)

- Action:
  - Jack:
    - move type : 3 (coach, alley,normal)
    - move target : 195
  - Police:
    - action type: 3 (move,search,arrest)
    - move target: ~300

# states:

- Simplified HELL:

  - move tracker: roman numeral I
  - jack placed on 1 out of reds
  - police placed on 5 out of 7 yellow squares
  - next nights: police pick +2 empty yellow and place 5 out f 7

# Done conditions (police pov)

- win :
  - jack have no valid moves
  - jack run out of time
  - police arrest jack
- lose:
  - 4 nights ends with jack reaching to hideout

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
