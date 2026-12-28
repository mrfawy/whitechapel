# Letters from Whitechapel: training its players

The game's half of the learning design: the problem, what each side sees and does, its rewards, its bots, its clients, and where the training stands. How the framework trains any game (the networks, PPO, where a side starts, the league, how progress is judged) is the [learning design](../../../doc/learning-design.md); why a side stops learning, and what was measured, is [When a side stops learning](stalled-learning.md). The rulebook, the reference for every rule, is [`Letters_From_whitechapel_rulebook.pdf`](Letters_From_whitechapel_rulebook.pdf).

## Where it stands

**What the leagues and selections established:**
- **The network: `gnn2x64h64` for both sides** (2 message-passing layers, 64 wide, heads 64). The network selection `arch-3` found no candidate clearly better (each side 64 or 256 wide, heads 64 or 128): a single round's ±10 margin was larger than the differences, and a 256-wide network took 3 to 4 times as long to train for at most 2 points. Heads help from two message-passing layers up: with heads 64 every police run did better than every run without (69–72% against 63–67%). The current leagues' networks are twice as wide (`gnn2x128h128`, the bases fast4 and fast5 go on from).
- **Jack learns in the league; the police learned once, then held.** Copying the cheater in 4 DAgger rounds, with police PPO settings of their own (more decisions an update, λ near 1), fast4's generation-1 police main went from 33% to 64% against fast3's Jack, the first police run that learned, and won 55% against Jack's Nash mix (fast4's league measured its players against that mix) where the heuristic bot and fast3's police pick won 40%. The mains after it held that level without adding to it. Before that, no police player had beaten the heuristic bot's 58%.
- **Why the police stall** (fast4's diagnostics; the measurements in [When a side stops learning](stalled-learning.md#what-was-measured)): their policy moves (a run changes its likeliest move on ~46% of positions) without winning more; their entropy is flat, so it isn't exploration; a police game is ~290 decisions and its outcome is barely predictable from one position (even a critic that knows where Jack is explains ~10%), so an update's outcomes are mostly luck. Steadier updates (learning rate 1e-4, 32,768 decisions an update) moved the policy a third as much and won no more. The cheater, which knows where Jack is, wins 100% against Jack's Nash mix: the gap is information.
- **What the auxiliary head found:** the police actor knows nothing about Jack's spot beyond its belief (a head on its frozen node vectors: one of 72 spots, the belief one of 76), but a network trained to predict it does far better (one of 48). Hence the police's auxiliary head ([auxiliary heads](../../../doc/auxiliary-heads.md)); in fast5's first updates it narrowed Jack to about 31 spots.
- **The reward fix:** a night's shaping now adds up to exactly zero, so a lost game totals negative for both sides; before it, a game Jack lost paid him +0.37.
- **Hand-made shaping is near its limit:** the best potentials, together, explain 5–9% of a night's outcome at this level of play; the nearest officer's distance to Jack's way home (a term of `pursuit`) is the strongest alone. The formation potentials predicted less ([measured](stalled-learning.md#formation-potentials-for-the-police)).

**What runs now:**
- **`police-shapers-1` on srv** (a selection, on the code srv has; on this code the same comparison is three run jobs of Whitechapel's study): does `formation` teach the police more than no shaping and `pursuit`, from fast4's base against fast4's Jack? Its baseline, no shaping, learned from 40% to 67% over 295k decisions; `pursuit` reached 71% at 197k; `formation` runs last.
- **fast5 is stopped** after its first generation's mains: its police main, from fast4's trained pick with the auxiliary head, held level (56% to 57% over 918k decisions) while the head narrowed Jack to one of about 28 spots. The warm-up copy learning in the selection and the trained pick holding level in fast5 point at the starting network; the selection's three candidates and then a selection over `start` alone would tell. `research/whitechapel/league.toml` still describes fast5.

**Open items, in order:**
1. **`police-shapers-1`'s verdict,** then `police-networks-1` (which network the police learn best with, at the same budget).
2. **If the police still plateau:** the next candidates in [When a side stops learning](stalled-learning.md#next-candidates).
3. **A pass mark against another player:** a copy's verdict compares it with its teacher, which says little when no network can play like the teacher (the cheater); comparing it with the heuristic bot as well would.
4. **Agreement by kind of decision** (moves, searches, arrests), which needs the game to say which kind each decision is; and for moves, how far the network's crossing is from the heuristic's or the cheater's, not only whether it is the same one.
5. **Jack's own setup choices:** where and when to kill (the murder spot and the Time of the Crime are random today). That is part of his strategy, since it starts his trail home.
6. **Clients:** tune the desktop assistant with the user, then bring the web client up to the current rules, then online play (section 5).
7. **Open question:** whether the human-player tools (belief, min-cuts, shortest paths) should share the belief tracker.

---

## 1. The problem

*Letters from Whitechapel* is a hidden-movement game for two sides.
- **Jack** commits a murder each night and must get back to his hideout before his moves run out, unseen.
- **The police**, five detectives, move on the crossings between the spots, searching spots for clues and trying to arrest him.
- **The game:** four nights, one hideout for the whole game.
- **How it ends:** Jack wins if he escapes on the last night. He loses if he is arrested or runs out of moves.
- **Information:** Jack knows everything. The police know only the public record: crime scenes, the kind of move Jack made (normal, alley or coach), clues, empty searches and failed arrests.

**How it's framed for training:**
- **An episode is the whole game:** what Jack does on night 1 decides how much the police learn about his hideout for the later nights. Single nights remain only for training runs by hand (`episode = "night"` in `research/whitechapel/train.toml`).
- **The setup is random** (the murder spot, the Time of the Crime, the police placement), so the networks learn to play well whatever the setup. At a physical board the setup is entered instead (section 5).
- **The police are one team:** one network decides for all five officers, one after another, each decision seeing what the earlier officers just did. In the real game the detectives consult openly, so they are one player with a five-part move. Deciding officer by officer keeps each choice small (about 13 options instead of 13⁵ for all five at once), the way AlphaStar splits its actions.
- **Lopsided:** a good Jack beats the heuristic police only about 25% of the time, while police networks beat Jacks 75–90%; the main exploiter's thresholds are relative to what its side's players win against the main for this reason.

## 2. What each side sees and does

**Jack sees what a Jack player sees:** the board, his position and hideout, the officers, the clues, empty searches and failed arrests, the night, his moves and tokens left. He also gets the distance from every spot to his hideout: he could work it out himself, but a network learns it slowly from raw positions. He does **not** model what the police think.

**The police see the public board plus a belief.** A particle filter keeps thousands of hypotheses of Jack's path tonight and of his hideout. It turns the public record into the probability that Jack is on each spot now, and that each spot is his hideout. The police network is given this belief rather than having to infer it from the raw history: a large head start, and what a good human player keeps in mind.

**The belief, in design terms** (`env/components/track/belief_tracker.py`):
- **Moves** follow the same public kind Jack made (normal, alley, coach), blocked by officers as in the game.
- **The move model:** steps towards each hypothesis's hideout are preferred; steps that would leave home out of reach are unlikely, since the rules force Jack home in time; a share of steps is random, so a Jack who wanders first isn't treated as impossible.
- **Evidence:** an empty search means "not visited so far"; a clue means "visited so far"; a failed arrest means "not here now".
- **The hideout narrows across nights.** When Jack declares he is home, the hypotheses' positions at that moment are evidence for the hideout, and that evidence multiplies night after night.
- **Safeguards:** a small floor keeps the truth from ever reaching probability 0; if evidence wipes out every hypothesis, the night is replayed with ten times more.
- **How good it is:** when Jack declares, the true hideout gets about 20% on average, with about 20 of ~187 candidates ranked above it. It is sharp after each murder but misleads late in a night (Jack's true spot ~100th of 195), and its move model is hand-written, not how real Jacks move.

**The critic and the auxiliary head:** the police critic also sees Jack's real position and hideout, and every spot's distance to each; Jack's critic needs nothing extra, since Jack already sees the truth. The game declares one hidden fact for an auxiliary head, Jack's spot, for the police, with their location belief as its prior; Jack declares none.

**Actions** are one per board location:
- **Jack:** a normal, alley or coach move to a spot, then declare or stay silent when he reaches his hideout.
- **An officer:** move to a crossing (staying put included), or search or arrest at an adjacent spot.

**The graph** (`env/rl/graph.py`): the real board, 429 nodes (195 spots, 234 crossings). The printed board connects spots almost only to crossings, so messages also travel along Jack's spot-to-spot moves and the officers' crossing-to-crossing moves, each kind of link with its own weights.

**Speed:** the belief filter is most of the cost of a game. It is skipped when nobody reads it (Jack training against police bots that don't use it), which makes those games 12× faster. Vectorising the filter gained only 20%, so it stays readable, and training scales with more cores instead. A whole game against a network that reads the belief takes about a minute, so a league's matches play in worker processes; the bots play about 1,300 decisions a second, a police training run about 13.

## 3. Its rewards

- **The outcomes:** ±1 for the game; each night Jack gets home but the last, +0.25 to Jack and −0.25 to the police (the last night is the game's outcome). The loser can win every night but the last, so those nights must be worth less than the outcome (3 × 0.25 < 1): the reward settings refuse more (`env/rl/reward_config.py`).
- **Shaping restarts each night:** a night's shaping adds up to zero, and the next night's new positions pay nothing.
- **Discount:** γ 0.99 for Jack (about 33 decisions a game) and 1 for the police (about 290): at 0.997 the police's outcome was worth 0.42 by their first decision, less than the shaping, and lost games added up positive.

Each side's Φ is one shaper (`env/rl/shaping/`), a formula of the shaping terms (`env/rl/shaping/terms.py`). By default Jack's is `home` and the police's `pursuit`:

| Side | Shaper | Potential Φ: its terms | Weight | Why |
|---|---|---|---|---|
| Jack | `home` | closer to his hideout | 1.0 | his goal; at 0.1 it was too weak to guide him |
| police | `pursuit` | the nearest officer closer to Jack's true position | 0.25 | closing in is how a night is won |
| | | the nearest officer closer to Jack's shortest way home | 0.25 | standing across his route cuts him off, as the cheater posts its officers |
| | | more belief on Jack's true spot | 0.1 | rewards searches that tell them something, without making clue counts the goal (a clue bonus can be farmed) |
| | | more belief on his true hideout | 0.05 | the same, for the hideout across nights |

On a game that tracks no belief (Jack learning against belief-free bots), `pursuit`'s belief terms are 0. The other shapers are tried by a shaper selection:

| Shaper | Side | Φ | Scale | Why that scale |
|---|---|---|---|---|
| `formation` | police | how well the whole formation is placed to block Jack's way home or arrest him: 0.8 · P_block (cut off from home, the officers frozen where they stand) + 0.2 · P_arrest (the share of his next spots an officer can reach) | 2.1 | pursuit's movement: pursuit moves about 0.0132 a police decision, this formula about 0.0063 |
| `none` | either | 0: the outcomes alone | | |

The police collect the distance shaping by moving where their belief says Jack probably is: the hidden truth is in the reward, never in what the actor sees.

## 4. The scripted bots

Every bot uses only what its side may know, and only legal moves (`env/rl/policies/`).

| Side | Bot | Plays |
|---|---|---|
| Jack | random | any legal move |
| Jack | shortest path | straight home; declares as soon as he can |
| Jack | wander | random moves while he has moves to spare, then straight home |
| Jack | evasive | only moves that keep home reachable in time; among those, as far from the nearest officer as possible while still heading home (more urgently as spare moves run out); avoids tonight's clues; special moves only when an officer is next to him |
| police | random | any legal move |
| police | heuristic | each officer moves next to the spots most likely to hold Jack, not counting spots already covered this turn; arrests when a spot is likely enough (≥ 30%), otherwise searches where Jack most likely passed |

**Bot against bot**, Jack's win rate (arrest rate in brackets):

| Police ↓ / Jack → | random | shortest path | wander | evasive |
|---|---|---|---|---|
| **one night** (50 games) | | | | |
| random | 2% (12%) | 92% (8%) | 66% (20%) | 92% (8%) |
| heuristic | 0% (20%) | 60% (40%) | 58% (32%) | 78% (22%) |
| **whole game** (30 games) | | | | |
| random | 0% (13%) | 67% (33%) | 33% (47%) | 77% (23%) |
| heuristic | 0% (23%) | 13% (87%) | 10% (67%) | 17% (83%) |

Over whole games the heuristic police's hideout belief narrows night after night, so even the evasive Jack escapes only 17% of the time.

**The police's benchmark, the cheater, is never a player.** It knows Jack's spot and his hideout, which the police can't. Officers in order move towards posts on Jack's shortest way home, the first at Jack and the last at his hideout, so they close in and cut him off. It searches next to Jack and arrests only when an officer is next to him, so it never wastes an arrest. Over 30 whole games it arrested every Jack bot every time, and it won 100% against Jack's Nash mix in fast4's league. It is the police's `benchmark`, the upper line of their ratings plot, and the teacher their fast4 warm-up copied.

**The leagues' pools:** Jack's evasive bot and the police's heuristic and random bots; the weaker Jack bots (random, shortest path, wander) lost over 90% of their games to fast3's police and would only teach the police how weak Jacks move.

## 5. Clients: playing assistants

**Decision (user):** a client is a **playing assistant next to a physical board**. It mirrors what happens on the board and suggests moves from the trained networks. Online play comes later on the same foundation.

**Modes:**

| Mode | Who acts | Shown | The person |
|---|---|---|---|
| **Watch** | two policies (bots or networks) | everything, Jack included | checks the policies behave as expected |
| **Assist the police** | the person plays the police; Jack is played on the board | public information only, and the police belief | enters each Jack move kind and each search or arrest result; plays the officers, with suggestions |
| **Assist Jack** | the person plays Jack; the police are played on the board | the whole board | enters each officer's move and search; plays Jack, with suggestions; the tool says what to answer to a search |

**Design choices:**
- **Seats:** each side is played by a *policy*, the *person* at the tool, someone *mirrored* from the board, or later a *remote* player (`play/seat.py`).
- **One engine for everything:** the game engine can take the night's setup as input (the officers' crossings, the murder spot, the Time of the Crime, the hideout) instead of drawing it at random. It can also run with Jack's position unknown: then his moves are reported only by kind, and the results of searches and arrests are entered. Training, watching and both assist modes all use the same rules code.
- **Suggestions:** a network's top three moves with their probabilities, or a bot's pick. The person takes one with a click or plays their own.
- **Undo and redo:** any move can be taken back (a night's setup included) and played again, in every mode and once the game is over. It corrects a move mis-entered from the board, and steps back and forth through a game to study it. Playing another move instead forgets the moves taken back.
  - **One pair of buttons:** the desktop client has one Undo and one Redo, drawn as the usual curved arrows. While a night's setup is being clicked in, Undo takes back its choices one at a time; with none made, Undo and Redo reach the moves, a night's setup being one move.
  - **Keys:** each button's key is set in `ui/client/keys.toml`: u undo, r redo, space the next move, p pause, b the belief overlay, escape cancel, c and n a search's or arrest's result (a clue or a catch, or nothing), 1 to 5 the Time of the Crime.
  - **Space is the likely next move:** the suggested move (its own button when it is one, such as declaring the escape), Jack's normal move when he is reported from the board (the most common report), a step of a paused watched game, or confirming a night's setup. A whole police round can be entered from the keyboard.
  - **Search or arrest by click:** a left click on a spot searches it and a right click arrests there, said under the prompt while an arrest is allowed: searches are far more common, so they take no extra choice.
  - **What to tell the police:** when the police are mirrored, a search's or arrest's answer ("Tell them: nothing at spot 68") is shown large at the top of the panel until the next entry.
  - **Asking at the board:** when the police's suggestion is a search or an arrest, the panel asks the question to put at the board ("Officer 2: what's at spot 41?") and one key plays it with the answer: c a clue (or Jack caught), n nothing. Most searches and arrests find nothing, so n moves straight on to the next one; a wrong answer is undone like any move.
  - **Entries that fit no route:** when Jack is mirrored from the board, a move or result the police belief finds no route of Jack to fit (a clue where he can't have been) is played and the belief leaves it out, as always; the panel shows it in red with a reminder that undo takes it back. It alerts and never blocks: the person at the board decides.
  - **How it stays correct:** the game isn't reversed step by step. A game draws only from its own generator, seeded by the session (never from Python's `random`, which another game in the same process could move), so an undo builds a new game from the same seed and replays every command before the last. The board, the public record, the police belief and the log are then exactly those of a game that stopped there, because the same rules code built them. A whole game replays in about 0.2 s.
  - **Watching:** an undo pauses a watched game; stepping or resuming plays the moves taken back first, then the policies move again.
- **What the person sees:** spots by their printed numbers, never internal ids; crossings picked on the board; strong colours readable on the map; the police belief as an overlay on demand (off, Jack's location, his hideout), its strength following the probability.
- **The game server in Docker** (`make docker-server`, from the same `Dockerfile` as the training image): gunicorn with Flask-SocketIO in threading mode, one worker (the games live in its memory) with many threads. Each room's game is a play session (people at the web client play both sides) behind its own lock. `make docker-up` runs the whole game (server and client) with docker compose.
- **State of the work:** the play sessions and the desktop client are built (the client to tune with the user); the web client's server side is built (one session per room, a `play` event taking any legal move and a `commands` list of them, `api/app.py`), and the web client is next, brought up to the current rules (coach and alley moves, declaring, the search and arrest flow); online play after it.

## 6. Its own lessons

- **The belief must never rule the truth out:** an earlier belief gave Jack's true spot probability 0 on half the turns; the particle filter's floor never does.
- **One-night skills don't carry over to whole games:** a Jack winning 85% of single nights against the heuristic police won 0% of whole games and ran out of moves on night 2. Hence whole-game episodes.
- **Past the start, Jack's shaping hardly matters, and no better potential was found:** two whole-game Jack runs from the same network, with the distance shaping at 1.0 and at 0, ended at 28% and 31%; over 600 bot games, no candidate (his time to spare, the nearest officer's distance, the belief on his spot or hideout, their combinations) predicted whether he gets home better than the distance to his hideout (AUC about 0.6 for all). The sensible Jacks never ran out of moves: they got home or were arrested, and an arrest turns on whether the police guess right.
- **Copying the bots beats a ladder of runs against them:** a ladder took about 2½ hours and left fast1's mains below the bots (its police 80% where the heuristic wins 91%); copying reaches their level in about 40 minutes.
- **A night's outcome takes little luck out of a police move:** a fresh critic predicts it no better than the game's (7% against 10%), because the police stop Jack on only ~10% of nights, the night they win the game. The shaping within a night is the part that guides the moves.

---

## Appendix: the rules as implemented

Checked against the rulebook (pp. 6, 9–23). What the engine leaves out is listed at the end, under "Not modelled".

- **Officers may stay put:** an officer moves 0, 1 or 2 crossings (p. 16). Officers ignore the numbered circles (p. 16): one step joins two crossings past any run of circles. On the board, two streets join two circles with no crossing between (26–28, 45–47), so a step can pass both circles, and no officer can block Jack between them.
- **Search or arrest:** each officer takes *one* action (p. 17): arrest at one adjacent spot, *or* search adjacent spots in an order he chooses, stopping at the first clue. After an empty search he must search another adjacent spot, and can no longer arrest, until he finds a clue or none is left (p. 17). He can't stop early, and every officer acts. Officers act 1 → 5.
- **Special moves:** coach and alley tokens per night are 3/2, 2/2, 2/1, 1/1 (pp. 14, 19–21).
  - **Coach:** two moves in one, through police crossings allowed. Both spots count as visited, and it uses two spaces of the move track.
  - **Alley:** any spot on the same block, one space.
  - The move kind is public. The last move onto the hideout must be a normal move.
  - **Night 3 has a double murder:** Jack's first move goes from the first crime scene to the second, and the police act first.
- **Moves per night and the Time of the Crime:** the move track reads V IV III II I | 1 … 15, and the Time of the Crime is where the night starts (pp. 6, 13–14, 18). Killing at I gives Jack 15 moves; waiting until V gives him 19. He loses if he isn't home after square 15. **Decision (user):** the Time of the Crime is random each night (I 80%, II–V 5% each), so training stays mostly on 15-move nights.
- **Declaring is Jack's choice** (pp. 16, 18): right after a normal move onto his hideout, he chooses to declare (the night ends) or stay silent (the police learn nothing). No declaration after a special move. If his last move is used and he hasn't declared, he loses.
- **Later nights' police placement** (pp. 10–11): from night 2, officers start on the five crossings where they ended plus two yellow crossings left free, never two on one crossing. The tokens "do not need to match the colors" of last night's pawns: any officer may start on any of those seven crossings, so officers can swap crossings. At most two officers start on the two new crossings, since five of the seven tokens go on last night's crossings and two tokens are fake. Night 1: the seven yellow crossings, the officers on any five of them.
- **A game always ends:** officers may stay put, so a police turn always has a legal move; a game ends within ~1,600 steps, and past 3,000 the game raises, as a bug detector.

**Not modelled:**
- **Before the murder** (pp. 9–13): Jack's Woman tokens (real and fake targets), the Wretched pawns, the face-down Police Patrol tokens with their two fake Patrols, and Jack revealing one patrol each time he waits. A night starts at the murder, with the five officers on the board and known to Jack, as after the Alarm Whistles (p. 14). So the police never bluff with fake patrols, and Jack never plays against unknown ones.
- **Where and when Jack kills:** in the rulebook Jack picks a marked Woman's circle and decides each turn whether to wait. Here the murder spot is any red spot without a prior murder, and the Time of the Crime is drawn at random in training or entered at a physical board.
- **Optional rules:** Jack's Letters (p. 22) and False Clues (p. 23) aren't implemented.

## Reading

- ★ Thrun, Burgard & Fox, *Probabilistic Robotics* (2005), ch. 4: particle filters, the police belief.
- Silver & Veness, "Monte-Carlo Planning in Large POMDPs", NeurIPS 2010 (POMCP).
- ★ Nijssen & Winands, "Monte Carlo Tree Search for the Hide-and-Seek Game Scotland Yard", IEEE TCIAIG 2012: a close cousin of Whitechapel, and the shape of a search-based police.
- Khalil et al., "Learning Combinatorial Optimization Algorithms over Graphs", NeurIPS 2017: RL with a graph network scoring each node, the closest to the police's moves.
