# Whitechapel RL: review, decisions and plan

The guideline for training AI players for *Letters from Whitechapel*. It records what was wrong with the original training code, what was decided, what is built, and what comes next. Work through it in order; the next step is always in [Where we are](#where-we-are).

- **Branches:** `dev` is the active development branch (created from `rlib_mlp` at `d65e61d`, which stays untouched). Work happens on feature branches that are merged into `dev` by pull request on `git@github.com:mrfawy/whitechapel.git`.
- **History:** `git log dev`. This document describes the current state only.

## Guiding principles

1. **The rulebook is the reference** (`doc/Letters_From_whitechapel_rulebook.pdf`). Fix problems at the root by making the game follow the rules, never with workarounds.
2. **Simple and effective.** Use maintained libraries (no hand-written PPO), keep the game code readable, and add no second engine. Optimise only in simple ways.
3. **Action masking is critical.** Every policy only ever chooses legal actions, whatever the library.
4. **Fail loudly.** Illegal actions and impossible game lengths raise errors; they are never silently ignored.
5. **Watch training in TensorBoard**, not in console dumps.
6. **One decision at a time.** Discuss items singly, with short pros and cons.
7. **Readable, organised code.** One class per file (the original engine's `events/`, `commands/`, `Game.py` and `fsm/GameEndState.py` catalogs may keep theirs), databases only through an ORM (SQLAlchemy, no SQL strings), small packages with clear names.

## How to use this document

Items have IDs that commits and discussions can refer to ("fixes B4"):

- **B**: blocking bug in the original code.
- **S**: secondary issue.
- **G**: game-rule fidelity.
- **P**: performance.
- **R**: recommendation or design decision.

Each item gives the problem (as found in the original code), the decision, and what was done.

---

## Where we are

**Steps 1–8 are done** (belief tracker, env-correctness batch, PettingZoo env, Tianshou training, scripted bots and the training runner, GNN, the first self-play league and its long run). The GNN passed J0 and J1 (one night); the flat MLP couldn't pass J0. **Decided:** the league is a PSRO meta-game with a Nash solver plus a main and an exploiter per side (R6.3), replacing the first league's Elo, opponent weighting and hurdle. See [section 6](#6-order-of-work) for the full order of work.

**What training has taught us so far:**
- **The pipeline works:** on one fixed game (`FIXED_SEED=3`) even a flat MLP reaches 60–74% (R6.1).
- **The "go home" shaping must be strong enough** to guide exploration: weight 1.0, not 0.1 (R5).
- **Per-spot actions need a per-spot scorer:** the flat MLP couldn't generalise across random games (2–7% after 300k decisions); the GNN learned (55% at ~20k decisions with 2 message-passing layers, R3).
- **Skills carry up with `--init`:** starting from the J0 graduate, J1 reached 85% of single nights against the heuristic police (the `evasive` bot: 78%).
- **One-night training doesn't carry over to later nights:** that same Jack wins 0% of whole games against the heuristic police, so real training uses whole games (R8).
- **Speed:** the env is 12× faster when nobody reads the police belief; the belief tracker itself stays as it is (vectorising gave only ~20%), so police training scales with more cores (P1).
- **A main from random weights can't start against strong opponents:** league `mx`'s first Jack main ended 50k decisions at 0% against mostly `heuristic` police, so the outcome reward never came. Both sides now warm up on a curriculum of easy games first (R6.6).
- **The first long league run** (Elo league, 142 generations, ~2 days on `srv`): the networks learned (Jack against random police 0% → 80%), but against the strongest opponents the scripted bots stayed as good or better, because the league's design wasted most of the training (R6.3, "The first long run").

**The training strategy** (R6.3 has the details):
- **Goal:** one Jack network and one police network strong enough to play people, including a human who adapts mid-game. So what counts is how exploitable each *single* network is, not only how a mix of networks does on average.
- **The league:** a population per side (scripted bots, imported networks, every trained snapshot) and the table of match results between them. Its **Nash equilibrium** (PSRO's meta-game) gives the mixes and the ratings, so copies and weak players never crowd out the strong ones (the first league's failure).
- **Roles, per side:**
  - a **main**, the network we'll deploy, continued every generation against fixed shares of the other side's population (its Nash mix, its main, its exploiter, everyone alike)
  - an **exploiter**, trained only against the other side's current main to find its habits, a stand-in for an adaptive human; it restarts from scratch now and then to look for new ones
- **Every run trains its whole budget**; a snapshot is the network at the end of the run.
- **Rewards:** win or lose (±1), plus potential-based shaping. Jack is pulled towards his hideout; the police are pulled towards Jack's true position, which they can only follow through their belief, and towards a sharper belief. The police critic also sees the hidden truth and distances to it.
- **Measures** (TensorBoard `league-<name>`): the game's value, each main's rating and worst case, the yardstick against every scripted bot, how well each exploiter beats the main it targets (each single network's exploitability), and PSRO's estimate of the population's exploitability: how much each new main gains on the Nash mix it trained against, beyond what its own side's mix wins (`psro/<side>_main_gain`; their sum `psro/nash_conv` shrinks towards 0 as the league converges; no extra games).
- **Deployment pick:** per side, the main snapshot with the highest **worst case**: its lowest win rate against any opponent it has ever played, every exploiter included. `make remote-best` (or `make league-best` on the machine itself) copies the two picks to `training/deploy/<league>/` (`jack.pt`, `police.pt`, `pick.txt`), so at the end of a run the two networks to deploy are known and pulled, and the training machine isn't needed any more.

**Where the runs are, and next actions in order:**
1. **Warm-up `warmup-gat`, then league `gat1`, on `srv`, with GATv2 networks (R3):** both sides start from random GATv2 weights (3 layers, 64 wide) and climb their curricula (R6.6), Jack first (a fixed game, random nights, the heuristic police, whole games), then the police (a fixed game against a Jack heading straight home, random nights, whole games against `shortest_path`, then `evasive`); the league starts both mains from the results, with the seven seeds imported as opponents (`make remote-league LEAGUE=gat1 CURRICULUM=warmup-gat NET=gat IMPORTS=…`). Watch it in TensorBoard (http://192.168.10.72:6006: the curriculum stages' runs, then `league-gat1`) and with `make remote-status LEAGUE=gat1`. Its first stage is also the check that GATv2 learns: Jack's win rate on the fixed game rises from 0%.
2. **At the end:** `make remote-best LEAGUE=gat1` pulls the two networks to deploy to `server/training/deploy/gat1/`; `make remote-pull` brings everything else back.
3. **Then:** the number of layers, 2 against 3, on the same experience (R3); a bigger budget per generation or longer matches, depending on what the league shows; later, Jack choosing where to kill (R6.3, "Missing decisions").

**Clients (R12), while the league runs:** the clients become playing assistants next to a physical board (watch, assist the police, assist Jack). The play sessions and the pygame client (`make play`) are built; next, tune the pygame client with the user, then the web client.

**Open question:** whether the human-player tools (belief, min-cuts, shortest paths) should share the new belief code (R4). This can wait.

---

## Status board

| ID | Title | Status |
|----|-------|--------|
| B1 | League round trains 1 iteration from fresh weights | resolved by the R1 port |
| B2 | Police reward is always 0 | fixed: zero-sum ±1 |
| B3 | Both agents observed every step | fixed: AEC env |
| B4 | Jack-location belief is wrong (0 at the true location on ~51% of turns) | fixed: particle filter |
| B5 | Env crashes from night 2 onward | fixed |
| B6 | LSTM `max_seq_len=2`, 5-dim encoder bottleneck, `lr=1e-5` | fixed: GNN per side (R3), lr 3e-4 |
| B7 | Hideout belief ignores end-of-night evidence | fixed |
| B8 | Jack's observation lacks public info (clues, empty searches, failed arrests) | fixed |
| S1 | Game ends inside observation code | fixed |
| S2 | Operator-precedence bug in `CluesAndSuspicion` | fixed |
| S3 | Empty police mask can hang the game | not reachable (officers can always stay put) |
| S4 | Win-rate and Elo bookkeeping are meaningless | fixed: real outcomes and real matches; ratings by Nash averaging (R6.3) |
| S5 | Ray unpinned; removed RLlib APIs | fixed: uv + lockfile |
| S6 | Env tests disagree with the env | fixed |
| S7 | Jack reward shaping isn't potential-based | resolved by R5 |
| S8 | Flaky `test_round_jackLose` | fixed |
| S9 | `HuntingTheMonster` listener leak | fixed |
| G1 | Police can't stay put | not a bug |
| G2 | Search order fixed, doesn't stop at a clue | fixed |
| G3 | Officer can search and arrest in one turn | fixed |
| G4 | Coach/alley moves missing; token counts wrong | fixed |
| G5 | Jack gets 16 moves instead of 15 | fixed |
| G6 | Declaring escape should be Jack's choice | fixed |
| G7 | Later-night placement can double-book a crossing | fixed |
| P1 | Env too slow for RL | improved; belief off when nobody reads it (12×); the tracker itself stays as is (vectorising gave only ~20%); scale with cores |
| R1 | Training stack: PettingZoo AEC + Tianshou, masked PPO | done |
| R2 | Observation and action spec | done |
| R3 | GNN with per-node policy head | **done** (`rl/networks/gnn/`): passes stage 0; 2 layers learn ~5× faster per decision |
| R4 | Belief tracking (particle filter) | done |
| R5 | Rewards: zero-sum, potential-based shaping; asymmetric police critic | done |
| R6 | Training sequence: ladders as reference, then the self-play league | J0 and J1 (one night) passed; first league run done; PSRO league built (R6.3) |
| R7 | IS-MCTS police benchmark | later |
| R8 | Episode = whole game (one night for the first rungs) | done (env option) |
| R9 | Police: one shared network acting officer by officer | done (env) |
| R10 | Deployment: Docker Compose, play against the AI online | later |
| R11 | Remove the legacy game code | done (server); the client side is part of R12 |
| R12 | Clients as playing assistants: watch, assist the police, assist Jack; play sessions, then pygame, then web | play sessions and the pygame client built; tune it, then the web client |

---

## 0. The system

- **Game:** *Letters from Whitechapel* as a state machine (`server/fsm/`).
  - Each night: `LevelN` → `Hell` (automated setup: hideout, crime scene, police placement, tokens), then a loop of three phases:
    - `EscapeTheNight`: Jack's move (normal, alley or coach), plus the declare decision.
    - `HuntingTheMonster`: officers 1–5 move.
    - `CluesAndSuspicion`: officers search or arrest.
  - 4 nights, one hideout for the whole game.
  - Jack wins by escaping on the last night. He loses on arrest, or when his moves run out.
- **State** lives in trackers (`server/components/track/`, behind `TrackingFacade`), updated from `pymitter` events.
  - The board is a graphml file with three views: `gBoard` (full), `gJack` (spot to spot) and `gPolice` (crossing to crossing, including 2-step moves and staying put).
  - `BeliefTracker` holds the police's belief about Jack's location and hideout, computed from public information only (R4).
- **RL layer** (`server/rl/`):
  - The PettingZoo AEC env with two agents, `jack` and `police`. One police network acts for officers 1–5 in turn (R9).
  - Observations and actions (R2), rewards (R5), policies behind one interface, scripted or trained (R6.2), and the single-agent wrapper that trains one side against a frozen opponent.
- **Networks** (`rl/networks/gnn/`, R3): a graph network on the board. Each side has its own actor and critic (R3, "Networks per side").
- **Training** (`server/training/`): Tianshou 2.0 masked PPO. `train.py` trains one side against a frozen opponent (R6.1); the self-play league (`league/`, R6.3) runs it generation after generation, alternating sides; everything logs to TensorBoard; `watch.py` shows a game on the pygame board.

**Design intentions (user):**
1. **Random setup is intentional.** In the real game Jack picks his targets and the police placement follows set rules. Both networks should play well whatever the setup, so `Hell` randomises it.
2. **The hideout belief must narrow across nights.** When Jack declares his escape, his possible locations at that moment contain the hideout. Intersecting those sets night after night closes in on it (B7).
3. **Two sides, each with its own networks:** Jack (escape to the hideout every night, evade) and police (spread out, search, arrest). Each side has its own actor and critic (R3).
   - Jack sees what a Jack player sees (B8).
   - The police see the public state plus the belief the engine computes. The network is given the belief rather than having to infer it from raw history.
4. **Police are individuals who coordinate.** One network decides for all five, officer by officer, and each decision sees what the earlier officers did (R9).
5. **Training alternates:** Jack learns against frozen police, then police learn against frozen Jacks. The self-play league (R6.3) does this automatically, sampling opponents from a pool of scripted bots and earlier networks, weighted toward the hard ones.
6. **Both sides matter;** the README leans toward a strong police AI.

**Constraints:** development runs on this machine (8 CPU cores, 31 GB RAM, no GPU), so torch is installed CPU-only (`server/pyproject.toml`; remove the CPU index block on a GPU machine). The long league run is meant for a bigger machine.

---

## 1. Blocking bugs (original code)

Any one of these explains "the model never learns", whatever the network. The original RLlib code (`server/cust_env/`, `server/league/`, `server/ai/`, `server/rlib_train.py`) has been deleted; it is still in git history. The old RLlib checkpoints in `server/league/bank/` (18 files, 109 MB, untracked) are kept on disk; delete them by hand if they aren't needed. The empty `server/venv/` folder is obsolete (uv uses `server/.venv`).

### B1. Each league round trained for 1 iteration, from fresh weights
- **Problem:**
  - `RLibTrainer` stopped each round after `training_iteration: 1` (~20 games), and built and trained a second algorithm whose result was thrown away.
  - Every round started from random weights, so learning could carry over only through the model bank (win rate > 0.6), which a 1-iteration policy rarely reached.
  - With RLlib's Learner API, loading weights into the policy model was likely overwritten at the next weight sync.
- **Decision:** don't patch RLlib; port to Tianshou (R1). The new training loop continues from the previous weights and trains each phase until a criterion is met (R6.3).

### B2. The police reward was always 0
- **Problem:** the env returned `{"jack": r, "police": 0}`, so the police got no learning signal.
- **Decision and fix:** zero-sum game outcome, ±1 (`rl/env.py`, weighted by `rl/reward_config.py`). Per-night results are mid-game signals and belong to the R5 shaping, not the terminal reward (episodes are whole games, R8).

### B3. Both agents got an observation on every step
- **Problem:**
  - In RLlib, an agent that gets an observation is expected to act, so Jack's trajectory was padded with forced no-ops during police phases (12.5 env steps per Jack move). With γ = 0.99 per env step, end-of-night rewards barely reached early decisions.
  - The police mask was all zeros on every Jack turn, so uniform-random noise went into the police training batch.
- **Fix:** the PettingZoo AEC env asks only the side to move. Rewards accumulate between an agent's own turns.

### B4. The Jack-location belief was wrong
- **Problem:** the old `NavTracker` gave the true Jack location belief 0 on **51% of Jack turns** in random games.
  - It merged different time steps in one graph, so a spot reached and extended earlier could never be a current position again.
  - It never allowed returning through the crime scene.
  - It used softmax(distance from the kill) as the "probability".
  - It was never reset between nights.
- **Fix:** `server/components/track/BeliefTracker.py`, a particle filter over Jack's paths tonight. NavTracker was removed (one component for consistency), and the UI's nav graph now comes from `BeliefTracker.navGraph()` (same JSON format, so no client change).
  - **Each particle carries:** its current spot, the spots it has visited tonight, a hideout hypothesis, and its path log-likelihood under every possible hideout.
  - **Moves** are the same public kind Jack made (normal, alley, coach leg), so police block normal moves just as in the game.
  - **The move model:**
    - Steps toward the particle's hideout hypothesis are preferred (`goalBias=2`).
    - Steps that leave the hideout out of reach in the moves left are unlikely (`infeasibleWeight=0.05`), since the rules force Jack home in time.
    - A share of steps is uniformly random (`wanderMix=0.3`), so a Jack who wanders before heading home isn't treated as nearly impossible.
  - **Evidence:**
    - An empty search at X means "not visited X *so far*" (Jack may still go there later).
    - A clue at X means "visited X so far".
    - A failed arrest at X means "not on X now" (`ArrestFailed` event).
  - **Safeguards:**
    - The belief blends in 2% of uniform weight over an exact superset of Jack's possible spots, so the truth never gets probability 0.
    - If evidence removes every particle, the night is replayed from its log with 10× the particles. If that also fails, the evidence is skipped and counted in `depletions` (with a warning).
  - **Event-order trap:** a night ends *inside* the `JackMoved` dispatch, so `BeliefTracker` must register before `JackTracker` (see the comment in `TrackingFacade`).
- **Results:**

  | Jack (random police) | turns | true location at P = 0 | mean P at true location | uniform over possible spots |
  |---|---|---|---|---|
  | random ×30 | 446 | **0%** (NavTracker: 51%) | 0.105 | 0.092 |
  | shortest path ×40 | 663 | **0%** (NavTracker crashed) | 0.387 | 0.243 |

  `wanderMix` was chosen by the mean log belief at Jack's real spot over 60 games (higher is better):

  | Jack | wanderMix 0 | wanderMix 0.3 |
  |---|---|---|
  | wanders, then heads home late | −5.06, 2 depletions | −4.21, 0 depletions |
  | wanders a little | −4.46, 1 depletion | −4.01, 0 depletions |
  | always shortest path | −2.71 | −3.36 |

  - Without `wanderMix`, a wandering Jack made the filter reject real evidence as "inconsistent". Checking against Jack's real path showed the evidence was always right and the particles had simply lost him.
  - A small blur against a direct Jack buys robustness against a deceptive one.
  - On ~8% of turns no particle is on Jack's spot. That's sampling noise (~2% with 10× the particles), and the 2% blend keeps those turns non-zero.
- **Tests:**
  - `tests/components/track/test_BeliefTracker.py`, including a full-game invariant across nights.
  - `tests/rl/test_policies.py::test_belief_follows_a_wandering_jack`.
- **Later:** the move model is the main lever. In self-play, drive the particles with the current Jack policy, so the belief follows the opponent's actual strategy. The deadline term stays either way, because the rules force it.

### B5. The env crashed from night 2 onward
- **Problem:** NavTracker referenced an undefined variable once a second night added a new start node, and queried pruned nodes. With a shortest-path Jack, 16 of 30 games crashed, so training would crash as soon as Jack improved.
- **Fix:** NavTracker is gone. Games cross all nights without errors.

### B6. Model and hyperparameters
- **Problem:**
  - `max_seq_len=2` left the LSTM with no real memory.
  - The police encoder squeezed the 195-dim belief, the hideout belief and each officer's location to 5 numbers each.
  - Neither side's network knew the board layout.
  - `lr=1e-5` was ~30× below the usual PPO starting point.
- **Decision:**
  - No LSTM at first. Both observations are complete each turn: Jack's state is Markov, and the police belief summarises the history.
  - Learning rate 3e-4.
  - First a plain MLP as a pipeline check, then the GNN (R3).
  - Networks are plain PyTorch modules, with only a thin library-specific adapter.
- **Done:** first a flat MLP (`rl/networks/`: `MaskedActor`, 2×256 with the mask applied inside, and `Critic`). It works as a pipeline check but couldn't pass stage 0, so the default is now the GNN (R3). The MLP stays available (`--net mlp`).
- **Later:** recurrence may return after PPO's limits are reached, e.g. to notice an opponent's tendencies within a game (R3 option B, recurrent PPO).

### B7. The hideout belief ignored end-of-night evidence
- **Problem:** the hideout belief started uniform, and the only update was zeroing each night's crime scene. Nothing narrowed it to "where Jack could have been when he got home".
- **Fix:** `BeliefTracker.onJackArrivedHideout`.
  - When Jack declares, each particle on spot X counts as evidence for "hideout = X", importance-weighted by how likely its path was if X were the hideout.
  - That evidence is multiplied into the previous belief: a soft intersection across nights.
  - A 1% floor over the possible spots keeps the true hideout above 0.
  - Standing on a spot earlier isn't evidence against it, since Jack may have stayed silent (G6).
- **Result** (shortest-path Jack, 111 declarations): on average the true hideout gets P ≈ 0.2, and ~20 of ~187 candidate spots rank above it.

### B8. Jack's observation lacked the public information
- **Problem:** Jack saw only the night, the move, his location, his hideout and the police, but not the revealed clues, empty searches or failed arrests that a Jack player sees on the board.
- **Decision (user):** Jack observes exactly what a Jack player sees: the board, his location and hideout, the police, the searches and their results, failed arrests, the night and the move. He does **not** model what the police think, so he gets no police-belief inputs.
- **Done:** `rl/encoding.py` (R2).

---

## 2. Secondary issues

### S1. The game ended inside the observation code
- **Problem:** `EscapeTheNight.getAvailableCommands` emitted `JackHasNoValidMoves`, so building an observation ended the game, and `done` came one step late.
- **Fix:** `getAvailableCommands` is a pure query. `EscapeTheNight.onEntry` ends the game if Jack starts his turn with no legal move. Tests: `tests/fsm/test_EscapeTheNight.py`.

### S2. Operator-precedence bug in `CluesAndSuspicion`
- **Problem:** a `PoliceSearch` on any spot was accepted without validation.
- **Fix:** the G2/G3 rewrite checks every command against the legal list. A test checks that a search on a non-adjacent spot is rejected.

### S3. An empty police mask could hang the game
- **Problem (as read):** with every neighbouring crossing occupied, an officer would have no legal move.
- **Finding:** it can't happen. Officers can always stay put (see G1).
- **Decision (user):** no truncation workaround. With correct rules a game always ends (at most ~1,600 env steps). As a bug detector only, the env raises `RuntimeError` past 3,000 steps.

### S4. Win-rate and Elo bookkeeping were meaningless
- **Problem:**
  - `Match.play()` returned a coin flip.
  - "Win rate" compared reward sums.
  - Sampling from a softmax over raw Elo (~1000) overflowed to NaN.
- **Decision (user):** keep the design (a pool of past versions, Elo ratings, pruning the weakest) and fix the bookkeeping:
  - Real outcomes in `info`. **Done:** the env reports `outcome` (an `Outcome` enum) and `winner` (a `Side`).
  - Real evaluation matches. **Done** in the self-play league (R6.3). Ratings use Nash averaging, not Elo: the first long run showed Elo inflated by beating many weak copies (R6.3).

### S5. Ray was unpinned; the code used removed RLlib APIs
- **Fix:** uv with `server/pyproject.toml`, `server/uv.lock` and Python 3.11 (`server/.python-version`).
  - **Dependency groups:**
    - **core:** networkx, pymitter, pydantic < 2, numpy.
    - **server:** flask, flask-socketio, eventlet, gunicorn, redis.
    - **env:** pettingzoo, gymnasium.
    - **train:** env, plus CPU torch, tianshou 2.0 and SQLAlchemy 2 (the league's registry).
    - **ui:** pygame.
    - **dev:** env, plus pytest.
  - `server/Dockerfile` installs from the lockfile (venv in `/opt/venv`, because compose mounts `./server` over `/app`).
  - The old `requirements.txt` files and `environment.yml` are removed.
  - Pydantic stays < 2 for now.
- **Usage:** `cd server && uv sync` (core + dev), adding `--group server|train|ui` as needed. Or use the Makefile (see [section 6](#how-to-run)).

### S6. The env tests disagreed with the env
- **Fix:** the tests' intent was kept, rewritten for the AEC env (`tests/rl/test_env.py`). They check:
  - Only the acting agent observes.
  - Every observation has a correct mask.
  - Outcomes are zero-sum.
  - The episode ends on the correct step for an arrest, running out of moves, and an escape.
  - Illegal actions raise.
  - PettingZoo's official `api_test` passes.

### S7. Jack's reward shaping wasn't potential-based
- **Problem:** the old shaping was a per-step distance cost plus a `+3·night` bonus, which could change which strategy is best.
- **Resolved by R5.**

### S8. `test_round_jackLose` was flaky
- **Fix:** `tests/test_Game.py` now plays seeded whole games where the police stay put and only search. One test checks that Jack runs out after exactly the moves the track allows; another checks that a Jack heading home wins all 4 nights.

### S9. `HuntingTheMonster` never unregistered its listener
- **Problem:** each round added a `PoliceMoved` listener that was never removed.
- **Fix:** `onExit` unregisters it. Test: `test_no_listener_buildup_across_rounds`.

---

## 3. Game-rule fidelity

Checked against the rulebook (pp. 6, 10–21) and implemented per the rules. The only deliberate simplification is the randomised `Hell` setup (section 0).

### G1. Police can't stay put: not a bug
- **Rulebook (p. 16):** an officer moves 0, 1 or 2 crossings.
- **Finding:** `calcPoliceGraph`'s 2-step edges (n → u → n) give every crossing a self-loop, so staying put is already a legal move. A test locks this in (`test_officers_may_stay_put`).

### G2 + G3. Search and arrest
- **Rulebook (p. 17):** each officer takes *one* action: arrest one adjacent circle, *or* search adjacent circles in an order he chooses, stopping at the first clue.
- **Problem:** the code searched in a fixed order, kept going after a clue, and allowed searching and then arresting in the same turn.
- **Fix:** `fsm/CluesAndSuspicion.py`.
  - The first decision is `arrest(X)` or `search(X)` on any adjacent spot.
  - An arrest ends the officer's action.
  - A search either finds a clue (done) or comes up empty; after an empty search the next decision is `search(Y)` on a remaining spot, with arrest masked.
  - Officers without adjacent spots are skipped. Officers act 1 → 5.
  - Tests: `tests/fsm/test_CluesAndSuspicion.py`.

### G4. Coach and alley moves; token counts
- **Rulebook (pp. 14, 19–21):**
  - Coach/alley tokens per night: 3/2, 2/2, 2/1, 1/1.
  - **Coach:** two consecutive adjacent circles. It may pass police crossings; both circles are distinct from each other and from the start, both are recorded as visited, and it uses two move-track spaces.
  - **Alley:** any circle on the same block perimeter (`server/board/alley.json`), one move-track space.
  - The move type is public.
  - The last move onto the hideout must be a normal move.
  - **Night 3 double event:** two kills on consecutive track cells. Moving from the first to the second uses Jack's first move, the police don't know the order, and the police act first.
- **Done:**
  - Commands `MoveJackAlley` and `MoveJackCoach` (one per leg). `JackMoved` carries the public `MoveKind`.
  - `SpecialMoveTracker` (tokens left, coach in progress); `Hell` emits the token events; the level configs use the rulebook counts.
  - `EscapeTheNight` offers the moves: a coach needs a token and ≥ 2 moves left, and the police act only after both legs.
  - Double event via `LevelConfig.doubleEvent`. `JackTracker` relocates Jack on the second kill, and both scenes count as visited.
  - `BeliefTracker` follows every move kind and the double event.
  - Tests: `tests/fsm/test_SpecialMoves.py`.
- **Client:** the React client and `app.py` only send normal moves so far (R12).

### G5. 15 moves per night; random Time of the Crime
- **Rulebook (pp. 6, 13–14, 18):** the move track reads **V IV III II I | 1 … 15** (code indices 0–19). The Time of the Crime is where the night starts: killing at I gives Jack 15 moves, waiting until V gives him 19. Jack loses if he isn't home after square 15.
- **Problem:** the code always killed at I, then let Jack move once more after square 15 (16 moves).
- **Fix:**
  - Jack's last move lands on square 15.
  - **Decision (user):** the Time of the Crime is part of the random setup, sampled each night from `LevelConfig.timeOfCrimeWeights`. The default `GameConfig.TIME_OF_CRIME_WEIGHTS` is I 80%, II–V 5% each, which keeps training mostly on 15-move nights. No kill-or-wait action is modelled.
  - The double event takes the Time-of-the-Crime cell and the one to its right.
  - Tests: `test_MoveTracker.py`, `test_Hell.py`, `test_Game.py`.

### G6. Declaring escape is Jack's decision
- **Rulebook (pp. 16, 18):** Jack *may* declare his escape when he moves onto his hideout, but not after a special move.
- **Decision (user):** follow the rules as closely as possible.
  - Right after a normal move onto his hideout, Jack makes one immediate extra decision: **`DeclareEscape`** (the night ends) or **`SkipDeclare`** (his turn ends, and the police learn nothing).
  - No declaration is offered after a special move.
  - **Out of moves:** decided right after Jack's last move. If square 15 is used and he hasn't declared, he loses at once. He may still declare on his last move.
- **Done:** `EscapeTheNight`, the `DeclareEscape`/`SkipDeclare` commands, and `tests/fsm/test_DeclareEscape.py`. The belief narrows the hideout only on declarations.
- **Client:** the client must offer "declare / stay silent" (R12).

### G7. Later-night police placement
- **Rulebook (pp. 10–11):** from night 2 on, the 7 placement crossings are the 5 crossings where officers ended plus 2 yellow crossings left *free* at the end of the previous night.
- **Problem:** the 2 extra crossings were drawn from all yellow crossings, so two officers could start on one crossing.
- **Fix:** the 2 extra crossings are drawn only from free yellow crossings. A test over 50 random placements checks that no crossing is ever shared.

---

## 4. Performance

### P1. The env was too slow for RL
- **Problem:** ~230 env steps/s per core.
  - Every `Game()` reloaded the board from disk.
  - Jack's legal-move check enumerated paths with networkx on every call.
  - The belief tracker copied arrays on every filter.
- **Decision (user):** no second engine. Only simple optimisations that keep the code readable, then scale with parallel envs.
- **Done (~2× faster):**
  - The board is loaded once per process.
  - One cached legal-move table (`GraphFacade.normalMovePaths()`) serves Jack's real moves and the belief tracker.
  - Location objects are built once per id.
  - The belief tracker uses float32 arrays and makes no copies when a filter drops nothing.
  - Seeded games are reproducible across processes; alley destinations used to come from an unordered set.
- **Profiled (the stage-0 env: Jack vs random police, one night):** 54 Jack decisions/s in one process, each with ~10 police steps. **The police belief tracker takes ~92% of it**, mostly its particle move step (`BeliefTracker._move`), which loops in Python over particle positions with small arrays for all ~195 hideout hypotheses.
- **Decision (user):** the belief is the police's main observation and stays on by default and wherever anything reads it (police learning, the heuristic police bot, watching, the server). The one exception is **Jack learning against belief-free police bots**: Jack never sees the belief (B8) and the random police don't read it, so there it's pure overhead.
  - `WhitechapelEnv(police_belief=False)` (`Game(belief=False)`, `BeliefTracker(enabled=False)`) skips the tracker: **54 → 658 decisions/s (12×)**.
  - It fails loudly: a police observation raises, and police reward weights must be 0. The game plays out exactly the same (tested: same seed and moves → same game).
  - Training (`train.py`) switches it off only when Jack learns against a police policy that doesn't read the belief (`Policy.readsBelief` is False: `random`). The wrapper refuses a belief-reading opponent with tracking off.
- **Vectorising the tracker: tried, not worth it.** Moving all particle groups at once, with one table of move weights, made `_move` only ~20% faster (10.1 → 8.1 ms per call on identical states), not the hoped-for 3–5×. **Decision (user):** don't complicate the code for that; it stays as it is. Police training scales with parallel envs instead (more cores, a bigger machine). A cheaper lever if needed later: fewer particles (`numParticles`, default 2000), checked against the belief log-score test.

---

## 5. Recommendations and design decisions

### R1. Training stack
- **Decision (user):**
  - **PettingZoo AEC env** as the library-agnostic core. It's the standard interface for turn-based multi-agent games.
  - **Tianshou** (2.0) as the trainer, with **masked PPO** first. TorchRL is the backup.
  - No hand-written PPO. Prefer the simplest library that reaches state-of-the-art results.
  - Other algorithms (e.g. recurrent PPO) only once PPO's limits are reached.
- **Masking safety net** (it doesn't depend on library support):
  1. The mask is applied inside our own actor network.
  2. Tests sample many actions and assert none is illegal.
  3. The env raises on an illegal action.
  - For value-based methods, also check that the target's max over next actions respects the next state's mask.
- **Not chosen:**
  - SB3: masking exists only in `MaskablePPO`, and `RecurrentPPO` has none.
  - RLlib: its API churn caused S5.
  - PufferLib: fewer algorithms.
  - OpenSpiel: needs a rewrite in its API; it's a reference for R7.
- **Tianshou 2.0 API** (it differs from the 1.x docs):
  - Algorithm: `PPO(policy=ProbabilisticActorPolicy(actor, dist_fn, ...), critic, optim=AdamOptimizerFactory(...))`.
  - Training: `algorithm.run_training(OnPolicyTrainerParams(...))`.
  - It treats a missing info key as a null and aborts, so every step's info carries the same keys.

### R2. Observations and actions
Defined in `server/rl/encoding.py` (feature names listed there). All values are in [0, 1]. The observation is per-node tables (spots, crossings) plus global features: the GNN reads the tables as node features, the flat MLP concatenates everything. Jack and the police have different observations and actions, so each side's networks are sized to its own (R3).

- **Jack observation** (what a Jack player sees, B8):
  - **Per spot (9):** Jack here, hideout, crime scene tonight / earlier, clue, searched empty, failed arrest, red marked, **distance to his hideout** (shortest normal-move path, scaled to [0, 1]). Jack knows his hideout and the board, so the distance is information he has. It is given ready-made because a plain MLP couldn't learn it from one-hot inputs (stage 0).
  - **Per crossing (6):** officer 1–5 here, yellow marked.
  - **Global (9):** night (one-hot, 4), moves left, coach and alley tokens left, coach second leg, declare pending.
- **Police observation** (public information plus the belief):
  - **Per spot (10):** location belief, hideout belief, crime scenes, clue, searched empty, failed arrest, choosable now, searched by the active officer, red marked.
  - **Per crossing (8):** officer 1–5 here, active officer here, moved this turn, yellow marked.
  - **Global (18):** night (one-hot, 4), moves left, Jack's coach and alley tokens left, sub-phase (move / choose action / continue search), active officer (one-hot, 5), Jack's last move kind (public).
  - **Critic only (`privileged`):** Jack's true location and hideout. These never reach the actor (tested).
- **Actions** (one per node; everything illegal is masked):
  - **Jack:** `Discrete(3·195 + 2)`: normal / alley / coach to each spot, then `declare`, `don't declare`.
  - **Police:** `Discrete(234 + 2·195)`: move to each crossing (including its own), search each spot, arrest each spot.

### R3. Model architecture: GNN with a per-node policy head (`rl/networks/gnn/`)
- **Graph:** the real board, 429 nodes (195 spots + 234 crossings; spot idx i → node i, crossing idx j → node 195 + j). The R2 features are the node inputs, with the global features appended to every node.
- **Links:** the printed board alone connects spots almost only to crossings, so neighbouring spots are several hops apart. Messages therefore travel along three kinds of link, each with its own weights:
  - **board:** spot–crossing and crossing–crossing (449 + 140 edges)
  - **jack:** spot to spot, Jack's normal moves (775)
  - **police:** crossing to crossing, police moves of 1 or 2 crossings
- Plain PyTorch, no graph library. The links are defined as row-normalised matrices (3 × 429 × 429) and stored as sparse matrices (under 1.4% of the entries are links).
- `layers` message-passing layers (GraphSAGE style: own state + the average over each kind of link, residual + layer norm). `layers=0` is the plain per-node head: each node is scored from its own features (and the globals) only.
- **Policy head:** one shared scorer per node type, then the mask, then a softmax.
  - Jack: 3 scores per spot (normal / alley / coach), plus declare / stay silent from the pooled nodes.
  - Police: 1 score per crossing (move) and 2 per spot (search / arrest).
- **Value head:** pooled node embeddings (mean + max) plus the global features.
- **Why:**
  - The network gets the board structure for free instead of learning adjacency from index embeddings.
  - A lesson learned at one node applies everywhere.
  - The action space lines up with the map.
  - See Appendix B.1–B.2 for the concepts.

#### Networks per side: one architecture, four separate networks
Jack and the police share the network **code** (the architecture above), not the networks. `build(net, side, observation space, action count, …)` (`rl/networks/build.py`) builds every network for one side, with its own weights, sized to that side's observation and actions:

| | Jack | Police |
|---|---|---|
| **Actor input** (per spot / per crossing / global) | 9 / 6 / 9 features (R2) | 10 / 8 / 18 features, incl. the location and hideout belief |
| **Actor output** | 587 = 3 per spot (normal / alley / coach) + declare / stay silent (from the pooled nodes) | 624 = 1 per crossing (move) + 2 per spot (search / arrest) |
| **Critic input** | Jack's observation (he already knows the true state) | the police observation **plus the privileged truth** (Jack's location and hideout) as 2 extra spot features |
| **Critic output** | one value | one value |

- So there are four networks: Jack's actor and critic, and the police's actor and critic. Actor and critic are separate networks too (no shared trunk).
- **Asymmetric actor-critic** (R5, Appendix B.5): the police critic sees hidden information that the police actor never sees (tested); it exists only during training, so this improves learning without leaking anything into play. Jack's critic needs no extra input: Jack's observation already holds the true state, and he doesn't model what the police think (B8). Giving Jack's critic the police belief is a possible later improvement, not done.
- A checkpoint records its side and network (`side`, `net`, `hidden`, `layers`, `rl/checkpoints.py`), so it can only be loaded for that side.

#### Results, cost and defaults
- **Results on stage 0** (Jack vs random police, random games; target 21%, random Jack 1%):

  | Network | Result | Wall time |
  |---|---|---|
  | flat MLP | 2–7% after 300k decisions (failed) | 15 min |
  | per-node head (`layers=0`, width 64) | 33% at ~100k decisions | 7 min |
  | **2 layers, width 64** | **55% at ~20k decisions** | 10.4 min |
  | 2 layers, width 32 | 22% at ~20k decisions | ~4 min |

  Message passing makes Jack learn ~5× faster per decision: each spot also sees its neighbourhood (officers nearby, clues). One run each, so treat the gaps as indicative.
- **Cost:** a training step (batch 256, actor + critic) takes ~50 ms with 0 layers, ~560 ms with 2 layers at width 64, ~250 ms at width 32. The per-node linear maps dominate (4 per layer, on all 429 nodes), not the links. The links are sparse matrices (under 1.4% non-zero); the dense version was ~35% slower.
- **Defaults:** `gnn`, 2 layers, width 64, for both sides (`--hidden 32` for quick runs).

#### Attention: GATv2 (`--net gat`)
- **Question:** does an attention layer learn better than averaging the neighbours? GATv2 (Brody et al., "How Attentive are Graph Attention Networks?", ICLR 2022) lets each node weigh each neighbour by a learned score from both their states (e.g. the crossing with an officer on it), in several heads.
- **Built:** `AttentionLayer` (`rl/networks/gnn/attention_layer.py`): one PyTorch Geometric `GATv2Conv` per kind of link (4 heads), in the same skeleton as `MessageLayer` (own weights, residual, layer norm); a batch becomes one graph of B boards with offset node numbers. `--net gat` builds it (`gnn` stays the mean layer); checkpoints record it. PyTorch Geometric (pure Python, no compiled extensions) is in the `train` group; the mean layer stays plain PyTorch.
- **Cost:** ~65% more parameters (200k against 122k, actor + critic, 64 wide, 3 layers) and ~4× the compute per forward pass.
- **What decides:** how much a network learns from the same experience (games and decisions played), not how fast it trains. The best player is the goal; wall time is only how long we wait (no GPU on `srv`), and a network that ends stronger after the same games is the better learner.
- **The network is swappable:** `NetworkSpec` (`rl/networks/network_spec.py`: kind, width, layers) is what the curriculum and the league hand on to every new network; neither looks inside it. `NET=gat` on `make curriculum`, `make league` and `make remote-league` swaps it everywhere.
- **The long run uses GATv2:** rather than first running a GNN league as a baseline, `srv` trains GATv2 from scratch (warm-up `warmup-gat`, league `gat1`). The GNN's warm-up result (`warmup1`, all stages passed) is kept in `server/training/curricula/warmup1/` as a baseline. `make showdown LEAGUES="<a> <b>"` plays leagues' deployment picks against each other on the same games (against the same police, the better Jack wins more, and the other way round), for any later comparison at equal experience: the same curricula and the same number of league generations.
- **One change at a time:** GATv2 keeps the GNN's 3 layers, so attention is the only difference. The number of layers is a separate question (layers set how far a node sees, three steps on the board; attention sets how it weighs its neighbours), studied afterwards: 2 against 3 layers, the same experience, the same showdown.

#### Later
- **Option B:** a transformer over game events that *learns* the belief. It's harder to train, so try it only after the GNN works.

### R4. Belief tracking
- Particle filter, described in B4 and B7.
- `visitedShare()`: the share of particles that visited each spot tonight (how likely Jack passed it). `HeuristicPolice` searches by it.
- **Open question:** should the human-player tools from the README (belief, min-cuts, shortest paths) share this code?

### R5. Rewards
Defined in `server/rl/reward_config.py` (`RewardConfig`, the weights), `server/rl/shaping/` (one `Shaper` class per shaping function) and `server/rl/potentials.py` (`Potentials`, the sum of a side's shapers).

- **Outcome:** zero-sum ±1 at game end (B2).
- **Shaping:** potential-based, `F = γ·Φ(next decision) − Φ(this decision)` between an agent's own consecutive decisions, with Φ = 0 at the end. Over a game the shaping adds up to a constant, so it speeds up learning without changing which strategy is best.
  - **Jack** (`JackHideoutDistance`): `Φ = −1.0 · dist(Jack, hideout) / maxDist` (weight 0.1 was too weak: stage 0).
  - **Police, distance** (`PoliceJackDistance`): `Φ = −1.0 · dist(nearest officer, Jack's true spot) / maxDist`, the police counterpart of Jack's. The police never see Jack, so the only way to collect it is to move towards where the belief says he probably is: what the `heuristic` police do, and what the first league's networks did too little (their officers spread out like random ones). Distances from a crossing are from the nearest spot next to it (`board_cache.crossingDistances`; the two mid-street crossings use their neighbours' spots).
  - **Police, belief** (`PoliceLocationBelief`, `PoliceHideoutBelief`): `Φ = 0.1 · log b_loc(true Jack location) + 0.05 · log b_hideout(true hideout)`, with ε = 1e-3. It rises when police actions make the belief more right, so it rewards useful clues and empty searches without making clue count the goal (a per-clue bonus can be farmed).
  - Using hidden information in a reward is legitimate: the actor never sees it.
- **Discount:** γ Jack 0.99, γ police 0.997 (police make many more decisions per game).
- **Asymmetric critic:** the police critic also sees the true state, per spot (`rl.encoding.PRIVILEGED`): Jack's location and hideout, and the path length from every spot to each of them (a 3-layer GNN only sees 3 steps around a node; the board is much wider). The police actor sees only its observation. Jack's critic gets no extra input. See R3, "Networks per side".
- **Pluggable:** a weight of 0 switches a shaper off; to try another shaping function, write a new `Shaper` and pass it to the env (`WhitechapelEnv(shapers=[…])`). The outcome and the shaping are reported separately in `info` (`outcome_reward`, `shaping`). Fade the shaping out once the policies are competent.
- **Police observation and coordination:** every officer's decision shows which officer is acting (`active_officer_1…5`), where it is (`active_officer_here`), where all five are (`officer_1…5_here`) and which already moved this turn (`moved_this_turn`). Officers decide one after another, and the mask only allows the acting officer's moves, so one shared network can give each officer its own move (R9). Measured on the first league's networks: their officers are as spread out as random police (average 4 steps apart), so they don't clump together.

### R6. Training procedure (implementation spec)
Numbers marked *(default)* are starting values to tune, not requirements.

#### R6.1 The opponent ladders (reference) and the training runner
**Decided:** the self-play league (R6.3) replaces running the ladders by hand. With the scripted bots in its pool, the league's first generations play out the same ladder automatically. The ladders below stay as the reference: their rungs and the bot-against-bot table (R6.2) are the baselines for judging the league, and J0 and J1 (both passed) validated the training step the league reuses.

Each side climbs its own **ladder of ever-stronger frozen opponents**: scripted bots first, then the other side's trained networks. **Each rung starts from the previous rung's graduate** (`--init <checkpoint>`, `INIT=`), so skills carry up the ladder; only J0 and P0 start from scratch. The top of both ladders is alternating self-play (R6.3), whose opponent pools start with each ladder's graduates. Each rung must pass its check before the next one starts. **If a check fails, fix the pipeline or env first; don't tune past it.**

**Jack's ladder** (police opponents):

| Rung | Opponent | Episode | Pass check | State |
|---|---|---|---|---|
| J0 (stage 0) | `random` police | one night | win rate ≥ random Jack's + *(default)* 20 points | **passed** (GNN, 55%) |
| J1 | `heuristic` police | one night → whole game | Jack beats `heuristic` police more often than the `shortest_path` and `evasive` bots do (one night: > 78%; whole game: > 17%) | **one night passed** (85%); whole game left to the league (one-night training doesn't carry over to later nights) |
| J2 | trained police (frozen checkpoints from the police ladder) | whole game | Jack beats them more often than the best scripted Jack does | after P3 |

**The police's ladder** (Jack opponents):

| Rung | Opponent | Episode | Pass check | State |
|---|---|---|---|---|
| P0 | `random` Jack | one night | **arrest rate** ≥ random police's + *(default)* 20 points. A random Jack loses ~99% anyway, mostly by running out of moves, so the win rate says nothing; arrests show the police learned to search and catch. | |
| P1 | `shortest_path` Jack | one night → whole game | police win rate ≥ random police's + *(default)* 20 points (random police win only 8% of nights, 33% of games against it) | |
| P2 | `wander`, then `evasive` Jack | whole game | police beat them more often than `heuristic` police do (Jack wins < 10% / < 17%) | |
| P3 | trained Jacks (frozen GNN checkpoints from Jack's ladder, e.g. the stage-0 graduate) | whole game | police beat them more often than `heuristic` police do | |

**Then the self-play league** (R6.3): each generation, each side's main trains against a mix of the other side's population (its Nash mix, its main, its exploiter, everyone), and each side's exploiter trains against the other side's new main, in a population seeded with the scripted bots (and any imported networks). Pass: the mains' ratings, worst cases and yardstick rise, and the exploiters find it ever harder to beat them (R6.4).

**The runner** (`training/train.py`, `make train`) trains any rung by hand; the league calls the same training step (`train.run`):
- `--side jack|police`: the learner.
- `--opponent`: any `Policy` (`rl.policies.make`): a scripted one by name or a checkpoint path.
- `--episode night|game`.
- **Pass check:** `--metric win|arrest` (the learner's win rate, or the arrest rate for P0), passed at a random learner's rate + `--target`, or at an absolute `--pass-at`.
- **Belief tracking** is on when the police learn or the opponent reads it, and off otherwise.
- `--init <checkpoint>`: start from a graduate's actor and critic. The network shape comes from the checkpoint, and a checkpoint of the other side is refused.

| Rung | Command |
|---|---|
| J0 | `make stage0` (= `make train SIDE=jack OPPONENT=random`) |
| J1 | `make train SIDE=jack OPPONENT=heuristic PASS_AT=0.78 INIT=<J0 best.pt>`, then `EPISODE=game PASS_AT=0.17 INIT=<that best.pt>` |
| P0 | `make train SIDE=police OPPONENT=random METRIC=arrest` |
| P1 | `make train SIDE=police OPPONENT=shortest_path INIT=<P0 best.pt>` |
| P2 | `make train SIDE=police OPPONENT=evasive EPISODE=game PASS_AT=0.83 INIT=<P1 best.pt>` |
| P3 | `make train SIDE=police OPPONENT=training/checkpoints/<jack run>/best.pt EPISODE=game INIT=<P2 best.pt>` |

P2's bar: the evasive Jack wins 17% of whole games against the heuristic police, so the police must win more than 83%.

The GNN (R3) is the network for all rungs, built separately for each side; the flat MLP couldn't pass J0.

#### R6.2 Policies: scripted bots and trained networks
**One interface for all policies** (`server/rl/policies/`), so scripted rules and trained networks are interchangeable: as a training opponent, in `make watch`, or in a self-play pool.
- `base.py`: `Policy` has `side`, `act(env, rng) -> action` and `readsBelief` (whether the env must track the police belief for it).
- `uniform.py`: `RandomPolicy` (either side). `jack/`: `ShortestPathJack`, `WanderJack`, `EvasiveJack`. `police/`: `HeuristicPolice`. `board.py`: board facts they share.
- `trained.py`: `TrainedPolicy`, a checkpointed network (`rl/checkpoints.py`). It plays from its side's observation and is picklable, so it can be an opponent in the training worker processes.
- `make(side, spec)` turns a name (`"evasive"`) or a checkpoint path (`"…/best.pt"`) into a policy.
- **Rules:** a policy uses only what its side knows (Jack: his location and hideout, the board; police: the public board and their belief, never the hidden truth), and chooses only legal actions (tested). **New scripted policies go in `jack/` or `police/` and are registered in that folder's `__init__.py`.**

| Side | Name | Behaviour | State |
|---|---|---|---|
| Jack | `random` | any legal action | done |
| Jack | `shortest_path` | normal move closest to the hideout (alley/coach only when no normal move gets closer); declares as soon as allowed | done |
| Jack | `wander` | random normal moves while he has moves to spare, then `shortest_path`; hides where he's going | done |
| Jack | `evasive` | only moves that keep the hideout reachable in time; among those, maximise distance to the nearest officer (capped at 4 steps) minus `w`·distance to the hideout, with `w = 1 + 4/(1 + spare moves)`; avoid tonight's clues; coach/alley only when an officer is next to him; declares on arrival (first version: no bluffing by staying silent) | done |
| Police | `random` | any legal action | done |
| Police | `heuristic` | **move:** officers in order, each to the legal crossing with the most location belief on its adjacent spots, not counting spots covered by officers who moved before it this turn; **clues:** arrest the most likely adjacent spot if its belief is ≥ 0.3, otherwise search the spot Jack most likely passed (`BeliefTracker.visitedShare()`, the share of particles that visited it) | done |

The bots double as the R7 baselines and keep a share of the self-play pool (R6.3).

**Bot against bot**, Jack's win rate (arrest rate in brackets). These are the baselines for the ladder's pass checks (R6.1):

| Police ↓ / Jack → | `random` | `shortest_path` | `wander` | `evasive` |
|---|---|---|---|---|
| **one night** (50 games) | | | | |
| `random` | 2% (12%) | 92% (8%) | 66% (20%) | 92% (8%) |
| `heuristic` | 0% (20%) | 60% (40%) | 58% (32%) | 78% (22%) |
| **whole game** (30 games) | | | | |
| `random` | 0% (13%) | 67% (33%) | 33% (47%) | 77% (23%) |
| `heuristic` | 0% (23%) | 13% (87%) | 10% (67%) | 17% (83%) |

Over whole games the heuristic police's hideout belief narrows night after night, so they wait ever closer to Jack's home; the best scripted Jack (`evasive`) escapes only 17% of the time. That is J1's bar.

#### R6.3 The self-play league: PSRO with mains and exploiters (`training/league/`, `make league`)
**Goal:** start it on a machine, come back days later to strong Jack and police networks, with no manual steps; strong enough to face a human who adapts mid-game.

**The algorithm:** a population and its meta-game, as in Policy Space Response Oracles (PSRO, Lanctot et al. 2017), with AlphaStar's league roles (Vinyals et al. 2019): per side, one **main** and one **exploiter**.
- **Population:** each side's scripted bots, any **imported** networks, and every main and exploiter **snapshot** (the network at the end of a training run).
- **Meta-game:** the table of match results between the two populations: `wins[j, p]` = Jack j's win rate against police p (every pair plays one match, *default 20 whole games, fixed seeds per pairing*).
- **Equilibrium:** the table's Nash equilibrium (a small linear program, `nash.py`) gives each side a **mix**, a probability per member. Dominated players and copies get weight 0, however many there are.
- **Ratings (Nash averaging, Balduzzi et al. 2018):** a player's rating is its win rate against the other side's mix. Unlike Elo, beating many weak players doesn't raise it, and copies don't change anyone's rating.

**Why mains and exploiters, not only PSRO's mix:** PSRO's guarantee is for the equilibrium *mix*, and only over the population trained so far. A human who adapts mid-game can spot which network they face and exploit its habits for the rest of the game, so what matters for deployment is how exploitable each single network is. An **exploiter** is a stand-in for that human: a learner trained only against the current main, to find its habits and punish them. The main then trains against the exploiters too.

**One generation:**
1. **Mains:** per side (Jack, then police), the main continues from its latest snapshot (generation 1: `--start-jack` / `--start-police`, else the `plain` network, random weights) and trains for the **whole budget** *(default 50k decisions, whole games)*, no early stop, against fixed shares of the other side's population (`mixes.mainMix`), one opponent drawn per game (`PolicyMix`):
   - **Nash** *(40%)*: by the other side's equilibrium mix, so the strong opponents come up most and copies get nothing
   - **main** *(20%)*: the other side's current main
   - **exploiter** *(20%)*: the other side's current exploiter
   - **uniform** *(20%)*: every member alike, for variety

   A group with nobody in it (no exploiter yet, in generation 1) gives its share to the others. Both main snapshots join the population.
2. **Exploiters:** per side, the exploiter trains only against the other side's **new** main. It continues from its last snapshot, or restarts from scratch (`plain`) once it has beaten the main *(70%)* of the time at the end of a run, or after *(3)* generations, so it keeps looking for new weaknesses. Both exploiter snapshots join.
3. **Matches and the equilibrium:** every pair that hasn't met plays a match; then **prune** each side towards *(default 20)* networks, removing only networks settled outside the Nash mix: outside it now and at the start of each of the last `pruneAfter` *(default 3)* generations, since one solve of 20-game matches can leave a useful player out once (lowest rated first; never the bots, the latest main or the current exploiter; while too few have settled out, a side keeps more); then solve again. Each generation records the Nash mix it starts from (`start_mixes`), which its mains train against, so a resumed generation trains against the same mix.

**Snapshots are the end of each run** (`last.pt`), not the run's "best" checkpoint: its first evaluation, at 0 decisions, counts too, so "best" can be the untrained starting network (in the first league, 32 of 71 Jack and 39 of 71 police "new" networks were copies of their parents), and the best of several noisy evaluations favours a lucky one.

**Deployment** (`deployment.py`): per side, the **active main snapshot with the highest worst case**, its lowest win rate against any opponent it has ever played (every exploiter the league produced, the bots, the imports), ties broken by the average: the network hardest to beat by anything the league has produced. Only active mains are candidates, because they've played the whole current population, so their worst cases compare fairly. `make league-status` lists the top five per side; `make league-best` copies the two picks to `training/deploy/<league>/` (`jack.pt`, `police.pt`, and `pick.txt` with each pick's name, generation, worst case, average and source); `make remote-best` does that on the training machine and pulls the folder back. How well the latest exploiter beats the main (`exploit/…` in TensorBoard) estimates how exploitable the main is.

**Imports, starts and network shapes:** `--imports` (`make league IMPORTS="…"`) adds checkpoints to a new league's population; `--start-jack` / `--start-police` set where each main starts (to carry a league's progress into a new one). A checkpoint stores its own shape (`net`, `hidden`, `layers`), so every member loads as it was trained, whatever its layer count: 3-layer snapshots and 2-layer imports play each other. A run keeps its parent's shape (`--init`); the league's `hidden`/`layers` *(default 64, 3)* only shape the `plain` networks.

**Registry:** one sqlite file per league, `training/leagues/<name>/league.sqlite` (gitignored), only through SQLAlchemy ORM models:

| Table | Holds |
|---|---|
| `players` | id, side, kind (bot / network), role (main / exploiter; none for bots and imports), name (unique per side: `random` plays both), checkpoint path, parentId, generation, rating and weight (from the latest equilibrium), games played, active (false once pruned), created |
| `start_mixes` | generationId, playerId, weight: every active player's weight in its side's Nash mix at the start of each generation (pruning, exploitability) |
| `matches` | jackId, policeId, games, jackWins, arrests, seed, created: real results only, so the table can always be rebuilt |
| `generations` | value (Jack's equilibrium win rate once done), started, finished (empty: running or interrupted) |
| `best_responses` | one training run: generation, side, role, parentId and init (the starting checkpoint), training run, snapshot checkpoint, trainRate and randomRate (the learner's and a random learner's win rate against its opponents at the end), championId (the snapshot's player), started, trained |
| `flags` | milestones passed, e.g. `bootstrapped` |

**Bootstrap** (new registry): the bots of both sides (Jack: `random`, `shortest_path`, `wander`, `evasive`; police: `random`, `heuristic`) and the imports, then a match between every pair and the first equilibrium. An interrupted bootstrap completes on the next start.

**Unattended running:**
- Each step is a transaction, so a crash or reboot resumes where it stopped (`make league` restarts the loop): a finished run isn't retrained, a snapshot joins only once, and only the missing matches are played.
- Each training run is an ordinary TensorBoard run. The league adds its own curves (`league-<name>`): `league/value` (the game's value), each side's population and support (members in the mix), `main/<side>_rating` and `main/<side>_worst_case`, `exploit/<side>_exploiter_vs_main`, `train/<side>_<role>_rate` (and the random learner's), the **yardstick** `yardstick/<side>_vs_<bot>` (the main against each scripted bot of the other side, comparable whatever the population holds), and the bots' ratings.
- `make league-status` lists each side's members with rating, weight, worst case, role and checkpoint path, so `make watch` can play any of them.
- **Worker processes start with spawn, not fork** (`train.vectorEnv`). A forked worker copies the parent's memory, including PyTorch's internal locks; once the parent has run a network, a worker running a network opponent can wait forever on a lock copied while held. Test: `test_workers_with_a_network_opponent_do_not_hang`.

**Code** (`training/league/`, one class per file):
- `models/`: `Player`, `Match`, `Generation`, `BestResponse`, `Flag`, the `PlayerKind` and `Role` enums and the declarative `Base`.
- `registry.py`: `Registry`, every query and update through the ORM; each write is one transaction (rolled back on error).
- `meta_game.py`: `MetaGame`, the table, its solution, win rates and worst cases; `nash.py`: the linear programs; `equilibrium.py`: `Equilibrium` (mixes, ratings, value); `mixes.py`: a main's opponent mix.
- `league.py`: `League`; `league_config.py`: `LeagueConfig`; `matches.py`: `play()`, the evaluation games; `match_result.py`: `MatchResult`; `paths.py`: checkpoint paths relative to `server/`, so a registry copied between machines still finds its networks; `standings.py`; `__main__.py`: the command line.
- **Tests:** `tests/rl/test_league.py`, with stand-ins for games and training (`tests/rl/league_fakes/`).

**Compute:** police training runs at the belief tracker's speed (P1), and so does Jack's whenever the police mix holds `heuristic` or a network. Each generation has four training runs (two mains, two exploiters), then the four snapshots play the population (about 20 players per side). `--no-exploiters` halves the training, back to plain PSRO-style mains.

**Missing decisions:** Jack doesn't yet choose where to kill: the murder spot is a random red spot and the Time of the Crime is random (`fsm/Hell.py`, G5), the women and wretched aren't modelled, and "kill or wait" is skipped. The network does see the result: `crime_scene_tonight` (both spots on night 3) and `crime_scene_earlier` per spot, and the night as a one-hot input every node receives. Choosing the murder spot is part of Jack's strategy (it starts the trail to his hideout), so it's a candidate for a later step.

##### What the first long run taught us
The first league (league `main`, 142 generations over ~2 days on `srv`) alternated sides, one learner per generation, against a PFSP-weighted mix of the other side's pool (weight `(1 − p)²` by Elo, plus a 20% uniform share), and kept a candidate if it out-rated its parent or beat the mix by 10 points more than a random learner. **What it showed** (20-game matches):

| | start | after ~140 generations |
|---|---|---|
| Jack network vs random police | 0–20% | 75–85% |
| Jack network vs heuristic police | 0% | 5–15% (`shortest_path`: 25%) |
| `evasive` Jack vs police network | 90% | 25–45% (vs heuristic: 10%) |

**Why it stalled:**
1. **Copies crowded out the strong opponents.** PFSP weights are per member; one `heuristic` against ten similar police networks got only 14% of Jack's training games.
2. **The hurdle accepted almost everything** (70/72 Jack, 63/71 police generations): a random Jack wins 0% against the mix, so Jack's pass mark was 10%.
3. **Most generations trained a fifth of their budget:** the hurdle was also the early stop, so 66 of 72 Jack and 49 of 71 police generations stopped after the first 10k of 50k decisions.
4. **Over half the new networks were copies:** a run's "best" checkpoint can be the untrained start (above), and it was in 32 of 71 Jack and 39 of 71 police generations.
5. **Elo misled:** the Jack networks topped the ratings by beating weak police networks. By Nash averaging over the same matches, the best Jack networks rate 36% against `evasive`'s 28%, and the best police networks tie `heuristic` at 64%. These networks (Jack g125, g127, g129, g139; police g138, g140, g142, the old equilibrium's members) are kept in `training/seeds/` as imports for the PSRO league.

#### R6.4 Evaluation and metrics
- **In the league:** each new snapshot plays a match *(default 20 whole games, fixed seeds per pairing)* against every member of the other side's population, scripted bots included; the meta-game table, the equilibrium and the ratings come from these (R6.3).
- **Yardstick:** every generation logs each main's win rate against every scripted bot of the other side (`yardstick/…`), comparable across generations whatever the population holds. If 20 games prove too noisy, a periodic longer match (e.g. 200 games) against the bots can be added.
- **Game outcomes** come from the env's `info`, never from reward sums.
- **TensorBoard** (`training/logs/tb/<run>`):
  - **Logged now:** Tianshou's train/test stats (returns, episode lengths), its update stats (actor, critic and entropy losses), and the learner's evaluation rate `eval/<metric>_rate` (win or arrest) against a random learner's `eval/random_<metric>_rate`.
  - **To add:** approx-KL, clip fraction, value explained variance, each reward component separately (R5).

#### R6.6 Curricula: a warm-up before the league (`training/curriculum/`, `make curriculum`)
**Why (user):** a main starting from random weights against strong opponents rarely wins, so the outcome reward almost never comes: league `mx`'s first Jack main ended its 50k-decision run at 0% against a police mix of mostly `heuristic`. Each side first learns its goal in easy games (Jack: heading home pays; the police: getting close to Jack pays), then faces ever harder bots. This is a warm-up, not the league: one network per side against fixed bots, no population, no Nash mix, no exploiters.

**A curriculum** is a ladder of stages (`Stage`: opponent, night or whole game, an optional fixed game, a pass mark, a budget). Each stage is a `train.run` that starts from the previous stage's network (the first from a new 3-layer network) and stops as soon as it passes or its budget is spent. The network moves on either way: a passed stage hands on the network that passed, an unpassed one the end of its run. The summary says which stages passed.

**Jack's stages** (`stages.py`):

| Stage | Games | Police | Passes at | Budget |
|---|---|---|---|---|
| `fixed-night` | one fixed setup (seed 3), night 1, replayed | random | 80% | 100k |
| `nights-random` | random setups, night 1 | random | 60% | 200k |
| `nights-heuristic` | random setups, night 1 | heuristic | 50% | 300k |
| `games-random` | whole games | random | 50% | 300k |
| `games-heuristic` | whole games | heuristic | 20% (`evasive`: ~17%) | 400k |

The stages against random police run without the belief tracker (P1), so they're fast.

**The police's stages** (the opponent is a Jack bot; random Jack never gets home, so the police would "win" without learning anything; police win rates of the scripted police measured on 40 games):

| Stage | Games | Jack | Random police | Heuristic | Passes at | Budget |
|---|---|---|---|---|---|---|
| `fixed-night` | one fixed setup (seed 3), night 1, replayed | shortest_path (heads straight home) | 10% | 25% | 60% | 100k |
| `nights-shortest` | random setups, night 1 | shortest_path | 12% | 25% | 25% | 200k |
| `games-shortest` | whole games | shortest_path | 25% | 95% | 70% | 300k |
| `games-evasive` | whole games | evasive | 38% | 88% | 70% | 400k |

A single night is hard for the police (they must arrest Jack in it); over whole games the hideout narrows night after night.

**Running:** `make curriculum CURRICULUM=<name>` trains Jack's ladder, then the police's, into `training/curricula/<name>/` (gitignored): each finished stage's network (`<side>/<stage>.pt`), the results `jack.pt` and `police.pt`, and `<side>-summary.txt`; a rerun skips the finished stages. With `CURRICULUM=<name>`, `make league` (and `league-tmux`, `remote-league`) runs or resumes the curriculum first, then starts both mains from its results (`--start-jack`, `--start-police`). Tests: `tests/rl/test_curriculum.py`.

#### R6.5 Code layout
- **`server/rl/`:**
  - `env.py`: the PettingZoo env.
  - `encoding.py`: R2.
  - `reward_config.py`, `potentials.py`, `shaping/` (one `Shaper` per shaping function): R5.
  - `policies/`: the `Policy` interface and every policy, scripted, trained, or a per-game mix (R6.2).
  - `side.py`, `outcome.py`: the shared enums `Side` (the two agents) and `Outcome` (how an episode ended).
  - `single_agent.py`: one side learns while a frozen opponent plays inside `step()`.
  - `networks/`: the networks, one class per file: `masked_actor.py`, `critic.py` (the flat MLP), `gnn/` (the graph networks: `graph_actor.py`, `graph_critic.py`, `graph_net.py`, `message_layer.py`, `adjacency.py`, R3), and `build.py` (`build(net, …)` makes either).
  - `checkpoints.py`: the checkpoint format (`save`, `loadActor`).
- **`server/training/`:**
  - `train.py`: the training step (`run()`), for any side and opponent; `make train` runs it by hand (R6.1).
  - `train_result.py`: `TrainResult`, what `run()` returns.
  - `league/`: the self-play league (R6.3, its code listed there).
  - `curriculum/`: curricula, the easy-to-hard ladders a side climbs before the league (R6.6).
  - `watch.py`: play one game on the pygame board with any mix of bots and checkpoints.
- **Env options:** `single_night` (R8), `rewards=RewardConfig(...)`, `police_belief` (P1), `render_mode="human"` (the pygame board), `reset(seed=…)`. The Time-of-the-Crime distribution becomes an option when a rung needs it.

### R7. Non-RL baselines and other approaches (later)
- **Information-set MCTS police:** sample Jack positions from the belief particles and plan by simulation. Often very strong in hidden-movement pursuit games.
  - **First benchmark** once the league produces strong police networks.
  - Possibly also a teacher for the police network (imitation).
- **Heuristic police** built on the README's path-count and min-cut tools.
- **R-NaD (DeepNash), ReBeL / Student of Games:** references only, relevant if self-play plateaus.

### R8. Episode = the whole game
- **Decision (user):** an episode is the whole 4-night game, and a night's end is just another step, so the AI learns that tonight's play matters later.
  - Jack's route on night 1 decides how much the hideout candidates shrink.
  - The police should value narrowing the hideout.
- The one-night episode (`single_night=True`, where escaping that night is a Jack win) is only for quick pipeline checks (J0, the one-night part of J1). **Measured:** a Jack trained on night 1 only (J1, 85% of nights against heuristic police) wins 0% of whole games against them and mostly runs out of moves on night 2, so real training must see all nights.
- Mid-game signals come from the R5 shaping. The long police horizon is handled by γ = 0.997.
- **Only if training is too slow later:** start some games at a later night by fast-forwarding the earlier nights with bots or the current policies.

### R9. Police coordination: one shared network, officer by officer
- CTDE exists for agents that can't share information while acting. The detectives consult openly and see everything (rulebook p. 16), so the police are one agent with a multi-part action.
- One network decides officer by officer, in fixed order 1 → 5, with one team reward. Each decision sees what the earlier officers just did (`moved_this_turn`, `searched_by_active`).
- **Action space:** acting jointly would mean ~13⁵ ≈ 360,000 choices per turn. In sequence it's ~13 per decision (at most 22, including staying put), and search/arrest at most 8. The output is a fixed 234 crossing scores plus the mask. This is the decomposition AlphaStar uses (Appendix B.2).
- **Optional later:** let the policy choose which officer acts next (the rules allow any order).

### R10. Deployment: play against the AI online (later)
- **Goal (user):** once training is done, run the server and client with Docker Compose so people can play against the AI online.
- **Current state:**
  - `docker-compose.yml` builds `server/` (`server/Dockerfile`, installs from `uv.lock`) and `client/`, plus redis.
  - The root `Dockerfile` (2021: Ubuntu + Python + Docker-in-Docker) is tracked in git but missing from this working copy. It's unused by compose. Leave it out of commits; `git restore Dockerfile` brings it back.
- **To do:**
  - Inference-only model loading (the trained policies without the training stack).
  - The AI plays a side through the same FSM command path the UI uses.
  - The client lets a human choose Jack or the police. The client must first be up to date with the rules (R12).
  - Production web server settings.

### R11. Legacy game code (server: done)
- **Background:** the game used to run on an older implementation: root-level `*State.py` state classes plus `NavTree.py` for the nav graph and candidates. The state machine in `server/fsm/` replaced it.
- **Removed:** the modules `AlarmWhistlesState.py`, `CluesAndSuspicionState.py`, `CorpseOnSideWalkState.py`, `GameState.py`, `GameStateType.py`, `NavTree.py` and `GameUtils.py`; the never-collected root tests `test_Game.py` and `test_NavTree.py`; `demo.py`; `Game.py`'s legacy methods and fields; `app.py`'s dead handlers (`candidate`, `start/move`, `place/kill`, `place/police`, `next/*`, `move/police/ai`, `future`); `JackTracker`'s old hideout belief (`BeliefTracker` has it).
- **Fixed on the way:** `getGameSate()` reports `gameOver` from the game's real status.
- **Kept:** the web server's live handlers (`newGame`, `gameState`, the boards, `move/jack`, `move/police`, `search`, `arrest`) and the human-player tools (`degree`, `path/shortest`, `path/simple`, `mincut`, `alley`). `tests/test_app.py` covers them through Flask-SocketIO's test client.
- **The client side** (the React client's dead states and buttons, and the current rules) moves to R12.

### R12. Clients and play modes
**Decision (user):** a client is a **playing assistant** next to a physical board, mirroring what happens there; online play comes later on the same foundation. Two clients share one server-side engine: the **pygame** window first (it grows from today's viewer into a full client with buttons), then the **web** client once the pygame one does what's wanted.

**Modes:**

| Mode | Who acts | Shown | The human |
|---|---|---|---|
| **Watch** | two policies (bots or networks) | everything, Jack's true position included (today's `make watch`) | watches, to check the policies behave as expected |
| **Assist the police** | the human plays the police; Jack is mirrored (played outside the tool) | public information only: the murder spot(s), Jack's move kinds (normal, coach, alley), clues, empty searches, failed arrests; the police belief on the board | enters the murder spot and each Jack move kind; on the police's turn picks a crossing per officer, then a search or an arrest, and enters the result (clue, nothing, arrest failed) |
| **Assist Jack** | the human plays Jack; the police are mirrored | the whole board: Jack's position and hideout, the officers as reported | enters each officer's move and each search or arrest; on Jack's turn picks the move (normal, coach, alley, declaring); the tool says what to answer to a search |

In both assist modes the tool keeps the state from what's entered, shows the legal options, and **suggests** a move from our trained policy for that side (the top moves and their probabilities). The human takes the suggestion with one click or plays their own.

**Seats:** each side has one.
- `policy`: a bot or network plays it (watch; later a human against our AI inside the tool).
- `human`: the person at the tool, with suggestions.
- `mirrored`: someone outside the tool; the human enters what they publicly do.
- `remote`: another person over the network (online play, later, R10).

**Engines:**
- **Watch and assist Jack:** the game FSM runs on the true state, because Jack's side knows everything. The mirrored police's moves are entered as commands; the FSM answers searches from Jack's real trail.
- **Assist the police:** Jack's position is unknown, so the FSM can't run. It needs a **public-information engine**: the officers, the public record and the belief tracker, with Jack's move kinds and each search result entered as input.
- **The setup is entered too:** for training, `Hell` draws the setup at random (the officers' starting crossings, the murder spot(s), the Time of the Crime). At a physical board these happen there, so the session takes them as input. The removed legacy states (`AlarmWhistlesState`, `CorpseOnSideWalkState`, `StartMoveState`) did that, but couldn't run any more; the session adds it on the state machine.
- **Highlights:** each phase marks its legal targets (`activeSpots`, `activeCrossings`, sent as `highlightedSpots` and `highlightedCrossings`), and clients draw them as the possible next actions; the suggestion comes on top.

**Work, one PR each, in order:**
1. **Play sessions** (server, no UI): **built**.
   - **The engine** (`fsm/GameOptions.py`): `setupEntered` makes each night wait for a `NightSetup` command (checked by `Hell.setupErrors`, including G7); `jackReported` keeps a mirrored Jack's position unknown: his turn takes `ReportJackMove` (normal, alley, coach as one report for both legs), `ReportJackEscape` or `ReportJackStuck`, and searches and arrests carry their result (`PoliceSearch.clue`, `PoliceArrest.arrested`). The same events follow, so the belief tracker, move track, tokens and nights are unchanged. The defaults are the training simulation: seeded games replay exactly as before.
   - **The sessions** (`server/play/`): `Session(jack seat, police seat, policies)` with the modes `Session.watch`, `Session.assistPolice`, `Session.assistJack`. `setupRules()` (allowed crossings, murder spots and count, whether the hideout is needed) and `setup(NightSetup)`; `options()` and `play(cmd)` for whoever acts (refused moves come back with a reason); `suggest(k)` (a network's top moves with probabilities, or a bot's pick); `step()`/`advance()` for policy seats. `PolicyView` lets policies read a session's game as they read the RL env; `play/labels.py` gives each command a readable label.
   - **Tests:** `tests/fsm/test_mirrored_board.py` (the engine) and `tests/play/test_session.py` (the three modes, suggestions, refusals, whole assisted games).
2. **The pygame client** (`ui/client/`, `make play`): **built**; to tune with the user before the web client.
   - **Use:** `make play MODE=watch JACK=… POLICE=…`; `make play MODE=police SUGGEST=<police policy>`; `make play MODE=jack SUGGEST=<Jack policy>` (a bot name or a checkpoint, e.g. `training/deploy/mx/police.pt`). Click the highlighted locations (cyan rings) on the board; the panel has everything else. The top suggestion has a gold ring; space plays it. Keys: space (play suggested; step a paused watch), p (pause), u (undo a setup choice), Esc (cancel a choice).
   - **Watch:** pause, step.
   - **Assist the police:** the setup (officers 1–5, the murder spot(s), the Time of the Crime); Jack's turn as report buttons (normal, alley, coach, moved and declared, can't move); your officers' moves and searches or arrests on the board, with the police policy's top three suggestions; "Clue found / Nothing" and "Caught Jack! / Nobody there" for each result. The board shows the police belief, not Jack.
   - **Assist Jack:** the setup with the hideout on night 1 (only you see it); your moves with the Jack policy's suggestions (a spot that allows several moves asks which); the police's moves and searches entered on the board, with "Tell them: a CLUE / nothing" after each search. The board shows Jack, his hideout and the police belief (where they probably think he is).
   - **Names and colours:** spots are named by their printed number (1–195), as on the web client; crossings have no number and are only picked and shown on the board ("Officer 1 moves"). Internal ids (`n254`) never show. Markers use one palette (`ui/palette.py`) of strong colours with dark or white outlines, readable on the brown and yellow map: violet rings for what you can click, a white ring with a rank number for each suggestion, crimson crime scenes, an emerald hideout, white clues, slate failed arrests; both panels show the legend. **Beliefs on demand:** the belief button (key `b`) cycles the police belief overlay: off, Jack's location, his hideout. Each spot's colour strength follows its probability (√(p / 30%): 30% and up opaque, 5% clearly visible, 1% faint, so an even spread stays faint), and the likeliest three show their percentage from 5% up (`ui/UIBelief.py`). `make watch` shows both beliefs this way.
   - **Code** (one class per file): `client.py` (`Client`: state, input, drawing, the loop), `client_panel.py`, `button.py`, `setup_draft.py` (`SetupDraft`), `turn_input.py` (`TurnInput`), `picking.py`. The board layers are the ones `make watch` uses. Tests: `tests/ui/test_client.py` drives it like a person (clicks on highlighted locations and buttons) under a headless display.
   - **Each night starts by mirroring the board's setup:** click the five officers' crossings in order (only the crossings the rules allow are highlighted: yellow on night 1, then G7); click the murder spot (two on night 3); pick the Time of the Crime (I–V); in assist-Jack, click the hideout once on night 1. "Undo last" until the setup is confirmed. There's no suggestion here: the policies don't make setup choices yet (R6.3, "Missing decisions").
3. **The web client** on the same sessions, through the socket API. The React client is brought up to the current rules: coach and alley moves; declaring escape; the search/clue/arrest flow (G2/G3); clues, empty searches, failed arrests, moves left and tokens on the board; and the legal actions of the side to move. Its dead parts go: the unreachable states (`StartMoveState.js`, `CorpseOnSideWalkState.js`, `AlarmWhistlesState.js`, entered on old state ids), the buttons calling removed handlers (`next/*`, `night/advance`), the Future tool (or rebuilt on `BeliefTracker`), `candidateSlice`, and `NightLegend.js`'s `coachLeft`/`alleyLeft`. Build check: `npm install`, then `npm run build`, then a full game through the UI.
4. **Later:** online play (`remote` seats, R10).

---

## 6. Order of work

| Step | Work | Items | State |
|------|------|-------|-------|
| 1 | Belief tracker (particle filter, hideout narrowing); NavTracker removed | B4, B5, B7 | **done** (`0750c7d`) |
| 2 | Env-correctness batch: uv/lockfile; pure legal-move queries; rulebook search/arrest; coach/alley/double event; 15 moves + random Time of the Crime; declare; police placement; flaky test; listener leak; simple speed-ups | S1, S2, S5, S8, S9, G2–G7, P1 | **done** (`2e8030c`…`814a3ba`) |
| 3 | PettingZoo AEC env: acting agent only, R2 observations/actions, R5 pluggable rewards with privileged critic inputs, real outcomes in `info`, single-night mode, seeding, step cap | B2, B3, B8, R2, R5, S4 (outcomes), S6 | **done** (`d6fea4a`) |
| 4 | Tianshou port, masked PPO, TensorBoard; R6 stage 0 | R1, B1, B6, R6.1 | **done**: stage 0 passed with the GNN per-node head (the flat MLP couldn't) |
| 5 | Scripted bots and the policy interface; a general training runner (`--init`); J1 as the last manual rung | R6.1, R6.2, R8 | **done**: J1 passed one night (85%); whole games go to the league |
| 6 | GNN with per-node policy head, separate actor/critic | R3 | **done, brought forward**: passes stage 0 (2 layers: 55% at ~20k decisions) |
| 7 | The first self-play league (sqlite registry via SQLAlchemy, PFSP opponent mix, hurdle, Elo, pruning, resume); replaces the manual ladder | R6.3, S4, R9 | **done** (`331c93e`) |
| 8 | The first long league run, on `srv` (rsync, tmux, remote targets) | R6.3 | **done**: the networks learned, but the design wasted most of the training (R6.3, "The first long run") |
| 9 | PSRO league: Nash meta-solver, Nash-averaging ratings, both sides per generation, full budgets, snapshots from the end of each run, imports, yardstick; 3-layer networks; police distance shaping and the critic's distance fields; shapers as classes | R5, R6.3, R6.4 | **done** |
| 10 | Mains and exploiters per side (AlphaStar roles) on the PSRO meta-game; worst-case deployment pick and `league-best`/`remote-best`; `--start-jack`/`--start-police`; `LEAGUE_ARGS` | R6.3 | **done** (league `mx`: Jack's main couldn't start, see R6.6) |
| 13 | A warm-up curriculum per side (easy games first), then the league from its results | R6.6 | **built**; running on `srv` (warm-up `warmup1`, league `mx2`) |
| 11 | Remove the legacy game code (server) | R11 | **done** |
| 12 | Clients: play sessions (server), then the pygame client, then the web client | R12 | play sessions and the pygame client **built**; tuning, then web |
| later | IS-MCTS police benchmark; deployment (Compose, play online) | R7, R10 | |

### How to run
From `server/`, or use the top-level shortcuts in brackets:

| Command | What it does |
|---|---|
| `make sync-train` | install the training dependencies (CPU torch, Tianshou, TensorBoard, SQLAlchemy) |
| `make test` [`make test-server`] | run the tests |
| `make train` | start TensorBoard in the background (skipped if it's already up), then train one rung (R6.1); knobs `SIDE` (jack/police), `OPPONENT` (a policy name or a checkpoint `.pt`), `EPISODE` (night/game), `METRIC` (win/arrest), `TARGET` / `PASS_AT`, `DECISIONS EPOCH ENVS EVAL`, `FIXED_SEED` (replay one game every episode, as a pipeline check), `INIT` (start from a checkpoint), `JACK_DISTANCE` (Jack's distance-shaping weight), `NET` (`gnn` default, `gat` or `mlp`), `LAYERS` (default 2), `HIDDEN` (default 64) |
| `make stage0` [`make train-stage0`] | J0: `make train` with Jack against random police, one night |
| `make league` | run the PSRO league (R6.3), forever by default; resumes after a crash; knobs `LEAGUE` (name, default `default`), `GENERATIONS` (0 = forever), `BUDGET` (decisions per best response), `EVAL_GAMES`, `ENVS`, `IMPORTS` (checkpoints that join a new league, space-separated), `NET` (the kind of every new network: `gnn` default, or `gat`), `LEAGUE_ARGS` (any other league option, e.g. `--start-jack <ckpt> --no-exploiters`; `python -m training.league --help`) |
| `make curriculum` | the warm-up (R6.6): Jack's curriculum, then the police's, `CURRICULUM=<name>`, `NET` (the new network's kind); resumes at the first unfinished stage. `make league … CURRICULUM=<name>` runs it first and starts both mains from it |
| `make league-status` | each side's members with rating, weight, worst case and role, best first, with checkpoint paths (for `make watch`), and the top deployment picks |
| `make league-best` | copy each side's deployment pick to `training/deploy/<LEAGUE>/` (`jack.pt`, `police.pt`, `pick.txt`) |
| `make showdown` | every league's deployment Jack against every league's deployment police (R3), `LEAGUES="<a> <b>"`, `GAMES` (per pair, default 400); the picks come from `make remote-best` / `make league-best`; the table goes to `training/logs/showdown-<leagues>.txt` |
| `make league-tmux` / `league-attach` / `league-stop` | run the league in a detached tmux session that survives logout (same knobs as `make league`); attach to it (detach: Ctrl-b d); stop it with Ctrl-C, after which `make league` or `league-tmux` resumes it |
| `make remote-push` / `remote-setup` [top level] | copy the code to the training machine (`REMOTE`, default `srv`; rsync, no git there) / install its training dependencies |
| `make remote-league` / `remote-status` / `remote-stop` [top level] | start or resume / show / stop league `LEAGUE` there, in tmux (same knobs as `make league`) |
| `make remote-best` [top level] | pick league `LEAGUE`'s deployment networks on the training machine and copy them to `server/training/deploy/<LEAGUE>/` |
| `make remote-pull` [top level] | copy the registries, checkpoints and TensorBoard logs back |
| `make tunnel` [top level] | forward the training machine's TensorBoard to http://localhost:6007 |
| `make tensorboard` / `make tensorboard-stop` | start / stop TensorBoard at http://localhost:6006 |
| `make play` | the pygame client (R12): `MODE=watch` (`JACK`, `POLICE`, `DELAY`), `MODE=police` or `MODE=jack` (assist at a physical board; `SUGGEST`: the policy that suggests your moves), `SEED` |
| `make watch` | play one game on the pygame board; knobs `JACK POLICE` (a bot name or a checkpoint `.pt`), `SEED`, `NIGHT=1` (night 1 only), `DELAY` (seconds after every action, Jack's and each officer's; default 0.6), `GREEDY=1` (trained policies take their most likely action instead of sampling) |
| `make help` | list the targets |

- **Runs and checkpoints:** each run has one name (`<side>-vs-<opponent>-<net>-<episode>[-fixedN]-<time>`, e.g. `jack-vs-heuristic-gnn2-night-…`) used for its TensorBoard folder `training/logs/tb/<run>/` and its checkpoint folder `training/checkpoints/<run>/`. That folder holds `best.pt` (best evaluation rate, saved whenever it improves) and `last.pt` (end of the run). A checkpoint stores the side, the network (`net`, `hidden`, `layers`), the actor and critic weights, and the run, the decision count, the evaluation rate (win or arrest) and the arguments (`rl/checkpoints.py`). `rl.policies.make(side, path)` plays one.
- A run stops on its own once it passes. Its evaluation counts real outcomes reported by the test envs (wins, arrests), not positive returns, so stronger shaping can't make a loss look like a win.
- Watching a run's best policy: `make watch JACK=training/checkpoints/<run>/best.pt NIGHT=1` (or `POLICE=…` for a police checkpoint). The window shows the board (Jack's true position, each officer in its own colour and number with a ring on the active one, the police's location belief in red and hideout belief in green, crime scenes, clues, empty searches and failed arrests). Next to it, an info panel shows the night, the phase (e.g. "Jack is on his hideout: declare?", "Clues: searching (no arrest now)"), the active player, Jack's moves and tokens left, tonight's counts, the result, and a running log of every move, search and arrest. The renderer reads the game's own events (`ui/UIEventLog.py`), so it works wherever the env renders (`WhitechapelEnv(render_mode="human")`). The console prints one line per Jack decision and the result.
- Logs (`training/logs/`) and checkpoints are gitignored.

**On the training machine** (`srv`, 4 cores / 8 threads, 14 GiB RAM, no GPU; LAN 192.168.10.72):
1. From this machine: `make remote-push` (the code, plus `training/seeds/`) and `make remote-setup` (uv and make come from `srv`'s package manager; uv lives in `~/.local/bin`, which the remote targets put on the PATH).
2. `make remote-league LEAGUE=<name> [IMPORTS="…"]`: the league runs in tmux there, and TensorBoard listens on the LAN at http://192.168.10.72:6006 (or `make tunnel`).
3. `make remote-status LEAGUE=<name>` for the standings; `make remote-best LEAGUE=<name>` to pull the two networks to deploy; `make remote-pull` for everything (registries, checkpoints, logs).
4. A reboot or crash: `make remote-league` again; the league resumes from its registry.

---

## Appendix A. The original review's measurements

The review drove the old FSM and `cust_env` adapters directly, without Ray, using the same per-step logic as the old `WhiteChapelEnv.step()`. It ran on random and shortest-path Jacks against random police (Python 3.11, networkx 3.2, pydantic 1.10). That code no longer exists on `dev`; the simulation script is in this file's git history.

| Run | Outcome | Notes |
|-----|---------|-------|
| random Jack ×30 | 23 out of moves, 7 arrested, 0 errors | never reached night 2; 188 env steps/game; 12.5 env steps per Jack move; police mask all-zero on 450/450 Jack turns; true-location belief = 0 on 228/450 Jack turns |
| shortest-path Jack ×30 | 2 Jack wins, 12 arrested, **16 crashes** (15 `NameError` in NavTracker, 1 `NodeNotFound`) | true-location belief = 0 on 87/326 Jack turns |
| random ×20, timing | 3,640 steps in 16 s | ~230 env steps/s on one core |

---

## Appendix B. Concepts and reading guide

Where the ideas in this document come from: the plain idea first, then the sources. ★ = start here.

### B.1 Graph neural networks (R3)
**Idea:** a neural network that works directly on a graph.
- Every node holds a vector of features. In each layer, every node collects its neighbours' vectors (a "message"), combines them with its own, and passes the result through a small network whose weights are **shared by all nodes**.
- After k layers, each node's vector summarises its k-hop neighbourhood. For us: after 2–3 layers, a crossing's vector "knows" the belief on the spots around it and where the nearest officers are.

**Why it fits:** the network gets the board's structure for free instead of learning from data that crossing #17 is next to spot #83. Shared weights mean a lesson learned in one corner of the map applies everywhere.

- ★ W. L. Hamilton, *Graph Representation Learning* (book, 2020; free PDF on the author's site), chapters 5–7: message passing.
- Gilmer et al., "Neural Message Passing for Quantum Chemistry", ICML 2017: the general message-passing framework.
- Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks", ICLR 2017 (GCN): the simplest widely used layer.
- Hamilton, Ying & Leskovec, "Inductive Representation Learning on Large Graphs", NeurIPS 2017 (GraphSAGE).
- Veličković et al., "Graph Attention Networks", ICLR 2018 (GAT): neighbours weighted by learned attention.
- Battaglia et al., "Relational inductive biases, deep learning, and graph networks", 2018: an overview of why structure helps.

### B.2 Per-node policy head (R3)
**The usual "flat" head:** the network ends in one big layer with an output per action, e.g. 234 outputs for "move to crossing 0…233". Each output has its own weights, so the network must learn about every crossing separately, with no idea which ones are neighbours.

**Per-node head:** the GNN already produces one vector per node. A small scorer, **the same few weights for every node**, turns each node's vector into one number: how good choosing this node is right now. Illegal nodes are masked out, and a softmax over the remaining scores gives the action probabilities.
- So a rule like "a crossing next to high-belief spots is a good place to move" is learned once and applies to every crossing.
- It's the graph version of AlphaZero's per-square policy outputs, and of **pointer networks**, which output a choice among their inputs.

Sources:
- ★ Vinyals, Fortunato & Jaitly, "Pointer Networks", NeurIPS 2015: choosing among input elements.
- ★ Khalil et al., "Learning Combinatorial Optimization Algorithms over Graphs", NeurIPS 2017: RL with a GNN that scores each node, then picks one. The closest in spirit to our police moves.
- Kool, van Hoof & Welling, "Attention, Learn to Solve Routing Problems!", ICLR 2019: an RL policy that picks the next node to visit.
- Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play", Science 2018 (AlphaZero): per-square policy outputs.
- Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 2019 (AlphaStar): pointer-style selection, multi-part actions decided one after another (like our officers, R9), and a league with a pool of past players (R6).

### B.3 Action masking (R1, R2)
**Idea:** set the scores of illegal actions to −∞ before the softmax, so they get probability 0 and no gradient.
- ★ Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 2022.

### B.4 PPO and its practical details (R1, B6)
- Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
- ★ Huang et al., "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track 2022: what actually makes PPO work.
- Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", NeurIPS 2022 (MAPPO): PPO with a centralised critic for teams.

### B.5 Asymmetric actor-critic (R5)
**Idea:** the critic exists only during training, so it may see hidden information (Jack's true location) to estimate values better. The actor, the part that plays, sees only what the player legitimately sees.
- ★ Pinto et al., "Asymmetric Actor Critic for Image-Based Robot Learning", RSS 2018.

### B.6 Reward shaping (R5)
**Idea:** extra rewards of the form γΦ(s') − Φ(s) speed up learning without changing which strategy is best.
- ★ Ng, Harada & Russell, "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping", ICML 1999.

### B.7 Particle filters and beliefs (B4, R4)
**Idea:** represent "where could Jack be" by many sampled hypotheses. Move them with a motion model, and drop or re-weight them as observations come in.
- ★ Thrun, Burgard & Fox, *Probabilistic Robotics* (2005), ch. 4: particle filters.
- Silver & Veness, "Monte-Carlo Planning in Large POMDPs", NeurIPS 2010 (POMCP): particle beliefs plus tree search.

### B.8 Self-play, leagues and opponent pools (R6)
- Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games", 2016 (NFSP).
- ★ Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning", NeurIPS 2017 (PSRO): the league's algorithm (R6.3).
- ★ Balduzzi et al., "Re-evaluating Evaluation", NeurIPS 2018: why Elo is inflated by copies and assumes transitivity; Nash averaging, the league's ratings.
- Bighashdel et al., "Policy Space Response Oracles: A Survey", 2024.
- McAleer et al., "Self-Play PSRO: Toward Optimal Populations in Two-Player Zero-Sum Games", ICLR 2024.
- Han et al., "TStarBot-X: An Open-Sourced and Comprehensive Study for Efficient League Training in StarCraft II Full Game", 2020: a league reimplementation and its costs.
- OpenSkill (Joshy, 2024): a fast, open TrueSkill-like rating system with uncertainty (`pip install openskill`).
- AlphaStar (B.2): league training, prioritised fictitious self-play.

### B.9 Episode boundaries (R8)
- Pardo et al., "Time Limits in Reinforcement Learning", ICML 2018: why truncation ≠ termination, and bootstrapping.

### B.10 Hidden-movement pursuit games (R7)
- ★ Nijssen & Winands, "Monte Carlo Tree Search for the Hide-and-Seek Game Scotland Yard", IEEE Trans. Computational Intelligence and AI in Games, 2012. *Scotland Yard* is a close cousin of Whitechapel: hidden movement, a team of pursuers, public clues.
