# Whitechapel RL review: findings and recommendations

A working document for going through the training problems over several sessions.

- **Started:** 2026-11-26
- **Code reviewed:** branch `rlib_mlp`, commit `d65e61d` ("fix test case"). **All work happens on branch `rl-review`.**
- **Scope:** `server/` game core (FSM, trackers, graph), `server/cust_env/`, `server/league/`, `server/rlib_train.py`. The older `server/ai/` (SB3 / older RLlib attempts) and the React client weren't reviewed in depth.

## Guiding principle

**The original game rules (`doc/Letters_From_whitechapel_rulebook.pdf`) are the reference** (user, 2026-11-27). Fix problems at their root by making the game follow the rules, not with workarounds.

## How to use this document

Each item has an ID (B = blocking bug, S = secondary issue, G = game-rule fidelity, P = performance, R = recommendation), so it can be referenced from a session or a commit ("fixes B4").

**Confidence**, so you can see what still needs confirming:

- **Verified**: reproduced by running the game logic (see [Appendix A](#appendix-a-how-the-numbers-were-produced)).
- **Read**: found by reading the code. Very likely right, but not executed.
- **Likely**: depends on library behaviour I couldn't run here (RLlib isn't installed). Needs confirming.

**Status:** `open` · `discussing` · `agreed` · `disputed` · `fixed` · `wontfix` · `later` · `resolved by <item>`. Every item starts `open`. Put your clarifications in the *Notes* line of each item.

### Status board

| ID | Title | Confidence | Status |
|----|-------|------------|--------|
| B1 | League round trains 1 iteration from fresh weights | Read / Likely | agreed (resolved by R1 port) |
| B2 | Police reward is always 0 | Read | fixed (new env, zero-sum ±1) |
| B3 | Both agents observed every step | Verified | fixed (AEC env) |
| B4 | Jack-location belief is wrong (0 at true location ~51% of turns) | Verified | fixed (particle filter, `0750c7d`) |
| B5 | Env crashes from night 2 onward | Verified | fixed |
| B6 | LSTM `max_seq_len=2`, 5-dim encoder bottleneck, `lr=1e-5` | Read | agreed (MLP sanity → GNN, at port) |
| B7 | Hideout belief ignores end-of-night evidence (no cross-night intersection) | Read | fixed (`0750c7d`) |
| B8 | Jack's observation lacks public info (clues, empty searches, failed arrests) | Read | fixed (new env) |
| S1 | Game ends inside observation (side effect in `getAvailableCommands`) | Read | fixed |
| S2 | Operator-precedence bug in `CluesAndSuspicion.processCmd` | Read | fixed |
| S3 | Empty police mask can hang the game; no truncation | Read | not reachable (staying put already legal) |
| S4 | Win-rate and Elo bookkeeping are meaningless | Read | agreed (league rebuilt in port, design kept) |
| S5 | Ray unpinned; code uses removed RLlib APIs | Read | fixed (uv + lockfile, Py 3.11) |
| S6 | Env tests disagree with the env | Read | fixed (`tests/rl/test_env.py`) |
| S7 | Jack reward shaping isn't potential-based | Read | resolved by R5 |
| S8 | `test_round_jackLose` is flaky (unseeded random Jack) | Verified | fixed |
| S9 | `HuntingTheMonster` listener leak (one more listener per round) | Verified | fixed |
| G1 | Police can't stay put (rulebook: 0, 1 or 2 crossings) | ~~Read~~ wrong | not a bug (self-loops already allow it) |
| G2 | Search order is fixed and doesn't stop at the first clue | Read | fixed |
| G3 | An officer can search and then arrest in the same turn | Read | fixed |
| G4 | Coach/alley moves missing; token counts differ from the rulebook | Read | fixed |
| G5 | Jack may get 16 moves per night instead of 15 | Verified | fixed |
| G6 | Declaring escape is optional (rulebook); code ends the night automatically | Read | fixed |
| G7 | Later-night police placement can put two officers on one crossing | Read | fixed |
| P1 | Env is too slow for RL (~385 env steps/s per core) | Verified | fixed (~2× faster; parallel envs at step 4) |
| R1 | Training stack: PettingZoo AEC env + Tianshou (masking critical), masked PPO first | — | agreed |
| R2 | Observation and action spec for both sides | — | done (`rl/encoding.py`) |
| R3 | GNN: board graph, per-node policy head, separate actor/critic, plain PyTorch | — | agreed |
| R4 | Belief tracking (particle filter) | — | done (see B4/B7) |
| R5 | Rewards: pluggable, potential-based, privileged (log-belief at truth), asymmetric critic | — | env side done (`rl/rewards.py`); critic at step 4 |
| R6 | Training sequence: stages 0–3, scripted bots, self-play league, evaluation (implementation spec) | — | agreed |
| R7 | Search-based police (IS-MCTS) benchmark; game-theory methods as references | — | later |
| R8 | Episode = whole game; one night only for the stage-0 sanity check | — | agreed |
| R9 | Police coordination: one shared network acting in sequence, no CTDE needed | — | agreed |
| R10 | Deployment: Docker Compose server + client, play against the AI online | — | later |

Section 0 (system understanding): **agreed** 2026-11-27.

---

## 0. My understanding of the system (please correct)

*Describes the system as reviewed (`d65e61d`). Later decisions change parts of it (e.g. G5: Jack actually got 16 moves; NavTracker was replaced in B4).*

- **Game:** *Letters from Whitechapel*, modelled as a state machine. Per night: `LevelN` → `Hell` (automated setup: Jack's hideout, kill spot, police placement) → loop of `EscapeTheNight` (one Jack move) → `HuntingTheMonster` (5 officers move, one after another) → `CluesAndSuspicion` (each officer searches or arrests on adjacent spots). The game runs for 4 nights (0–3). Jack has 15 moves per night (`MoveTracker` 4 → 19). Jack wins by reaching the hideout on the last night, and loses on arrest or when he runs out of moves.
- **State** lives in trackers (`TrackingFacade`), which update from events (`pymitter`). The board is a graphml with three views: `gBoard` (full), `gJack` (spot to spot), `gPolice` (crossing to crossing, with 2-step edges).
- **RL env:** `WhiteChapelEnv`, an RLlib `MultiAgentEnv` with two policies.
  - `jack` sees everything: its location, its goal, all 5 police.
  - `police` is one policy acting for officers 1–5 in turn. It sees a belief over Jack's location (`NavTracker.calcBelief`) and over his hideout, plus `activeMember` and `activeSpot`.
  - Actions: Jack has `noop | move-to-spot` (196). Police have `noop | search | arrest | move-to-crossing` (3 + crossings). Both use action masks.
- **Model:** PPO in RLlib's RLModule API. Embeddings or linear layers per feature, concatenated, then a 512-unit LSTM, then MLP policy and value heads, with action masking.
- **Training:** `LeagueTrainer` picks a side at random, trains it against a frozen opponent from `ModelBank`, saves to the bank when win rate > 0.6, re-scores with Elo and prunes the weakest.
- **Goal (README):** primarily a strong police AI (tools for human players, then learned policies), with Jack as the adversary for self-play.

**Status:** agreed (2026-11-27)

Notes (user, 2026-11-27):
1. **Random setup is intentional.** In the real game Jack picks his targets and the police order is set, but the two networks (Jack, police) should play well whatever the setup, so setup is automated and randomised. The police need a **hideout belief that narrows across nights**: when Jack reaches his hideout, the set of possible Jack locations at that moment contains the hideout. Intersecting those sets night after night (e.g. 50 candidates after night 1, 20 after night 2, 10 in the intersection) should close in on the hideout. If no feature captures this, we need to model it. → The FSM path doesn't do this; see **B7**.
2. **Structure confirmed:** 4 nights × 15 moves, same hideout all game. The plan was to train one night at a time with a state containing night, location belief and hideout belief (the intersection). Unsure whether that's a valid simplification. → See **R8**.
3. **Turn order confirmed**; check the search/arrest details against the rulebook. → Done, see **G2/G3** (one action per officer: search *or* arrest, never both). Jack sees police moves but can only act on his turn. That's fine as long as he's only asked to act on his turn (**B3**).
4. **Police are individuals that must coordinate** (cover area, corner Jack). Ideally one network, not five; officers see each other's positions. CTDE was considered, but the code is primitive here. → See **R9**.
5. **Information split confirmed.** There are two networks: Jack (escape/evade to the hideout across all nights) and police (spread out, search, arrest). Jack sees everything; police see partial state plus the belief. *Clarification:* "the network doesn't learn the belief" meant the **police network**. The engine computes the belief and feeds it in, rather than the police network inferring it from raw history (R3 option B).
6. **Training loop is a first idea, open to suggestions.** Plan: play k games where Jack learns, then k where police learn. Worry: if both learn at once, self-play may collapse against a moving target. Sampling from previous generations should help against overfitting and forgetting. → See **R6**.

---

## 1. Blocking bugs

Any one of these is enough to explain "the model never learns", whatever the network.

### B1. Each league round trains for 1 iteration, from fresh weights
- **Where:** `server/league/RLibTrainer.py:101-125`, `server/league/SelfPlayCallback.py:39,56,74`
- **What:**
  1. `stop = {"training_iteration": 1}`. With RLlib's default `train_batch_size` (~4000 env steps, and ~190 env steps per game, see B3), a round is about 20 games.
  2. Line 106, `algo = config.build().train()`, builds and trains a *second* algorithm whose result is thrown away. That doubles the cost and does nothing useful.
  3. Every round builds a new algorithm with random weights. Learning can only carry over through the model bank (win rate > 0.6), which a policy trained for 1 iteration from scratch will rarely reach.
  4. **Likely:** with `_enable_learner_api=True`, the weights being trained live in the Learner, not in `algorithm.get_policy(p).model`. `load_state_dict` on the policy model (preloading a trainable player, or sampling an opponent) would then be overwritten at the next Learner → worker weight sync, and `state_dict()` there may not be the learner's latest weights. So preloading and opponent sampling may be no-ops.
- **Confidence:** items 1–3 Read; item 4 Likely (needs checking on the exact Ray version used).
- **Suggested fix:** train each round until a criterion is met (win rate vs the frozen opponent, or N iterations), restore from a checkpoint instead of starting fresh, and move weights through the Learner API (or leave RLlib, see R1).
- **Status:** agreed: don't patch in RLlib; resolved by the R1 port. The new training loop must continue from the previous weights and train each phase until a criterion is met.
- **Notes:** 2026-11-27: the user agreed to move away from RLlib if needed, but wants an existing library, not hand-written PPO (R1 updated).

### B2. The police reward is always 0
- **Where:** `server/cust_env/WhiteChapelEnv.py:211`, which returns `{"jack": r, "police": 0}`.
- **What:** the police policy gets no learning signal at all. The tests expect a zero-sum ±5 (`tests/cust_env/test_WhiteChapelEnv.py:49-50, 64-65, 81-82`), so this looks like a regression.
- **Confidence:** Read
- **Suggested fix:** zero-sum terminal reward (`police = -jack` for the outcome), plus separate potential-based shaping for police (see R5).
- **Status:** agreed (2026-11-27)
- **Notes (user, 2026-11-27):** definitely a bug; police need a learning signal. Zero-sum is the starting point: Jack reaching the hideout on a night is a loss for police that night, and Jack surviving all nights ends the game with police losing. In-between rewards are to be decided under R5, staying open to trying different ideas later. **Decision:** game outcome ±1 zero-sum. Per-night outcomes are signals in the middle of the game, so they belong to R5 shaping, not to the terminal reward (episodes are whole games, R8).

### B3. Both agents get an observation on every step
- **Where:** `server/cust_env/WhiteChapelEnv.py:181-184` (`obs()` returns `jack` and `police` every step), `:86-91` (police mask).
- **What:** in RLlib, an agent that gets an observation is expected to act on the next step. Only the active agent's action is applied.
  - Jack's trajectory is padded with forced-`noop` steps during every police phase. Measured: **12.5 env steps per Jack move**.
  - With γ=0.99 (default), rewards are discounted per *env step*, so the horizon is effectively ~100 env steps, about 8 Jack moves. A night is 15 moves (~190 env steps), so end-of-night and end-of-game rewards barely reach early decisions.
  - The police mask is built with `getAvailableCommands(activeActor)`. On Jack's turn that returns Jack's commands, which `PoliceAdapter.commandsToMask` ignores, so the mask is **all zeros on 100% of Jack turns** (measured). All logits become `FLOAT_MIN`, sampling is uniform, and those samples go into the police training batch as noise.
  - `test_reset` / `test_step` assert `len(obs) == 1`, so the original design was "observe only the acting agent".
- **Confidence:** Verified
- **Suggested fix:** return an observation only for the agent who acts next. RLlib accumulates an agent's rewards between its own observations. Alternatively use the PettingZoo AEC API (R1), which is built for turn-based games.
- **Status:** agreed (2026-11-27): resolved by the R1 port (AEC asks an agent to act only on its turn).
- **Notes:** discussing this raised B8 (what Jack should see when his turn comes).

### B4. The Jack-location belief is wrong
- **Where:** `server/components/track/NavTracker.py` (whole class; key lines 43-48, 94-98, 110-142)
- **What:** this belief is the police's most important feature, and it's unreliable.
  - **Measured:** the true Jack location had **belief = 0 on 228 of 450 Jack turns (51%)** in random games.
  - The nav graph is a single `DiGraph` with one node per spot, so it merges different time steps. `onJackMoved` only extends from frontier nodes (`out_degree == 0`). A spot that was reached earlier and already extended can never be a "current" position again, even though Jack can be there at step *k* by another path. Interior nodes (Jack's possible positions at earlier steps) still get probability mass.
  - `extendTo` refuses edges into start nodes, so Jack can never come back through the kill spot.
  - `calcBelief` = softmax(shortest-path distance from the kill). That isn't a probability of anything. It just makes far nodes exponentially more likely (distance 10 vs 5 → ×148).
  - `onEmptyFound` / `onClueFound` prune the merged graph, which compounds the errors.
  - The graph is never reset between nights (see B5).
- **Confidence:** Verified (the 51% figure); the causes are Read.
- **Suggested fix:** R4 (particle filter, or exact set tracking). Add a test invariant: **P(true location) > 0 on every turn**, plus a calibration check (average belief at the true location should be clearly above uniform).
- **Status:** fixed (2026-11-27, approved by the user)
- **Notes (user, 2026-11-27):** agreed to the particle-filter approach; NavTracker was a very poor estimate. Its idea (from each start, add edges to the moves Jack could have made given the police) is kept inside the filter's move step.
- **Done (2026-11-27):** new `server/components/track/BeliefTracker.py` (police beliefs from public info only), wired through `TrackingFacade` (`getJackLocBelief`, `getJackGoalBelief`) and used by `WhiteChapelEnv`, the pygame UI and the React client. **NavTracker was removed** (user, 2026-11-27: one component for consistency). The client's nav-graph view now comes from `BeliefTracker.navGraph()`: the paths the surviving particles took tonight (nodes carry the location belief, edges the share of particles that made that move). Same JSON format, so no client change.
  - Each particle carries: current spot, spots visited tonight, a hideout hypothesis, and its path log-likelihood under every hideout. Moves are legal (police block crossings) and biased toward the hypothesis (`goalBias=2`).
  - Filters: empty search = not visited *so far* (Jack may still go there later; getting this wrong was a bug during development); clue = visited so far; failed arrest = not here now. New `ArrestFailed` event emitted by `CluesAndSuspicion`.
  - Guarantee: a 2% share of uniform belief over an exact superset of possible spots, so the truth never gets probability 0. Depletion falls back to replaying the night with 10× particles.
  - Event-ordering trap: a night transition happens *inside* the `JackMoved` dispatch, so belief trackers must register before `JackTracker` (comment in `TrackingFacade`).
  - Tests: `server/tests/components/track/test_BeliefTracker.py` (13 unit tests incl. the nav graph and game-state serialisation, plus a full-game invariant test across night boundaries). 14/14 pass. The old `test_NavTracker.py` was removed with NavTracker.
- **Measured** (random police; old NavTracker in brackets):

  | Jack | turns | true loc P = 0 | mean P at true loc | uniform over possible spots |
  |---|---|---|---|---|
  | random ×30 | 446 | **0%** [51%] | 0.105 | 0.092 |
  | greedy ×40 | 663 | **0%** [crashed] | 0.387 | 0.243 |

- **Known limits / follow-ups:**
  - The belief is only as good as the assumed Jack motion model. `goalBias` was tuned against a greedy test Jack (1 → 3 moves the true hideout from ~34th to ~6th place); 2 was chosen to avoid overfitting that test Jack. Against a random Jack all values stay only slightly above uniform. **Principled next step:** in self-play, drive the particles with the current Jack policy (belief under the opponent's actual strategy).
  - Cost: ~385 env steps/s in simulation after removing NavTracker (was ~230 with NavTracker alone). Belief updates are vectorised; P1 covers the rest.
  - **User note (2026-11-27):** agreed that Jack's motion model belongs in self-play, but Jack is necessarily greedy to some degree: he must reach the hideout before the moves run out. The model already has both parts: a **deadline term** (moves that leave the hideout unreachable in the remaining moves get weight 0.05) and a **goal bias** (2.0). Self-play can later fit how purposeful Jack really is; the deadline term stays because the rules force it.

### B5. The env crashes from night 2 onward
- **Where:** `server/components/track/NavTracker.py:119`, `:57`, `:34-35`
- **What:**
  - `calcDist` references `jackLoc_belief`, which isn't defined in that function. It's hit whenever the nav graph has more than one start node (in-degree 0), which happens once a new night adds a new kill while the old night's graph is still there (`reset()` only runs in `__init__`).
  - `onClueFound` calls `nx.has_path(self.nav, clue.id, v)` when the clue node may already have been pruned from `nav`, which raises `NodeNotFound`.
  - **Measured with a greedy Jack (shortest path to hideout):** 15/30 games raised `NameError`, 1/30 raised `NodeNotFound`. A random Jack never finished night 1 (0/30), which is why this stays hidden during early training. **Training will crash as soon as Jack starts to improve.**
- **Confidence:** Verified
- **Suggested fix:** reset nav tracking on `NightAdvanced`. The B4 rewrite replaces this code anyway.
- **Status:** fixed (2026-11-27)
- **Notes:** the crashing code (NavTracker) is gone; the belief and the nav-graph view come from `BeliefTracker`. Simulated games now cross all nights without errors (0 errors in 70 games; greedy Jack wins 22/40 against random police).

### B6. Model and hyperparameters
- **Where:** `server/league/RLibTrainer.py:68-69`, `server/cust_env/net/police/PoliceEncoder.py:45-57`, `server/cust_env/net/jack/JackEncoder.py`
- **What:**
  - `max_seq_len=2`: the LSTM is trained on 2-step windows, so it effectively has no memory. With B3, those 2 steps are usually no-ops.
  - An LSTM isn't needed here anyway. Jack sees everything, so his state is Markov. For police, a correct belief (B4) already summarises all past observations. A recurrent layer only makes sense if you want the network to *learn* the belief from raw history (see R3, option B).
  - `PoliceEncoder` maps the 195-dim belief to **5** numbers, the hideout belief to 5, and each officer's 234-way location to 5. That's 55 dims in total, which can't represent "which crossings are next to the high-belief spots". The action head then has to map a 512-dim vector to 234 crossing indices with no notion of the board's layout.
  - Jack's encoder (separate 16-dim embeddings per police slot, by node index) also has no notion of the board's layout. It has to learn adjacency from scratch through index embeddings.
  - `lr=1e-5` is ~30× below the usual PPO starting point (3e-4).
- **Confidence:** Read
- **Suggested fix:** for a first sanity check, an MLP on full-width inputs with lr 3e-4. Then the GNN in R3.
- **Status:** agreed (2026-11-27); applied during the R1 port
- **Notes (user, 2026-11-27):** agreed on the direction. The LSTM had some value for learning how a game unfolds, but the GNN is the more modern approach and should be tried soon, once the pipeline and game dynamics are confirmed working.
- **Decision:**
  - No LSTM in the first version; learning rate 3e-4.
  - First model: a plain feed-forward network, as a sanity check that the new pipeline learns.
  - Then the GNN (R3) soon after.
  - Both sides' observations are now complete each turn (Jack: full board + public search marks; police: particle belief + the same marks), so memory isn't required.
- **Framework independence:** networks are plain PyTorch modules (observation in, mask applied inside, logits + value out). Only a thin adapter is library-specific (Tianshou takes arbitrary modules as actor/critic).
- **Possible return of recurrence later:** noticing an opponent's tendencies within a game (e.g. a Jack who loops back) isn't captured by belief + night/move. A reason to revisit recurrence (R3 option B, recurrent PPO) after PPO's limits are reached.

### B7. The hideout belief ignores end-of-night evidence
- **Where:** `server/components/track/JackTracker.py:81-98`, `server/cust_env/WhiteChapelEnv.py:99-101`
- **What:** `jackGoal_belief` starts uniform over all unmarked spots, and the only update is zeroing each night's kill spot (`excludeFromHideoutBelief`, called from `onJackPlaced`). When Jack reaches his hideout and the night ends, nothing narrows the hideout candidates to "where Jack could have been at that moment". The night-over-night intersection exists only in the **old** `Game.py:148-156` / `NavTree.py` path, which the FSM/env doesn't use. So the police's `jackGoalBelief` input carries almost no information, and the main cross-night signal the user described (section 0, note 1) is missing.
- **Caution:** a hard intersection is only safe if the location belief never excludes the true location. With the current belief (B4, true location at 0 on ~51% of turns) the true hideout would often be removed and stay removed for the rest of the game. Fix B4 first, or keep the hideout belief soft: posterior ∝ prior × P(Jack at h at night end), with a small floor.
- **Suggested fix:** on night end, update `hideout_belief(h) ∝ hideout_belief(h) · P_end_of_night(h)`, using the R4 belief. With particles this is exact: count the particles that end at each spot.
- **Confidence:** Read
- **Status:** fixed (2026-11-27, approved by the user)
- **Notes:** implemented in `BeliefTracker.onJackArrivedHideout`. At night end every particle on spot X (and not there earlier) counts as evidence for "hideout = X", importance-weighted by how likely its path was if X were the hideout. That's multiplied into the previous belief, giving a soft intersection across nights. Floor: 1% of the mass spread over spots in the exact support (where Jack stands), so the true hideout always keeps P > 0.
  - Measured (greedy Jack ×40, 111 night ends): true hideout mean P = 0.21 and on average ~20 spots rank above it, from ~187 candidates. It gets < 0.1% in 14/111 night ends (with 5,000 particles: 3/111). Quality depends on the motion model (see B4 follow-ups).

### B8. Jack's observation is missing the public information
- **Where:** `server/cust_env/WhiteChapelEnv.py:53-84` (`observeJack`), `server/cust_env/adapter/JackAdapter.py:23-45`
- **What:** Jack sees only night, move, his location, his hideout and the 5 police positions. He doesn't see what the police **know**: revealed clues, spots searched and found empty, or failed arrests. Jack's information about the true state is complete, but these public results are part of the board a Jack player sees and reacts to (e.g. not walking back past a revealed clue trail).
- **Decision (user, 2026-11-27):** Jack's observation = what a Jack player actually sees: the board, his location, the police locations, previous searches and their results (clues / empty), failed arrests, the current night and the current move. Jack does **not** model what the police think, so no police-belief inputs.
- **Fits with:** the GNN node features (R3): clue / searched-empty / failed-arrest flags per spot.
- **Status:** agreed
- **Notes (user, 2026-11-27):** Jack doesn't need a belief about his own location or hideout; he knows them. He also doesn't reason about what the police think. The earlier suggestion of giving Jack the police's belief was dropped.

---

## 2. Secondary issues

### S1. The game ends inside the observation code
- **Where:** `server/fsm/EscapeTheNight.py:56-58`
- **What:** `getAvailableCommands` emits `JackHasNoValidMoves` when Jack has no moves. It's called while building observations (`WhiteChapelEnv.observeJack`) and from `onEntry`. The game switches to `GameEndState` during `obs()`, after `rewards()` has already run, so `done` is reported one step late, after an extra dummy step. Querying for legal moves shouldn't change game state.
- **Suggested fix:** make `getAvailableCommands` side-effect free, and check for "no legal moves" explicitly in the state's `onEntry` / after the transition.
- **Status:** fixed (2026-11-27, step 2 commit 2). `getAvailableCommands` is a pure query; `EscapeTheNight.onEntry` ends the game if Jack starts his turn with no legal move. Tests in `tests/fsm/test_EscapeTheNight.py`.
- **Notes:** the check moves to `EscapeTheNight.onEntry` (start of Jack's turn), so the game ends on the correct step.

### S2. Operator-precedence bug in `CluesAndSuspicion.processCmd`
- **Where:** `server/fsm/CluesAndSuspicion.py:88-91`
- **What:** `isinstance(cmd, Noop) or (isinstance(cmd, PoliceSearch) or isinstance(cmd, PoliceArrest) and cmd.at.id in [...])` parses as `Noop or Search or (Arrest and valid)`, so a `PoliceSearch` on any spot is accepted without validation. The mask currently hides this, but the server/UI path doesn't go through the mask.
- **Status:** fixed (2026-11-27, step 2 commit 2), via the G2/G3 rewrite: every command is checked against the legal list. Test: a search on a non-adjacent spot is rejected.
- **Notes:**

### S3. An empty police mask can hang the game; there's no truncation
- **Where:** `server/components/track/plan/MovementPlanner.py:19-25`, `server/cust_env/WhiteChapelEnv.py:218-221`
- **What:** if every adjacent crossing of the active officer is occupied, the legal move list is empty, so the mask is all zeros. Any action is rejected, the same officer stays active, and the game never moves on. `truncations` is always `False`, so nothing would end such an episode. Fixing G1 (allowing a 0-crossing move) removes the root cause. ~~Add a max-step truncation regardless.~~ (superseded by the decision below)
- **Status:** not reachable (2026-11-27). Officers can already stay put (see the G1 correction), so an officer always has a legal move and the hang can't happen. The bug-detector step cap moves to the AEC env (step 3), where env steps are counted.
- **Notes (user, 2026-11-27):** follow the original rules; fix the root cause. **Decision:** no truncation workaround. With correct rules a game always ends (at most ~1,600 env steps). As a bug detector only, the env raises an error if a game exceeds 3,000 steps, the same policy as illegal actions (fail loudly, never silently).

### S4. Win-rate and Elo bookkeeping are meaningless
- **Where:** `server/league/Match.py:52`, `server/league/SelfPlayCallback.py:27-34`, `server/league/LeagueTrainer.py:78-79`
- **What:**
  - `Match.play()` returns a coin flip, so Elo ratings and population pruning are random.
  - "Win rate" compares episode reward sums between the two policies. With police reward = 0 (B2), Jack "wins" whenever his shaped reward is positive, which has nothing to do with the game result.
  - `samplePreTrained` takes a softmax over raw Elo (~1000): `np.exp(1000)` overflows to `inf`, so the probabilities are NaN.
- **Suggested fix:** record the real result (`GameStatus`) in `infos` and compute win rate from that. Play real evaluation matches. Sample opponents with a temperature-scaled softmax over Elo.
- **Status:** agreed (2026-11-27). The league is rebuilt in the R1 port with these fixes.
- **Notes (user, 2026-11-27):** this part was weakly implemented, but the core design was the right goal: a pool of past versions, Elo ratings, pruning the weakest. **Keep that design**; fix the bookkeeping (real outcomes in `info`, real evaluation matches, overflow-safe Elo-based sampling).

### S5. Ray isn't pinned; the code uses removed RLlib APIs
- **Where:** `server/environment.yml`, `server/cust_env/net/**`, `server/league/RLibTrainer.py`
- **What:** `ray[rllib]` is unpinned. The code uses Ray 2.7–2.9-era APIs (`_enable_rl_module_api`, `_enable_learner_api`, `SingleAgentRLModuleSpec`, `MultiAgentRLModuleSpec`, `check_input_specs`, `PPOTorchPolicy` alongside RLModules) that have since been removed or renamed, so it won't run on a current install. `server/venv` is empty (Python 3.14, no packages), and `requirements.txt` doesn't list ray, torch, gymnasium or pymitter.
- **Status:** fixed (2026-11-27, step 2 commit 1)
- **Done:**
  - `server/pyproject.toml` + `server/uv.lock` + `server/.python-version` (3.11).
  - Resolved: networkx 3.6.1, numpy 1.26.4, pydantic 1.10.27, pymitter 1.1.3, flask 3.1.3, flask-socketio 5.7.2, torch 2.15.0, **tianshou 2.0.1** (a new major version: check its API at step 4, not the 1.x docs), pettingzoo 1.27.0, gymnasium 1.4.0.
  - Usage: `cd server && uv sync` (core + dev), add `--group server|train|ui` as needed; `uv run pytest`.
  - All 38 tests pass in the pinned env. The server app and the pygame UI import fine.
  - `server/Dockerfile` now installs from the lockfile with uv (venv in `/opt/venv`, since compose mounts `./server` over `/app`); the image builds and imports the game + server packages.
  - Makefile targets use uv.
  - Removed: root and server `requirements.txt`, `server/environment.yml`.
- **Decision (user agreed, "uv is the way to go"):** uv + `server/pyproject.toml` + committed `uv.lock`, **Python 3.11**.
  - Dependency groups: **core** (networkx, pymitter, pydantic<2, numpy), **server** (flask, flask-socketio, eventlet, gunicorn, redis), **train** (torch, tianshou, pettingzoo, gymnasium), **ui** (pygame), **dev** (pytest).
  - Remove `environment.yml` and the old `requirements.txt`. Docker (R10) installs from the lockfile.
  - Pydantic stays < 2 for now; v2 migration is optional later.
  - Verified working core versions (scratch env): Python 3.11, networkx 3.2.1, pydantic 1.10, numpy 1.x, pymitter 1.1.3, gymnasium 0.28.1.

### S6. The env tests disagree with the env
- **Where:** `server/tests/cust_env/test_WhiteChapelEnv.py`
- **What:** the tests expect one observation per step, police reward ±5, and Jack win reward 5. The env gives two observations, police 0, and Jack win 10. Either the tests or the env drifted. The tests describe the better design.
- **Status:** agreed (2026-11-27) · **Notes:** keep the tests' intent and rewrite them for the new AEC env: only the acting agent observes; every observation has a correct action mask; zero-sum ±1 outcome; correct ending step for arrest, out-of-moves and Jack win; illegal actions raise. The old tests are removed with the RLlib env.

### S7. Jack's reward shaping isn't potential-based
- **Where:** `server/cust_env/WhiteChapelEnv.py:187-211`
- **What:** on each move Jack gets `-dist_to_goal / 12` (a per-step cost, not a difference of potentials), plus `+3*night` on finishing a night, +10 for a win and -5 for a loss. Arbitrary shaping can change which strategy is optimal. For example, the +3·night bonus can outweigh the win/loss gap, and the -dist term rewards the shortest path even when evasion is better. The police side has no shaping at all.
- **Suggested fix:** R5.
- **Status:** resolved by R5 (2026-11-27) · **Notes:** the agreed R5 reward design (zero-sum ±1, potential-based shaping, pluggable components) replaces this shaping.

### S8. `test_round_jackLose` is flaky
- **Where:** `server/tests/test_Game.py:23`
- **What:** it plays random, unseeded Jack moves and asserts the state sequence. When the random Jack happens to reach his hideout, the asserts fail. Same failure rate before and after the B4 changes (3/20 vs 2/20 runs).
- **Suggested fix:** seed it, or pick Jack moves that avoid the hideout.
- **Status:** fixed (2026-11-27, step 2 commit 2). `tests/test_Game.py` rewritten: seeded whole games where police stay put and only search. One checks Jack runs out after exactly the moves the track allows; one checks a Jack who heads home wins all 4 nights.

### S9. `HuntingTheMonster` never unregisters its event listener
- **Where:** `server/fsm/HuntingTheMonster.py` (`ee.on(PoliceMoved.id, ...)` in `__init__`)
- **What:** found while implementing step 2. A new `HuntingTheMonster` is created every round, and each registers a `PoliceMoved` listener that is never removed: 17 listeners after 15 Jack moves, all called on every police move. Harmless for correctness (old instances have empty queues), but it wastes time and grows through the game.
- **Status:** fixed (2026-11-27, step 2 commit 2): `onExit` unregisters. Test: `test_no_listener_buildup_across_rounds`.

---

## 3. Game-rule fidelity

Checked against `doc/Letters_From_whitechapel_rulebook.pdf` (pp. 6, 10–21). Per the guiding principle, all of these are implemented per the rules. The only deliberate simplification is the randomised Hell setup (section 0, G5).

### G1. Police can't stay put
- **Rulebook (p. 16):** "a policeman can move up to a distance of two (0, 1, or 2) Crossings". Pawns may pass over other pawns but can't end on one.
- **Code:** `MovementPlanner.getPossiblePoliceMoves` offers only neighbours in `gPolice`. 1- and 2-step moves exist (`GraphLoader.calcPoliceGraph:91-99`), but staying put (0) doesn't. Occupancy is checked only at the destination, which is correct.
- **Effect:** police can't hold a blocking position, and S3 can happen.
- **Status:** **not a bug; my earlier reading was wrong** (found 2026-11-27 while implementing). `calcPoliceGraph`'s 2-step edges (n→u→n) give every one of the 234 crossings a self-loop, so each crossing is adjacent to itself and `MovementPlanner` already offers staying put. No code change; a test now locks it in (`test_officers_may_stay_put`).

### G2. Search order is fixed and doesn't stop at the first clue
- **Rulebook (p. 17):** the detective *chooses* which adjacent circle to inspect next. "If it does [appear], he places a Clue marker … and that Policeman's action ends."
- **Code:** `CluesAndSuspicion` queues adjacent spots in a fixed order (`graphFacade.adjSpots`), and after a clue it keeps going to the next spot.
- **Effect:** police get more information than the rules allow, and the search order isn't a decision.
- **Status:** fixed (2026-11-27, step 2 commit 2), together with G3

### G3. An officer can search and then arrest in the same turn
- **Rulebook (p. 17):** "Each Policeman pawn can execute only one action … either look for clues or execute an arrest, but not both." An arrest names *one* adjacent circle.
- **Code:** at each queued spot the policy picks Search or Arrest, so it can search spots 1–2 and then arrest at spot 3. It also can't arrest a spot without first walking the queue to it.
- **Suggested fix:** model the officer's action as a choice, e.g. `arrest(spot)` for any adjacent spot, or `search` followed by choosing which spot to inspect next until a clue is found or none remain.
- **Status:** fixed (2026-11-27, step 2 commit 2). `fsm/CluesAndSuspicion.py` rewritten to the agreed action model: (1) first decision `arrest(X)` or `search(X)` on any adjacent spot; (2) arrest ends the officer's action; (3) search: clue → done, empty → next decision is `search(Y)` on the remaining spots, arrest masked; (4) officers without adjacent spots are skipped. Officers act 1–5. Tests: `tests/fsm/test_CluesAndSuspicion.py` (9 tests).

### G4. Coach/alley moves are missing; token counts differ from the rulebook
- **Rulebook (p. 14):** coach/alley tokens per night: 3/2, 2/2, 2/1, 1/1.
- **Code:** only normal moves exist (`EscapeTheNight` has `todo` for coach/alley). The level configs say 3/2, 1/1, 1/1, 1/1. The old `Game.py` / `NavTree.py` path has coach/alley logic that the FSM path doesn't use.
- **Verified (2026-11-27):** the night-3 double murder (see the decision below). Hideout: any spot except red ones; the code matches. Police placement in later nights: see **G7**.
- **Status:** fixed (2026-11-27, step 2 commit 3). Implemented per the rulebook (pp. 14, 19–21):
  - **Coach:** two consecutive adjacent circles, may pass police crossings, both distinct from each other and from the start, both recorded as visited, uses two move-track spaces.
  - **Alley:** any circle on the same block perimeter (`server/board/alley.json`), one move-track space.
  - **Tokens per night (coach/alley):** 3/2, 2/2, 2/1, 1/1.
  - **The last move onto the hideout must be normal.**
  - **Move type is public** (the police see the token).
  - **Night 3 double event:** two kills; police don't know the order; moving from the first to the second uses Jack's first move; police act first.
  - **Jack actions:** `normal(X)`, `alley(X)`, coach as two decisions `coach(X)` → `coach(Y)`, all masked by the rules.
  - **BeliefTracker:** coach (two steps ignoring police blocks, both visited), alley, double event (two possible starts, both visited).
- **Done:**
  - Commands `MoveJackAlley`, `MoveJackCoach` (one per leg); `JackMoved` carries the public `MoveKind`.
  - `SpecialMoveTracker` (tokens left, coach in progress); `Hell` now emits real token events; level configs use the rulebook counts.
  - `EscapeTheNight` offers normal/alley/coach moves. A coach needs a token and ≥ 2 moves left; the second leg can't return to the start; police act only after both legs. Only a normal move onto the hideout ends the night.
  - Night 3 double event: `LevelConfig.doubleEvent`, two kills on consecutive track cells, Jack escapes from the second (first move used), police act first. `JackTracker` relocates Jack on the second kill; both scenes count as clues.
  - BeliefTracker moves particles with the same public move kind; double-event particles start at either scene with both visited.
  - Tests: `tests/fsm/test_SpecialMoves.py` (6); the belief invariant test now exercises special moves.
  - Simulation (30 random-move Jacks + 30 greedy, random police): 0 errors, true-location P = 0 on 0 of 984 Jack turns, 0 depletions, all move kinds used, games reach night 4.
- **Follow-ups:**
  - The React client and `app.py` only send normal moves; exposing coach/alley to human players belongs to R10.
  - The hideout posterior still drops particles that stood on X *before*; with special moves and G6 (`declare`) that rule changes. Fixed with G6.

### G5. Jack may get 16 moves per night instead of 15
- **Code:** `Hell` sets the move track to index 4 and `MoveTracker.maxMoves = 19`. Jack moves at indices 4…19 (16 moves) before `JackHasNoValidMoves`. In simulation, games lost on time had 16 Jack turns.
- **Rulebook (p. 18):** Jack loses if he hasn't reached his hideout "by the end of the last possible move on his move track sheet (square '15')".
- **Verified against the rulebook pictures (pp. 6, 13–14):** the board's move track reads **V IV III II I | 1 2 … 15**. The Time of the Crime starts on I and moves *left* toward V each time Jack waits instead of killing, so waiting gives Jack *more* moves: 15 when killing at I, up to 19 at V. Code indices: 0=V … 4=I, 5=square 1 … 19=square 15; `Hell` always puts the kill at I (index 4).
  - **Off-by-one confirmed:** Jack must stop at square 15 (index 19), but the code lets him move once more from there. A 16th move that reaches the hideout wins the night.
  - **Waiting isn't modelled:** the kill is always at I (fewest moves for Jack); the kill-or-wait choice belongs to the simplified Hell phase (wretched, patrol tokens).
- **Status:** fixed (2026-11-27, step 2 commit 2), except the night-3 double event, which lands with G4. `MoveTracker` ends the night when Jack lands on square 15 without reaching home (exactly 15 moves when killing at I). `Hell` samples the Time of the Crime from `LevelConfig.timeOfCrimeWeights` (default `GameConfig.TIME_OF_CRIME_WEIGHTS` = I 80%, II–V 5% each). BeliefTracker's deadline uses the moves left *after* the current move. Tests: `test_MoveTracker.py`, `test_Hell.py`, `test_Game.py`.
- **Decision (user, 2026-11-27):**
  - Fix the off-by-one per the rules: Jack's last move lands on square 15.
  - **The Time of the Crime is part of the random setup:** sampled per night from I–V (Jack gets 15–19 moves). No kill-or-wait action is modelled, which keeps the setup simple.
  - The sampling distribution is configurable and weighted **mostly to I** (15 moves) to keep training lean. Suggested default: I 80%, II–V 5% each.
  - Night 3 double event: the two kills take the Time-of-the-Crime cell and the one to its right (rulebook p. 21). Done with G4.
  - The belief tracker reads the moves left from `MoveTracker`, so it follows automatically.

### G6. Declaring escape is optional in the rulebook; the code ends the night automatically
- **Rulebook (p. 16, 18):** "If Jack moves onto his Hideout, he *may* declare that his escape was successful". Also: "Jack cannot declare his escape if he just used a Special Movement to move onto his Hideout. The last move that takes Jack into his Hideout must always be a normal move."
- **Code:** `JackTracker.onJackMoved` ends the night as soon as Jack stands on his hideout.
- **To decide:** make "declare escape" a Jack decision (rules-exact; allows bluffing by passing through), or keep it automatic after a normal move. The special-move restriction applies either way (see G4).
- **Status:** fixed (2026-11-27, step 2 commit 4). **Decision (user):** go with what's closest to the reference rules.
  - **Refined while implementing (rules-exact):** the rulebook lets Jack declare *at the moment* he moves onto his hideout, not at a later turn (otherwise the police could arrest him there first). So right after a normal move onto the hideout, Jack gets one immediate extra decision: **`DeclareEscape`** (the night ends) or **`SkipDeclare`** (his turn ends, the police play; they learn nothing). The earlier wording "`declare` alongside his moves" was imprecise.
  - After a special move onto the hideout, no declaration is offered.
  - **Out of moves:** decided right after Jack's last move. If square 15 is used and he hasn't declared, he loses at once (no extra police turn). He can still declare on his last move. This check moved from `MoveTracker` to `EscapeTheNight`.
  - BeliefTracker updates the hideout belief only on a declaration, and no longer treats "stood on X earlier" as evidence against X (he may have stayed silent).
  - Tests: `tests/fsm/test_DeclareEscape.py` (6). Simulation (60 games): 0 errors, true location never at P = 0; at declarations the true hideout averages P = 0.17 with ~24 of ~187 spots ranked above it (about the same as before).
  - Follow-up (R10): the React client must offer declare / stay silent.

### G7. Later-night police placement can put two officers on one crossing
- **Rulebook (pp. 10–11):** night 1: patrol tokens on yellow-bordered crossings. Nights 2–4: 7 tokens on the 5 crossings where officers ended the previous night **plus 2 yellow-bordered crossings not occupied** at the end of the previous night; 5 of the 7 are real officers.
- **Code:** `Hell.police_alarmWhistle` picks the 2 extra crossings from *all* yellow crossings, so one may already hold an officer. Then 5 of the 7 are sampled, so two officers can start on the same crossing, which the rules forbid. The random choice itself fits the randomised setup (section 0).
- **Fix:** sample the 2 extra crossings from yellow crossings not occupied at the end of the previous night. Add a test that officers never share a crossing.
- **Status:** fixed (2026-11-27, step 2 commit 2). The 2 extra crossings come only from yellow crossings free at the end of the previous night (with 7 yellow crossings, at least 2 are always free). Test: 50 random placements, never a shared crossing.
- **Notes:**

---

## 4. Performance

### P1. The env is too slow for RL
- **Measured:** 20 random games (3,640 env steps) took 16 s wall-clock on one core, including belief computation each step as the env does.
- **Why:** each `Game()` reloads and rebuilds the graph from disk (`GraphFacade.__init__`), and the network encoders build their own `Game()` too (`JackEncoder.py:47`, `PoliceEncoder.py:42`). `getPossibleNormalMoves` enumerates all paths with networkx for every neighbour on every call. The many small pydantic objects and event dispatch also add up.
- **Why it matters:** PPO on a game like this needs roughly 10⁷–10⁸ steps. At 230 steps/s that's 12 hours to 5 days per core for 10⁷ steps.
- **Suggested fix:** load the board once (module-level cache). Precompute numpy arrays for adjacency, all-pairs distances, and the "spot→spot move blocked by crossing c" sets. Keep the FSM for rules and the UI, and add a lean array-based state for training. A 10–100× speed-up is realistic. ~~(lean engine)~~ superseded: no second engine (decision below).
- **Status:** agreed (2026-11-27)
- **Profile (15 random games, under the profiler):** Jack's legal-move check (networkx path enumeration through subgraph views) ~25%; BeliefTracker array copies on every filter ~30%; board reload per `Game()` ~13% (0.12 s/game); the rest event dispatch / state switches. Without the profiler: ~385 env steps/s.
- **Decision (user, 2026-11-27):** no second engine. Only **simple** optimizations that don't complicate the existing code:
  - Load the board once per process.
  - One shared move-legality cache in `GraphFacade`, used by both Jack's real moves and the belief tracker (simplifies: one implementation).
  - BeliefTracker: float32, no copies when nothing is dropped.
  - Scale with parallel envs (Tianshou subprocess vector envs) rather than deeper rewrites.
  - Nothing invasive (event bus, pydantic models stay as they are). Each change is measured and kept readable.
- **Done (2026-11-27, step 2 commit 5):**
  - `GraphFacade` loads the board once per process and shares it (the board is never modified at runtime).
  - `GraphFacade.normalMovePaths()`: one cached legal-move table used by Jack's real moves *and* the belief tracker; BeliefTracker's duplicate copy removed.
  - Location objects (`JackLocation`/`PoliceLocation`) built once per id.
  - BeliefTracker: float32 log-likelihoods, no array copies when a filter drops nothing, `np.unique` instead of a Python set.
  - **Measured:** same 30 seeded games (identical 4,553 steps), paired runs on a loaded machine: **~2× faster** (e.g. 328 → 631 steps/s). The test suite went from ~12 s to ~3–5 s. What remains is mostly the belief tracker's particle update, which is inherent; scale further with parallel envs (step 4).
  - **Found: games weren't reproducible from a seed.** Alley destinations came from a Python `set` of strings, whose order changes between processes. Now sorted; seeded games are identical across hash seeds. **For step 3:** the env's `seed` must also seed the belief tracker's numpy generator.

---

## 5. Recommendations

### R1. Training stack: a library-agnostic env, then a maintained library
- **Constraint (user, 2026-11-27):** no hand-written PPO. Use existing libraries, keep the env as the reusable core, and be able to try different algorithms. Leaving RLlib is fine if needed. The library must handle turn-based play, partial observability and action masks.
- **Layer 1, the interface:** wrap the FSM as a **PettingZoo AEC env** (`agent_selection`, per-agent `observe()`, `action_mask` in the observation). AEC is the standard interface for turn-based multi-agent games, and most libraries accept it (Tianshou, TorchRL, RLlib, PufferLib, SB3 via wrappers). This is what keeps the library choice open.
- **Final decision (2026-11-27): Tianshou** (see the update in the notes below; masking is critical). *The original SB3 recommendation is kept below for context.*
- **Layer 2, the trainer. Originally recommended: Stable-Baselines3 + sb3-contrib `MaskablePPO`, with the opponent inside the env.**
  - Because training alternates (R6), each phase is a single-agent problem: the frozen opponent (sampled from the pool) plays its turns inside `step()`, so the learner only sees its own turns. That's turn-based (fixes B3 by construction) and partially observable (the learner gets only its own observation).
  - Mature, well documented, easy to debug. The team already used `MaskablePPO` in `server/ai/ModelTrainer.py`.
  - Custom networks plug in via `features_extractor_class` / a custom policy class (needed for the GNN in R3).
  - Limit: action masking exists only for `MaskablePPO`. Other SB3 algorithms (DQN, A2C, RecurrentPPO) don't support masks.
- **Originally the fallback, now primary: Tianshou.** It supports PettingZoo AEC directly, has a multi-agent policy manager (built-in turn-based self-play examples), and supports action masks across many algorithms (PPO, DQN family, etc.). It also takes arbitrary networks that output logits, which makes the per-node action head (R3) easy. Choose it if we need masked algorithms other than PPO, or if SB3's policy classes fight the GNN head.
- **Not for now:** RLlib (API churn already cost us, S5); PufferLib (great speed, fewer algorithms); OpenSpiel (strong imperfect-information algorithms, but the game must be rewritten in its API; keep it for R7).
- Pin versions: uv lockfile (S5).
- **Status:** agreed (2026-11-27): PettingZoo AEC env + **Tianshou**, masked PPO first.
- **Notes (user, 2026-11-27):**
  - **The environment is the priority.** A correct PettingZoo AEC env that follows the game rules (sequential turns, several police acting one after another, partial observability), so it can be ported to any training library. We'll flag anything in the game code that has to change to fit AEC.
  - **The trainer isn't fixed.** Don't anchor on existing code. Prefer simpler libraries, as long as they reach state-of-the-art algorithm performance. PPO isn't a goal in itself, just a decent start. Try others, e.g. recurrent PPO, only once we hit PPO's limits. Starting point: masked PPO (Tianshou's PPO, per the update below).
  - Caveat for later: SB3's `RecurrentPPO` (sb3-contrib) doesn't support action masks, so a masked recurrent policy would mean a different library (e.g. Tianshou) or a custom policy.
  - **Update (user, 2026-11-27): action masking is critical** for both sides (Jack's legal moves; police phase-specific actions: move / search / arrest). Known masking limits rule a library out now. → SB3 dropped as the primary choice (masking only in `MaskablePPO`). **Primary: Tianshou** (PettingZoo AEC support, masks for the DQN family built in, masks for policy-gradient methods applied in our actor network, custom actor/critic networks, which also suits R5's asymmetric critic). TorchRL is the backup (masked categorical distribution and action-mask transforms across algorithms, but more complex).
  - **Library-agnostic safety net:** (1) masking is applied inside our own policy network, so it doesn't depend on library support; (2) a test that samples many actions from each trained policy and asserts none is illegal; (3) the env raises an error on an illegal action during training instead of logging and ignoring it. Run the test on any library/algorithm before trusting it. For value-based methods (DQN family), also check that the target's max over next actions respects the next state's mask.
  - Changes the AEC env needs (to be covered under their own items): observe only the acting agent (B3), per-agent rewards that accumulate between that agent's turns (B2, R5), per-agent termination (no truncation workaround, S3), `action_mask` in every observation, no side effects in legal-move queries (S1), and the rule-accurate police action model (G1–G3).

### R2. Observation and action design
- **Jack:** full state; Markov, so no memory is needed.
- **Police:** the belief (R4) plus the public state: police positions, kill spots, revealed clues, searched-empty spots this night, move number, night, active officer, sub-phase (move / search / arrest).
- **Actions:** express them as "pick a node" so they line up with the graph (R3). Fix G1–G3 so actions match the rules.
- **Status:** agreed (2026-11-27). **Spec:**
  - **Jack observation** (only what a Jack player sees, B8):
    - Per spot: Jack here, hideout, tonight's crime scene(s), revealed clue, searched-empty, failed arrest, earlier nights' crime scenes.
    - Per crossing: which officer is here.
    - Global: night, move number / moves left, coach and alley tokens left, Time of the Crime, current step (normal or coach second leg).
  - **Police observation** (public info + belief):
    - Per spot: location belief, hideout belief, crime scenes, clue, searched-empty, failed arrest, active officer's searchable/arrestable spots.
    - Per crossing: officer positions, active officer, moved this turn (R9).
    - Global: night, move number, Jack's used special moves (public), current step (moving / choosing search or arrest / continuing a search).
    - **Critic only** (R5): Jack's true location and hideout; never in the actor's inputs.
  - **Actions** (one per node, everything else masked):
    - Jack: `normal(X)`, `alley(X)`, `coach(X)` → `coach(Y)`; right after a normal move onto the hideout: `declare` or `don't declare` (G4, G6).
    - Police: `move(C)` including the officer's own crossing (G1); then `arrest(X)` / `search(X)`, search continuing on the remaining spots (G2/G3).
  - The same layout serves the MLP sanity check now and the GNN later (as per-node features).
- **Notes:**

### R3. Model architecture
- **Option A (recommended): a graph neural network on the board.** ~430 nodes (spots + crossings), so a dense adjacency matmul is fine (no PyG required).
  - Node features: belief, hideout belief, police here, active officer here, kill, clue, searched-empty, active spot, Jack here (Jack side), marked red/yellow.
  - 4–6 message-passing layers (GraphSAGE / GAT style, residual + layer norm).
  - **Policy head = one logit per node** ("move to this crossing", "search/arrest this spot"), masked, plus a few global logits (e.g. Jack's `declare`). The action space then matches the map and transfers between positions.
  - Value head = pooled node embeddings + global features (night, move).
- **Option B: a transformer over events** (kills, clues, empty searches, police moves) if you want the network to *learn* the belief instead of receiving it. It's harder to train, so try it only after A works.
- Start with a plain MLP on full-width inputs to validate the pipeline (R6 stage 0, section 6 step 4), then switch to A.
- **Status:** agreed (2026-11-27). **Design:**
  - Graph = the real board (~430 nodes: 195 spots + crossings, map connectivity). R2 features as per-node inputs; global features appended to every node.
  - Plain PyTorch with a fixed adjacency matrix (no graph library).
  - 4–6 message-passing layers with residual connections + layer norm.
  - **Policy head:** one score per node, mask, softmax.
  - **Value head:** pooled node embeddings.
  - **Separate actor and critic** networks (the police critic gets privileged inputs, R5); the same structure for both sides.
- **Notes:** the user asked where these ideas come from. See **Appendix B** (concepts explained + reading guide).

### R4. Belief tracking
- **Particle filter:** keep K (1k–5k) sampled Jack trajectories for the current night that are consistent with all evidence (kill, clues = "visited so far tonight", empty searches = "not visited so far tonight", police blocks at move time). On each Jack move, extend each particle by a legal move. On each search result, drop the inconsistent ones and resample. Belief = particle histogram over current positions. Hideout belief can be weighted by "reachable within remaining moves".
- **Alternative:** exact tracking of the *set* of possible current positions, applying "empty search" exactly. Clue constraints need path history, so treat them approximately or keep visited-sets per particle.
- **Tests:** true location always has P > 0. Belief at the true location is on average well above uniform. Clue/empty updates never remove the true trajectory.
- This also powers the human-player tools from the README, so it's valuable outside RL too.
- **Status:** done (see B4/B7) · **Notes:** particle filter with per-particle hideout hypothesis + importance-weighted hideout posterior + exact-superset mixture; motion model is the main open lever. Step 2 extends it for coach/alley, double event and `declare` (G4, G6); step 5 adds `visitedShare()` (R6.2).

### R5. Rewards
- Terminal: zero-sum **±1** (Jack win / police win), agreed in B2.
- Shaping must be **potential-based** (`r' = r + γΦ(s') − Φ(s)`), which leaves the optimal strategy unchanged:
  - Jack: Φ = −dist(Jack, hideout) / maxDist, or "slack" = moves left − distance.
  - Police: Φ = −entropy(belief), or −log(number of possible positions).
- Fade shaping out once policies are competent.
- **Notes (user, 2026-11-27):** stay open to different shaping ideas over time. Idea: "cheat" by computing police shaping from the *true* Jack location and hideout, which the game knows but police don't see. That would link the belief the police see to how they're actually doing (getting closer), and reward finding clues, since clues confirm Jack was there this night and sharpen the particle filter / belief.

**Proposal (2026-11-27), building on the user's idea:**
- **Using hidden information in the reward is legitimate.** The policy never sees the reward when it acts; the reward only shapes training. This is standard ("privileged" information in training only). The one rule: hidden information must never reach the **actor's** inputs.
- **Recommended police potential: how much probability the police's belief puts on the truth.**
  `Φ_police = α · log b_loc(true Jack location) + β · log b_hideout(true hideout)`, with a small floor ε so log(0) can't happen.
  - It rises whenever police actions make their belief more right: an empty search removes wrong candidates, a clue confirms the true path. Informative clues are worth a lot, uninformative ones (e.g. right next to the kill spot) little. So it rewards *uncovering useful clues* without making clue count the goal.
  - The β term gives the cross-night hideout signal (B7) directly.
  - It depends on a belief that never excludes the truth (B4/R4); otherwise it's −∞-like noise.
- **Why not reward clue count or distance directly:**
  - A per-clue bonus can be farmed: police learn to search old, easy spots near the kill rather than corner Jack.
  - Raw distance to Jack (another privileged option) is fine as a potential, but it rewards being near Jack, not knowing where he is. Keep it as an alternative to try.
- **Asymmetric actor-critic** (complements shaping): the police **critic** (value function) also gets the hidden state (true Jack location, hideout), while the **actor** sees only the belief. This lowers the noise in learning without leaking information into play, and it's often more effective than shaping. Jack's critic is already fully informed. It needs a library/network setup where the critic gets extra inputs. Check this when picking the trainer (R1).
- **Make rewards pluggable:** the env computes each reward component separately (outcome, Jack distance potential, police belief potential, …), reports them in `info`, and a config chooses the weights. Trying a new idea becomes a config change, and every component is logged on its own.
- Suggested first default: outcome ±1; Jack Φ = −dist/maxDist (weight 0.1); police Φ = log-belief at the truth (α=0.1, β=0.05); no clue bonus. Fade shaping out later.
- **Status:** agreed (2026-11-27). The user agreed to all of it: privileged log-belief shaping, an **asymmetric critic** (police critic sees the full state, actor sees only the belief), pluggable reward components, and the suggested default weights as a starting point.

### R6. Training procedure: curriculum, then self-play
- **Status:** agreed (2026-11-27). The user asked for it to be documented so later agents can implement it. The spec below is that handoff. Numbers marked *(default)* are starting values to tune, not requirements.

#### R6.1 Stages
Each stage must pass its check before the next starts. If a check fails, fix the pipeline/env first; don't tune your way past it.

| Stage | Learner | Opponent | Episode | Pass check |
|---|---|---|---|---|
| 0. Pipeline check | Jack, plain MLP (B6) | `RandomPolice` | one night (R8 single-night mode) | Jack's win rate rises clearly above `RandomJack`'s measured baseline *(default: +20 points)* within a fixed budget *(default: 2M env steps)* |
| 1. Jack vs scripts | Jack | `RandomPolice`, then `HeuristicPolice` | one night → full game | Jack beats `HeuristicPolice` more often than `GreedyJack` and `EvasiveJack` do |
| 2. Police vs scripts | Police | `GreedyJack`, then `EvasiveJack` | one night → full game | Police beat `EvasiveJack` more often than `HeuristicPolice` does |
| 3. Alternating self-play | Jack, police in turn | frozen pool of the other side (R6.3) | full game (R8) | Elo keeps rising against the fixed scripted bots (R6.4) |

The GNN (R3) replaces the MLP once stage 0 passes. Stages 1–3 can run on either; compare both at stage 1.

#### R6.2 Scripted bots
All bots implement the same interface as trained policies, `act(observation, action_mask) -> action`, and only use that side's **legal observation** (R2). Police bots read the belief from their observation and never the hidden truth. Every bot only picks actions allowed by the mask.

- **`RandomJack`:** uniform over legal actions.
- **`GreedyJack`:**
  - Normal move to the legal spot with the shortest path to his hideout (ties at random).
  - `declare` as soon as it's allowed.
  - Uses a coach/alley only when no normal move keeps the hideout reachable in the moves left, or when every normal move is blocked.
- **`EvasiveJack`:**
  - Consider only moves that keep the hideout reachable in the moves left (`dist(next, hideout) <= movesLeftAfter`).
  - Among those, maximise `distance from the nearest officer` minus `w · distance to hideout`, with `w` rising as the slack (moves left − distance) shrinks.
  - Prefer moves away from revealed clues.
  - Use a coach/alley when an officer is adjacent and a token is left.
  - `declare` on arrival unless an officer is adjacent and the slack allows a bluff pass.
- **`RandomPolice`:** uniform over legal actions in every step (move, then search/arrest).
- **`HeuristicPolice`:**
  - **Move:** officers in order; each picks the legal crossing (staying put allowed) maximising the sum of location belief over its adjacent spots, *minus spots already covered* by officers who moved earlier this turn (simple coordination).
  - **Clues:** if the highest location belief among the officer's adjacent spots ≥ *(default)* 0.3, `arrest` it. Otherwise `search`, inspecting spots in descending order of "probability Jack visited this spot tonight".
  - Needs a small addition to `BeliefTracker`: `visitedShare()`, the fraction of particles that visited each spot. Cheap to compute from `visited`.

The bots double as the **R7 baselines** and stay in the self-play pool (R6.3).

#### R6.3 Alternating self-play (user's design, S4)
- **Loop:** train Jack against the frozen police pool, then police against the frozen Jack pool, and repeat. The learner continues from its previous weights (B1).
- **Phase length:** until the learner's win rate against the pool stops improving *(default: < 1 point gain over 3 consecutive evaluations)*, capped by a budget *(default: 5M env steps)*.
- **Snapshot:** after each phase, add the learner to its side's pool with Elo initialised from its evaluation results.
- **Opponent sampling:**
  - Prioritised fictitious self-play (AlphaStar): pick opponent `o` with weight `(1 − p_o)^2`, where `p_o` is the learner's current win rate against `o`, so harder opponents get picked more.
  - The scripted bots keep a fixed share of games *(default: 15%)*.
- **Elo:** from real evaluation matches only (S4); K = 32, start 1000 (as in `LeagueTrainer`).
- **Pruning:** when a pool reaches `max_pool_size` *(default: 10, as in `LeagueTrainer`)*, remove the lowest-Elo 20% (never the scripted bots).

#### R6.4 Evaluation and metrics
- **Fixed yardstick:** every checkpoint plays *(default)* 200 games against each scripted bot of the other side, with fixed seeds so results are comparable across checkpoints. Win rates against the changing pool alone can mislead.
- **Training metrics, logged per update:** policy entropy, value explained variance, approx-KL, clip fraction, each reward component separately (R5), illegal-action count (must be 0; the env raises anyway).
- **Game outcomes** come from the env's `info` (arrested / out of moves / Jack escaped), never from reward sums (S4).

#### R6.5 Suggested code layout
- `server/agents/`: the `Policy` interface, the scripted bots, a wrapper for trained networks.
- `server/training/`: stage runners (stages 0–2), the self-play league (R6.3), evaluation (R6.4).
- Env options needed: single-night mode (R8), Time-of-the-Crime distribution (G5), seeds.

- **Notes:** The user's plan (section 0, note 6) is to alternate: k games where Jack learns against frozen police, then k where police learn, sampling opponents from earlier generations. This is a sound, standard design (close to fictitious self-play / PSRO), and the worry about chasing a moving target is real; that's why pools exist. Suggested refinements:
  - Train each phase until a criterion is met (win-rate gain vs the frozen opponent), not for a fixed tiny budget (B1).
  - Sample opponents with **prioritised fictitious self-play**: pick the past opponents you currently lose to more often, and keep a small share of fixed scripted baselines in the pool so old lessons aren't forgotten.
  - Base Elo on real matches (S4).
  - Training both sides at once also works in practice (with a pool), but alternating is simpler to debug, so keep it.

### R7. Non-RL baselines and other approaches
- **Heuristic police** using the README's path-count DP / min-cut tools: a cheap, strong baseline to measure RL against.
- **Information-set MCTS** for police: sample Jack positions from the belief particles, search. Often very strong in hidden-movement pursuit games, and usable as a teacher (imitation / distillation into the GNN).
- Later, for game-theoretically sound play under hidden information: **R-NaD (DeepNash)**, **ReBeL / Student of Games**.
- **Status:** later (agreed 2026-11-27)
- **Notes:**
  - The basic baselines are the R6.2 scripted bots.
  - **First benchmark after R6 stage 3 works:** an information-set MCTS police player (sample Jack positions from the particle belief, plan by simulation; see Appendix B.10). Use it as a stronger yardstick, and possibly as a teacher (imitation) for the police network.
  - R-NaD / ReBeL stay as references, relevant only if self-play plateaus.

### R8. Train one night at a time, or the full 4-night game?
- **Question (section 0, note 2):** is it valid to train per night if the state includes night, location belief and hideout belief?
- **Short answer:** yes, the *state* is enough: night index, hideout belief, police positions and remaining tokens carry everything that links nights. What goes wrong is the *objective*. If an episode **terminates** at night end, the agent ignores what its play does to later nights. For example, Jack's route on night 1 decides how much the hideout candidates shrink, which only costs him on nights 2–4. Police likewise wouldn't value narrowing the hideout.
- **Suggested approach (superseded by the decision below):** keep night-sized episodes for speed, but treat night end as a **truncation with value bootstrap**, not a termination. The return at night end is V(start of next night), so the value function carries the 4-night outcome. Also start episodes from **random nights** (1–4) with plausible carried-over state (hideout belief from simulated earlier nights, prior police positions). A pure single-night episode with its own terminal reward is fine only as the very first curriculum stage (R6 step 1).
- **Status:** agreed (2026-11-27)
- **Decision (user: "go for real training"):** an episode = **the whole game (4 nights)**; night end is just another step. Simplest setup, and the AI learns that tonight's choices matter later.
  - The one-night episode stays only as the R6 stage-0 sanity check.
  - Police need a long horizon (many decisions per game): set the discount factor γ ≈ 0.997–0.999 for police, ≈ 0.99 for Jack. This is a config value, not extra code.
  - Mid-game signals come from the R5 shaping.
  - Only if training is too slow later: start some games at a later night by fast-forwarding earlier nights with scripted bots/current policies.

### R9. Police coordination: one shared network, acting in sequence
- **Question (section 0, note 4):** police must coordinate; is CTDE needed?
- **Short answer:** probably not. CTDE exists for agents that **can't share information when acting**. Here the detectives consult openly and see every officer's position and every result (rulebook p. 16: "After consulting together…"). So the police are effectively **one agent with a multi-part action**, and one shared network deciding officer by officer (which the env already does) is a centralised policy. Coordination comes from each decision seeing where the earlier officers just moved and what they found. That's the same structure used for multi-unit games (autoregressive action heads).
- **What to add:**
  - A per-node "moved this turn" / "searched this turn" feature, so the network knows what has been committed.
  - A shared team reward.
  - Optionally, let the policy choose *which* officer acts next (the rulebook allows choosing the order).
  - The GNN (R3) gives each officer a view of its surroundings for free.
- **When CTDE would matter:** only if you later want officers to act with limited communication, e.g. human + AI teams.
- **Status:** agreed (2026-11-27): one shared police network, officers act one after another in fixed order 1→5, one team reward, no CTDE.
- **Notes (user, 2026-11-27):** concern about action-space explosion. **Answer (measured on the board):** acting jointly would mean ~13⁵ ≈ 360,000 choices per turn (up to 22⁵ ≈ 5M). Acting in sequence means ~13 choices per decision (max 22, including staying put), 5 decisions in a row; search/arrest at most 8 (crossings have ~1.9 adjacent spots on average, max 4). The network outputs one score per crossing (234) and the mask leaves the legal ones, so the output size is fixed and small. Trade-off: no simultaneous "negotiation"; the shared team reward teaches earlier officers to leave room for later ones. This is the same decomposition AlphaStar uses (Appendix B.2).

### R10. Deployment: play against the AI online (later)
- **Goal (user, 2026-11-27):** once training is done, run server + client together with Docker Compose, so people can play against the AI online.
- **Current state:**
  - `docker-compose.yml` builds `server/` (`server/Dockerfile`, present) and `client/`, plus redis.
  - The root `Dockerfile` (commit `12bb735`, 2021: Ubuntu 18.04 + Python + Docker-in-Docker) is tracked in git but was missing from the backup copy. It shows as deleted in the working tree, is not used by compose or CI, and is safe in git (`git restore Dockerfile`). The user decided to leave it for now.
- **To do when we get there:**
  - Pinned server dependencies (S5).
  - Inference-only model loading: the trained Jack and police policies, without the training stack.
  - The AI plays a side via the same FSM/command path the UI uses.
  - The client lets a human choose Jack or police.
  - Production web server settings.
- **Status:** later
- **Notes:**

### Step 3 result: the RL environment (2026-11-27)
- **Where:** `server/rl/` (`env.py` the PettingZoo AEC env, `encoding.py` actions/observations, `rewards.py` rewards). Install with `uv sync` (the new `env` dependency group, included in `dev` and `train`, so no torch needed for the env and its tests).
- **Agents:** `jack`, `police`; only the side to move gets a non-empty action mask; police act for officers 1–5 in turn.
- **Actions:**
  - Jack: `Discrete(3·195+2)` = normal / alley / coach per spot, then `declare`, `don't declare`.
  - Police: `Discrete(234+2·195)` = move per crossing, search per spot, arrest per spot.
  - Illegal actions raise `ValueError`.
- **Observations:** `{"observation": {"spots", "crossings", "globals"[, "privileged"]}, "action_mask"}`, all values in [0, 1].
  - Jack: 8 features per spot, 6 per crossing, 9 globals.
  - Police: 10 / 8 / 18, plus `privileged` (true Jack location, true hideout) **for the critic only**. Feature names are listed in `rl/encoding.py`.
- **Rewards:** `RewardConfig` (outcome ±1 zero-sum; potentials: Jack distance 0.1, police location belief 0.1, police hideout belief 0.05; γ Jack 0.99, police 0.997). Shaping is applied between each agent's own consecutive decisions and is 0 at the end. Components are reported in `infos` (`shaping`, `outcome_reward`), along with `outcome` (`jack_escaped` / `jack_arrested` / `jack_out_of_moves` / `jack_escaped_night`) and `winner`.
- **Options:** `single_night=True` ends the episode when night 1 ends (R6 stage 0). `reset(seed=…)` makes a game fully reproducible (seeds `random` and the belief tracker).
- **Safety:** more than 3,000 steps raises `RuntimeError` (bug detector, S3).
- **Tests:** `tests/rl/test_env.py` (19). PettingZoo's official `api_test` passes. Also covered: only the side to move acts, illegal actions raise, Jack's observation has no beliefs, the police critic gets the truth, zero-sum outcomes, same seed → same game, shaping telescopes, and the episode ends right at an arrest, right after Jack's last move, after a 4-night escape, and after night 1 in single-night mode. **85 tests in total, stable.**
- **Speed:** ~670 env steps/s per core including observations and rewards.
- **Notes for step 4:**
  - Tianshou's built-in PettingZoo wrapper may assume all agents share one observation/action space (ours differ). Alternating training (R6.3) wraps one side as a single-agent env with the frozen opponent inside, so it shouldn't matter. Check when porting.
  - The Time-of-the-Crime distribution isn't an env option yet (it uses `GameConfig.TIME_OF_CRIME_WEIGHTS`). Add it when a stage needs it.

### Step 4 (in progress): Tianshou port and stage 0
- **Installed:** torch 2.15 (CPU) and Tianshou 2.0.1 via `uv sync --group train`. Tianshou 2.0's API differs from 1.x: `PPO(policy=ProbabilisticActorPolicy(...), critic, optim=AdamOptimizerFactory(...))`, trained with `algorithm.run_training(OnPolicyTrainerParams(training_collector=...))`.
- **`rl/single_agent.py`:** one side learns; the frozen opponent plays inside `step()` (R6.3). An opponent is `opponent(env, agent, rng) -> action` and asks only for what it needs (`env.legalActions()` for a random one, `env.observe()` for a network). Info has the same numeric keys on every step (`jack_won`, `outcome`): Tianshou treats a missing key as a null and aborts training.
- **`rl/networks.py`:** plain MLP actor (2×256) with the mask applied inside (illegal logits = −1e9), and an MLP critic that also reads the police's privileged inputs. Tests check the actor never picks an illegal action and ignores the privileged inputs.
- **`training/stage0.py`:** masked PPO (lr 3e-4, γ 0.99, GAE 0.95, clip 0.2, entropy 0.01), Jack vs random police, one night per episode, 7 parallel envs. It evaluates the win rate on 100 fresh games every 20k Jack decisions and passes at a random Jack's win rate + 20 points.
- **Throughput:** ~22 Jack decisions/s per env, measured cleanly in one process (the ~38 noted earlier was too optimistic); each Jack decision includes ~12 police steps and the belief updates; ~7 envs in parallel. Worth a profiling pass before long runs.
- **Baseline:** a random Jack wins **0–1%** of single nights against random police (100–200 games).
- **First run (stopped by the user at 140k of 300k decisions, ~68 min):** the Jack win rate went 3% → 4% → 4% → 2% → 6% → 8% → 4% (eval every 20k, 100 games). It is learning a little, far below the +20-point target, and slow: ~470 s per 20k at first, then ~600–800 s. Stage 0 is **not passed yet**. Per R6.1, investigate the pipeline before tuning.
- **Belief warnings seen during the run:** "no particle consistent with clue/empty, skipping it" (86 + 21 times). **Fixed (B4 follow-up):** replaying games and checking each piece of evidence against Jack's *real* path showed the evidence was always consistent, so the rules model was right and the particles simply missed him. Random Jacks never caused it; a scripted Jack who **wanders, then heads home late** (as a Jack hiding his hideout will) did. The move model (`goalBias=2`: each step away from home ~7× less likely) made such paths look nearly impossible. Fix: `wanderMix=0.3`, a share of steps assumed uniformly random. Sampling and the hideout weighting use the same model, so both stay correct. Measured over 60 games (mean log belief at Jack's real spot, higher is better):

  | Jack | wanderMix 0 | wanderMix 0.3 |
  |---|---|---|
  | wanders, then home (slack 0) | −5.06, 2 depletions | −4.21, 0 depletions |
  | wanders a little (slack 4) | −4.46, 1 depletion | −4.01, 0 depletions |
  | always shortest path | −2.71 | −3.36 |

  A small blur for a direct Jack buys robustness against a deceptive one. The remaining turns with no particle on Jack's spot (~8%) are sampling noise (10× the particles: ~2%); the 2% support blend keeps them non-zero. Test: `tests/rl/test_bots.py::test_belief_follows_a_wandering_jack`.
- **Scripted policies, switchable by name** (user, 2026-11-27): `server/rl/bots.py`, `bot(side, name)`. Jack: `random`, `shortest_path` (straight home, declares at once), `wander` (random moves while he has spare moves, then home). Police: `random`. Same `(env, agent, rng) -> action` shape as any opponent; `stage0.py --police <name>`. Step 5 adds `EvasiveJack` and `HeuristicPolice` here.
- **Makefile** (`server/Makefile`, rewritten for uv/Tianshou; the old conda/RLlib targets are gone, including `clean`, which deleted `league/bank`): `make stage0` starts TensorBoard first (in the background, skipped if already up) and then trains; knobs `DECISIONS EPOCH ENVS EVAL POLICE`. Also `make tensorboard`, `make tensorboard-stop`, `make sync-train`, `make test`, `make help`. Top level: `make train-stage0`, `make tensorboard`.
- **Logging is in TensorBoard now** (user, 2026-11-27: no progress dumps to the console). `stage0.py` runs as one Tianshou training call with `TensorboardLogger` (`update_interval=1`, since Tianshou counts that interval in updates), so the curves are Tianshou's own train/test/update stats (returns, episode lengths, actor/critic/entropy losses) plus `eval/jack_win_rate`. Runs go to `server/training/logs/tb/stage0-<time>` (gitignored). Watch with `cd server && uv run tensorboard --logdir training/logs/tb`. Evaluation uses a Tianshou test collector (a positive Jack return means a win, since shaping stays inside ±1), and `stop_fn` ends the run once the target is reached. The console prints one line per epoch.

---

## 6. Order of work (updated 2026-11-27, after the walkthrough)

All items are decided. Implementation order:

| Step | Work | Items | State |
|------|------|-------|-------|
| 1 | Belief tracker (particle filter, hideout narrowing), NavTracker removed | B4, B5, B7 | **done** (`0750c7d`) |
| 2 | **Env-correctness batch**, starting with uv/pyproject/lockfile; then legal-move queries without side effects, rulebook search/arrest model, officers may stay put, coach/alley/double event, 15-move fix + random Time of the Crime, `declare` action, flaky test, bug-detector step cap; belief tracker extended for special moves / double event / declare; simple speed-ups | S5 ✔, S1 ✔, S2 ✔, S3/G1 (not needed), G2 ✔, G3 ✔, G5 ✔, G7 ✔, S8 ✔, S9 ✔; G4 ✔, G6 ✔, P1 ✔ | **done** (`2e8030c`…) |
| 3 | PettingZoo AEC env: acting agent only, R2 observations/actions, R5 pluggable rewards (zero-sum ±1 + potentials, privileged critic inputs), real outcomes in `info`; bug-detector step cap; `seed` seeds `random` and the belief tracker; new env tests | B2, B3, B8, R2, R5, S4 (outcomes), S6 | **done** |
| 4 | Tianshou port, masked PPO with plain MLP; R6 stage 0 (one-night sanity check) | R1, B1, B6, R6.1 | |
| 5 | Scripted bots + R6 stages 1–2 (whole-game episodes) | R6.2, R8 | started: `rl/bots.py` (random, shortest_path, wander Jack; random police) |
| 6 | GNN with per-node policy head, separate actor/critic | R3 | |
| 7 | Alternating self-play league (pool, PFSP, Elo from real matches, pruning) + evaluation | R6.3, R6.4, S4, R9 | |
| later | IS-MCTS police benchmark; deployment (Compose, play online) | R7, R10 | |

## 7. Open questions

1. Which side is the priority: police AI, Jack AI, or both equally?
2. Are the missing coach/alley moves, "police must move" and fixed-order exhaustive search intentional simplifications (G1–G4)?
3. Compute budget? (The remote config mentions 40 CPUs / 2 GPUs per worker. Is that cluster still available?)
4. Which Ray version did training last run on, and what did "never learns" look like: flat reward curves, collapsing entropy, crashes?
5. Should the human-player tools (belief, min-cuts, shortest paths) share the new belief code (R4)?
6. Is the `server/ai/` directory (SB3 / older RLlib envs) still needed, or can it be archived?

**Answers:**
- **1:** both sides are trained (two networks, alternating self-play, section 0); the README leans toward a strong police AI.
- **2:** answered. The rulebook is the reference; G1–G6 get implemented per the rules (only the Hell setup stays randomised, section 0).
- **4:** moot, since RLlib is being replaced (R1).
- **6:** delete (user, 2026-11-27). Removed in step 2 commit 1: `server/ai/`, `server/cust_env/`, `server/league/`, `server/rlib_train.py` and their tests (all in git history). **Kept on disk:** the untracked old model checkpoints in `server/league/bank/` (18 files, 109 MB, git-ignored). They belong to the old RLlib models and are no use to the new networks; delete them by hand if you don't need them. The old, empty `server/venv/` folder is also obsolete (uv uses `server/.venv`).
- **3:** (user, 2026-11-27) no cluster for now; training runs on this machine: 8 CPU cores, 31 GB RAM, **no GPU**. So torch is installed CPU-only from the PyTorch index (`pyproject.toml`; remove that block on a GPU machine).
- **5:** still open; can wait.

---

## Appendix A. How the numbers were produced

RLlib isn't installed, so I simulated games by driving the FSM directly with the same per-step logic as `WhiteChapelEnv.step()` (build both masks, compute the belief, apply the active agent's action). The setup used Python 3.11 in a throwaway venv:

```bash
uv venv -p 3.11 wc-venv
uv pip install -p wc-venv/bin/python "networkx==3.2.1" pymitter "pydantic<2" "numpy<2" treelib "gymnasium==0.28.1"
cd server
../wc-venv/bin/python /path/to/sim.py "$PWD" random 30   # random Jack and random police
../wc-venv/bin/python /path/to/sim.py "$PWD" greedy 30   # shortest-path Jack, random police
```

Results (2026-11-26):

| Run | Outcome | Notes |
|-----|---------|-------|
| random ×30 | 23 out of moves, 7 arrested, 0 errors | never reached night 2; 188 env steps/game; 12.5 env steps per Jack move; police mask all-zero on 450/450 Jack turns; true-location belief = 0 on 228/450 Jack turns |
| greedy ×30 | 2 Jack wins, 12 arrested, **16 crashes** (15 `NameError` NavTracker.py:119, 1 `NodeNotFound`) | true-location belief = 0 on 87/326 Jack turns |
| random ×20 timing | 3,640 steps in 16 s | ~230 steps/s, one core |

`sim.py`:

```python
"""Simulate WhiteChapelEnv turn logic without Ray. Mirrors cust_env/WhiteChapelEnv.step()."""
import sys, os, random, logging, collections, traceback
import numpy as np
sys.path.insert(0, sys.argv[1]); os.chdir(sys.argv[1])
logging.disable(logging.CRITICAL)
from Game import Game, GameStatus
from components.track.ActiveActorTracker import Actor
from events.GameEvent import ActorType
from cust_env.adapter.JackAdapter import JackAdapter
from cust_env.adapter.PoliceAdapter import PoliceAdapter

JACK_MODE = sys.argv[2]  # random | greedy
N = int(sys.argv[3])
stats = collections.Counter(); outcomes = collections.Counter(); errors = collections.Counter()
lens, jack_turns, nights_reached = [], [], []
for ep in range(N):
    g = Game(); ja = JackAdapter(g.trackingFacade, g.graphFacade); pa = PoliceAdapter(g.trackingFacade, g.graphFacade)
    steps = jsteps = 0
    try:
        while g.getStatus() == GameStatus.IN_PROGRESS and steps < 5000:
            tf = g.trackingFacade; active = tf.getActiveActor()
            # what the env computes every step, for BOTH agents
            jm = ja.commandsToMask(g.fsm.currentState.getAvailableCommands(Actor(actorType=ActorType.jack)))
            pm = pa.commandsToMask(g.fsm.currentState.getAvailableCommands(active))
            bel = tf.navTracker.calcBelief()
            if g.getStatus() != GameStatus.IN_PROGRESS: stats["game_ended_inside_observation"] += 1; break
            if active.actorType == ActorType.jack:
                jsteps += 1
                stats["jack_turn"] += 1
                if pm.sum() == 0: stats["police_mask_ALL_ZERO_on_jack_turn"] += 1
                b = bel.get(tf.getJackLoc(), 0)
                stats["jack_true_loc_belief_zero"] += (b == 0)
                legal = np.flatnonzero(jm)
                if JACK_MODE == "greedy" and len(legal) > 1 or (JACK_MODE=="greedy" and legal[0] != 0):
                    goal = tf.jackTracker.jackGoal
                    a = min((x for x in legal if x != 0), key=lambda x: g.graphFacade.dist(ja.jackLoc_idx_n[x-1], goal), default=legal[0])
                else:
                    a = random.choice(legal)
                g.fsm.processCmd(ja.actionToCmd(a), active)
            else:
                stats["police_turn"] += 1
                if jm.sum() == 1 and jm[0] == 1: stats["jack_noop_only_obs_on_police_turn"] += 1
                legal = np.flatnonzero(pm)
                if len(legal) == 0: stats["police_mask_ALL_ZERO_on_own_turn"] += 1; a = 0
                else: a = random.choice(legal)
                g.fsm.processCmd(pa.actionToCmd(a), active)
            steps += 1
        if steps >= 5000: outcomes["STUCK(>5000 steps)"] += 1
        else: outcomes[str(g.getStatus()) + ":" + (str(g.fsm.currentState.reason) if hasattr(g.fsm.currentState, "reason") else "")] += 1
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        errors[f"{type(e).__name__}: {e} @ {os.path.basename(tb.filename)}:{tb.lineno}"] += 1
    lens.append(steps); jack_turns.append(jsteps); nights_reached.append(g.trackingFacade.getNight())
print(f"mode={JACK_MODE} episodes={N}")
print("outcomes:", dict(outcomes)); print("errors:", dict(errors))
print("nights reached (0-based):", dict(collections.Counter(nights_reached)))
print(f"env steps/episode: mean={np.mean(lens):.0f} max={max(lens)}; jack turns/episode mean={np.mean(jack_turns):.1f}")
print(f"env steps per jack turn: {np.sum(lens)/max(1,np.sum(jack_turns)):.1f}")
for k, v in sorted(stats.items()): print(f"  {k}: {v}")
```

---

## Appendix B. Concepts and reading guide

Where the ideas in this document come from, in plain terms first, then the sources. ★ = start here.

### B.1 Graph neural networks (R3)
**Idea:** a neural network that works directly on a graph. Every node holds a vector of features. In each layer, every node collects its neighbours' vectors (a "message"), combines them with its own, and passes the result through a small neural network whose weights are **shared by all nodes**. After k layers, each node's vector summarises its k-hop neighbourhood. For us: after 2–3 layers, a crossing's vector "knows" the belief on the spots around it and where the nearest officers are.

**Why it fits:** the network gets the board's structure for free instead of learning that crossing #17 is next to spot #83 from data. Shared weights mean a lesson learned in one corner of the map applies everywhere.

- ★ W. L. Hamilton, *Graph Representation Learning* (book, 2020; free PDF on the author's site). Chapters 5–7 cover message passing.
- Gilmer et al., "Neural Message Passing for Quantum Chemistry", ICML 2017: the general "message passing" framework.
- Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks", ICLR 2017 (GCN): the simplest widely used layer.
- Hamilton, Ying & Leskovec, "Inductive Representation Learning on Large Graphs", NeurIPS 2017 (GraphSAGE).
- Veličković et al., "Graph Attention Networks", ICLR 2018 (GAT): neighbours weighted by learned attention.
- Battaglia et al., "Relational inductive biases, deep learning, and graph networks", 2018: an overview of why structure helps.

### B.2 Per-node policy head (R3)
**The usual "flat" head:** the network ends in a big final layer with one output per action, e.g. 234 outputs for "move to crossing 0…233". Each output has its own separate weights, so the network must learn about every crossing individually and has no idea which ones are neighbours.

**Per-node head:** the GNN already produces one vector per node. A small scorer, **the same few weights for every node**, turns each node's vector into one number: "how good is choosing this node right now". Illegal nodes are masked out, and a softmax over the remaining scores gives the action probabilities. So the rule "a crossing next to high-belief spots is a good place to move" is learned once and applies to every crossing. This is the graph version of what AlphaZero does on a Go/chess board (one policy output per square, produced by shared convolution weights), and of **pointer networks**, which output a choice among their inputs.

- ★ Vinyals, Fortunato & Jaitly, "Pointer Networks", NeurIPS 2015: choosing among input elements.
- ★ Khalil et al., "Learning Combinatorial Optimization Algorithms over Graphs", NeurIPS 2017: RL with a GNN that scores each node, then picks one. Closest in spirit to our police moves.
- Kool, van Hoof & Welling, "Attention, Learn to Solve Routing Problems!", ICLR 2019: an RL policy that picks the next node to visit.
- Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play", Science 2018 (AlphaZero): per-square policy outputs.
- Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 2019 (AlphaStar): pointer-style selection of units/targets, multi-part actions decided one after another (like our officers, R9), and a league with a pool of past players (R6).

### B.3 Action masking (R1, R2)
**Idea:** set the scores of illegal actions to −∞ before the softmax, so they get probability 0 and get no gradient.
- ★ Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 2022.

### B.4 PPO and its practical details (R1, B6)
- Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
- ★ Huang et al., "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track 2022: what actually makes PPO work (learning rates, normalisation, …).
- Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", NeurIPS 2022 (MAPPO): PPO with a centralised critic for teams.

### B.5 Asymmetric actor-critic (R5)
**Idea:** the critic only exists during training, so it may see hidden information (Jack's true location) to estimate values better, while the actor (the part that plays) sees only what the player legitimately sees.
- ★ Pinto et al., "Asymmetric Actor Critic for Image-Based Robot Learning", RSS 2018.

### B.6 Reward shaping (R5)
**Idea:** extra rewards of the form γΦ(s') − Φ(s) speed up learning without changing which strategy is best.
- ★ Ng, Harada & Russell, "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping", ICML 1999.

### B.7 Particle filters and beliefs (B4, R4)
**Idea:** represent "where could Jack be" by many sampled hypotheses, move them with a motion model, and drop or re-weight them when observations come in.
- ★ Thrun, Burgard & Fox, *Probabilistic Robotics* (2005), ch. 4 (particle filters).
- Silver & Veness, "Monte-Carlo Planning in Large POMDPs", NeurIPS 2010 (POMCP): particle beliefs + tree search.

### B.8 Self-play, leagues and opponent pools (R6, S4)
- Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games", 2016 (NFSP).
- Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning", NeurIPS 2017 (PSRO).
- AlphaStar (B.2): league training, prioritised fictitious self-play.

### B.9 Episode boundaries (R8)
- Pardo et al., "Time Limits in Reinforcement Learning", ICML 2018: why truncation ≠ termination, and bootstrapping.

### B.10 Hidden-movement pursuit games (R7)
- ★ Nijssen & Winands, "Monte Carlo Tree Search for the Hide-and-Seek Game Scotland Yard", IEEE Trans. Computational Intelligence and AI in Games, 2012. *Scotland Yard* is a close cousin of Whitechapel: hidden movement, a team of pursuers, public clues.

---

## Session log

| Date | Covered | Decisions |
|------|---------|-----------|
| 2026-11-26 | Initial review | — |
| 2026-11-27 | Section 0 walkthrough | Section 0 agreed with clarifications. Added B7 (hideout belief), R8 (per-night training), R9 (police coordination); R6 notes record the alternating-training plan. Way of working: one item at a time. B1 agreed, to be resolved by the R1 port. R1 revised: existing library, no hand-written PPO; proposed PettingZoo AEC + SB3 MaskablePPO (opponent inside the env), Tianshou as fallback. R1 agreed: correct AEC env first; trainer to stay simple and swappable, starting with masked PPO; recurrent and other algorithms only after PPO's limits are reached. Masking declared critical, so primary trainer switched to Tianshou (TorchRL backup). B2 agreed: zero-sum ±1 outcome. R5 agreed: privileged log-belief potential, asymmetric critic, pluggable reward components. B3 agreed (resolved by AEC port). Added B8 (Jack must see public info: clues, empty searches, failed arrests, police beliefs), agreed. |
| 2026-11-27 | B8 clarified; B4/B5/B7 implemented | B8: police-belief inputs for Jack are optional. Implemented `BeliefTracker` (particle filter + hideout posterior) with tests; NavTracker crash fixes; added S8 (flaky test) and G5 (16 vs 15 moves). |
| 2026-11-27 | Review of the belief work | B8 corrected: Jack sees only what a player sees, no police beliefs. NavTracker removed; the UI nav graph now comes from `BeliefTracker.navGraph()`. Motion model: the deadline term stays (rules force Jack to be greedy), the goal bias to be fitted in self-play. Work moves to a new branch `rl-review`; `rlib_mlp` stays untouched. Root `Dockerfile`: missing from the backup copy (not deleted in-session), left as is; added R10 (deployment, later). B6 agreed: no LSTM at first, MLP sanity check then GNN; networks as plain PyTorch modules with a thin per-library adapter. S1 agreed; rule fixes to be done together as one env-correctness batch. S2 agreed (same batch, with G2/G3). S3/G1 agreed: rulebook is the reference; officers may stay put; no truncation, the env raises if a game exceeds 3,000 steps (bug detector). S4 agreed: league rebuilt in the port; pool/Elo/pruning design kept. S5 agreed: uv + pyproject + lockfile, Python 3.11, dependency groups. S6 agreed (rewrite env tests for the AEC env); S7 resolved by R5. S8 agreed (Jack avoids hideout, seeded). G2+G3 agreed: rulebook action model (arrest(X) or search(X); search continues on unsearched adjacent spots until a clue; skip officers with no spots). G4 agreed: coach, alley, token counts, normal-move-into-hideout, double event, all per rulebook. Added G6 (escape declaration optional). G5 verified from rulebook pictures (track V…I|1…15); off-by-one fix agreed; Time of the Crime randomised I–V, mostly I. G6 agreed: declaring escape is a Jack action (rules-exact). P1 agreed: no second engine; only simple, readable optimizations (board loaded once, shared move cache, lean belief arrays) + parallel envs. R2 agreed: consolidated observation/action spec. R3 agreed: GNN design; added Appendix B (concepts + reading guide). R6 agreed and written up as an implementation spec (stages, scripted bots, league, evaluation, code layout). R7 parked as later (IS-MCTS police benchmark after stage 3). R8 agreed: whole-game episodes for real training (γ per side), one night only for stage 0. R9 agreed (sequential officers avoid action-space explosion: ~13 choices per decision vs ~360k joint). **Walkthrough of all items complete.** |
| 2026-11-27 | End-to-end doc review | Fixed stale text (R1 now states Tianshou, R4/R8/S3/P1 superseded parts marked, B2's R8 reference, R3 references); B4/B7 marked fixed (the user approved the belief work); R4 added to the status board; G4's "to verify" resolved against the rulebook; added G7 (later-night police placement can double-book a crossing). |
| 2026-11-27 | Step 2, commit 1 | Old RLlib code deleted (user chose option 1). uv setup done: pyproject + lockfile (Py 3.11), Makefile and server Dockerfile on uv, 38/38 tests pass, Docker image builds. Untracked `league/bank/` checkpoints kept on disk. Note: Tianshou resolved to 2.0. |
| 2026-11-27 | Step 2, commit 2 | Rule fixes S1, S2 (via G2/G3), G3, G5 (15 moves, random Time of the Crime), G7, S8; found and fixed S9 (listener leak). **Correction:** G1 was not a bug (crossing self-loops already allow staying put), so S3 can't happen; the step cap moves to step 3. 54 tests pass, stable over 6 runs. |
| 2026-11-27 | Step 2, commit 3 | G4 done: coach, alley, rulebook token counts, normal-move-only arrival, night-3 double event (police first); belief tracker follows special moves and the double event. 60 tests pass; simulation of 60 games with special moves: 0 errors, truth never at P = 0. |
| 2026-11-27 | Step 2, commit 4 | G6 done: declaring escape is Jack's immediate decision after a normal move onto the hideout (`DeclareEscape` / `SkipDeclare`); out of moves is decided right after the last move; belief narrows the hideout only on declarations. 66 tests pass. |
| 2026-11-27 | Step 2, commit 5 (step 2 done) | P1: board loaded once, one shared move-legality cache, cached location objects, leaner belief arrays: ~2× faster. Found and fixed non-reproducible seeded games (alley order from a Python set). 66 tests pass. **Step 2 complete.** |
| 2026-11-27 | Step 3 (done) | PettingZoo AEC env in `server/rl/`: R2 observations/actions, R5 pluggable rewards with privileged critic inputs, outcomes in `info`, single-night mode, seeding, step cap. PettingZoo api_test passes; 85 tests pass; ~670 env steps/s per core. Fixes B2, B3, B8, S6. |
| 2026-11-27 | Step 4 (cont.) | First stage-0 run stopped at 140k decisions (win rate 1% → 4–8%, not passed). Logging moved to TensorBoard. Belief depletions traced to an over-confident move model (truth always consistent); fixed with `wanderMix=0.3`. Scripted bots in `rl/bots.py`; Makefile rewritten (`make stage0` starts TensorBoard first). 98+ tests pass. |
