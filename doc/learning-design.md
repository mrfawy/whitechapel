# The learning design

How THOTH trains the players of a two-sided, turn-based game, and why it is done this way: what it asks of a game, the networks, how they learn, where each side starts (its base) and the self-play league, how progress is judged, and what gets deployed. It describes the design as it is now, for any game. A game's own document says what its sides see and do, its bots and where its training stands; where an example makes a point clearer, it is Whitechapel's, and marked as one.

What comes next for the framework is in the [roadmap](roadmap.md); how the pieces are assembled in code is in [architecture](architecture.md).

## Principles

1. **The rules are the reference.** A problem is fixed at its root, by making the game follow its rules or the training follow its design, never with a workaround.
2. **Simple and effective.** Maintained libraries instead of hand-written algorithms, readable code, simple optimisations only.
3. **Only legal moves.** Every policy, trained or scripted, can only ever choose a legal action.
4. **Fail loudly.** Illegal actions and impossible game lengths are errors, never silently ignored.
5. **Measure, don't guess.** Training is watched in TensorBoard; win rates come from real game outcomes.
6. **One change at a time.** In discussions (one decision at a time, with pros and cons) and in training (so a result can be traced to its cause).

---

## 1. The problem, for any game

**What we want:** one network per side, each strong enough to play people, **including a person who adapts mid-game**. A person can spot a habit and play on it for the rest of the game, so what counts is how hard each *single* network is to beat. That one network is what gets deployed (section 7).

**How it's framed:**
- **Two learners, zero-sum:** a win for one side is a loss for the other. Each side has its own networks, because in an asymmetric game the two sides see and do different things.
- **The game says its rules, the framework the rest:** a game implements the `Game` protocol and its environment on `TurnBasedEnv` (`core/turn_based_env.py`): each side's observation and legal actions, its rewards and shapers, what the critic may see beyond the actor (its privileged observation), the hidden facts an auxiliary head may predict, and, for graph networks, its graph. The trainer, the league and the research loop know no game ([architecture](architecture.md)).
- **An episode is what the game says it is:** usually the whole game, since what a side does early decides what the other learns later (Pardo et al. 2018 on why a time limit isn't the end of a game).
- **Self-play** is the only source of strong opponents: expert games rarely exist, and scripted bots stop being a challenge once a network beats them.

### Draws and symmetric games

- **A draw counts as half a win.** A game may end with no winner (`EpisodeEnd.winner` is None: Connect Four's full board). Neither side gets an outcome reward, and every win rate counts the draw as half a win for each side: evaluations, matches, the league's table and ratings, the benchmark's scores and the probes. A trace records the winner as `draw`. Whitechapel and the toy chase never draw.
- **A symmetric game has one player for both seats.** When both sides are seats alike (`Game.symmetric`, `core/seats.py`), with the same moves, observations and rewards from either and only the first move apart, a side's network plays either seat. The framework then keeps one population instead of two:
  - **a run** names a seat as its `side` (by convention the first) and trains one player for both. Each training game draws the learner's seat evenly from the game's seed, and the training opponent takes the other seat;
  - **an evaluation** plays each opponent half its games from each seat. It is recorded in total and per opponent as for any game, and per seat as well (`eval/seat/<seat>/<metric>_rate`), which shows how much the first move is worth;
  - **a league** keeps one population, of the first seat, which plays against itself (section 5). It has one main, one main exploiter and one league exploiter, their opponents drawn from that same population. Every pair of players meets in both seatings, with the match's games shared between them; the table is the population against itself, even on its diagonal, and the deployment pick is one player;
  - **a trace's learner** is the player that played every game, in whichever seat, and the probes ask it from the seat it played in each game.

  A two-sided game such as Whitechapel keeps one population per side, unchanged.

## 2. The networks

**Three kinds,** named in a player's options (`net`): `gnn` and `gat`, graph networks over the game's graph (`GraphSpec`), and `mlp`, a flat network over the flattened observation.

**Why a graph network:**
- A board is often a graph. A graph network works on it directly: every location is a node, and each layer lets every node take in its neighbours' state.
- The network gets the board's structure for free, instead of learning from data which location touches which.
- Its weights are shared by all nodes, so a lesson learned in one corner of the board applies everywhere.
- *Example (Whitechapel, Jack against random police on random single nights):* a flat network won 2–7% after 300k decisions; a graph network without message passing 33% at ~100k; with 2 layers of message passing 55% at ~20k.

**The graph** is the game's: its node kinds, and its kinds of link, each with its own weights. Messages travel along every kind of link the game declares.

**Each layer** combines a node's own state with what it receives over each kind of link; with k layers a node sees k links around it.
- **Averaging** the neighbours (`gnn`, GraphSAGE's pattern).
- **Attention** (GATv2, Brody et al. 2022; `gat`): each node learns how much each neighbour matters. It costs about 65% more weights and 4× the computation.
- Which kind, how many layers and how wide is decided by comparing runs that differ in it alone, in the game's study ([the queue](queue.md#comparisons)): trained networks compared at **equal experience** (section 6), each on the benchmark beyond noise.

**The output:** the same small scorer turns every node's vector into the scores of the actions at that node. Then the mask, then the probabilities. It's the graph version of AlphaZero's per-square outputs and of pointer networks.

**The heads** turn the node vectors into scores (the actor) and a value (the critic). By default they are small: each action's score is a linear function of its node's vector, and the critic averages all nodes into one vector and reads the value through one hidden layer. With a head width (`--head-width`), each head is hidden layers of that width (`--head-layers`, 2 by default). That doesn't let a node see further across the board (only the message-passing layers do); it lets the network combine what it already sees in more complex ways, which matters most for a critic judging a whole position from one averaged vector.

**Four networks:** each side's actor (it plays) and critic (it judges positions, used only in training). The two sides share the architecture, not the weights. Each side's critic has its actor's shape unless the config gives it its own (`[<side>.critic]`): a value for the whole position is another job than choosing a move, so its size may well differ.

**The critic may see the hidden truth:** a game may give a side's critic a privileged observation (the asymmetric actor-critic idea, Pinto et al. 2018). The critic exists only in training, so it may see more to judge positions better, while the actor that plays sees only what its side may know. *Example:* Whitechapel's police critic sees where Jack really is.

**Auxiliary heads** ([auxiliary heads](auxiliary-heads.md)): an actor may also get a head per hidden fact its game declares, on the node vectors it plays from, trained on the truth and never played. An actor has them when its shape says `auxiliary` (`[<side>.actor] auxiliary = true`); a checkpoint keeps them, and a network with heads loads one without (fresh heads), as one without loads one with (the heads dropped).

**Swappable:** which networks every new player gets (the actor's kind, width, layers and heads, and the critic's) is one setting handed to every run and to the league. A saved network records its own shapes, so networks of different shapes play each other in one league.

## 3. How a network learns

**The algorithm:** PPO, the standard on-policy method, with masked actions, from the Tianshou library.
- PettingZoo's turn-based (AEC) interface is the core. It's the standard for turn-based games, and it asks only the side to move.
- Not chosen: RLlib (its API churn), SB3 (masking only in one algorithm).
- **Masking:** illegal actions get score −∞ inside the network itself (Huang & Ontañón 2022), so they get probability 0 whatever the training library does, and the game raises if one is ever played.
- **Settings,** each side's `[<side>.ppo]`: by default learning rate 3e-4, GAE λ 0.95, clip 0.2, entropy bonus 0.01, an update every 2,048 decisions, 7 games in worker processes. A side with long games and one outcome at their end wants more decisions an update and a λ nearer 1, so the outcome reaches its early moves. *Example:* Whitechapel's police, about 290 decisions a game, update every 32,768 decisions with λ 1.
- **Discount,** each side's `[<side>.rewards] gamma`: with long games, a γ below 1 can shrink the outcome below the shaping by a side's first decision. *Example:* Whitechapel's police at γ 0.997 valued their outcome at 0.42 by their first decision, so a lost game added up positive; at 1 the outcome counts in full.
- **The auxiliary step,** for an actor with auxiliary heads: after each PPO update, a step of its own on the same decisions: the heads' cross-entropy against the truth, plus a KL guard that keeps the policy where PPO left it (Phasic Policy Gradient's pattern). PPO's loss is unchanged, and a network without heads trains with PPO alone. Its settings are each side's `[<side>.auxiliary]` ([auxiliary heads](auxiliary-heads.md#the-training-step)).

**Where it runs:** the games play in worker processes, one per core, each running PyTorch on a single thread (left to its default, every worker's opponent network would start a thread per core, and the workers would fight over them). A learner trains on the GPU whenever the machine has one, PPO and imitation alike: its networks move there, and each network makes its inputs where its weights are; the game and the players in the workers stay on the CPU. Checkpoints are saved from the CPU, so they load anywhere.

### Rewards

- **The outcome:** +1 to the winner, −1 to the loser, at the end of the game.
- **Event rewards:** a game may reward events on the way (`eventRewards`), zero-sum. *Example:* Whitechapel pays each night Jack gets home, ±0.25, so a game has up to four outcomes instead of one. The game's reward settings refuse event rewards that could outweigh the outcome: a loser's total must stay negative.
- **Shaping**, to guide each side's moves towards those outcomes, always **potential-based**: a reward of Φ(after) − Φ(before) between a side's own decisions, paid at once (Ng et al. 1999). Where a stretch of play ends (the game's end, or where the game says one does: `shapingRestarts`), Φ returns to its value at the side's first decision of the stretch, so **a stretch's shaping adds up to exactly zero**: it moves reward earlier, never adds any (`core/turn_based_env.py`). It can't change which strategy is best or what a game totals; it only makes the right direction easier to find.
- **Each side's Φ is one shaper,** named in the run's rewards (`[<side>.rewards] shaper`): a formula registered by side and name in the game's shaper registry, with `none` (the outcomes alone) always available. Which shaper teaches best is decided by comparing runs that differ in it alone, in the game's study ([the queue](queue.md#comparisons)).
- **Hidden information may be used in a reward,** because the network that plays never sees it.
- **A game totals its outcome and its event rewards, and the loser's total is always negative** (a game's tests check it on whole games, for both sides).
- **Win rates come from the real game outcomes**, never from reward sums, so shaping can't make a loss look like a win.

**Measuring a shaper before training it:** a potential helps as much as it predicts the outcome (the best potential is the true value), so a new one is first scored on recorded games: how much of the stretch's outcome a logistic fit on it explains, and its AUC, next to the shapers already in use; and how much it moves a decision, so its scale can match theirs. Only then is it trained, in runs compared on the benchmark. *Example:* Whitechapel's formation potentials were scored this way and predicted less than the route term already in `pursuit`.

### A training run

A training run is the building block of everything else: a warm-up, a study's jobs, every league learner's step:
- One side's network is changed by an **objective**: `ppo` learns from playing **frozen opponents** (scripted policies, saved networks, or a mix of several with one drawn per game by weight), `imitate` copies a teacher's moves from its games against them (section 4). A run's definition names them by spec, and the trainer makes them in the run's process; the league fills it from its rules, and a run by hand or a study's job from a file ([runs](runs.md)).
- **Evaluation:** at its start and every `eval-every` decisions (an imitation: after each round), the learner plays a batch of games against its eval opponents (the training opponents unless the run names others), each its exact share by weight, on seeds drawn from the run's seed, as matches whatever the objective. Its win rate is logged, all together and per opponent, next to the side's random bot's on the same games as the baseline.
- **Patience:** a PPO run stops once `patience` evaluations in a row show no gain beyond noise over its last gain (section 6's rule; [runs](runs.md#how-a-run-trains-and-ends)); 0 trains the whole budget. A run stops only once it stops making progress, never on success (section 8). A league's runs have none: each trains its whole budget (section 5).
- **Two networks are kept:** the best evaluation's and the last. The best is not trustworthy as "the result": the first evaluation, before any learning, counts too, and the best of several noisy evaluations favours a lucky one. So the league always keeps the **last**.

## 4. Starting a side

**A base:** every league learner of a side starts from the side's **base**, and every reset returns to it (section 5). The league's config names it for every side; there is no default, since where a side starts is the league's first choice:
- **a checkpoint:** an earlier league's pick, or the network of an imitate run (a warm-up, below), taken as it is, its shape included; the side's actor table may only turn its auxiliary heads on or off;
- **`new`:** a new network of the side's shape (its actor and critic tables), drawn from the league's seed. Self-play from scratch: right for a game whose bots are weak or whose random start still wins sometimes.

The league keeps its own copy (`base/<side>.pt`), made when it starts, so a resumed league keeps the base it started from.

**Why a warm-up:**
- A network with random weights against strong opponents almost never wins, so the outcome reward never comes and nothing is learned (section 9).
- So a side's network can first copy a **teacher**, as AlphaStar's agents start from a network trained on human games: a sensible bot, or an earlier league's pick. The league then only has to improve on it.
- A warm-up is an imitate run like any other (section 3): whoever starts a league decides whether a side starts from one, and names its last network (`last.pt`) as the side's base.

**How a warm-up copies** (an imitate run, `[<side>.imitate]`):
- **The teacher and its opponents are the run's:** its `teacher` (a scripted policy by name, or a checkpoint), copied from its games against the run's training opponents, which also play the evaluations.
  - **An earlier league's pick teaches better than a bot:** it started from the bot and improved on it, so it holds the bot's skills and more. A new, larger network then starts where the earlier league ended; if it climbs past its teacher, its size made the difference.
  - **One teacher per side:** copying two would blend their moves into a play that switches plans mid-game.
  - **Agreement reads lower than a bot's:** a network samples its moves, so the move it played isn't always its likeliest one, and the copy can't match it every time even when it plays alike. The win rates are what to compare.
- **Each side its own shape:** a warm-up makes one side's network, of the run's shape, so one side's network can be larger than the other's.
- **What the network learns:** the actor the teacher's moves (cross-entropy over the legal moves); the critic the returns of the games played (the same rewards as in training), so the first PPO updates judge moves by a sensible value.
- **In rounds** (DAgger; [imitation learning](imitation-learning.md)): the first round copies the teacher's own games; each round after it, the network plays its own games, the teacher labels its positions, and the network trains on everything recorded so far, its critic on the returns of its own games. The rounds go on while they gain, as a PPO run's evaluations do: they stop once `patience` rounds in a row gain nothing beyond noise in their win rate, so a copy that still improves isn't cut short. Each round's epochs stop once they gain nothing on held-out decisions. It matters most for a teacher that knows what the side can't (a benchmark): in its own games its position alone would tell a copy what to do; on its own positions the copy learns what the teacher would do given what the side sees.
- **The recording** plays in worker processes, one per core; a game whose decisions follow each other closely keeps only one in several.
- **Its verdict,** in the run's report: the network's win rate against its eval opponents next to its teacher's, on the same games, and how often its likeliest move is the teacher's on decisions it didn't train on. A copy that wins about 80% of what its teacher wins is a fair start.

## 5. The league

**Why a league:** fixed opponents stop teaching once they're beaten, and a network trained against only its latest rival forgets how to beat the earlier ones (strategies go in circles). The league keeps every past player and trains each side against the whole population.

**The words used below:**

| | |
|---|---|
| **run** | one network training against fixed opponents for its budget of decisions, from a saved network; section 3 |
| **snapshot** | the network at the end of a run; it joins the population as a new player, and the next run of the same learner continues from it |
| **learner** | one of a side's three roles (main, main exploiter, league exploiter): a line of runs, each continuing from the last snapshot unless the learner resets |
| **reset** | the learner's next run starts from the base again, not from its last snapshot |
| **base** | the side's `base` (section 4): a checkpoint (an earlier league's pick, a warm-up's network) or a new network of its shape; where every learner starts and every reset returns |
| **population** | every player of a side: its pool (scripted policies and checkpoints) and every snapshot that joined; no player ever leaves |
| **pool, benchmark** | each side's roles in the config: its fixed pool, in the population from the start; what it is measured against and never plays |
| **generation** | one round of the league: six runs (per side a main and two exploiters), then matches between the new snapshots and the population; the progress plots get one point per generation |

So a main improves once per generation, through its one run: generation 7's main continues from generation 6's snapshot.

**Why this kind of league:** it is AlphaStar's league (Vinyals et al. 2019, Methods, "Populating the League"), our reference implementation: its roles, its formulas for the opponents, and a population no player leaves.
- **AlphaStar's roles:** each side has three learners. The **main** is the network we deploy; the **main exploiter** looks for the main's weaknesses, as a person studying it would; the **league exploiter** looks for blind spots of the whole population. The main learns from what both exploiters find.
- **AlphaStar's formula for the opponents:** a learner draws its opponents by prioritised fictitious self-play (PFSP): each weighted by how hard it is for the learner, from the learner's win rate x against it, so it trains most against what it loses to, and not at all against what it always beats. One mix for every learner (a Nash mix of the population, as PSRO solves) would collapse to a single player whenever one beats all the others: half a main's games would go to the newest player alone, and the weak spots older players still find would go untrained.
- **AlphaStar's population:** every snapshot stays a player for good. An old strategy the main has stopped beating is still there to train against, and a main's worst case counts everything the league ever produced. Its table is the games training plays (below), as AlphaStar's payoff table is, so a larger population costs no more matches.
- **Generations instead of AlphaStar's asynchronous learners:** all learners train in turn, one run each per generation, so a run is reproducible and the league resumes exactly after a crash. One generation is one AlphaStar snapshot interval: a learner trains its whole budget in it, as AlphaStar's train a fixed number of steps between snapshots.
- **A league stops once it stalls:** AlphaStar's league ran for a set time; this one runs generation after generation until its verdict says it has stalled (section 6), so a hypothesis is pushed as far as it goes and a league that has stopped learning spends nothing more. `generations` sets a length instead, for a test or a comparison at equal experience.

**Every decision from win rates, one rating to read them:** what the league decides, it decides from win rates, as AlphaStar does: each learner's opponents (PFSP), whether a main exploiter has exploited the main, the main's verification opponents, and the deployment pick (the worst case, section 7). Every player also gets a rating, the framework's one rating (below), shared with the benchmark: it ranks the standings, draws the ratings plot and tells the summary whether the newest players are the strongest (section 6). It decides nothing.

**The population:**
- **Members:** each side's pool (scripted policies and imported networks, e.g. an earlier league's picks), and every snapshot the league adds.
- **Frozen:** a snapshot never changes once it joins, and never leaves.
- **Player ids** count up as members join, so a member's id says when it joined; the payoff table (section 6) orders its rows and columns by them.

**The table and the ratings:**
- **The table:** the games training plays, giving the first side's win rate for each pair that has met (the payoff table, section 6). A run's last evaluation, its snapshot against each of the run's opponents (`train-eval`, 100 games shared by the run's mix, on fixed seeds), is kept with the run and becomes the snapshot's matches when it joins. So a learner's games go mostly to the opponents its mix weighs most, a pair whose players never trained against each other keeps an empty cell, and wherever a decision needs a win rate a pair that hasn't met counts as an even game (AlphaStar's rule). Beyond the runs, the league plays only the pools' matches at its start, the mains' extra games against their fixed pool (section 6), the main exploiters' probes and the benchmarks' games.
  - **Why the last evaluation:** it is the snapshot's own play, the network that joins, against the opponents the run trained against; the games before it were played by earlier versions of the network.
- **The ratings:** one Bradley-Terry model fitted by maximum likelihood to every game of its table and the benchmarks' games: the model Elo approximates, on Elo's scale (400 points for odds of ten to one), fitted from all the games at once instead of updated game by game. It is the benchmark's fit (`train/rating_fit.py`, [the benchmark](benchmark.md)), so a league's ratings read like a study's.
  - **One scale for both sides:** in a two-sided game the two sides are fitted together from their games against each other, the first side's first pool player pinned at 0. A rating says how a player does against the other side's whole population, and the side's ratings rise as it gets stronger against it.
  - **Its noise** comes with it, from the fit: two standard errors, about ±50 points for a player with 200 even games, ±25 with 800.
  - **It moves as the league plays on:** every redraw fits all the games, so an old snapshot's rating can shift a little as later players' games come in (AlphaStar's MMR plots, by training time, are drawn the same way).
  - **What it can't say:** a rating orders players along one line. Where strategies go in circles (A beats B, B beats C, C beats A) no line holds, and a player beating many copies of one weak strategy can rate higher than it plays (Balduzzi et al. 2018, section 9's first league). That is why no decision rests on it, and the payoff table shows the cycles it hides.

**A league is one folder,** `training/leagues/<name>/`, holding everything it uses and makes, so it can be copied, archived or deleted as a whole:

| | |
|---|---|
| `league.sqlite` | the registry: players, runs, matches, decisions |
| `report/` | the progress plots and the summary (section 6) |
| `base/<side>.pt` | its bases: the config's `base` checkpoint copied, or the new network it made |
| `imports/` | the checkpoints of the sides' pools, copied in when it starts |
| `runs/<run>/last.pt` | every training run's snapshot |
| `deploy/<side>.pt` | its deployment pick (section 7) |

Every `.pt` is a whole checkpoint: the actor and the critic, with the network's kind and shape. What carries over to a later league is a league's `deploy/` picks: the later league's config names them as its sides' bases or pool members, or a warm-up as its teacher.

### The three roles

Per side:

| | Main | Main exploiter | League exploiter |
|---|---|---|---|
| **Purpose** | the network to deploy: strong against everything | find the main's weaknesses, so the main learns to cover them | find what no member of the population beats |
| **Starts from** | the base (generation 1) | the base | the base |
| **Trains against** | the other side's current main, its players by PFSP, and the players it does worst against (below) | the other side's new main, with a curriculum while it can't win (below) | the other side's players by PFSP (below) |
| **Joins the population** | after every run | when it beats the main far more often than its side's players do (below), or after 2 runs | after every run |
| **After joining** | continues from its snapshot: **never resets** | **always resets** to the base | resets to the base with **25% probability**, otherwise continues |
| **AlphaStar** | 35% self-play, 50% PFSP over all past players, 15% forgotten players and exploiters; a snapshot every 2·10⁹ steps | the current mains; half of its games over past mains while it wins under 20%; joins on 70% or after 4·10⁹ steps | PFSP over all past players; joins on 70% against everyone or after 2·10⁹ steps |

The timeouts keep AlphaStar's proportions in generations: the main exploiter gets two main intervals to exploit a main, and the league exploiter one.

**The main's opponents,** drawn per game:

| Share | Opponents | Why |
|---|---|---|
| 35% | **the other side's current main** (self-play) | keep up with the opponent that will be deployed; the quickest learning signal |
| 50% | **PFSP:** the other side's players the generation started with, each weighted (1 − x)² by the main's win rate x against it (AlphaStar's f_hard), from its snapshot's matches; an even game for a pair that hasn't met | train most against what it loses to, however old; nothing against what it always beats |
| 15% | **verification:** the other side's past mains and main exploiters that the main does worse against than on average. With x its win rate against one and r its mean win rate against all the other side's players it has met, the candidates have x < r, weighted by r − x. | don't forget how to beat old strategies; learn from the weaknesses the exploiters found. This is AlphaStar's "forgotten players it can no longer beat", measured by the main's own standard: the paper's (1 − x)² would be nearly flat for a side that wins 10–30% against almost everyone, as in a lopsided game. With nobody below its mean (or generation 1), this share goes to self-play, as in AlphaStar. |

**The main exploiter's thresholds, relative to its side's players:** in a lopsided game AlphaStar's 70% and 20% can't be used as they are: the weaker side's exploiter would hardly ever join before its timeout, and the stronger side's would join at once.
- So an exploiter is measured against what its own side's players already achieve against that main. Call m their share of the main's games against them, and e the exploiter's win rate against the main. When the exploiters start, the main's games are its run's last evaluation, so m counts most the players its training weighed most, those it found hardest.
- **It has exploited the main** when e ≥ m + 0.4·(1 − m): it closed 40% of the gap between its side's players and always winning.
- **It is struggling** when e < 0.4·m.
- In a fair game (m = 50%) these are AlphaStar's 70% and 20%. If a side's players beat the other's main 15% of the time, its exploiter has exploited the main at 49% and is struggling below 6%; at 85%, it has exploited the main at 91% and is struggling below 34%.
- **Why its side's players:** an exploit is a weakness the side hadn't found. If its players already beat the new main most of the time, matching them is no finding. m is taken when the exploiters start, before any of them joins, and recorded, so a resumed league measures against the same value.

**The main exploiter's opponents:** the other side's **new** main, the one trained this generation.
- **A probe** starts each run: a match of the exploiter's starting network against that main.
- **If it isn't struggling:** all its games are against that main.
- **If it is struggling:** half its games are against that main, the other half against the other side's past mains, weighted by x(1 − x): those it beats about half the time teach the most. Here x is its win rate against each, from probe matches against them too.
- **The check** is its run's last evaluation against that main, the opponent of most of its games: no match of its own. The exploiter joins if it has exploited the main, or if this was its second run since its reset.
- It continues from its own weights between runs until it joins. A main that holds out for a whole timeout still gets the exploiter's snapshot as an opponent, as AlphaStar's timeout adds one.

**The league exploiter's opponents:** the other side's players the generation started with, alone, by PFSP weighted min(0.5, 1 − x) by its win rate x against each (AlphaStar's "linear capped"): every player it doesn't mostly beat alike, so it looks for blind spots across the whole population, not in one player. After a reset (and in generation 1) it has no snapshot yet, and every pair is an even game: it trains against every player alike. Its 25% reset is decided by a seeded draw recorded in the registry, so a resumed league makes the same decision.

**Why the generation's players:** the players that join during a generation (its new mains and exploiters) wait for the next generation to be anyone's PFSP opponents, so a learner's opponents don't depend on which runs ended first, and a resumed league trains against the same ones.

### One generation

1. **Mains:** both sides' mains train their budget (150k decisions of whole games by default), side by side. Both snapshots join, their runs' last evaluations their matches.
   - **Why the main gets the most:** it is what gets deployed. With every run at one budget, a main got a third of its side's training and its strength didn't move. The exploiters' job, finding a weakness, takes less (50k by default).
2. **Exploiters,** all four side by side:
   - each main exploiter first probes the new main, then trains its budget against it;
   - each league exploiter trains its budget against the other side's players by PFSP;
   - once all four have trained, each main exploiter is checked on its run's last evaluation and joins and resets, or keeps its weights for the next generation; each league exploiter joins, then resets or continues.
3. **The mains' pool games:** every main plays up to 100 games in all against each player of its fixed pool (the other side's pool), its run's games against them included, continuing the pair's seeds: its strength (section 6) is measured on them.
4. **The benchmarks:** each side's benchmark plays every player of the other side it hasn't met (100 games each). The progress curves and plots get their point for the generation.

**Generation 1:** all six learners start from their side's base; the population starts with the sides' pools.

**Whole budgets and last snapshots:** a league run trains its role's whole budget. A run's patience (section 3) suits a run that tests an idea, not a learner of a league: against a population that changes every generation and is weighted to what beats it, a main gains slowly and noisily, and patience would read that as no progress and stop it within an evaluation or two, so the exploiters would find its weak spots and it would never train long enough to close them. What stops is the league as a whole, once it stalls (section 6). Each side's runs are evaluated every `eval-every` decisions of its `[<side>.ppo]`, and the league keeps the run's last network: a run's "best" network can be its untrained start (section 9).

**Each side's budgets:** each side has its own budgets, a main's run and an exploiter's run, the same for both sides by default. A side whose task is harder can get more. A budget of 0 freezes a side: its runs happen and are evaluated, their snapshots join and play their matches, the players are rated and the picks are made, but its weights never change, so the other side trains against networks that hold still. That tests whether a side that stalls in self-play learns when its opponents stop moving.

**Unattended by design:** every step is recorded as it happens: each run with its last evaluation's games, each probe, check and reset decision, each snapshot joining, each match. After a crash or reboot the league resumes where it stopped and never redoes finished work. It runs for days without anyone watching, until stopped.

**Cost:** each generation has six training runs, the main exploiters' probes, the mains' games against their fixed pool and the benchmarks' games against the new players. The table costs nothing more: a run plays its last evaluation anyway. Matches and probes play in parallel, one per core; their seeds are fixed, so playing them apart changes nothing.
- **The same cost in every generation:** a new snapshot plays its run's opponents, not the whole population, so a generation's matches don't grow with the generations played, as in AlphaStar's league.
- **Runs side by side** (`parallel-runs`, 2 by default): a run keeps only part of the machine busy, since its game workers wait on the learner's network, so the runs of a step share it. Each run trains in its own worker process; its log lines carry its generation, side and role.

**Design first, then a big network:** the league's rules are settled with a small, fast network, so several generations take hours. Only once the progress plots show a healthy league does a slower, larger network get its days-long run.

## 6. How progress is judged

The measurements, how each is made, and which levers a pattern of them points to: [Reading a league](diagnostics.md).

**Reading any number:**
- **Noise:** a win rate over n games is uncertain by about ±1/√n: ±15% over 40 games, ±20% over 20, ±5% over 400. Differences inside that band mean nothing; trends over several evaluations or generations do. "Beyond noise" is two standard errors of the difference (`train/estimate.py`).
- **Baselines:** a random learner's win rate against the same opponent; the scripted policies against each other.
- **Compare at equal experience:** two versions are compared after the same games and decisions (the same base, the same number of league generations), or each pushed to its limit (each league run until it stalls), not after the same time. The goal is the strongest player; time is only how long we wait. A slower network that learns more from the same games is the better learner.

**A warm-up:** its run's verdict: the copy's win rate next to its teacher's, and how often it picks the teacher's move.

### A run: did its training help?

**A run's gain** is how much better the network got during that one run: its win rate against the run's own opponents at its end, minus the same at its start.
- **Where:** the league's log has every evaluation, and each run's own TensorBoard run shows them as `eval/win_rate`; the league's `train/<side>_<role>_rate` is the end of each run, one point per generation.
- **Reading it:** two 100-game evaluations differ by up to about ±14 points by chance alone, two 400-game ones by about ±7.
  - **Gains above that, run after run:** the runs are long enough to learn.
  - **Gains around 0, run after run:** the runs are too short to move the network, or the side has stalled (the game's own document keeps what was measured when one did).
  - **Losses, run after run:** training undoes something, e.g. a network copied from a teacher drifting from it in its first runs.
- **Gain and strength answer different questions.** A run's gain says whether the run beat its *current* opponents better; strength (below) says whether the main beats a *fixed* yardstick better from one generation to the next. A main can gain in every run without getting stronger, if it only learns to counter the latest opponents; that is what the league's past players and its PFSP are there to prevent.

### The league: is there still something to learn?

The league runs for days, so the question that matters is whether it is still learning, or has stalled and can be stopped. Three plots answer it, after AlphaStar's league plots (Vinyals et al. 2019, Fig. 4).
- **Where:** they are redrawn after every generation, in TensorBoard's Images tab (`progress/…`, with a slider through the generations), and as PNG files from `make league-report` (`make remote-report` on the training machine).
- **What they are made from:** the league's table (its runs' last evaluations, the pools' first matches, the mains' extra games against their fixed pool) and the benchmarks' games (section 5). Nothing from the game engine.

**1. Ratings** (`progress/<side>_ratings`): is the side getting stronger, and how close is it to the best it could play?
- **What it shows:** each snapshot's rating (section 5) by the generation it joined:
  - **the mains** as a line with its band of two standard errors, **the exploiters** as markers;
  - **the lower line:** the best rated player of the side's own pool, what its sensible scripted players and earlier picks reach;
  - **the upper line:** the side's benchmark, a player that knows what the side can't (*example:* Whitechapel's cheater knows where Jack is), rated with the players from its games against every player of the other side. It is very strong but not perfect, so it is a near-ceiling, not the optimum;
  - **a star** on the deployment pick (section 7).
- **How to read it:**
  - **Mains rising, generation after generation:** each main does better against the other side's whole population than the last.
  - **Mains flat, the newest level with the older within their bands:** the side has stopped getting stronger.
  - **A main on the lower line** plays no better than a scripted player; the closer it climbs to the upper line, the closer it is to playing as if it knew what it can't. A side without a benchmark has no upper line.
  - Every redraw rates all the snapshots again from all the games, so the curve is the league's current view of each generation, not what was drawn then.

**2. Strength** (`progress/<side>_strength`): is the main getting stronger against a yardstick that never moves?
- **What it shows:** each snapshot's win rate against a **fixed pool**, by the generation it joined.
  - **The pool:** the other side's `pool` (its config's when the league started). It never changes, so the yardstick is the same in every generation.
  - **The main** is a line with its band of two standard errors: 100 games against each pool player, so a few hundred in all, about ±6%.
  - **The exploiters** are markers, from the games their runs played against the pool, so they are more uncertain; a main exploiter, which trains against the main, usually has none.
- **How to read it:**
  - **Rising:** the main is learning.
  - **Flat inside its band for several generations:** it has stopped getting stronger against this pool.
  - **Flat at the top:** it beats the whole pool, which can no longer measure it. From then on, the ratings carry the signal; strong checkpoints in the pool delay this.
- **Why a fixed pool next to the ratings:** a rating is fitted on a population that grows, and a model stands between the games and it; a fixed pool's win rates compare across generations with neither.

**3. The payoff table** (`progress/payoff`): where are the counters and cycles?
- **What it shows:** the first side's win rate for every pair of the population that has met, rows the first side and columns the second, each labelled by id and kind (M main, E main exploiter, L league exploiter, I import), or by name for a scripted policy. Grey cells never met: a player meets the opponents its run trained against, and the later players whose runs trained against it.
  - **Colours** are centred on the table's mean, not on 50%, because a game can be lopsided: red cells favour the first side more than on average, blue ones the second.
- **How to read it:**
  - **Healthy:** "newer beats older": newer players of each side do better against the other side's older ones.
  - **Off-pattern cells:** a specialist counter (an exploiter's whole row or column standing out), or a cycle, which no rating shows.
  - TensorBoard's slider shows earlier generations' tables.

**Reading them together,** with the main exploiters' record (the scalars below):

| Strength (fixed pool) | Mains' ratings | Main exploiters | What it means | What to do |
|---|---|---|---|---|
| rising | rising | win less against the main | learning well | keep going |
| flat at the top | rising, or level | win less against the main | still learning, past the pool's reach: the main covers what its exploiters find | keep going; the verdict carries the signal |
| flat in its band | flat, the newest level with the older | still exploit the main | the networks keep changing but don't get better: the runs find no real improvement | more budget per run, or a larger network, rather than more generations |
| flat in its band | flat | time out | converged at this skill: an exploiter's run finds no weakness in the main | stop, and deploy (section 7) |
| falling or jumping | jumping | any | going in circles, or forgetting | read the payoff table for cycles; check that the main's verification share keeps the old strategies |
| below the sensible bot | on or below the lower line | any | the networks aren't competitive yet | check the bases (section 4): a warm-up's verdict, or a new network against strong opponents |

**The summary,** for the stop decision without reading every plot: `make league-report` prints it and writes it as `summary.txt` beside the plots. It measures a league's learning the way AlphaStar did, by its mains alone, relative to what the league produced, and per side gives:
- **the mains' rise:** the best rating among the side's mains of the last 3 generations, next to the best among its older mains. A rating is fitted from every game a main played, its exploiters' among them, so a main that beats what it meets better than before rates above its older selves;
- **the main exploiters' fall:** the main exploiters' win rate against the side's main in their checks of the last 3 generations, next to the 3 before, and whether the latest still exploited it. A main that learns what its exploiters find leaves them less to win;
- its benchmark's rating, when the side has one: the ceiling, with the side's players between their sensible bot and it.

It ends with a verdict:
- **Too early to tell:** fewer than 6 generations (the exploiters' measure compares two windows of 3), or no older main to compare.
- **Still learning:** a side's best main of the last 3 generations rates above its best older main beyond noise, or its main exploiters won less against its main than in the 3 generations before, beyond noise (a tie is not progress).
- **Stalling:** neither. When a main exploiter still exploits the main then, the verdict says so: the main has more to learn, and its recipe doesn't teach it.

What the verdict leaves out, and why:
- **The fixed pool** (plot 2): a weak pool (Connect Four's scripted bots) is beaten every time within a few generations, and then stays flat whatever the main learns. It is plotted, and never decides.
- **The exploiters' own ratings:** an exploiter rated above the mains shows a weakness the main hasn't learned to cover, not that the league is learning; counting it would keep a league going whose mains no longer move.
- **Absolute strength:** the league's measures are relative, so they never saturate, but they say only that the main beats what the league made. How strong it is is for a ruler held out of training, as AlphaStar's validation agents and human opponents were: a study's benchmark, which measures the league's pick after it ends.

**When it stops:** at its first "stalling" verdict (`progress.stalling`): neither side's mains rise and neither side's main exploiters fall; a league with a set `generations` runs that many instead. AlphaStar trained for a set time and had no stop rule; this one is the framework's, to spend no compute on a league that no longer learns. The league can also be stopped at any chosen time (its stop flag), since the deployment pick is valid at every point.

**The scalars behind the plots,** one point per generation in TensorBoard's Scalars tab, for detail:

| Measure (tag) | Meaning | Healthy |
|---|---|---|
| **strength** (`strength/<side>_main`) | the latest main against the fixed pool, as in plot 2 | rises, until the pool is beaten |
| **main's worst case** (`main/<side>_worst_case`) | its lowest win rate against any opponent it has played `worst-case-games` games against | rises, or holds while the population grows stronger. **The deployment criterion** (section 7). |
| main's rating (`main/<side>_rating`) | the latest main's rating, as in plot 1 | rises |
| yardstick (`yardstick/<side>_vs_<bot>`) | the main against each scripted policy of the other side | rises, then holds |
| main exploiter's probe and check (`exploit/<side>_main_exploiter_probe`, `…_check`, `exploit/<side>_side_vs_main`) | how the main exploiter did against the main before and after its run, next to its own side's players' rate against it | the check falls over time: the main gets harder to exploit |
| runs to exploit (`exploit/<side>_main_exploiter_runs`, `…_exploited`) | how many runs a main exploiter needed, and whether it exploited the main or timed out | rises, then timeouts: the main gets harder to exploit (AlphaStar saw its main exploiters weaken over time) |
| population (`league/<side>_population`) | members | grows by two or three a generation (a main exploiter joins only once it has exploited the main or timed out) |
| bots' ratings (`bots/<side>_<bot>_rating`) | each scripted policy's rating | holds: fixed players, they anchor the scale while the networks climb past them |
| training win rate (`train/<side>_<role>_rate`, `…_random_rate`) | each run's win rate against its own training opponents, next to a random learner's | well above the random learner's |

## 7. The result: what gets deployed, and comparing versions

- **The deployment pick:** per side, the main snapshot with the **highest worst case**: its lowest win rate against any opponent it has played at least `worst-case-games` games against (20 by default), every exploiter snapshot, scripted policy and import included. Ties go to the best average.
  - **Why the worst case:** a person who adapts will find a network's weakest spot, so the network hardest to beat by *anything* the league produced is the safest to deploy. The best average would reward beating weak players.
  - **Why a minimum of games:** the table is the games training plays, so a main may have met a player for a few games only, and a few games are too noisy to be a weak spot (a rate is uncertain by about ±45 points over 5 games, ±20 over 20).
  - Only mains are candidates: each has played its fixed pool on 100 games, the opponents its training weighed most, and every later exploiter whose run trained against it, so their worst cases compare fairly.
  - It is the framework's one answer to "which player is the best": the hardest to beat, as the benchmark's best member is the one of the highest worst match.
  - `make remote-best` writes them to the league's `deploy/` and copies that folder off the training machine, which isn't needed after that.
- **Comparing two versions** (two kinds of network, two reward designs, …): both start from the same base and train until each stalls, or for the same `generations`. Then every version's deployment pick of one side plays every version's pick of the other on the same 400 games: against the same opponent, the better player wins more. A run config with a budget of 0 plays them and trains nothing ([training manual](training-manual.md#7-taking-the-result)).

## 8. Scripted policies

Scripted policies are hand-written players that a game registers by side and name (`core/policy_registry.py`). They are the first opponents, the baselines that give the pass marks meaning, the teachers of the first warm-ups, and permanent members of every league's pool. Every one uses only what its side may know, and only legal moves, except a **benchmark**: a player that knows what its side can't, named as a side's `benchmark` and never in its `pool`. In the population it would be every learner's hardest opponent, and the other side would train against a cheater; instead it plays every player of the other side once, its games rate it with the players, and its rating is the upper line of its side's ratings plot (section 6). Which policies a warm-up copies, or a league plays or measures against, is the config's (a run's teacher, each side's pool and benchmark), never the trainer's.

An **oracle** is a seat's perfect player, for a game that has one (a solved game: Connect Four's is BitBully's solver), registered apart from the scripted policies (`core/oracle_registry.py`, one a seat). It never trains anything: not a teacher, an opponent, a pool or a benchmark member, since every one of those is made from the scripted policies and none can name it. A learner that met it would be handed the answer, and the study could no longer say what the framework learns on its own. It only measures, for the person: `make oracle` plays an agent in every seat it plays against the other seat's oracle, beside perfect play's record there (that seat's oracle against the same), the ceiling (in Connect Four 100% from the first seat, 0% from the second). Where a seat's rival has no oracle the seat isn't measured, and where the seat has none of its own it has no ceiling, so an asymmetric game with an oracle for one side is measured from the other. The research agent never runs it nor reads its measurements (training/oracles/<game>/), so the yardstick stays held out.

## 9. Lessons that shaped this design

What earlier attempts taught, in the framework's terms; the measurements behind them were Whitechapel's.

- **A flat network can't generalise across random games,** and a graph network can (section 2).
- **Shaping must be strong enough** to guide exploration from random weights; past the start it hardly matters. *Example:* Jack's distance shaping at 0.1 was too weak and 1.0 worked; later, two runs from the same network with and without it ended the same within noise.
- **Skills on part of a game don't carry over to whole games:** a Whitechapel Jack winning 85% of single nights won 0% of whole games. Hence training on the episode that will be played.
- **A network from random weights can't start against strong opponents:** a league's first player of a side ended its run at 0%. Hence a warm-up for such a side.
- **A warm-up of training runs left the networks below the bots,** a ladder of runs against bots taking hours, where copying the bots reaches their level in under an hour. Hence a warm-up by imitation.
- **A league run needs a real budget:** at 20k decisions a run (about 10 PPO updates) runs barely moved their networks, and the mains' strength stayed flat. A best response to a changing mix, over whole games, needs more.
- **Measure with enough games:** two evaluations of the same network on 100 games differed by 10 points; 20-game matches left the exploitability swinging by ±0.1 from one generation to the next. Hence larger run evaluations (400 games in long leagues), and 100 games for each main against each player of its fixed pool.
- **A long game with one outcome teaches little per update:** when a game is hundreds of decisions, decided by many later choices of both sides, even a critic that knows the hidden truth explains about 10% of how it ends, so an update's outcomes are mostly luck and the policy moves without winning more. More games an update, λ 1, event rewards and auxiliary predictions are the framework's answers; which of them a side needs is measured, not assumed.
- **A reward must total negative for a loss:** potentials dropped to 0 at a stretch's end paid a bonus for every stretch played, and a lost game totalled positive. Hence shaping that returns to its stretch's start, and reward settings that refuse event rewards that could outweigh the outcome.
- **The first league learned, but wasted most of its training** (Elo ratings, an opponent pool weighted by Elo, a hurdle to accept new networks):
  1. **Copies crowded out the strong opponents:** with ten similar networks in the pool, the strongest bot came up in only 14% of the other side's games.
  2. **The hurdle accepted almost everything,** and as an early stop it ended most runs at a fifth of their budget.
  3. **Over half the "new" networks were copies of their parents,** because a run's "best" network can be its untrained start.
  4. **Elo misled:** networks topped the ratings by beating weak copies; by Nash averaging over the same matches they rated far lower.
  - **Hence** opponents weighted by each learner's own win rates against them (AlphaStar's PFSP), the deployment pick by its worst case, ratings fitted from all the games at once that decide nothing, runs that stop only on no progress, and last snapshots.

## 10. Making a change

What a change means for training:
- **Reward settings or a side's shaper, what a side observes, or the network kind:** earlier networks learned another task. Try it in runs of the game's study first ([the queue](queue.md)), then a new league, from new bases (a new warm-up, or `new`). Networks with different inputs can't be loaded into the new design at all, so old imports must go too.
- **A warm-up's teacher or recording:** a new warm-up, and a league from its network.
- **League settings** (shares, budgets, match length, the exploiters' thresholds and timeouts): a running league can continue with the new settings; it keeps its population and results.
- **A new scripted policy:** new leagues include it from the start.
- **A game rule:** everything trained before played another game. Check the scripted policies against each other again, then retrain.
- **Always:** `make lint` and the tests pass (they also run on every pull request) before the training machine gets new code; one change at a time; versions compared at equal experience (section 7).

How to run, follow and continue the training is in the [training manual](training-manual.md).

## Reading

Where the ideas come from. ★ = start here.

**Graph neural networks** (section 2): every node holds a vector; in each layer it collects its neighbours' vectors, combines them with its own, and passes the result through a small network whose weights are shared by all nodes.
- ★ W. L. Hamilton, *Graph Representation Learning* (2020), chapters 5–7.
- Gilmer et al., "Neural Message Passing for Quantum Chemistry", ICML 2017.
- Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks", ICLR 2017.
- Hamilton, Ying & Leskovec, "Inductive Representation Learning on Large Graphs", NeurIPS 2017 (GraphSAGE: our `gnn`).
- Veličković et al., "Graph Attention Networks", ICLR 2018.
- ★ Brody, Alon & Yahav, "How Attentive are Graph Attention Networks?", ICLR 2022 (GATv2: our `gat`).
- Battaglia et al., "Relational inductive biases, deep learning, and graph networks", 2018.

**Per-node policy outputs** (section 2): the same small scorer rates every node, so a rule learned for one location applies to all of them.
- ★ Vinyals, Fortunato & Jaitly, "Pointer Networks", NeurIPS 2015.
- ★ Khalil et al., "Learning Combinatorial Optimization Algorithms over Graphs", NeurIPS 2017.
- Kool, van Hoof & Welling, "Attention, Learn to Solve Routing Problems!", ICLR 2019.
- Silver et al., AlphaZero, Science 2018: per-square policy outputs.

**Action masking and PPO** (section 3):
- ★ Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 2022.
- Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
- ★ Huang et al., "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track 2022.
- Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", NeurIPS 2022.
- Cobbe et al., "Phasic Policy Gradient", ICML 2021 (the auxiliary step).

**Asymmetric actor-critic and reward shaping** (section 3):
- ★ Pinto et al., "Asymmetric Actor Critic for Image-Based Robot Learning", RSS 2018.
- ★ Ng, Harada & Russell, "Policy Invariance Under Reward Transformations", ICML 1999.
- Pardo et al., "Time Limits in Reinforcement Learning", ICML 2018: why a time limit isn't the end of a game.

**Self-play, leagues and ratings** (sections 5–7):
- ★ Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 2019 (AlphaStar, the reference implementation: the league's roles, PFSP, a population no player leaves, the progress plots; Methods, "Populating the League").
- ★ Bradley & Terry, "Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons", Biometrika 1952 (the model the ratings fit); Elo, *The Rating of Chessplayers, Past and Present* (1978), for its scale.
- ★ Balduzzi et al., "Re-evaluating Evaluation", NeurIPS 2018 (what a single rating can't say: cycles, and copies of weak players).
- Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning", NeurIPS 2017 (PSRO: one mix for the population, the Nash equilibrium).
- Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games", 2016 (NFSP).
- Bighashdel et al., "Policy Space Response Oracles: A Survey", 2024.
- McAleer et al., "Self-Play PSRO", ICLR 2024.
- Perolat et al., "Mastering the game of Stratego with model-free multiagent reinforcement learning", Science 2022 (R-NaD, DeepNash).
