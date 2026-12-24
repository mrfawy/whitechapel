# Whitechapel AI: the design blueprint

How we train AI players for *Letters from Whitechapel*, and why it is done this way: the problem, what each side sees, the networks, how they learn, the two training phases, how progress is judged, and what earlier attempts taught us. It describes the current design only; the history is in `git log dev`.

Item IDs in the headings (R3, R6.3, G5, …) are referenced from the code and from commits; they stay stable.

## Principles

1. **The rulebook is the reference** (`doc/Letters_From_whitechapel_rulebook.pdf`). Problems are fixed at the root, by making the game follow the rules, never with workarounds.
2. **Simple and effective.** Maintained libraries instead of hand-written algorithms, readable game code, one engine, simple optimisations only.
3. **Only legal moves.** Every policy, trained or scripted, can only ever choose a legal action.
4. **Fail loudly.** Illegal actions and impossible game lengths are errors, never silently ignored.
5. **Measure, don't guess.** Training is watched in TensorBoard; win rates come from real game outcomes.
6. **One change at a time.** In discussions (one decision at a time, with pros and cons) and in training (so a result can be traced to its cause).
7. **Readable, organised code:** one class per file, databases only through an ORM, small packages with clear names.

---

## Where we are

- **The design below is built and tested,** including the league's three roles (section 6) and its progress plots (section 7).
- **`fast1`** (on `srv`, no GPU): a whole pipeline from scratch on a small network (a plain GNN, 2 layers, 32 wide), its mains training 150k decisions a generation and its exploiters 50k, stopped after 9 generations. Its deployment picks are in `training/leagues/fast1/deploy/`.
  - **Jack learned:** its main against its fixed pool rose from 38% to about 50% in three generations, past the evasive bot's 45%.
  - **The police couldn't be measured by the bots any more:** its main won about 95% against the Jack bots (the heuristic bot 91%), so the bots couldn't tell whether it still improved or its small network held it back.
- **`fast2`, stopped in its fourth generation: is the small network what holds the police back?**
  - **Networks:** a larger police (3 layers, 64 wide); Jack keeps the small one (2 layers, 32 wide), so the police's size is the one thing that changes.
  - **Warm-up:** each side copies `fast1`'s pick instead of its bot (section 5), so both start where `fast1` ended. Both copies win about what their teacher wins.
  - **Imports:** `fast1`'s picks join the population, so `fast1`'s Jack pick is in the police's fixed pool, a yardstick the bots no longer are.
  - **After three generations, size doesn't look like the limit:** the police main holds 88–90% against its fixed pool, and each of its runs ends a few points below where it started (69% to 65%, 66% to 57%, 69% to 65% against its opponents). Jack, on the small network, climbs (its main 51% to 63% against its fixed pool).
- **The police network experiment (`police-size-1`, on `srv`): heads help from two message-passing layers up.** Each police network copied `fast1`'s police, then trained 150k decisions against `fast1`'s Jack, on 3 seeds.
  - **The copies:** with no message passing the copy fails (50%, and 58% with heads 64, where the teacher wins 84%); from one layer up every copy wins what its teacher wins (85–89%), with heads or without.
  - **The runs:** at 2 and 3 layers, every run with heads 64 did better than every run without (its evaluations' mean 69–72% against 63–67%), and only those without drifted down, as `fast2`'s police (3 layers, no heads) did. At 1 layer the heads change nothing. The police learn little in a run either way: the best gain a few points and hold them.
  - **The pick:** 2 layers, 64 wide, heads 64; 3 layers is as strong and takes a third longer.
- **The network selection `arch-3` (on `srv`): no network was clearly better, so both sides take the cheapest, 2 layers, 64 wide, heads 64 (`gnn2x64h64`).** It compared the candidates in rounds against the other side's Nash mix; the network kind of selection, one trial per shape judged against a baseline, is in [Selectors](selectors.md#the-network-kind).
  - **Candidates:** four a side, all with 2 message-passing layers: each side 64 or 256 wide, with heads 64 or 128. Each candidate copied its side's `fast1` pick, then trained 50k decisions a round against the other side's Nash mix, the same for all, and every pairing played 100 games after each round.
  - **After four rounds** (stopped there), the mean win rate against the other side's mix over rounds 1–4 (each mean within about ±5):
    - Jack: 256h128 39%, 64h64 37%, 64h128 37%, 256h64 32%.
    - Police: 256h64 57%, 256h128 57%, 64h64 56%, 64h128 52%.
  - **The rankings changed every round.** A single round's ±10 margin was larger than the differences, so nothing was dropped and the Nash mixes never settled.
  - **Width doesn't pay:** a 256-wide network took 3 (Jack) to 4 (police) times as long to train as a 64-wide one, for at most 2 points.
- **`fast3`: Jack learned, the police didn't, over 5 generations.** Both sides' actors and critics twice `arch-3`'s choice (`gnn2x128h128`), `fast1`'s picks as imports and teachers, exploiters trained 100k decisions a run, one run at a time on srv (`packages/train/config/league.toml`).
  - **Jack:** its equilibrium win rate was 27% after generation 1 and 40–43% from generation 2 on; its mains of generations 2–5 rate 42% against the police's Nash mix.
  - **The police:** its mains rate 50–58% against Jack's Nash mix, no better than its generation-1 main or the heuristic bot (both 58%). Its exploiters gained in every run, while its mains held or lost ground within theirs (generation 4's: 61% to 49% against its opponents).
  - **The verdict after generation 5 was stalling:** on both sides the best of the last 3 generations rates level with the best older player (Jack 42%, police 58%).
  - **The picks then** (a copy in `models/fast3/deploy/`): Jack, generation 4's main (worst case 30%); the police, generation 1's main (worst case 53%).
- **`fast3` with Jack's budget at zero (generations 6–8): the police still didn't learn.** Against Jacks that no longer change, its runs ended where they started (59% to 53%, 62% to 52%, 47% to 47%, 58% to 58%, 61% to 66% against their opponents, ±10), and no police player rated above 58%, the heuristic bot's rating. A police game is about 290 decisions and a Jack game about 33, so a 150k-decision run gives the police about 520 games to Jack's 4,600, and at γ 0.997 its shaping outweighed the outcome: every game it lost still added up positive.
- **`fast3` with the police's learning changed (generation 9 on): still no gain.** The police main trained 450k decisions (about 1,760 games), with γ 1 and the distance shaping off, so a lost game's return is negative. It went from 62% to 56% against its opponents and rates 50%; the cheater, a benchmark that knows where Jack is (section 9), wins 100% against Jack's Nash mix.
- **Why the police don't learn** (measured on fast3's police mains and their runs' TensorBoard records):
  - **Not exploration:** their entropy stays at 0.8–1.0 per decision in every run.
  - **Not the heuristic bot's play:** on ~1,800 move decisions each, their likeliest move is the heuristic's 14–22% of the time and the cheater's 11–12% (chance about 8%). Their searches and arrests did improve: they match the heuristic's (and so mostly the cheater's) 20% in generation 1, 48% in generation 9.
  - **The moves get almost no signal:** a police update collected 2,048 decisions, about 7 games' outcomes, and with GAE's λ at 0.95 the outcome reached only the last ~20 of a game's ~290 decisions. The moves, the long-range decisions, learned only from the critic's guesses, which judge positions by where Jack really is.
  - **The belief is an estimate:** it once found no route of Jack's that fit a clue in 48 games (and dropped the clue); its move model is hand-written, not how real Jacks move.
- **`fast4`, running on srv since 2026-12-14** (`packages/train/config/league.toml`, the [training manual](training-manual.md) section 4): does copying the cheater, and police PPO settings that let the outcome reach their moves, get the police past the 58–59% fast3 never beat?
  - **The police copy the cheater in 4 rounds (DAgger, [imitation learning](imitation-learning.md)):** after the cheater's own games, the new network's own games, labelled with where the cheater would go. On its own positions it learns where Jack likely is given what it sees, from how fast3's and fast1's Jacks really move.
  - **Jack goes on from fast3's pick as it is,** with no warm-up.
  - **The police get PPO settings of their own:** 8,192 decisions an update (about 28 games) and λ 0.99, so the outcome reaches their moves; Jack keeps PPO's defaults (its games are about 33 decisions).
  - **The warm-up so far:** the copy's likeliest move is the cheater's on 61.6% of the cheater's own positions after round 1, then on its own positions 61.1% (round 2), 63.2% (round 3) and about 64% (round 4): each round starts above where the last one ended. These figures pool easy decisions with hard ones (a search has about 4 choices, a move about 13): they show the copy still learning, not how well it plays, which its win rates tell. A round takes from about 2 hours (round 1) to about 7 (round 4), which trains on every round's decisions, about 240k: the warm-up takes about 18 hours in all.
- **What to look for in `fast4`, in order** (the commands are in the [training manual](training-manual.md), section 6):
  1. **The warm-up's verdict,** `training/curricula/dagger-cheater-gnn2x128h128/police.txt`: the copy's win rate against the evasive bot and fast1's and fast3's Jack picks, next to the cheater's. It says "not passed" (no fair player wins what the cheater wins); its rate is against three opponents, one of them a bot, so it isn't comparable with fast3's ratings.
  2. **Generation 1's standings** (`make remote-status`): the police main, which started from the copy, rated against Jack's Nash mix next to the heuristic bot and fast3's police pick, rated the same way. Clearly above their 58–59% (65% or more), the warm-up gave the police a real head start.
  3. **The police runs** (TensorBoard: `train/police_main_rate`, and each run's `eval/win_rate`): in fast3 every police run ended where it started (±10 points). Runs that end clearly above their start mean the police learn in the league at last: the PPO settings' half of the experiment.
  4. **Each generation's summary** (`make remote-report`, `summary.txt`): the police's best of the last 3 generations against the best older player, and the verdict. Several "stalling" verdicts in a row from generation 4 on: stop the league.
  5. **Both sides together:** Jack learns too, so the police's gains can show up as Jack's ratings falling rather than the police's rising. `police_bounds.png` (the main between the heuristic and the cheater), `police_nash_mix.png` and `payoff.png` show who beats whom.
- **`fast4` so far: the police learned once, then held.** Generation 1's police main went from 33% to 64% against fast3's Jack, the first police run that learned, and rates 55% against Jack's Nash mix, where the heuristic bot and fast3's police pick rate 40%. Generations 2 and 3's police mains held that level without adding to it (60% → 62%, 64% → 62%). Jack's generation 2 main adapted (39% → 53% against the new police). After generation 2, each side's new players held most of its Nash mix, and the equilibrium moved the police's way (Jack 45%, then 43%).
- **When a side stops learning:** the candidate causes, ranked by what each fix is likely to buy against what it costs, and the order to work through them, are in [When a side stops learning](stalled-learning.md). First: a diagnostics report each generation writes, and bigger run evaluations.
- **`fast4`'s generation 6, the first with steadier police updates: steadier, no stronger.** The police main's policy moved a third as much (KL 0.30 against ~1.0) and its runs won no more; its critic explained 2%. Jack's rewards paid a lost game +0.37 (fixed: a night's shaping now adds up to zero). A network learns Jack's spot far better than the belief gives it (one of 48 spots against 76), and the police actor doesn't know it (72). fast4 is stopped (during generation 6).
- **`fast5`, running on srv since 2026-12-23** (`packages/train/config/league.toml`): fast4's picks as both sides' bases, the reward fix, and the police's auxiliary head predicting Jack's spot ([Auxiliary heads](auxiliary-heads.md)). What to watch: `update/auxiliary/jack_spot/one_of_n` falling from the belief's ~76 towards 48, and the police mains' runs ending above their start.
- **Selections before leagues** ([Selectors](selectors.md)): a change is tried as runs that differ in it alone, on a short budget, each judged against a baseline beyond noise. The first shaper selection, `police-shapers-1` (`packages/train/config/selections/police-shapers-1.toml`), asks whether the formation shaper (`formation`: blocking Jack's way home and covering where he can step) teaches the police more than no shaping and today's `pursuit`, from fast4's base against fast4's Jack.
- **Next, in order: the framework before the research loop.**
  1. **fast5's police main, then the first selections on srv:** fast5 runs on code that evaluates a run only at its start and end, so its police main's one measurement comes when the run ends; then fast5 stops, srv takes the current code, and runs `police-shapers-1`, then `police-networks-1`.
  2. **Telemetry** ([Telemetry](telemetry.md)): every played game leaves a trace of raw facts, and probes are registered over the traces, so new measurements need no new way of playing games.
  3. **One evaluation path:** a PPO run evaluates through the matches layer, as an imitate run does, with the run driving Tianshou's epochs through its public calls (`reset`, `execute_epoch`) instead of Tianshou's own evaluation step; so evaluating, and tracing an evaluation, exist once. With it, a setting for how many workers an evaluation plays in, so evaluations keep pace once training runs on a GPU (an evaluation of 300 games takes about 8–10 minutes on srv, about 12% of a run there). Selections keep an evaluation every 50k decisions, where their progress is watched; a long league run may space them more, side by side (`[<side>.ppo] eval-every` in its config).
  4. **Runs resume where they stopped:** a run saves a checkpoint at every evaluation (its networks, optimiser and progress) and, restarted, carries on from the last one instead of from its start, so an interrupted run (a spot machine reclaimed, a notebook session's end, a stopped league) loses at most one evaluation's training.
  5. **The framework apart from the game:** the framework's packages (core, agents, train, play, toy) renamed THOTH (`thoth.*`, entry-point groups `thoth.games`, `thoth.policies`, `thoth.shapers`, `thoth.networks`, `thoth.selectors`); `whitechapel` stays the game's (env), its ui, api and web.
  6. **The research loop** (its own branch): rebased onto the above, its evaluator reconciled with the selectors' reports, its probes probes over traces.
  7. **Later, not the highest priority:** selectors that propose their values (Optuna's sampler and pruner) instead of working through a list like a grid search, a refactor of the selector base ([When a side stops learning](stalled-learning.md), "After the list", 6); a learning-rate kind with values from a range ([Selectors](selectors.md), "Adding a selector"); a distributed trainer (actors on many machines feeding one learner) in place of today's. The trainer is one component behind `train.run`, and how it parallelises (env workers on one machine, or actors on many) is its own concern.
- **After the current list:** once it is exhausted, the next questions are of another kind: compute and general methods (learning the belief, memory, search) over built-in knowledge, after Sutton's "The Bitter Lesson". The hypotheses, their tests and when each starts are in [When a side stops learning](stalled-learning.md), "After the list".
- **Smaller pending items:**
  - **A pass mark against another player:** a copy's verdict compares it with its teacher, which says little when no network can play like the teacher (the cheater); comparing it with another player (the heuristic bot) as well would.
  - **Agreement by kind of decision** (moves, searches, arrests), which needs the game to say which kind each decision is; and for moves, how far the network's crossing is from the heuristic's or the cheater's, not only whether it is the same one.
- **Clients (R12):** the playing assistant for a physical board is built for the desktop (pygame); next, tune it with the user, then the web client.
- **Open question:** whether the human-player tools (belief, min-cuts, shortest paths) should share the belief tracker (R4).

---

## 1. The problem

*Letters from Whitechapel* is a hidden-movement game for two sides.
- **Jack** commits a murder each night and must get back to his hideout before his moves run out, unseen.
- **The police**, five detectives, move on the crossings between the spots, searching spots for clues and trying to arrest him.
- **The game:** four nights, one hideout for the whole game.
- **How it ends:** Jack wins if he escapes on the last night. He loses if he is arrested or runs out of moves.
- **Information:** Jack knows everything. The police know only the public record: crime scenes, the kind of move Jack made (normal, alley or coach), clues, empty searches and failed arrests.

**What we want:** one Jack network and one police network, each strong enough to play people, **including a person who adapts mid-game**. A person can spot a habit and play on it for the rest of the game, so what counts is how hard each *single* network is to beat. That one network is what gets deployed.

**How it's framed:**
- **Two learners, zero-sum:** a win for one side is a loss for the other. Each side has its own networks, because the two sides see and do different things.
- **An episode is the whole game** (R8): what Jack does on night 1 decides how much the police learn about his hideout for the later nights. Single nights remain only for training runs by hand (`episode = "night"` in `packages/train/config/train.toml`).
- **The setup is random** (the murder spot, the Time of the Crime, the police placement), so the networks learn to play well whatever the setup. At a physical board the setup is entered instead (R12).
- **The police are one team** (R9): one network decides for all five officers, one after another, each decision seeing what the earlier officers just did. In the real game the detectives consult openly, so they are one player with a five-part move. Deciding officer by officer keeps each choice small (about 13 options instead of 13⁵ for all five at once), the way AlphaStar splits its actions.
- **Self-play** is the only source of strong opponents: no expert games exist, and scripted bots stop being a challenge once a network beats them.

## 2. What each side sees and does (R2, R4)

**Jack sees what a Jack player sees** (B8): the board, his position and hideout, the officers, the clues, empty searches and failed arrests, the night, his moves and tokens left. He also gets the distance from every spot to his hideout. He could work it out himself, but a network learns it slowly from raw positions.

He does **not** model what the police think. That would be a later refinement.

**The police see the public board plus a belief.** A particle filter (R4) keeps thousands of hypotheses of Jack's path tonight and of his hideout. It turns the public record into the probability that Jack is on each spot now, and that each spot is his hideout. The police network is given this belief rather than having to infer it from the raw history. It's a large head start, and it's exactly what a good human player keeps in mind.

**The belief, in design terms (R4):**
- **Moves** follow the same public kind Jack made (normal, alley, coach), blocked by officers as in the game.
- **The move model:**
  - Steps towards each hypothesis's hideout are preferred.
  - Steps that would leave home out of reach are unlikely, since the rules force Jack home in time.
  - A share of steps is random, so a Jack who wanders first isn't treated as impossible.
- **Evidence:**
  - An empty search means "not visited so far".
  - A clue means "visited so far".
  - A failed arrest means "not here now".
- **The hideout narrows across nights** (B7). When Jack declares he is home, the hypotheses' positions at that moment are evidence for the hideout, and that evidence multiplies night after night.
- **Safeguards:**
  - A small floor keeps the truth from ever reaching probability 0.
  - If evidence wipes out every hypothesis, the night is replayed with ten times more.
- **Why this design:** the original belief gave Jack's true spot probability 0 on half the turns (B4). The particle filter never does. When Jack declares, the true hideout gets about 20% on average, with about 20 of ~187 candidates ranked above it.

**Actions** (R2) are one per board location:
- **Jack:** a normal, alley or coach move to a spot, then declare or stay silent when he reaches his hideout (G6).
- **An officer:** move to a crossing (staying put included), or search or arrest at an adjacent spot.

Illegal actions are **masked** inside the network itself, so they get probability 0 whatever the training library does, and the game raises if one is ever played (R1).

**Speed** (P1): the belief filter is most of the cost of a game. It is skipped when nobody reads it (Jack training against police bots that don't use it), which makes those games 12× faster. Vectorising the filter gained only 20%, so it stays readable, and training scales with more cores instead:
- **Training:** the games run in worker processes, one per core, each running PyTorch on a single thread. Left to its default, every worker's opponent network would start a thread per core, and the workers would fight over the cores.
- **Matches:** the league's matches are independent and their seeds are fixed, so they also play in worker processes, one match per core at a time. A whole game against a network that reads the belief takes about a minute, so a generation's matches would take longer than its training if played one by one.

## 3. The networks (R3)

**Why a graph network:**
- The board is a graph. A graph network works on it directly: every spot and crossing is a node, and each layer lets every node take in its neighbours' state.
- The network gets the board's structure for free, instead of learning from data that crossing 17 touches spot 83.
- Its weights are shared by all nodes, so a lesson learned in one corner of the map applies everywhere.
- **Measured:** a flat network couldn't learn Jack's first random-games task (2–7% after 300k decisions); the graph network did (55% at about 20k decisions).

| Jack vs random police, random single nights | Result |
|---|---|
| flat network | 2–7% after 300k decisions (failed) |
| graph, no message passing (each node alone) | 33% at ~100k decisions |
| **graph, 2 layers of message passing** | **55% at ~20k decisions** |

**The graph:** the real board, 429 nodes (195 spots, 234 crossings). The printed board connects spots almost only to crossings, so messages also travel along Jack's spot-to-spot moves and the officers' crossing-to-crossing moves. Each kind of link has its own weights.

**Each layer** combines a node's own state with what it receives over each kind of link. With 3 layers a node sees three links around it.
- **Averaging** the neighbours (`gnn`): the first networks.
- **Attention** (GATv2, Brody et al. 2022; `gat`): each node learns how much each neighbour matters, e.g. the crossing with an officer on it. It costs about 65% more weights and 4× the computation; it's what the current run uses.
- The choice between the two, and the number of layers, are settled by comparing trained networks at **equal experience** (R6.4), one change at a time: first attention with the same 3 layers, then 2 against 3 layers.

**The output:** the same small scorer turns every node's vector into the scores of the actions at that node (move here, search here, arrest here). Then the mask, then the probabilities. It's the graph version of AlphaZero's per-square outputs and of pointer networks (Appendix C).

**The heads** are what turns the node vectors into scores (the actor) and a value (the critic). By default they are small: each action's score is a linear function of its node's vector, and the critic averages all nodes into one vector and reads the value through one hidden layer. With a head width (`--head-width`), each head is hidden layers of that width (`--head-layers`, 2 by default). That doesn't let a node see further across the board (only the message-passing layers do); it lets the network combine what it already sees in more complex ways. It matters most for the police critic, which judges where five officers stand against Jack's real position from that one averaged vector.

| Police network | Weights | Update on 256 decisions |
|---|---|---|
| 2 layers, 32 wide | 23k | 243 ms |
| 2 layers, 32 wide, heads 64 | 43k | 262 ms |
| 2 layers, 32 wide, heads 128 | 90k | 398 ms |
| 3 layers, 64 wide | 117k | 1032 ms |

**Four networks:** Jack's actor (it plays) and critic (it judges positions, used only in training), and the police's actor and critic. The two sides share the architecture, not the weights. Each side's critic has its actor's shape unless the config gives it its own (`[jack.critic]`): the critic's job, a value for the whole position, differs from the actor's, so its size may well differ too.

**The police critic sees the hidden truth** (R5): Jack's real position and hideout, and every spot's distance to each. This is the asymmetric actor-critic idea: the critic exists only in training, so it may see more to judge positions better, while the actor that plays sees only the police's information (tested). Jack's critic needs nothing extra: Jack already sees the truth.

**Auxiliary heads** ([auxiliary heads](auxiliary-heads.md)): an actor may also get a head per hidden fact its game declares, on the node vectors it plays from, trained on the truth and never played. The police's predicts Jack's spot, as a correction on top of their belief (their only target; Jack declares none). An actor has them when its shape says `auxiliary` (`[police.actor] auxiliary = true`); a checkpoint keeps them, and a network with heads loads one without (fresh heads), as one without loads one with (the heads dropped).

**Swappable:** which networks every new player gets (the actor's kind, width, layers and heads, and the critic's) is one setting handed to both training phases. A saved network records its own shapes, so networks of different shapes play each other in one league.

## 4. How a network learns (R1, R5, R6.1)

**The algorithm (R1):** PPO, the standard on-policy method, with masked actions, from the Tianshou library.
- PettingZoo's turn-based multi-agent interface is the core. It's the standard for turn-based games, and it asks only the side to move.
- Not chosen: RLlib (its API churn broke the original code), SB3 (masking only in one algorithm).
- **Settings:** learning rate 3e-4, GAE λ 0.95, clip 0.2, entropy bonus 0.01; 7 games in parallel; updates every 2048 decisions.
- **The auxiliary step,** for an actor with auxiliary heads (section 3): after each PPO update, a step of its own on the same decisions: the heads' cross-entropy against the truth, plus a KL guard that keeps the policy where PPO left it (Phasic Policy Gradient's pattern). PPO's loss is unchanged, and a network without heads trains with PPO alone. Its settings are each side's `[<side>.auxiliary]` ([auxiliary heads](auxiliary-heads.md), "The training step").
- **Discount:** γ is 0.99 for Jack and 1 for the police. A police game is about 290 decisions and a Jack game about 33; at 0.997 the police's outcome was worth 0.42 by its first decision, less than the shaping, and lost games added up positive. At 1 the outcome counts in full, and a game's shaping adds up to minus the potential at its first decision.

**Rewards (R5):**
- **The outcome:** +1 to the winner, −1 to the loser, at the end of the game.
- **Each night's outcome:** the game is played night by night, and a night Jack gets home is an outcome of its own: +0.25 to Jack, −0.25 to the police. Not the last night, which is the game's outcome. It gives up to four outcomes a game instead of one, each decided by a quarter of the decisions (doc/stalled-learning.md).
- **Shaping**, to guide each side's moves towards those outcomes, always **potential-based**: a reward of Φ(after) − Φ(before) between a side's own decisions, paid at once. At the end of every night (and of the game), Φ returns to its value at the side's first decision of that night, so **a night's shaping adds up to exactly zero**: it moves reward earlier, never adds any. It can't change which strategy is best (Ng et al. 1999) or what a game totals, the next night's new positions pay nothing, and a game totals its outcome and its nights' outcomes. It only makes the right direction easier to find.

  Each side's Φ is **one shaper, named in the run's rewards** (`[jack.rewards] shaper`, `[police.rewards] shaper`): a formula made of the shaping terms (`env/rl/shaping/terms.py`) times its scale factor, registered by side and name (`env/rl/shaping/`). By default Jack's is `home` and the police's `pursuit`:

  | Side | Shaper | Potential Φ: its terms | Weight | Why |
  |---|---|---|---|---|
  | Jack | `home` | closer to his hideout | 1.0 | his goal; at 0.1 it was too weak to guide him |
  | police | `pursuit` | the nearest officer closer to Jack's true position | 0.25 | closing in is how a night is won. At 1.0 with γ 0.997 it outweighed the outcome (fast3); now a night's shaping adds up to zero, so it can't. |
  | | | the nearest officer closer to Jack's shortest way home | 0.25 | standing across his route cuts him off, as the cheater posts its officers |
  | | | more belief on Jack's true spot | 0.1 | rewards searches that tell them something, without making clue counts the goal (a clue bonus can be farmed) |
  | | | more belief on his true hideout | 0.05 | the same, for the hideout across nights |

  `pursuit` is scaled 1.0: its terms' weights are its formula's. On a game that tracks no belief (Jack learning against belief-free bots), its belief terms are 0. The other shapers, each a formula of its own, are tried by a shaper selection ([Selectors](selectors.md)):

  | Shaper | Side | Φ | Scale | Why that scale |
  |---|---|---|---|---|
  | `formation` | police | how well the whole formation is placed to block Jack's way home or arrest him: 0.8 · P_block (cut off from home, the officers frozen where they stand) + 0.2 · P_arrest (the share of his next spots an officer can reach) | 2.1 | pursuit's movement: pursuit moves about 0.0132 a police decision, this formula about 0.0063 |
  | `none` | either | 0: the outcomes alone | | |

  Hidden information may be used in a reward, because the network that plays never sees it: the police collect the distance shaping by moving where their belief says Jack probably is.
- **A game totals its outcome and its nights' outcomes, for each side, and the loser's total is always negative** (tested on whole games for both sides). The reward settings refuse night outcomes that could outweigh the game's: the loser can win every night but the last, so those nights must be worth less than the outcome (3 × 0.25 < 1).
- **Win rates come from the real game outcomes**, never from reward sums, so shaping can't make a loss look like a win.

**A training run (R6.1)**, the building block of both phases:
- One side's network is changed by an **objective**: `ppo` learns from playing **frozen opponents** (scripted bots, saved networks, or a mix of several with one drawn per game by weight), `imitate` copies a teacher's moves from its games against them (section 5). A run's definition names them by spec (its training opponents), and the trainer makes them in the run's process; each selector fills it from its rules, and a run by hand from a file ([Selectors](selectors.md)).
- **Evaluation:** every so many decisions (an imitation: after each round) the learner plays a batch of games against its eval opponents (the training opponents unless the run names others), one drawn per game by weight, and its win rate is logged, all of them together and each one's apart. So is a random learner's against the same opponents, as the baseline.
  - League runs evaluate only at their start and end, on 100 games each (±10%): the last network is kept whatever the evaluations say, so they only measure how much the run learned.
- **Patience:** a PPO run stops once `patience` evaluations in a row show no gain beyond noise over its last gain (section 7's rule; [Selectors](selectors.md#how-a-run-trains-and-ends) says how); 0 trains the whole budget. A run stops only once it stops making progress, never on success ("Why whole budgets", section 6).
- **Two networks are kept:** the best evaluation's and the last.
  - The best is not trustworthy as "the result": the first evaluation, before any learning, counts too, and the best of several noisy evaluations favours a lucky one.
  - So the league always keeps the **last** one (R6.3).

## 5. Phase 1: the warm-up (R6.6)

**Why:**
- A network with random weights against strong opponents almost never wins, so the outcome reward never comes and nothing is learned. A league's first Jack, started from scratch, ended its run at 0% (section 10).
- So each side's network first copies the side's **teacher**, as AlphaStar's agents start from a network trained on human games: a sensible bot, or an earlier league's pick. The league then only has to improve on it.
- The warm-up's two networks are the league's **base networks**: every league learner starts from its side's, and every reset returns to it (section 6).

**How:**
- **An imitate run per side** (section 4, R6.1), **the teacher and its opponents the config's:** each side's `[<side>.imitate] teacher` (a scripted policy by name, or a checkpoint), copied from its games against the other side's `pool`, in the recording and in the verdict. With no earlier league, the teachers are the sensible bots: Jack the evasive one, the police the heuristic one.
  - **An earlier league's pick teaches better than a bot:** it started from the bot and improved on it, so it holds the bot's skills and more.
  - **One teacher per side:** copying two would blend their moves into a play that switches plans mid-game.
  - **Its agreement reads lower than a bot's:** a network samples its moves, so the move it played isn't always its likeliest one, and the copy can't match it every time even when it plays alike. The win rates are what to compare.
  - **What it buys:** a new, larger network starts where the earlier league ended instead of at the bots' level. If it then climbs past its teacher, its size made the difference.
- **Each side its own shape:** the warm-up makes one side at a time when asked (`SIDE=`), so the police's network can be larger than Jack's.
- **What the network learns:** the actor the teacher's moves (cross-entropy over the legal moves); the critic the returns of the games played (the same outcome and shaping rewards as in training), so the first PPO updates judge moves by a sensible value.
- **In rounds** (`[<side>.imitate] max-rounds`, DAgger; [imitation learning](imitation-learning.md)): the first round copies the teacher's own games; each round after it, the network plays its own games, the teacher labels its positions, and the network trains on everything recorded so far, its critic on the returns of its own games. The rounds and each round's epochs stop once they gain nothing beyond noise. For the police copying the cheater, which happens to know where Jack is, this matters most: in the cheater's own games its officers stand where Jack is, so the formation alone would tell a copy where to go. On its own positions the copy learns where the cheater would go given what the police see, a correction of the belief learned from how real Jacks move.
- **The recording:** 40k of Jack's decisions; 60k of the police's, keeping one in four (the police make about 290 decisions a game, each much like the last), each round. The games play in worker processes, one per core.
- **Its verdict:** the network's win rate against the same opponents next to its teacher's, on the same 100 games each, and how often its likeliest move is the teacher's on decisions it didn't train on. It passes at 80% of the teacher's win rate.
- **A side whose network exists is done:** it is never made again, so a resumed league keeps its base networks. A warm-up made on one machine is copied to another as its folder.
- About 20 minutes per side on 8 cores, most of it recording.

**Measured** on the fast network (2 layers, 32 wide):

| Side | Agrees with the bot | The network wins | The bot wins |
|---|---|---|---|
| Jack, copying evasive | 86% | 40% | 46% |
| police, copying heuristic | 65% | 88% | 88% |

**Not measured yet:** whether a league's first PPO runs keep what the copy learned. A single 50k run from the Jack copy against the league's kind of opponents answers it before a long run; if the copy loses more than a few points, the fix is AlphaStar's, a penalty for straying from the copy.

## 6. Phase 2: the league (R6.3)

**Why a league:** fixed opponents stop teaching once they're beaten, and a network trained against only its latest rival forgets how to beat the earlier ones (strategies go in circles). The league keeps every past player and trains each side against the whole population.

**The words used below:**

| | |
|---|---|
| **run** | one network training against fixed opponents for a set number of decisions (150k for a main, 50k for an exploiter), from a saved network; section 4 |
| **snapshot** | the network at the end of a run; it joins the population as a new player, and the next run of the same learner continues from it |
| **learner** | one of a side's three roles (main, main exploiter, league exploiter): a line of runs, each continuing from the last snapshot unless the learner resets |
| **reset** | the learner's next run starts from the base network again, not from its last snapshot |
| **base network** | the warm-up's network (section 5): where every learner starts and every reset returns |
| **population** | every player of a side: its pool (bots and checkpoints, never pruned) and the snapshots not pruned |
| **teacher, pool, benchmark** | each side's roles in the config: what its warm-up copies; its fixed pool, in the population from the start; what it is measured against and never plays |
| **generation** | one round of the league: six runs (per side a main and two exploiters), then matches between the new snapshots and the population, then the equilibrium solved again; the progress plots get one point per generation |

So a main improves once per generation, through its one run: generation 7's main continues from generation 6's snapshot.

**Why this kind of league:** it follows AlphaStar's league (Vinyals et al. 2019, Methods, "Populating the League"), with one change from PSRO (Lanctot et al. 2017).
- **AlphaStar's roles:** each side has three learners.
  - The **main** is the network we deploy.
  - The **main exploiter** looks for the main's weaknesses, as a person studying it would.
  - The **league exploiter** looks for blind spots of the whole population.
  - The main learns from what both exploiters find.
- **PSRO's equilibrium instead of AlphaStar's formula:** AlphaStar picks opponents by a formula of win rates (prioritised fictitious self-play, PFSP). We solve the **Nash equilibrium** of the population's results instead: the mix each side would use if it played perfectly against this population. Weak players and copies get weight 0, however many there are, and training against that mix gives each side's best answer to the strongest opponents so far.
- **Generations instead of AlphaStar's asynchronous learners:** all learners train in turn, one run each per generation, so a run is reproducible and the league resumes exactly after a crash. One generation is one AlphaStar snapshot interval: a main's run is one interval of training.

**The population:**
- **Members:** each side's scripted bots, any imported networks (an earlier league's mains, e.g. a small network's league importing into a larger one's), and every snapshot the league adds.
- **Frozen:** a snapshot never changes once it joins.
- **Player ids** count up as members join, so a member's id says when it joined. The progress plots (section 7) use them as the time axis.

**The table and the equilibrium:**
- **The table:** every Jack plays every police player once, a match of 20 whole games on fixed setups, giving Jack's win rate for each pair.
- **The equilibrium:** a small linear program gives each side's equilibrium mix (the **Nash mix**).
- **Ratings, by Nash averaging** (Balduzzi et al. 2018): a player's rating is its win rate against the other side's Nash mix. Unlike Elo, beating many weak players or many copies doesn't raise it (section 10).
- **The game's value:** Jack's win rate when both sides play their mix.

**The base networks:** the warm-up's two networks (section 5), one per side, play the part of AlphaStar's supervised networks. Every learner starts from its side's base network, and every reset goes back to it. A league can't start without them: a network with random weights doesn't learn against the league's opponents (section 10). The league keeps its own copy, so it no longer needs the warm-up once started.

**A league is one folder,** `training/leagues/<name>/`, holding everything it uses and makes, so it can be copied, archived or deleted as a whole:

| | |
|---|---|
| `league.sqlite` | the registry: players, runs, matches, decisions |
| `report/` | the progress plots (section 7) |
| `base/jack.pt`, `base/police.pt` | its base networks, copied from the warm-up |
| `imports/` | the checkpoints of the sides' pools, copied in when it starts |
| `runs/<run>/last.pt` | every training run's snapshot |
| `deploy/jack.pt`, `deploy/police.pt` | its deployment pick (section 8) |

Every `.pt` is a whole checkpoint: the actor (it plays) and the critic (used only in training), with the network's kind and shape. What carries over to a later league is a league's `deploy/` picks: the later league's config names them as its sides' teachers and in their pools (section 5).

### The three roles

Per side:

| | Main | Main exploiter | League exploiter |
|---|---|---|---|
| **Purpose** | the network to deploy: strong against everything | find the main's weaknesses, so the main learns to cover them | find what no member of the population beats |
| **Starts from** | the base network (generation 1) | the base network | the base network |
| **Trains against** | the other side's current main, its Nash mix, and the players it does worst against (below) | the other side's new main, with a curriculum while it can't win (below) | the other side's Nash mix |
| **Joins the population** | after every run | when it beats the main far more often than its side's Nash mix does (below), or after 2 runs | after every run |
| **After joining** | continues from its snapshot: **never resets** | **always resets** to the base network | resets to the base network with **25% probability**, otherwise continues |
| **AlphaStar** | 35% self-play, 50% PFSP over all past players, 15% forgotten players and exploiters; a snapshot every 2·10⁹ steps | the current mains; half of its games over past mains while it wins under 20%; joins on 70% or after 4·10⁹ steps | PFSP over all past players; joins on 70% against everyone or after 2·10⁹ steps |

The timeouts keep AlphaStar's proportions in generations: the main exploiter gets two main intervals to exploit a main, and the league exploiter one.

**The main's opponents,** drawn per game:

| Share | Opponents | Why |
|---|---|---|
| 35% | **the other side's current main** (self-play) | keep up with the opponent that will be deployed; the quickest learning signal |
| 50% | **the other side's Nash mix** at the start of the generation | the strongest opponents, by the equilibrium; in place of AlphaStar's PFSP |
| 15% | **verification:** the other side's past mains and main exploiters that the main does worse against than against the Nash mix. With x its win rate against one in the table and r its rating, the candidates have x < r, weighted by r − x. | don't forget how to beat old strategies; learn from the weaknesses the exploiters found. This is AlphaStar's "forgotten players it can no longer beat", measured by the main's own standard: the paper's (1 − x)² would be nearly flat for Jack, who wins 10–30% against almost everyone. With nobody below its rating (or generation 1), this share goes to self-play, as in AlphaStar. |

**The main exploiter's thresholds, relative to the Nash mix:** the game is lopsided, so AlphaStar's 70% and 20% can't be used as they are. A good Jack beats the heuristic police only about 25% of the time, while police networks beat Jacks 75–90%. With the paper's numbers, a Jack exploiter would hardly ever join before its timeout, and a police exploiter would join at once.
- So an exploiter is measured against what its own side's Nash mix already achieves against that main. Call the mix's win rate against the main m, from the table, and the exploiter's e.
- **It has exploited the main** when e ≥ m + 0.4·(1 − m): it closed 40% of the gap between the mix and always winning.
- **It is struggling** when e < 0.4·m.
- In a fair game (m = 50%) these are AlphaStar's 70% and 20%. Two examples:
  - **A Jack exploiter:** if Jack's mix beats the police main 15% of the time, it has exploited the main at 49% and is struggling below 6%.
  - **A police exploiter:** if the police mix beats the Jack main 85% of the time, it has exploited the main at 91% and is struggling below 34%.

**The main exploiter's opponents:** the other side's **new** main, the one trained this generation.
- **A probe** starts each run: a match of the exploiter's starting network against that main.
- **If it isn't struggling:** all its games are against that main.
- **If it is struggling:** the run needs a curriculum.
  - Half its games are against that main.
  - The other half are against the other side's past mains, weighted by x(1 − x): those it beats about half the time teach the most. Here x is its win rate against each, from probe matches against them too.
- **A check match** ends each run, against the same main. The exploiter joins if it has exploited the main, or if this was its second run since its reset.
- It continues from its own weights between runs until it joins. A main that holds out for a whole timeout still gets the exploiter's snapshot as an opponent, as AlphaStar's timeout adds one.

**The league exploiter's opponents:** the other side's Nash mix at the start of the generation, alone. That is PSRO's best response to the population, without the main's self-play and verification shares. Its 25% reset is decided by a seeded draw recorded in the registry, so a resumed league makes the same decision.

### One generation

1. **The start mix** is solved and recorded: the Nash mix the generation starts from.
2. **Mains:** both sides' mains train their whole budget (150k decisions of whole games), side by side. Both snapshots join, and play every opponent.
   - **Why the main gets the most:** it is what gets deployed. With every run at 50k, a main got a third of its side's training, about 25 PPO updates a generation, and its strength didn't move in six generations. The exploiters' job, finding a weakness, takes less.
3. **Exploiters,** all four side by side:
   - each main exploiter first probes the new main, then trains its whole budget (50k decisions) against it;
   - each league exploiter trains its whole budget against the start mix;
   - once all four have trained, each main exploiter plays its check match and joins and resets, or keeps its weights for the next generation; each league exploiter joins, then resets or continues.
4. **Matches:** every new pair plays its match (20 games). Then, continuing each pair's first match's seeds:
   - every main plays up to 100 games in all against each player of its fixed pool (the other side's pool): its strength (section 7) is measured on them;
   - every pair of players in the Nash mix plays up to 60 games in all: the mix and the ratings are solved on those cells, and 20 games leave each of them ±20% uncertain.
5. **Pruning:** each side is brought back towards 20 networks, so the matches stay affordable.
   - Only networks **settled outside the Nash mix** are removed: outside it now and at the start of the last 3 generations. A single solve of 20-game matches is noisy and can leave a useful player out once.
   - The lowest rated go first.
   - Never removed: the pools (the fixed pool the progress plots measure against, section 7), the current main, and the latest snapshot of each exploiter.
   - A side keeps more than 20 until enough have settled out.
6. **The equilibrium** is solved again and recorded. Each side's benchmark plays every player of the other side it hasn't met (100 games each). The progress curves and plots get their point for the generation.

**Generation 1:** all six learners start from their side's base network; the population starts with the sides' pools.

**Why whole budgets and last snapshots:** the first league stopped runs as soon as they cleared a low hurdle. Most trained a fifth of their budget, and over half its "new" networks were copies of their parents (section 10). That stop was on **success**: a run that passed stopped while it was still learning. A PPO run's patience (section 4) stops on **no progress** instead: only once several evaluations in a row gain nothing beyond noise over its last gain, so what it cuts is budget that would have bought nothing. The league uses it too: each side's runs are evaluated every `eval-every` decisions of its `[<side>.ppo]` and stop after `patience` evaluations in a row without a gain over their last gain, and the league keeps the run's last network either way. fast5's police mains, evaluated every 150k decisions, stop after about 450k without gain instead of training 900k, and keep training while they gain about 2.3 points every 150k (fast4's flat runs took ~19 hours each).

**Each side's budgets:** each side has its own budgets, a main's run and an exploiter's run, the same for both sides by default. A side whose task is harder can get more. A budget of 0 freezes a side; everything else is the league as described: its runs happen and are evaluated, their snapshots join and play their matches, the Nash mix is solved and the picks are made, but its weights never change, so the other side trains against networks that hold still. That tests whether a side that stalls in self-play learns when its opponents stop moving.

**Unattended by design:** every step is recorded as it happens: each run, probe, check match and reset decision, each snapshot joining, each match. After a crash or reboot the league resumes where it stopped and never redoes finished work. It runs for days without anyone watching, until stopped.

**Cost:** each generation has six training runs (per side a main and two exploiters), the main exploiters' probes and check matches, then the new snapshots' matches against the other side's population and the Nash mix's extra games. Matches and probes play in parallel, one per core.
- **Runs side by side** (`parallelRuns`, 2 by default): a run keeps only part of the machine busy, since its game workers wait on the learner's network, so the runs of a step share it. Each run trains in its own worker process; its log lines carry its generation, side and role.
- A run's speed is the learner's, not the game's: the bots play about 1,300 decisions a second, a training run about 50.

**Design first, then a big network:** the league's rules are settled with a small, fast network (a plain GNN, 2 layers), so a warm-up and several generations take hours. Only once the progress plots show a healthy league does the slower, larger network (GATv2) get its days-long run.

**Missing decision:** Jack doesn't yet choose where to kill or when (the murder spot and the Time of the Crime are random, G5). That is part of his strategy, since it starts his trail home, so it's a candidate for later.

## 7. How progress is judged (R6.4)

The measurements, how each is made, and which levers a pattern of them points to: [Reading a league](diagnostics.md).

**Reading any number:**
- **Noise:** a win rate over n games is uncertain by about ±1/√n: ±15% over 40 games, ±20% over 20, ±5% over 400. Differences inside that band mean nothing; trends over several evaluations or generations do.
- **Baselines:**
  - a random learner's win rate against the same opponent;
  - the scripted bots against each other (section 9).
- **Compare at equal experience:** two versions are compared after the same games and decisions (the same warm-up, the same number of league generations), not after the same time. The goal is the strongest player; time is only how long we wait. A slower network that learns more from the same games is the better learner.

**The warm-up:** each side's verdict: the copy's win rate next to its bot's, and how often it picks the bot's move.

### A run: did its training help?

**A run's gain** is how much better the network got during that one run: its win rate against the run's own opponents at the end of the run, minus the same at its start, each on 100 games.
- **Where:** the league's log has both evaluations, e.g.
  ```
  [g7 jack main]       0 decisions  win rate 31%   the start of the run
  [g7 jack main] 150,000 decisions  win rate 45%   its end: a gain of 14 points
  ```
  Each run's own TensorBoard run shows them as `eval/win_rate`, and the league's `train/<side>_<role>_rate` is the end of each run, one point per generation.
- **Reading it:** two 100-game evaluations differ by up to about ±14 points by chance alone.
  - **Gains above that, run after run:** the runs are long enough to learn.
  - **Gains around 0, run after run:** the runs are too short to move the network (as `fast1`'s were at 20k decisions); a larger budget, before more generations.
  - **Losses, run after run:** training undoes something, e.g. a network copied from a bot drifting from it in its first runs (section 5).
- **Gain and strength answer different questions.** A run's gain says whether the run beat its *current* opponents better; strength (below) says whether the main beats a *fixed* yardstick better from one generation to the next. A main can gain in every run without getting stronger, if it only learns to counter the latest opponents; that is what the league's past players and the Nash mix are there to prevent.

### The league: is there still something to learn?

The league runs for days, so the question that matters is whether it is still learning, or has stalled and can be stopped. Five plots answer it, after AlphaStar's league plots (Vinyals et al. 2019, Fig. 4) and PSRO's diagnostics (Lanctot et al. 2017).
- **Where:** they are redrawn after every generation, in TensorBoard's Images tab (`progress/…`, with a slider through the generations), and as PNG files from `make league-report` (`make remote-report` on the training machine).
- **What they are made from:** the league's own matches, including its extra games for the mains against their fixed pool and for the Nash mix's pairs (section 6). Nothing from the game engine.

**Bounds** (`progress/jack_bounds`, `progress/police_bounds`): how close is the side to the best it could play?
- **What it shows:** per generation, three win rates against the other side's Nash mix that the generation ended with:
  - **the main** of that generation;
  - **the lower line:** the best player of the side's own pool, what its sensible scripted players and earlier picks reach;
  - **the upper line:** the side's benchmark, a player that knows what the side can't (the police's cheater knows where Jack is). It is very strong but not perfect, so it is a near-ceiling, not the optimum. It meets every player of the other side once, so its line covers every generation.
- **How to read it:** a main on the lower line plays no better than a scripted player; the closer it climbs to the upper line, the closer it is to playing as if it knew what it can't. A side without a benchmark has no upper line.

**1. Strength** (`progress/jack_strength`, `progress/police_strength`): is the main getting stronger?
- **What it shows:** each snapshot's win rate against a **fixed pool**, by the generation it joined.
  - **The pool:** the other side's `pool` (bots and checkpoints, its config's when the league started). It is never pruned, so the yardstick is the same in every generation.
  - **The main** is a line with its band of two standard errors: 100 games against each pool player, so a few hundred in all, about ±6%.
  - **The exploiters** are markers, hollow once pruned; they play the pool's 20-game matches only, so they are about twice as uncertain.
- **How to read it:**
  - **Rising:** the main is learning.
  - **Flat inside its band for several generations:** it has stopped getting stronger against this pool.
  - **Flat at the top:** it beats the whole pool, which can no longer measure it. From then on, the bounds and plots 2 and 4 carry the signal; strong checkpoints in the pool delay this.
- **Why not Elo:** Elo against a changing population misled the first league, which rated networks highly for beating weak copies (section 10). A fixed pool never changes, so its win rates compare across generations.

**2. Exploitability** (`progress/exploitability`): how much is left to learn?
- **What it shows:** per side, how much the league exploiter beats the Nash mix it trained against, beyond what its own side's mix does. The league exploiter trains only against that mix, so it is the side's best response (PSRO's oracle). **NashConv**, the black line, is the two sides' gains together.
- **How to read it:**
  - **Falling towards 0:** a best response finds less and less to exploit, so the league converges.
  - **High and flat:** the mix still has holes, but the league isn't closing them.
  - It is a lower bound (a 50k-decision run is only an approximate best response), so its trend counts more than its level.

**3. The Nash mix by kind of player** (`progress/jack_nash_by_role`, `progress/police_nash_by_role`): are our networks the strongest players yet?
- **What it shows:** each generation's Nash mix (the mix a perfect player would use against this population), summed into the pool's bots and checkpoints, mains, main exploiters and league exploiters, as stacked areas.
- **How to read it:**
  - **Healthy:** the networks take the mix over from the pool.
  - **The pool keeps most of it:** the league's networks aren't competitive with it yet.
  - **Exploiters taking much of it:** they found strategies the main doesn't beat; the main should learn them in the next generations.

**4. The Nash mix by player id** (`progress/jack_nash_mix`, `progress/police_nash_mix`): do newer players beat older ones?
- **What it shows:** one row per generation (the Nash mix it ended with) and one column per player id, in order of joining, so each row sums to 1.
- **How to read it:**
  - **Healthy:** a diagonal: the weight moves to the right, onto the newest snapshots. AlphaStar read the same pattern as "latest strategies dominate the previous ones, without much forgetting or cycling".
  - **Old players keeping weight for many generations:** the new ones aren't better than them; learning has stalled.
  - **Weight jumping back and forth between the same few:** strategies are going in circles.

**5. The payoff table** (`progress/payoff`): where are the counters and cycles?
- **What it shows:** Jack's win rate for every pair of the current population, rows Jack and columns police, each labelled by id and kind (M main, E main exploiter, L league exploiter, I import), or by name for a bot.
  - **Colours** are centred on the game's value, not on 50%, because the game is lopsided: red cells favour Jack more than the equilibrium does, blue ones the police.
- **How to read it:**
  - **Healthy:** "newer beats older": rows of newer Jacks redder towards older police, columns of newer police bluer towards older Jacks.
  - **Off-pattern cells:** a specialist counter (an exploiter's whole row or column standing out), or a cycle.
  - TensorBoard's slider shows earlier generations' tables.

**Reading them together:**

| Strength | Exploitability | Nash mix (by id) | What it means | What to do |
|---|---|---|---|---|
| rising | falling | moving onto the newest | learning well | keep going |
| flat at the top | falling | moving onto the newest | still learning, past the pool's reach | keep going; plots 2 and 4 carry the signal |
| flat in its band | high, flat | moving onto the newest | the networks keep changing but don't get better: the runs find no real improvement | more budget per run, or a larger network, rather than more generations |
| flat in its band | high, flat | old players keep it | stalled with holes left | as above |
| flat in its band | near 0, flat | old players keep it | converged at this skill: nothing left to learn with this setup | stop, and deploy (section 8) |
| falling or jumping | any | jumping between the same few | going in circles, or forgetting | check that the main's verification share and the pruning keep the old strategies |
| below the sensible bot | any | bots keep most of it | the networks aren't competitive yet | check the warm-up's networks (section 5) |

**The summary,** for the stop decision without reading every plot: `make league-report` prints it and writes it as `summary.txt` beside the plots. Per side, it gives:
- the latest main against its fixed pool now and 3 generations earlier;
- its exploitability;
- its best snapshot of the last 3 generations against the other side's Nash mix, next to its best older player (earlier snapshots, its pool);
- its benchmark's win rate against the other side's Nash mix, when the side has one (the police: the cheater, section 9). The benchmark knows what the side can't, so it is the ceiling: the side's players sit between their sensible bot and it.

It ends with a verdict:
- **Too early to tell:** fewer than 4 generations.
- **Still learning:** a main's strength rose beyond noise (more than twice the standard error of the difference), or a side's best snapshot of the last 3 generations rates above its best older player beyond noise. Holding the Nash mix is not enough: every player in an equilibrium's mix rates the game's value, so newer players that only tie older ones share the mix too.
- **Stalling:** neither of these.

**When to stop:** when the summary says "stalling" in several reports in a row, which means:
- the mains' strength is flat within its band;
- NashConv has stopped falling, ideally near 0;
- the newest players rate no higher than older ones against the other side's Nash mix.

The main exploiters needing their whole timeout points the same way. The league can also be stopped at any chosen time, since the deployment pick is valid at every point.

**The scalars behind the plots,** one point per generation in TensorBoard's Scalars tab, for detail:

| Measure (tag) | Meaning | Healthy |
|---|---|---|
| **strength** (`strength/<side>_main`) | the latest main against the fixed pool, as in plot 1 | rises, until the pool is beaten |
| **exploitability** (`psro/<side>_exploitability`, `psro/nash_conv`) | as in plot 2 | falls towards 0 |
| **main's worst case** (`main/<side>_worst_case`) | its lowest win rate against any member of the other side | rises, or holds while the population grows stronger. **The deployment criterion** (section 8). |
| main's rating (`main/<side>_rating`) | its win rate against the other side's Nash mix | rises |
| yardstick (`yardstick/<side>_vs_<bot>`) | the main against each scripted bot of the other side | rises, then holds |
| main's gain (`psro/<side>_main_gain`) | how much better the new main does against the start mix than its own side's mix did; a blurrier exploitability, since the main trains only half its games against that mix | positive early, shrinking towards 0 |
| main exploiter's probe and check (`exploit/<side>_main_exploiter_probe`, `…_check`, `exploit/<side>_mix_vs_main`) | how the main exploiter did against the main before and after its run, next to its own side's mix | the check falls over time: the main gets harder to exploit |
| runs to exploit (`exploit/<side>_main_exploiter_runs`, `…_exploited`) | how many runs a main exploiter needed, and whether it exploited the main or timed out | rises, then timeouts: the main gets harder to exploit (AlphaStar saw its main exploiters weaken over time) |
| league exploiter vs the mix (`exploit/<side>_league_exploiter_vs_mix`) | the league exploiter's win rate against the Nash mix it trained against | falls: fewer blind spots left |
| game value (`league/value`) | Jack's win rate when both sides play their mix | settles; its level says which side the game favours at this skill |
| population and support (`league/<side>_population`, `…_support`) | members, and members in the Nash mix | if the support holds only bots, the networks aren't competitive yet |
| bots' ratings (`bots/<side>_<bot>_rating`) | each scripted bot's rating | fall as the networks overtake them |
| training win rate (`train/<side>_<role>_rate`, `…_random_rate`) | each run's win rate against its own training opponents, next to a random learner's | well above the random learner's |

## 8. The result: what gets deployed, and comparing versions

- **The deployment pick:** per side, the main snapshot with the **highest worst case**: its lowest win rate against any opponent it ever played, every exploiter snapshot, bot and import included. Ties go to the best average.
  - **Why the worst case:** a person who adapts will find a network's weakest spot, so the network hardest to beat by *anything* the league produced is the safest to deploy. The best average would reward beating weak players.
  - Only current mains are candidates, because they have played the whole current population, so their worst cases compare fairly.
  - `make remote-best` writes them to the league's `deploy/` and copies that folder off the training machine, which isn't needed after that.
- **Comparing two versions** (two kinds of network, two reward designs, …): both are trained on the same warm-up and for the same number of generations. Then every version's deployment Jack plays every version's deployment police on the same 400 games.
  - Against the same police, the better Jack wins more.
  - Against the same Jack, the better police let him win less.

## 9. The scripted bots (R6.2)

The bots are hand-written players. They are the first opponents, the baselines that give the pass marks meaning, and permanent members of every league's population. Every bot uses only what its side may know, and only legal moves.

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

**The police's benchmark, the cheater, is never a player.** It knows Jack's spot and his hideout, which the police can't. Officers in order move towards posts on Jack's shortest way home, the first at Jack and the last at his hideout, so they close in and cut him off. It searches next to Jack and arrests only when an officer is next to him, so it never wastes an arrest. Over 30 whole games it arrested every Jack bot every time. It is the police's `benchmark` in the config, never in their `pool`: in the population it would dominate the police's Nash mix and turn every Jack's rating into a rating against a cheater. Instead it plays every Jack once (`pool-games` games each), and the report gives its rate against Jack's Nash mix, the upper line of the police's bounds plot (section 7).

## 10. Lessons that shaped this design

- **The original training code couldn't learn, whatever the network** (Appendix B):
  - each round trained one short iteration from fresh weights;
  - the police reward was always 0;
  - the belief was wrong on half the turns;
  - the game crashed from night 2.
- **A flat network can't generalise across random games**, and a graph network can (section 3).
- **Shaping must be strong enough** to guide exploration: Jack's distance shaping at 0.1 was too weak; 1.0 works.
- **Past the start, the shaping hardly matters, and no better one was found:**
  - **On or off:** two whole-game Jack runs against the heuristic police from the same network, 50k decisions each, with Jack's distance shaping at 1.0 and at 0, ended at 28% and 31%, the same within noise.
  - **Better potentials:** over 600 bot games, none of several candidates predicted whether Jack gets home that night better than the distance to his hideout (AUC about 0.6 for all): his time to spare (moves left minus the way home around the police), the nearest officer's distance, the police belief on his spot or hideout, and their combinations.
  - **Why:** the sensible Jacks never ran out of moves; they got home or were arrested (88% arrested against the heuristic police). An arrest turns on whether the police guess right, which no simple function of the position captures.
  - **Hence** the shaping stays as it is (R5). It matters most for a network that starts from random weights, and the warm-up now starts from the bots' moves.
- **One-night skills don't carry over to whole games:** a Jack winning 85% of single nights against the heuristic police won 0% of whole games and ran out of moves on night 2. Hence whole-game episodes.
- **A network from random weights can't start against strong opponents:** a league's first Jack ended its run at 0% against mostly heuristic police. Hence a warm-up.
- **A warm-up of training runs left the networks below the bots:** a ladder of runs against bots, from one memorised night to whole games against the heuristic police, took about 2½ hours. `fast1`'s mains started the league from it below the sensible bots (its police main won 80% against the Jack bots where the heuristic police win 91%; its Jack main 30% where the evasive bot wins 45%), and the league's runs didn't close the gap. Copying the bots reaches their level in about 40 minutes. Hence the imitation warm-up.
- **A league run needs more than a warm-up stage:** `fast1`'s first five generations, at 20k decisions a run (about 10 PPO updates), barely moved their networks. Its Jack mains ended each run below where they started, its league exploiters gained nothing on the mix they trained against, and its mains' strength stayed flat. The warm-up's first task is learned in 20k decisions; a best response to a changing mix, over whole games, needs more. Hence 50k.
- **Measure with enough games:** two evaluations of the same network on 100 games differed by 10 points; the 20-game matches left the exploitability swinging by ±0.1 from one generation to the next. Hence 100-game evaluations at a run's start and end, and 60 games for the pairs the Nash mix is solved on.
- **The first league learned, but wasted most of its training** (142 generations, two days; Elo ratings, an opponent pool weighted by Elo, a hurdle to accept new networks):
  - **It did learn:** its Jack networks went from 0% to about 80% against random police.
  - **But against the strongest opponents the bots stayed as good or better:** its best Jack won 5–15% against the heuristic police.
  - **Why it stalled:**
    1. **Copies crowded out the strong opponents:** with ten similar police networks in the pool, the heuristic police came up in only 14% of Jack's games.
    2. **The hurdle accepted almost everything,** and as an early stop it ended most runs at a fifth of their budget.
    3. **Over half the "new" networks were copies of their parents,** because a run's "best" network can be its untrained start.
    4. **Elo misled:** the Jack networks topped the ratings by beating weak police networks. By Nash averaging over the same matches, the best of them rated 36% against the evasive bot's 28%.
  - **Hence** the Nash equilibrium for mixes and ratings, whole budgets, and last snapshots.

## 11. Making a change

What a change means for training:
- **Reward settings or a side's shaper, what a side observes, or the network kind:** earlier networks learned another task. Try it in a selection first ([Selectors](selectors.md)), then run a new warm-up and a new league.
  - Networks with different inputs can't be loaded into the new design at all, so old imports must go too.
- **The warm-up's teachers or recording:** a new warm-up.
- **League settings** (shares, budgets, match length, pruning, the exploiters' thresholds and timeouts): a running league can continue with the new settings; it keeps its population and results.
- **A new scripted bot:** new leagues include it from the start; it gets a line in the bot-against-bot table.
- **A game rule:** everything trained before played another game. Check the bot-against-bot table again, then retrain.
- **Always:** `make lint` and the tests pass (they also run on every pull request) before the training machine gets new code; one change at a time; versions compared at equal experience (section 8).

## 12. Clients: playing assistants (R12)

**Decision (user):** a client is a **playing assistant next to a physical board**. It mirrors what happens on the board and suggests moves from our trained networks. Online play comes later on the same foundation (R10).

**Modes:**

| Mode | Who acts | Shown | The person |
|---|---|---|---|
| **Watch** | two policies (bots or networks) | everything, Jack included | checks the policies behave as expected |
| **Assist the police** | the person plays the police; Jack is played on the board | public information only, and the police belief | enters each Jack move kind and each search or arrest result; plays the officers, with suggestions |
| **Assist Jack** | the person plays Jack; the police are played on the board | the whole board | enters each officer's move and search; plays Jack, with suggestions; the tool says what to answer to a search |

**Design choices:**
- **Seats:** each side is played by a *policy*, the *person* at the tool, someone *mirrored* from the board, or later a *remote* player.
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
- **Order of work:**
  1. The play sessions (server): **built**.
  2. The desktop client: **built**; to tune with the user.
  3. The web client, brought up to the current rules: coach and alley moves, declaring, the search and arrest flow. Its server side is **built**: one session per room, a `play` event taking any legal move and a `commands` list of them (`api/app.py`, `api/`).
  4. Online play.

## 13. Later

The long-term directions (compute, a learned belief and memory, search, fewer hand rewards and scripted pieces) are ordered as hypotheses in [When a side stops learning](stalled-learning.md), "After the list"; the items below are the smaller ones, or the same seen from the design.


- **Layers:** 2 against 3 message-passing layers, at equal experience (R3).
- **Training on a GPU:** a cloud machine with a GPU takes only Docker images; the training image carries the CUDA build of torch ([training manual](training-manual.md) section 10). A learner trains on the GPU whenever the machine has one (PPO and imitation alike): its networks are moved there, and each network makes its inputs where its weights are. The game itself (and the police belief) and the players in the env workers stay on the CPU, so the GPU speeds up the learning updates, which dominate with wide or attention networks. Checkpoints are saved from the CPU, so they load anywhere.
- **Jack's own setup choices:** where and when to kill (section 6, "Missing decision").
- **Learning the belief:** a network that reads the game's events and learns its own belief, instead of being given the filter's (R3, option B). Harder to train; only if the given belief limits the police.
- **Recurrent networks,** to notice an opponent's habits within a game.
- **A search-based police benchmark** (R7): information-set Monte Carlo tree search, sampling Jack's position from the belief and planning by simulation. Often very strong in hidden-movement games. Possibly a teacher for the police network.
- **If self-play stalls:** R-NaD (DeepNash) or ReBeL-style methods (references in Appendix C).
- **Online play** (R10): the server and client deployed together, so people can play against the AI.

---

## Appendix A. Game rules as implemented (G1–G7)

Checked against the rulebook (pp. 6, 9–23). What the engine leaves out of the rulebook is listed at the end, under "Not modelled".

- **G1. Officers may stay put:** an officer moves 0, 1 or 2 crossings (p. 16).
  Officers ignore the numbered circles (p. 16): one step joins two crossings past any run of circles. On the board, two streets join two circles with no crossing between (26–28, 45–47), so a step can pass both circles, and no officer can block Jack between them.
- **G2, G3. Search or arrest:** each officer takes *one* action (p. 17):
  - arrest at one adjacent spot, *or*
  - search adjacent spots in an order he chooses, stopping at the first clue.

  After an empty search he must search another adjacent spot, and can no longer arrest, until he finds a clue or none is left (p. 17). He can't stop early, and every officer acts. Officers act 1 → 5.
- **G4. Special moves:** coach and alley tokens per night are 3/2, 2/2, 2/1, 1/1 (pp. 14, 19–21).
  - **Coach:** two moves in one, through police crossings allowed. Both spots count as visited, and it uses two spaces of the move track.
  - **Alley:** any spot on the same block, one space.
  - The move kind is public. The last move onto the hideout must be a normal move.
  - **Night 3 has a double murder:** Jack's first move goes from the first crime scene to the second, and the police act first.
- **G5. Moves per night and the Time of the Crime:** the move track reads V IV III II I | 1 … 15, and the Time of the Crime is where the night starts (pp. 6, 13–14, 18).
  - Killing at I gives Jack 15 moves; waiting until V gives him 19. He loses if he isn't home after square 15.
  - **Decision (user):** the Time of the Crime is random each night (I 80%, II–V 5% each), so training stays mostly on 15-move nights. Jack's choice to wait isn't modelled yet.
- **G6. Declaring is Jack's choice** (pp. 16, 18): right after a normal move onto his hideout, he chooses to declare (the night ends) or stay silent (the police learn nothing).
  - No declaration after a special move.
  - If his last move is used and he hasn't declared, he loses.
- **G7. Later nights' police placement** (pp. 10–11): from night 2, officers start on the five crossings where they ended plus two yellow crossings left free, never two on one crossing.
  - The tokens "do not need to match the colors" of last night's pawns: any officer may start on any of those seven crossings, so officers can swap crossings.
  - At most two officers start on the two new crossings, since five of the seven tokens go on last night's crossings and two tokens are fake.
  - Night 1: the seven yellow crossings, the officers on any five of them.

**Not modelled** (the rulebook's rules the engine leaves out):
- **Before the murder** (pp. 9–13): Jack's Woman tokens (real and fake targets), the Wretched pawns, the face-down Police Patrol tokens with their two fake Patrols, and Jack revealing one patrol each time he waits. A night starts at the murder, with the five officers on the board and known to Jack, as after the Alarm Whistles (p. 14). So the police never bluff with fake patrols, and Jack never plays against unknown ones.
- **Where and when Jack kills:** in the rulebook Jack picks a marked Woman's circle and decides each turn whether to wait (the Time of the Crime, I to V). Here the murder spot is any red spot without a prior murder, and the Time of the Crime is drawn at random in training (G5) or entered at a physical board.
- **Optional rules:** Jack's Letters (p. 22) and False Clues (p. 23) aren't implemented.

## Appendix B. The original code and what was fixed

The original training (RLlib, the old state classes and their belief) is gone from the code; it remains in the git history. What was wrong, and what replaced it:

| ID | Problem in the original | Now |
|---|---|---|
| B1 | each league round trained one short iteration, from fresh weights | training runs continue from the previous network and train their whole budget (R6.3) |
| B2 | the police reward was always 0 | zero-sum ±1 outcome, plus shaping (R5) |
| B3 | both sides got an observation every step, padding Jack's experience with forced no-ops | only the side to move observes and acts |
| B4 | the Jack belief gave his true spot probability 0 on 51% of turns | the particle filter (R4): never 0 |
| B5 | the game crashed from night 2 (16 of 30 games with a direct Jack) | no crashes across all nights |
| B6 | a memoryless LSTM, a 5-number bottleneck for the police inputs, a learning rate 30× too low | graph networks per side (R3), learning rate 3e-4 |
| B7 | the hideout belief never narrowed | narrows on every declaration, night after night (R4) |
| B8 | Jack didn't see the clues, empty searches and failed arrests | he sees what a Jack player sees (R2) |
| S1 | building an observation could end the game | queries never change the game |
| S2 | any search was accepted | every command is checked against the legal moves |
| S3 | a police turn could hang with no legal move | can't happen: officers may stay put (G1); a game always ends within ~1,600 steps; past 3,000 the game raises, as a bug detector |
| S4 | win rates from reward sums; Elo from coin flips | real outcomes; ratings by Nash averaging (R6.3) |
| S5 | unpinned libraries, removed APIs | pinned with a lockfile |
| S6–S9 | tests that disagreed with the game, a flaky test, a listener leak | fixed |
| P1 | ~230 game steps/s | ~2× faster by simple means; the belief is skipped when unused (12×); scale with cores |

## Appendix C. Concepts and reading

Where the ideas come from: the plain idea first, then the sources. ★ = start here.

### C.1 Graph neural networks (R3)
**Idea:** every node holds a vector. In each layer, every node collects its neighbours' vectors, combines them with its own, and passes the result through a small network whose weights are **shared by all nodes**. After k layers a node's vector summarises its k-step neighbourhood.
- ★ W. L. Hamilton, *Graph Representation Learning* (2020), chapters 5–7.
- Gilmer et al., "Neural Message Passing for Quantum Chemistry", ICML 2017.
- Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks", ICLR 2017.
- Hamilton, Ying & Leskovec, "Inductive Representation Learning on Large Graphs", NeurIPS 2017 (GraphSAGE: own state plus the neighbours' average, our `gnn`).
- Veličković et al., "Graph Attention Networks", ICLR 2018 (GAT).
- ★ Brody, Alon & Yahav, "How Attentive are Graph Attention Networks?", ICLR 2022 (GATv2: our `gat`).
- Battaglia et al., "Relational inductive biases, deep learning, and graph networks", 2018.

### C.2 Per-node policy outputs (R3)
**Idea:** instead of one output per action with its own weights, the same small scorer rates every node, so a rule learned for one crossing applies to all of them.
- ★ Vinyals, Fortunato & Jaitly, "Pointer Networks", NeurIPS 2015.
- ★ Khalil et al., "Learning Combinatorial Optimization Algorithms over Graphs", NeurIPS 2017: RL with a graph network scoring each node, the closest to our police moves.
- Kool, van Hoof & Welling, "Attention, Learn to Solve Routing Problems!", ICLR 2019.
- Silver et al., AlphaZero, Science 2018: per-square policy outputs.
- Vinyals et al., AlphaStar, Nature 2019: pointer-style choices, multi-part actions decided one after another (like our officers), and league training.

### C.3 Action masking (R1)
**Idea:** illegal actions get score −∞ before the probabilities, so probability 0 and no gradient.
- ★ Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 2022.

### C.4 PPO (R1)
- Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
- ★ Huang et al., "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track 2022.
- Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", NeurIPS 2022.

### C.5 Asymmetric actor-critic (R5)
**Idea:** the critic exists only in training, so it may see hidden information; the actor sees only what the player may see.
- ★ Pinto et al., "Asymmetric Actor Critic for Image-Based Robot Learning", RSS 2018.

### C.6 Reward shaping (R5)
**Idea:** extra rewards γΦ(s') − Φ(s) speed up learning without changing which strategy is best.
- ★ Ng, Harada & Russell, "Policy Invariance Under Reward Transformations", ICML 1999.

### C.7 Particle filters and beliefs (R4)
**Idea:** represent "where could Jack be" by many sampled hypotheses, moved by a motion model and re-weighted or dropped as evidence comes in.
- ★ Thrun, Burgard & Fox, *Probabilistic Robotics* (2005), ch. 4.
- Silver & Veness, "Monte-Carlo Planning in Large POMDPs", NeurIPS 2010 (POMCP).

### C.8 Self-play, leagues and equilibria (R6)
- ★ Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning", NeurIPS 2017 (PSRO).
- ★ Balduzzi et al., "Re-evaluating Evaluation", NeurIPS 2018 (Nash averaging; why Elo misleads).
- ★ Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 2019 (AlphaStar: the league's roles, PFSP, the progress plots; Methods, "Populating the League").
- Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games", 2016 (NFSP).
- Bighashdel et al., "Policy Space Response Oracles: A Survey", 2024.
- McAleer et al., "Self-Play PSRO", ICLR 2024.
- Perolat et al., "Mastering the game of Stratego with model-free multiagent reinforcement learning", Science 2022 (R-NaD, DeepNash).

### C.9 Episodes (R8)
- Pardo et al., "Time Limits in Reinforcement Learning", ICML 2018: why a time limit isn't the end of the game.

### C.10 Hidden-movement pursuit games (R7)
- ★ Nijssen & Winands, "Monte Carlo Tree Search for the Hide-and-Seek Game Scotland Yard", IEEE TCIAIG 2012: a close cousin of Whitechapel.

## Appendix D. Operating the runs

How to run, follow and continue the training is in the [training manual](training-manual.md): the commands and their config files, the training machine, a league built on an earlier one's picks, the progress reports, TensorBoard, the selectors, and Docker.

**The game server in Docker** (`make docker-server`, from the same `Dockerfile` as the training image): gunicorn with Flask-SocketIO in threading mode, one worker (the games live in its memory) with many threads. Each room's game is a play session (people at the web client play both sides) behind its own lock. `make docker-up` runs the whole game (server and client) with docker compose.
