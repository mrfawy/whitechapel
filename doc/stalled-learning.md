# When a side stops learning

What can stop a side's networks from improving in a league, ranked by what each fix is likely to buy against what it costs. Nothing is off limits (settings, the networks, the losses, PPO, the training loop), but we work through the list in order, measuring before changing.

## What we have seen

- **fast3's police never learned in a run** in 10 generations: each run ended where it started (±10 points). Their entropy held at 0.8–1.0, and their moves weren't the heuristic bot's. An update saw about 7 games, and the outcome reached only the last ~20 of a game's ~290 decisions.
- **fast4's police learned once, then held.** With their own PPO settings (8,192 decisions an update, λ 0.99), generation 1's main went from 33% to 64% against fast3's Jack. Generations 2 and 3's mains held about that level (60% → 62%, 64% → 62%) without adding to it. Their entropy fell from 0.87 to about 0.70 in generation 1, then stayed there.
- **fast4's Jack** gained once (generation 2's main, 39% → 53%) and was flat otherwise.
- **The league moves even when single runs don't:** after generation 2, each side's new players held most of its Nash mix, and the equilibrium moved the police's way (Jack 45%, then 43%).

## The candidates, ranked

Impact is what a fix would likely do to the plateau, given what we've measured. Cost is development time and srv time. The first two fix nothing themselves; they decide which of the rest are worth doing.

| Rank | Candidate | What it addresses | Evidence so far | Cost | Expected impact |
|---|---|---|---|---|---|
| 1 | **Diagnostics from existing runs,** as a report each generation writes: how far each run moves the policy (its start and end networks compared on the same positions), the returns split into outcome and shaping, how much of the returns the critic explains, and the mains' habits (arrests, searches) | whether a run's policy stopped moving, or moves without winning more; it points at ranks 4–7 | hand checks only | a few hours of code, no srv time | decides the next steps; no gain itself |
| 2 | **Bigger run evaluations** (`train-eval` 100 → 400 games) | a run's gain under ~14 points can't be seen | every flat run so far is within noise | config only; about +1.5 hours a generation (~6%) | makes every later decision reliable |
| 3 | **An auxiliary loss: the network also predicts the hidden state** (for the police, Jack's true spot and hideout), supervised from the truth, which training has | the belief bottleneck: the network learns its own estimate of what it can't see from real opponents' play, in the network that picks the moves | the cheater wins 100%, so the gap is information; the belief dropped evidence it couldn't explain 11 times in 192 games | a new head and a loss term: a few days; the same srv time | high: aims at the likeliest ceiling |
| 4 | **PPO's step per side** (passes per update, learning rate) | a policy that stopped moving | generation 1 gained in its first quarter, then went flat | config only | high if rank 1 shows little movement |
| 5 | **The entropy weight per side** | a policy settled into one habit too early | the police's entropy fell to ~0.70 and stayed; their mains never found fast3's arrest-probing | config only | medium, if rank 1 points here |
| 6 | **The shaping weights** (the police's belief potentials) | shaping that rewards a sharp belief rather than catching Jack | unmeasured | config only | medium, if rank 1 points here |
| 7 | **A critic without the privileged part, or λ 1** | noisy credit for the early moves | unmeasured; raising λ already helped | a network setting or config; a generation to see | medium |
| 8 | **Throughput:** a GPU for the learner, or more workers | more experience per hour | the learner trains on CPU; generation 1 learned in its first quarter, so more budget alone won't lift a plateau | hours of setup (Docker GPU) | medium: speeds up the rest, cures nothing |
| 9 | **Distillation from a teacher during PPO** (kickstarting): a fading term pulling towards the teacher's move | the teacher's knowledge kept flowing during the league, not only in the warm-up | the copy's gain held at about 62% | a loss term and its schedule: days | medium; rank 3 meets the information gap more directly |
| 10 | **A memory in the policy** (a recurrent network) | everything about the past arriving through the belief | as rank 3 | large: a new network family, new checkpoints, slower training | high but costly; worth it if rank 3 helps, then saturates |
| 11 | **A learned belief as a game component,** apart from the network | as rank 3 | as rank 3 | more than rank 3, with a separate model to train and keep in step | lower than rank 3 for more work |
| 12 | **More history in the observation** (the sequence of move kinds, earlier nights' evidence) | what a human player tracks that the observation leaves out | not checked | game code and retraining (the observation's layout changes) | low to medium; ranks 3 and 10 cover much of it |
| 13 | **The network's reach** (3 layers, attention) | coordinating officers across the board | weak: network selection found no clear winner | days of network selection | low |
| 14 | **League settings** (self-play share, prioritised opponents) | opponents that don't push in a learnable direction | the main is flat against its fixed pool too, so it isn't only a moving target | config | low |
| 15 | **A new league from another start** (fast3's police pick as teacher or base) | the warm-up's copy as a local optimum | fast3's pick is back in the police's mix at 29% | a new league: days | low for its cost |

## What the measurements showed (fast4, generations 1–4)

**The run diagnostics** (`make league-diagnostics`, rank 1; how to read them: [Reading a league](diagnostics.md)):
- **The policy keeps moving:** every police main changed its likeliest move on about 46% of its positions per run (KL about 1.0), and Jack's runs 35–47%. Rank 4 is ruled out.
- **Entropy is flat** (police about 0.73, Jack about 1.1–1.2): the policy didn't collapse. Rank 5 is unlikely.
- **The police mains drift towards arrest-probing** (arrests a game: 21, 43, 67, 47), the habit fast3's police found: they learn something, not something that wins more.
- **The critics explain almost none of the returns:** −15% to 27% across 20 runs.

**The critic test** (generation 4's police main, 300 games against its Jack mix; critics trained on 240 games, measured on the other 60):

| Critic | Share of the held-out returns explained |
|---|---|
| the main's own critic | −1% |
| a fresh one of its shape, trained on the real returns | 11% |
| the same, trained on the outcome alone | 10% |
| a fresh bigger one (3 layers, 256 wide) | 10% |

- **Not the shaping** (rank 6): it adds +0.48 a game with a spread of 0.07, the same in won and lost games, and the outcome alone is no easier to predict.
- **Not the critic's size:** the bigger one is no better.
- **The main's critic learns badly:** it trains on targets built from its own guesses (λ 0.99), and ends below a fresh critic trained on 240 games.
- **The outcome is barely predictable from one position,** even knowing where Jack is: about 10% at best. Many later choices of both sides, both sampling, decide a game. So no critic takes much of the luck out of an update, and an update's ~28 games' outcomes are mostly luck: the policy moves without winning more. Generation 1 gained anyway because its copy started far from good play.

## The order now

1. **Done:** the diagnostics report (rank 1), 400-game run evaluations (rank 2).
2. **Applied:** λ 1 for the police (rank 7, its cheap half): the critic learns real returns, the moves are judged without its guesses. Expected: a small gain at most; it makes the critic honest, not useful.
3. **Next: per-night outcomes** (below): more signal per game, each easier to predict.
4. **Then:** more games per update (`collect-steps` 16k–32k) with a budget or a speed to match (rank 8), and the auxiliary prediction of Jack's position (rank 3).
5. **Measured on fast4's generation 6:** steadier updates (learning rate 1e-4, 32,768 decisions an update) moved the police's policy a third as much (KL 0.30 against ~1.0) and won no more; the critic explained 2%. Jack's rewards paid a lost game +0.37 (fixed: shaping adds up to zero over every night). A network learns Jack's spot far better than the belief gives it (one of 48 spots against 76) and the actor doesn't know it yet (72): the auxiliary prediction (rank 3) is next, designed in [Auxiliary heads](auxiliary-heads.md).

## Proposal: per-night outcomes

A game is four nights, and each night has an outcome of its own: Jack gets home, or the police end the game (an arrest, or Jack out of moves). Today only the game's end is rewarded, once per ~290 police decisions.

- **The reward:** when a night ends with Jack home, Jack gets +w and the police −w (zero-sum), on top of the game's ±1. The weight w, say 0.25, is the game's reward setting (Whitechapel's `RewardConfig`), not trainer code.
- **Why it should help:** up to four outcomes a game instead of one, each decided by about a quarter of the decisions, so each move's credit is far less luck. The police learn to stop Jack tonight, which is what wins the game.
- **What it changes:** it is not policy-invariant shaping: it adds value to stopping Jack early, which the game already rewards (a game the police win ends on a night Jack didn't get home).
- **The check before building it,** cheap and local: rerun the critic test with "Jack gets home tonight" as the target. If a critic predicts the night's outcome much better than the game's (well above 10%), the per-night signal is worth building.
- **Decided:** w = 0.25, with distance shaping per night (below).
- **The check, run beside it:** a fresh critic predicts the night's outcome no better than the game's (7% against 10% of the held-out returns). The police stop Jack on only ~10% of nights, the night they win the game, so a night's outcome is nearly always "Jack got home": it rewards catching him sooner, but doesn't take much luck out of a move's credit. The shaping within a night is the part that does.

## Shaping per night

Applied with the night outcome:
- **Every night's shaping counts on its own**, and the next night's new positions pay nothing. As first applied, every potential dropped to 0 at a night's end, so a night's shaping added up to minus its first potential, and since every potential is negative (a distance, a log belief), that was a bonus for every night played. fast4's generation 6 measured it (the reward breakdown): a game Jack lost paid him +0.37 (shaping +1.0, nights +0.37, outcome −1). Each potential now returns at a night's end to its value at the side's first decision of the night, so a night's shaping adds up to exactly zero, and a lost game totals negative for both sides (tested).
- **The police close in** (the nearest officer's distance to Jack, 0.25) **and stand across his way home** (the nearest officer's distance to his shortest route to his hideout, 0.25). With γ 1 these guide the moves without changing which play is best.
- **A lost game totals negative for its loser, Jack or the police** (tested). The golden games were re-recorded each time: every action and outcome is the same; only the rewards they hash changed.

## Measured: formation potentials for the police

A proposal: shape the police by what the officers achieve together rather than by the nearest one, with two potentials computed from the rules and the true state:
- **P_block:** the fewest track spaces Jack needs to get home with the officers frozen where they stand (a normal move can't pass a police-held crossing; a coach and an alley ignore them but spend tokens; the last move home a normal one, G6), against the moves left: a sigmoid of the slack.
- **P_arrest:** (a) the chance at least one officer gets an arrest in, Jack where he is; (b) the share of Jack's next spots some officer can reach.
- **The route race,** a formation version of the route shaper: for each spot on Jack's shortest ways home, whether some officer can stand next to it before Jack gets there.

**The test:** a potential helps as much as it predicts the outcome (the best potential is the true value, Ng et al. 1999), so each was scored, before any training, on how well it predicts whether Jack gets home that night: fast4's generation 6 police main against Jack's Nash mix, 400 games, scored on 12,069 police decisions of 80 held-out games (Jack got home on 87% of those nights). The share of the night's outcome a logistic fit explains, and the AUC:

| Potential | Explains | AUC |
|---|---|---|
| P_block | 1.9% | 0.54 |
| P_arrest (a), now | 0.2% | 0.57 |
| P_arrest (b), his next spots | 0.6% | 0.59 |
| the route race (share, margin) | 1.7%, 2.5% | 0.60, 0.64 |
| the nearest officer's distance to Jack (in `pursuit`) | 2.5% | 0.62 |
| **the nearest officer's distance to his way home (a term of `pursuit`)** | **4.4%** | **0.68** |
| those two | 5.1% | 0.69 |
| those two and the race | 5.5% | 0.70 |
| all eight | 9.2% | 0.73 |

**What it says:** each is weaker than the route term alone, and together they add about four points for six more hand-made potentials. P_block barely varies where these police play: with his coach and alley Jack almost always still has a way home, so a potential that hardly moves with the police's moves gives them little to learn from. Hand-made potentials, the best of them together, explain 5–9% of a night's outcome at this level of play, about what a fresh critic does; the learned prediction of Jack's spot is the richer signal (fast5's head narrowed him from ~76 spots to ~31 in its first updates).

**How much each moves:** on the same decisions, the route term's formula moves about 0.011 a police decision, P_block's about 0.005 and the interception's (the race as a potential: the formation can cut every way home ahead of him) about 0.014.

**Built as one shaper, measured by training:** blocking and arresting combine in `police.formation` (0.8 · P_block + 0.2 · P_arrest, arresting carrying about two thirds of the pull, scaled 2.1 to pull as hard as `pursuit`); the interception potential, flat, isn't built. The training comparison against no shaping and `pursuit` is the first shaper selection ([Selectors](selectors.md), `packages/train/config/selections/police-shapers-1.toml`).

## After the list: general methods over built-in knowledge

The ranked list above works inside the design we have: a hand-made belief, hand-made rewards, hand-set settings, teachers and bots. Once it is exhausted (the auxiliary head and its follow-ups have been tried, and a side still stalls or plateaus soon after), the next questions are of another kind. They follow Richard Sutton's "The Bitter Lesson" (2019): over 70 years of AI, general methods that make use of more computation, mainly **learning** and **search**, have beaten methods built on human knowledge of the domain, by a wide margin. Built-in knowledge helps first, then plateaus, and even holds back the general methods, until more compute lets them take over (chess, Go, speech, vision). The rule it gives: build methods that find structure themselves, rather than building in what we have found.

### What we have built in

| Built-in knowledge | Why it was added | What it has cost | What would learn it instead |
|---|---|---|---|
| **The belief:** a particle filter with a hand-written model of Jack's moves | the police can't see Jack | it misleads late in a night (Jack's true spot ~100th of 195) and is the networks' ceiling: they play like the heuristic bot that reads it | the network's own estimate (the auxiliary head, then memory), the filter a prior to lean on less, then none |
| **Shaping:** Jack's distance home, the police's distance to Jack and to his route, their belief at his spot and hideout | to guide moves towards outcomes too rare to learn from | a reward bug that paid Jack for losing; weights tuned by hand; a return that measured nights survived rather than winning | credit from the outcome, carried by a better critic, learned predictions and search |
| **Per-night outcomes** | more outcomes a game, each easier to credit | the nights a loser can win must stay below the game's worth (now checked) | the same; it is the game's own structure, the lightest of these |
| **The critic's distance features** | to judge positions with the truth | little measured gain (the critic explains ~10% at best) | learned from the privileged truth itself |
| **Teachers and bots:** the heuristic, the cheater, warm-ups that copy them | a start better than random | a warm-up's copy as a local optimum the league never left | self-play from scratch, given enough compute; bots kept as yardsticks only |
| **Hand-set training settings** per stall (λ, learning rate, decisions an update) | to fix what each measurement showed | each fixed one symptom; the stall stayed | the methods below, which make most of them matter less |

### The directions, as hypotheses

Each is a bet that compute and learning can replace something we built in, with the test that decides it and when to start it.

1. **Compute is the binding constraint.**
   - **Hypothesis:** the police train ~13 decisions a second on a CPU (~1 million a day); the results Sutton cites used billions. A pipeline 10–100× faster would do more than any reward or setting.
   - **First test, cheap:** profile one decision's time (the engine, the particle filter, the networks' forward passes, the update) on srv. The particle filter is the likely largest share; a learned belief would let it go.
   - **Then:** a GPU for the learner, more and faster game workers, a faster engine where the profile points.
   - **When:** any time; it speeds every other step, so it is the first of these.
2. **The network learns the belief, then needs no filter.**
   - **Hypothesis:** a network that learns where Jack is from experience beats the hand filter, and a network with memory of the game's events needs no filter at all.
   - **Steps:** the auxiliary head (built: the filter is its prior); then an ablation, the head without the belief as input; then a recurrent network reading the history of clues, searches and moves (rank 10); then the filter removed.
   - **Test:** the head's "one of N" against the belief's (76 spots in fast4), and the police's strength when the belief is taken away.
   - **When:** after fast5 shows what the head does.
3. **Search buys strength with compute.**
   - **Hypothesis:** the police decide better by planning than by a single forward pass: sample Jack positions from the learned belief, play each forward, choose the move that does best across them (information-set Monte Carlo search). Methods made for hidden-information games (ReBeL, Student of Games) are the full version.
   - **Test:** a search police against the network it searches with, on the same games (the paired test); then search as a teacher, the network learning the search's moves (expert iteration, as AlphaZero learns from its search).
   - **When:** once the learned belief is good enough to sample from (direction 2), and the pipeline fast enough to simulate (direction 1).
4. **Fewer hand rewards.**
   - **Hypothesis:** with learned predictions and search carrying the credit, shaping is scaffolding: the outcome (with the nights) is enough.
   - **Test:** an ablation per shaper, each run with and without it on the same games; a shaper stays only if removing it hurts at the compute we have.
   - **When:** after directions 2 and 3 give the learner its signal.
5. **Fewer scripted pieces.**
   - **Hypothesis:** self-play from a random start reaches past a teacher's copy, given the compute.
   - **Test:** one league without a warm-up, against one with, at equal experience.
   - **When:** last: it needs the compute of direction 1 most.

6. **A search over hypotheses, once there are many.**
   - **Hypothesis:** with a large space of settings (learning rates, γ, shapers, network shapes together), a sampler that proposes the next candidate from the results so far, and a pruner that stops weak candidates early by comparing them with the other candidates at the same point, find a good set with far fewer runs than a list or a grid.
   - **How:** Optuna, as the selector's candidate source and pruner (a study is a selection, a trial a candidate's run; the trainer's evaluations report to the trial, which may stop it): a refactor of the selector base, which today works through its list of values like a grid search. The selectors' design leaves room for it: where candidates come from and when one stops are its parts.
   - **When:** after the framework's own next steps (rl-review, "Where we are", "Next") and direction 1: samplers such as TPE need tens of trials, and a run takes hours on a CPU; and with evaluations large enough (or repeated) that a sampler doesn't chase one run's luck.

### Until then

At one 8-core machine, built-in knowledge still pays where it is cheap and can be overridden: a teacher to start from, the belief as a prior the network can down-weight (the auxiliary head's learned multiple), the per-night outcomes. The rules meanwhile:
- **Knowledge as scaffolding:** a new heuristic is one the learning can override or that can be switched off.
- **It earns its place:** every built-in piece keeps a way to measure it removed, and stays only while removing it hurts.
- **New effort prefers what grows with compute:** throughput, learned estimates, memory, search, over another shaper or another setting.
