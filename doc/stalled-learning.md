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
