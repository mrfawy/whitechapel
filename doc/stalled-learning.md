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

## The order

1. **Now, while fast4 runs:** ranks 1 and 2. Rank 1 is local work. Rank 2 is a config change fast4 takes when it resumes after a generation.
2. **Then, by what rank 1 shows:**
   - the policy stopped moving: ranks 4 and 5;
   - it moves without winning more: ranks 6 and 7.
   - These are config changes, applied between generations.
3. **The structural bet,** rank 3, built while fast4 finishes and tried in the next league, since it changes the network.
