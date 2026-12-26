# When a side stops learning

What can stop Whitechapel's sides from improving in a league, what was measured, and what to try next, ranked by what each is likely to buy against what it costs. Nothing is off limits (settings, the networks, the losses, PPO, the training loop), but changes come from measurements, one at a time. Where the training stands is in [training its players](learning.md#where-it-stands); how to read the measurements is in [Reading a league](../../../doc/diagnostics.md).

## What is seen

- **The police learned once, then held.** With their own PPO settings and a copy of the cheater as their start, fast4's generation-1 police main went from 33% to 64% against fast3's Jack; the mains after it held about that level (60% → 62%, 64% → 62%) without adding to it. In fast3, with PPO's defaults, no police run had learned at all.
- **Jack** gained once (fast4's generation-2 main, 39% → 53% against the new police) and was flat otherwise.
- **The league moves even when single runs don't:** after fast4's generation 2, each side's new players held most of its Nash mix, and the equilibrium moved the police's way (Jack 45%, then 43%).

## What was measured

**The run diagnostics** (`make league-diagnostics GAME=whitechapel`, fast4's generations 1–4):
- **The policy keeps moving:** every police main changed its likeliest move on about 46% of its positions per run (KL about 1.0), and Jack's runs 35–47%. A policy that stopped moving is ruled out.
- **Entropy is flat** (police about 0.73, Jack about 1.1–1.2): the policy didn't collapse, so exploration is unlikely to be the cause.
- **The police mains drift towards arrest-probing** (arrests a game: 21, 43, 67, 47), the habit fast3's police found: they learn something, not something that wins more.
- **The critics explain almost none of the returns:** −15% to 27% across 20 runs.

**The critic test** (generation 4's police main, 300 games against its Jack mix; critics trained on 240 games, measured on the other 60):

| Critic | Share of the held-out returns explained |
|---|---|
| the main's own critic | −1% |
| a fresh one of its shape, trained on the real returns | 11% |
| the same, trained on the outcome alone | 10% |
| a fresh bigger one (3 layers, 256 wide) | 10% |

- **Not the shaping:** it adds +0.48 a game with a spread of 0.07, the same in won and lost games, and the outcome alone is no easier to predict.
- **Not the critic's size:** the bigger one is no better.
- **The main's critic learned badly** on targets built from its own guesses (λ 0.99); the police now train at λ 1, on real returns.
- **The outcome is barely predictable from one position,** even knowing where Jack is: about 10% at best. Many later choices of both sides, both sampling, decide a game, so an update's outcomes are mostly luck: the policy moves without winning more. Generation 1 gained anyway because its copy started far from good play.

**A night's outcome:** a fresh critic predicts it no better than the game's (7% against 10% of the held-out returns): the police stop Jack on only ~10% of nights, so a night's outcome is nearly always "Jack got home". The per-night rewards stay (they reward catching him sooner), but the shaping within a night is the part that takes luck out of a move's credit.

**Steadier updates** (fast4's generation 6: learning rate 1e-4, 32,768 decisions an update): the police's policy moved a third as much (KL 0.30 against ~1.0) and won no more; its critic explained 2%.

**The rewards' breakdown** (fast4's generation 6): a game Jack lost paid him +0.37 (shaping +1.0, nights +0.37, outcome −1), because every potential dropped to 0 at a night's end. Fixed: each potential returns at a night's end to its value at the side's first decision of the night, so a night's shaping adds up to zero and a lost game totals negative for both sides.

**The hidden-state check** ([auxiliary heads](../../../doc/auxiliary-heads.md)): as if Jack were on one of N spots, the belief gives one of 76, a head on the police actor's frozen node vectors one of 72, and the actor's network trained with a head one of 48. The actor knows nothing beyond the belief, and a network can learn far more: the police's auxiliary head is built on this, and in fast5's first updates it narrowed Jack to about 31 spots.

### Formation potentials for the police

Shaping the police by what the officers achieve together, rather than by the nearest one, with potentials computed from the rules and the true state:
- **P_block:** the fewest track spaces Jack needs to get home with the officers frozen where they stand (a normal move can't pass a police-held crossing; a coach and an alley ignore them but spend tokens; the last move home a normal one), against the moves left: a sigmoid of the slack.
- **P_arrest:** (a) the chance at least one officer gets an arrest in, Jack where he is; (b) the share of Jack's next spots some officer can reach.
- **The route race:** for each spot on Jack's shortest ways home, whether some officer can stand next to it before Jack gets there.

Each was scored, before any training, on how well it predicts whether Jack gets home that night: fast4's generation-6 police main against Jack's Nash mix, 400 games, scored on 12,069 police decisions of 80 held-out games (Jack got home on 87% of those nights). The share of the night's outcome a logistic fit explains, and the AUC:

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

**What it says:** each is weaker than the route term alone, and together they add about four points for six more hand-made potentials. P_block barely varies where these police play: with his coach and alley Jack almost always still has a way home, so a potential that hardly moves with the police's moves gives them little to learn from. Hand-made potentials, the best of them together, explain 5–9% of a night's outcome at this level of play, about what a fresh critic does; the learned prediction of Jack's spot is the richer signal.

**Built as one shaper, measured by training:** blocking and arresting combine in `formation` (0.8 · P_block + 0.2 · P_arrest, scaled 2.1 to pull as hard as `pursuit`; on the same decisions the route term moves about 0.011 a police decision and P_block about 0.005). The comparison against no shaping and `pursuit` is `police-shapers-1`, running on srv; on this code, run jobs of Whitechapel's study that differ in the shaper alone.

## The causes still open

Applied already: the diagnostics report, 400-game run evaluations, λ 1 for the police, per-night outcomes, steadier updates, the reward fix, and the auxiliary head. Ruled out: a policy that stopped moving, a collapsed entropy, the shaping's size, the critic's size. What remains, ranked:

| Rank | Candidate | What it addresses | Evidence so far | Cost | Expected impact |
|---|---|---|---|---|---|
| 1 | **The auxiliary head's effect on play** (fast5) | the belief bottleneck: the network learns its own estimate of where Jack is | the head narrows Jack far below the belief; whether the police then win more is open | running | high: aims at the likeliest ceiling |
| 2 | **The shaper** (`police-shapers-1`) | shaping that guides the moves towards stopping Jack | hand-made potentials explain 5–9% of a night | running | low to medium |
| 3 | **More games per update, with the speed to match** (a GPU for the learner, more workers) | an update's outcomes being mostly luck | more decisions an update halved the noise without a gain so far; the learner trains on a CPU | hours of setup | medium: speeds up the rest, cures nothing |
| 4 | **Distillation from a teacher during PPO** (kickstarting): a fading term pulling towards the teacher's move | the teacher's knowledge kept flowing during the league, not only in the warm-up | the copy's gain held at about 62% | a loss term and its schedule: days | medium |
| 5 | **A memory in the policy** (a recurrent network) | everything about the past arriving through the belief | as rank 1 | large: a new network family, new checkpoints, slower training | high but costly; worth it if the head helps, then saturates |
| 6 | **More history in the observation** (the sequence of move kinds, earlier nights' evidence) | what a human player tracks that the observation leaves out | not checked | game code and retraining | low to medium; ranks 1 and 5 cover much of it |
| 7 | **The network's reach** (3 layers, attention: `police-networks-1`) | coordinating officers across the board | weak: the network selection found no clear winner | days of selection | low |
| 8 | **League settings** (self-play share, prioritised opponents) | opponents that don't push in a learnable direction | the main is flat against its fixed pool too, so it isn't only a moving target | config | low |
| 9 | **A new league from another start** (fast3's police pick as teacher or base) | the warm-up's copy as a local optimum | fast3's pick came back into the police's mix at 29% | a new league: days | low for its cost |

## Next candidates

1. **Read fast5 and `police-shapers-1`:** whether the head's police win more than fast4's (their mains' runs ending above their start), and which shaper teaches most.
2. **If the head helps,** an ablation: the head without the belief as input, then memory (rank 5).
3. **If nothing in the list moves the police,** the directions below.

## After the list: general methods over built-in knowledge

The list above works inside the design we have: a hand-made belief, hand-made rewards, hand-set settings, teachers and bots. Once it is exhausted, the next questions follow Richard Sutton's "The Bitter Lesson" (2019): general methods that use more computation, **learning** and **search**, beat built-in knowledge of the domain once there is compute enough. Their general form is the framework's [roadmap](../../../doc/roadmap.md#long-term-directions); here is what they mean for Whitechapel.

### What we have built in

| Built-in knowledge | Why it was added | What it has cost | What would learn it instead |
|---|---|---|---|
| **The belief:** a particle filter with a hand-written model of Jack's moves | the police can't see Jack | it misleads late in a night (Jack's true spot ~100th of 195) and is the networks' ceiling: they play like the heuristic bot that reads it | the network's own estimate (the auxiliary head, then memory), the filter a prior to lean on less, then none |
| **Shaping:** Jack's distance home, the police's distance to Jack and to his route, their belief at his spot and hideout | to guide moves towards outcomes too rare to learn from | a reward bug that paid Jack for losing; weights tuned by hand | credit from the outcome, carried by a better critic, learned predictions and search |
| **Per-night outcomes** | more outcomes a game, each easier to credit | the nights a loser can win must stay below the game's worth (checked) | the same; it is the game's own structure, the lightest of these |
| **The critic's distance features** | to judge positions with the truth | little measured gain (the critic explains ~10% at best) | learned from the privileged truth itself |
| **Teachers and bots:** the heuristic, the cheater, warm-ups that copy them | a start better than random | a warm-up's copy as a local optimum the league never left | self-play from scratch, given enough compute; bots kept as yardsticks only |
| **Hand-set training settings** per stall (λ, learning rate, decisions an update) | to fix what each measurement showed | each fixed one symptom; the stall stayed | the methods below, which make most of them matter less |

### The directions, as hypotheses

1. **Compute is the binding constraint.** The police train ~13 decisions a second on a CPU (~1 million a day); the results Sutton cites used billions. **First test, cheap:** profile one decision's time (the engine, the particle filter, the networks' forward passes, the update) on srv; the particle filter is the likely largest share, and a learned belief would let it go. **Then:** a GPU for the learner, more and faster game workers, a faster engine where the profile points. **When:** any time; it speeds every other step.
2. **The network learns the belief, then needs no filter.** The auxiliary head (built: the filter is its prior); then the head without the belief as input; then a recurrent network reading the history of clues, searches and moves; then the filter removed. **Test:** the head's "one of N" against the belief's (76), and the police's strength when the belief is taken away. **When:** after fast5 shows what the head does.
3. **Search buys strength with compute.** The police decide by planning: sample Jack positions from the learned belief, play each forward, choose the move that does best across them (information-set Monte Carlo search; ReBeL and Student of Games are the full version). **Test:** a search police against the network it searches with, on the same games; then search as a teacher, the network learning the search's moves (expert iteration). **When:** once the learned belief is good enough to sample from, and the pipeline fast enough to simulate.
4. **Fewer hand rewards.** With learned predictions and search carrying the credit, shaping is scaffolding. **Test:** an ablation per shaper (`police-shapers-1` is the first: `none` against the shapers); a shaper stays only if removing it hurts. **When:** after directions 2 and 3.
5. **Fewer scripted pieces.** Self-play from a random start reaches past a teacher's copy, given the compute. **Test:** one league from `new` bases, against one from warm-ups' networks, at equal experience. **When:** last: it needs the compute of direction 1 most.

### Until then

At one 8-core machine, built-in knowledge still pays where it is cheap and can be overridden: a teacher to start from, the belief as a prior the network can down-weight (the auxiliary head's learned multiple), the per-night outcomes. The rules meanwhile:
- **Knowledge as scaffolding:** a new heuristic is one the learning can override or that can be switched off.
- **It earns its place:** every built-in piece keeps a way to measure it removed, and stays only while removing it hurts.
- **New effort prefers what grows with compute:** throughput, learned estimates, memory, search, over another shaper or another setting.
