# Benchmark

The ruler that decides whether a change made progress. It is not a new procedure: it is the framework's one evaluation, played against a mix of every agent that has been the best so far, each weighted by its rating. Every game it plays is kept in one table, read two ways: **the verdict**, an agent's score against the mix, which says whether an idea beats everything seen so far; and **the progression**, every agent's rating, which shows how strong each one is and how the study has gone. How to use it to decide what to train next is in [the research guide](research-guide.md).

## One evaluation, three uses

The evaluation plays an agent (a checkpoint or a bot) against a weighted pool of opponents, a set number of games on set seeds, and reports its win rate, in total and per opponent, with its noise. What differs between its uses is only the pool and what the result is for:

| Use | Its pool | What the result is for |
|---|---|---|
| a run | the run's eval opponents | patience: is the run still gaining? |
| a league | the population, which changes every generation | the league's own rules: its PFSP weights, its ratings, when to stop |
| the benchmark | its members, its anchors and every agent it promoted, weighted by their ratings | deciding whether an agent is better than everything kept so far |

The first two steer training and may change with any hypothesis. Only the benchmark judges progress.

## Why a mix weighted by rating

A ruler has to stay informative as agents get stronger, and to show it when one gets better at beating its predecessors and worse at everything else. A fixed set of opponents does the first for a while, until every agent beats it; replacing them with the latest best does neither, since each newcomer is measured against the agents it trained to beat, and what it forgot leaves the pool with them.

So members never leave, and an agent is measured against a mix of them: **a softmax of their ratings**. The stronger a member, the more of a measurement's games it gets: a member rated the benchmark's `temperature` higher (400 rating points, left out) gets e times as many. It is the softmax OpenAI Five sampled its past selves with, so as not to learn only to beat its predecessor (OpenAI, "Dota 2 with Large Scale Deep Reinforcement Learning", 2019), over a different score: theirs, a quality that falls as the learner beats it, is one learner's view; a ruler is the same for every candidate, so it takes the members' ratings. A population's **best member**, the hardest to beat, is the one of the highest **worst match**, its lowest win rate against the rival population's members (of equals, the one of the higher mean rate): a near-perfect score against the one opponent it trained against can't make an agent the best, a weak spot does show. The mix sorts the members by itself:

- **The best holds the largest share, not all of it**: the members just below it hold the rest, so beating the best by a lot makes up for little of the ground lost to them. The temperature sets how much the best counts: lower, the mix is mostly the best; higher, it spreads towards every member alike.
- **A member far below the best has little weight**: it stays in the table, and costs few games or none. A weight is the member's share of a measurement's `games` in whole games, so one too far below to get a game has a weight of 0: it is no opponent, and can't be an agent's worst member.
- **The ruler gets harder by itself**: each promotion adds a member near the top, and the mix moves up with it.

A Nash mix (the mix of members no member beats, as PSRO measures its population) sorts the members too, but whenever one member beats every other it is that member alone: each newcomer is then measured against the one agent it trained to beat, and nearly deterministic agents learn each other's few lines. A rating is an average over all of an agent's games, so one that beats the agent it trained against nearly always rates high, and the mix leans towards the newest members: a limit of the weighting, and the reason the best member is chosen by its worst match, not its rating.

## What a benchmark is

Two files per game:

| File | Written by | Holds | Changes |
|---|---|---|---|
| **its config**, `research/<game>/benchmark.toml` | a person, once | each population's **anchors**, its first members, agents of its own side, under `[anchors]` by side (`police = [...]`: police bots by name or police checkpoints; one population for a symmetric game), `games` (the games of one match), `seed` (what its games' seeds are drawn from; left out: 0), `episode` (left out: the game's whole game), `temperature` (the mixes' softmax temperature, in rating points; left out: 400) | never |
| **its store**, `training/benchmarks/<game>/benchmark.sqlite` | the benchmark itself, made on first use | its **versions**: version 0 its anchors, one more with each promotion (when, what its candidates came from, the agents it added with their scores), each with its mixes once solved (every member's weight); every **match** it has played (the player's wins, a draw counting half, and games; a pair's record is all its matches, from either side); every **measurement** of an agent against a version's mix | added to only |

The store is one sqlite file (`BenchmarkStore`, through the ORM, one model per table in `train/benchmark/models/`), each write one transaction: a benchmark stopped anywhere resumes from it, and a new study's benchmark starts from a new file. A member is known by its name, a bot's or a checkpoint's path from the root; a bot and a checkpoint never change under their name. Its code is `thoth.train.benchmark`; it knows no study: whoever uses it passes the agents it measures.

## The table and its mixes

The members an agent of a side plays are its **rival population's**: the other side's in a two-sided game, the population itself in a symmetric one.

- **A two-sided game** (Jack and the police) has a member list per population, and its table is one population's members against the other's: an entry is the row member's win rate. Each population has its best member, and each its mix, a softmax of its members' ratings; the two sides' ratings are on one scale.
- **A symmetric game** (Connect Four) has one member list, and its table is the members against each other, each pair played from both seats; its entry for one member is one minus its rival's, and its diagonal one half. Its one mix is a softmax of the members' ratings.
- **A population none of whose members ever beats the rival's best** (a two-sided game's, when one side's best wins every game) is measured as its own best member alone.

A match is `games` games, from both seats in a symmetric game, on seeds of its own, drawn from the benchmark's seed and what the match is, so no game is ever played twice. When a member joins, it plays one match against each member of its rival population, so the members' part of the table is complete (a new benchmark's anchors play theirs before its first measurement). A version's mixes are solved from that part once its members' matches are played, and kept with it: from then on the version's mix is fixed, whatever games come in. Agents are measured against the latest version's. Before anything is measured or promoted, the latest version's missing matches are played and its mix solved, so a version made just before a stop is completed by the next use. Every other game the benchmark plays, a measurement's, is added to the table too: it is what the ratings are fitted from.

## Measuring

```
uv run benchmark --game <game> <agent> [<agent> ...] [--side <side>]
```

An agent plays its side against its rival population's mix, the latest version's: `games` games, shared between the members by their weight in whole games (`WeightedOpponent`), so a member of no weight plays none. Its score is **its win rate against the mix**, with its noise (a draw counting half); beside it, its rate against each member of weight with that member's weight, its worst member, the members it trained against (from its record, so an overlap between training and the ruler is visible), and the version of its mix.

A checkpoint plays its own side; a bot plays the side of the one population that has a bot of its name, and `--side` says which when both have one (Whitechapel's `random`). That is the one rule for an agent named on its own, wherever a command takes one (`agents/agent_side.py`).

A measurement is kept in the store with its games: an agent is measured once per version. A promotion makes a new version, so a score from before it compares only with scores of the same version: comparing two agents is measuring both against the latest version's mix.

## Promoting

```
uv run benchmark --game <game> propose <agent> [<agent> ...]                    # who beats the mix and would join; adds no member
uv run benchmark --game <game> promote <agent> [<agent> ...] [--source <label>]   # the same, those that join in a new version
```

A candidate **joins when it beats the mix**: its score as its side against its rival's mix (the latest version's) is above **the bar**, the score its own population's best member gets against that same mix, by more than its noise. It does better against the mix than the best member does, so the population is stronger with it. Every candidate that beats the mix joins, all of them in one new version; each plays its row of the table, and the version's mixes are solved. A candidate that doesn't beat the mix joins nothing, and `promote` makes no version when none joins; `--source` names what the candidates came from (a league's name, a study's job).

There is no rule for when: a study promotes its best agents as it finds them, and a person may promote agents of their choosing.

**The cost.** A promotion plays each new member one match against each member of its rival population; a measurement is one match against the mix, however many members there are.

## Ratings: the progression

The verdict says whether an agent beats everything kept so far; it doesn't say how strong each agent is, or how the study got where it is. That is the ratings' job: every agent the table has a game of, measured or a member, gets a rating, fitted from all of the table's games at once (Bradley-Terry, by maximum likelihood: the model Elo approximates, on Elo's scale, 400 points for odds of ten to one), with its noise. The game's first anchor (of its first population, in a two-sided game) is pinned at 0, so the scale stays where it is as the table grows; a rating may move a little when new games come in, as the fit sees more. A league fits the same model over its own games (`train/league/league_ratings.py`), so a league's ratings and a study's read alike.

A rating is no verdict. It weighs every game alike, so an agent can rate high by beating many weak members by a lot while losing to the one that matters, and most of a rating's games are against members everyone beats; the mix spends its games on the members that decide. The ratings describe; the mix decides.

```
uv run benchmark --game <game> ratings    # every agent's rating, with its noise, best first; plays nothing
```

**The study report** (`study-report --game <game>`) is computed from the study's data alone, its queue, its jobs' configs and the benchmark's store, never from the research agent's words, so the same data always gives the same report and two studies compare. It lists every done job's agents, numbered in the order their jobs ended, with each job's **type** (what it does, read from its config: `league`, or a run's objective, `ppo` or `imitate`), its agents' rating and their score against the latest version's mix (or not measured), and the versions; and it writes each done job's config as it ran to `report/configs/<job>.toml`.

**The best agent** of each population is the benchmark's best member, the hardest to beat (the one of the highest worst match): its rating, its worst match and the member it is against, and when a job of the study made it, what it is, its network as its checkpoint names it (its kind, shape and representation), and how it was trained, the jobs from the baseline (the first job that added nothing to its game's example config, `research/<game>/train.toml`) to it, each started from the agent of the one before. Each step shows its type, the job it started from, its rating, its **gain** over the step before (marked within noise when the two ratings' noise covers it) and its **ideas**: the keys it set to a value of its own, neither the example's nor a default, leaving out what the constraints fix, its name and what it plays against; a step with none is more training. A plug-in is chosen by name in a config, so the steps name the ones the best agent was made with. A step's gain is its ideas': the step before is the same agent without them.

**Its plot** has two panels on one axis, the job numbers of its table:

- **above, every agent by rating:** the members as orange dots (the anchors at #0, a promoted agent at the number of its job: the job its promotion's `--source` names, so a league's runs promoted from it are at the league's), the agents tried besides as grey dots, each with its noise; a dashed line at each promotion, after the last job that ended before it, the latest named by its version (the mix's below); and one star, named: the benchmark's best member, the agent to deploy. Left to right is the study's history: the orange dots climb as the bar rises, and the dead ends show below them;
- **below, the bar:** the latest version's mix, each job's share of it (the anchors' together at #0), the members every new agent is measured against; the best member's share in the star's gold.

The highest rating and the star can differ: a rating is an average over all of an agent's games, so one that beats the agent it trained against nearly always rates high, while the best member is the one whose hardest match is the best. A high rating without the star is a rating some of its games inflate. A two-sided game has one scale, its sides' ratings fitted together from their games against each other, and one plot per side.

## The first benchmarks

- Letters from Whitechapel (`research/whitechapel/benchmark.toml`): Jack's anchors fast4's, fast3's and fast1's Jack picks (`training/leagues/<league>/deploy/jack.pt`) and `evasive`; the police's their police picks and `heuristic`; whole games.
- Connect Four (`research/connect_four/benchmark.toml`): anchors `random` and `greedy`.
