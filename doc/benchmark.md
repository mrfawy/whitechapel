# Benchmark

The ruler that decides whether a change made progress. It is not a new procedure: it is the framework's one evaluation, played against the Nash mix of every agent that has been the best so far. How to use it to decide what to train next is in [the research guide](research-guide.md).

## One evaluation, three uses

The evaluation plays an agent (a checkpoint or a bot) against a weighted pool of opponents, a set number of games on set seeds, and reports its win rate, in total and per opponent, with its noise. What differs between its uses is only the pool and what the result is for:

| Use | Its pool | What the result is for |
|---|---|---|
| a run | the run's eval opponents | patience: is the run still gaining? |
| a league | the population, which changes every generation | the league's own rules: ratings, Nash mixes, when to stop |
| the benchmark | the Nash mix of its members: its anchors and every agent it promoted | deciding whether an agent is better than everything kept so far |

The first two steer training and may change with any hypothesis. Only the benchmark judges progress.

## Why a Nash mix

A ruler has to stay informative as agents get stronger, and to show it when one gets better at beating its predecessors and worse at everything else. A fixed set of opponents does the first for a while, until every agent beats it; replacing them with the latest best does neither, since each newcomer is measured against the agents it trained to beat, and what it forgot leaves the pool with them.

So members never leave, and an agent is measured against their **Nash mix**: the mix of members that no member beats, solved from every member's results against every other (as AlphaStar's league and PSRO measure their populations; D. Balduzzi et al., "Re-evaluating Evaluation", 2018). The mix sorts the members by itself:

- **A member everyone beats has no weight**: it stays in the table, and costs no games.
- **Copies share their weight**: a line of similar agents doesn't count once per agent.
- **Forgetting shows**: an old member that beats a newcomer gets weight again, and every agent after has to beat it too.
- **The ruler gets harder by itself**: its weight goes to the strongest members, the latest best as soon as it joins.

## What a benchmark is

Three files per game:

| File | Written by | Holds | Changes |
|---|---|---|---|
| **its config**, `research/<game>/benchmark.toml` | a person, once | each population's **anchors**, its first members, under `[anchors]` by side (`police = [...]`: bots by name or checkpoints; one population for a symmetric game), `games` (the games of one match), `seed` (the first seed of its games; left out: 0), `episode` (left out: the game's whole game) | never |
| **its table**, `training/benchmarks/<game>/table.json` | the benchmark itself | every pair of members' result, one match each: its wins (a draw counting half) and games | a row added for each member that joins |
| **its log**, `training/benchmarks/<game>/log.jsonl` | the benchmark itself | one record per promotion, appended: when, what its candidates came from, the agents it added with their scores, and each population's new mix (every member's weight) | appended only |

A member is known by its name, a bot's or a checkpoint's path from the root; a bot and a checkpoint never change under their name. Its code is `thoth.train.benchmark`; it knows no study: whoever uses it passes the agents it measures.

## The table and its mixes

The members an agent of a side plays are its **rival population's**: the other side's in a two-sided game, the population itself in a symmetric one.

- **A two-sided game** (Jack and the police) has a member list per population, and its table is one population's members against the other's: an entry is the row member's win rate. Its Nash mixes are the table's equilibrium (`train/nash.py`, a linear program): one mix of rows and one of columns, and **its value**, the rows' win rate when both play their mix.
- **A symmetric game** (Connect Four) has one member list, and its table is the members against each other, each pair played from both seats; its entry for one member is one minus its rival's, and its diagonal one half. Its mix is the equilibrium of that table, and its value is one half.

A match is `games` games, on the benchmark's seed, from both seats in a symmetric game. When a member joins, it plays one match against each member of its rival population, and the table keeps the result: no pair is ever played again. The mixes are solved from the table after every promotion and kept in the log's record; the active mix of a population is its latest record's (no record yet: its anchors' table, solved).

## Measuring

```
uv run benchmark --game <game> <agent> [<agent> ...] [--side <side>]
```

An agent plays its side against its rival population's active mix: `games` games, shared between the members by their weight in whole games (`WeightedOpponent`), so a member of no weight plays none. Its score is **its win rate against the mix**, with its noise (a draw counting half); beside it, its rate against each member of weight with that member's weight, its worst member, the members it trained against (from its record, so an overlap between training and the ruler is visible), and the log record of its mix.

A checkpoint plays its own side; a bot plays the side of the one population that has a bot of its name, and `--side` says which when both have one (Whitechapel's `random`). That is the one rule for an agent named on its own, wherever a command takes one (`agents/agent_side.py`).

A score is kept beside its agent (a bot's in `training/benchmarks/<game>/`) under a fingerprint of the mix it was measured against (its members, their weights, the games and the seed): an agent is measured once per mix. A promotion changes the mix, so a score from before it compares only with scores of the same mix: comparing two agents is measuring both on the active mix.

## Promoting

```
uv run benchmark --game <game> propose <agent> [<agent> ...]                    # who would join, and the mixes they would make; writes nothing
uv run benchmark --game <game> promote <agent> [<agent> ...] [--source <label>]   # the same, added to the table and the log
```

A candidate **joins when it beats the mix**: its score as its side against its rival's active mix is above the value its own population's mix gets there (one half in a symmetric game, the table's value for a side of a two-sided one) by more than its noise. No mix of the members already in does as well, so the population is stronger with it (PSRO's criterion). Every candidate that beats the mix joins; each plays its row of the table, the mixes are solved again, and one record is appended with them. A candidate that doesn't beat the mix leaves nothing, and `promote` appends no record when none joins; `--source` names what the candidates came from (a league's name, a study's job).

There is no rule for when: a study promotes its best agents as it finds them, and a person may promote agents of their choosing.

**The cost.** A promotion plays each new member one match against each member of its rival population; a measurement is one match against the mix, however many members there are.

## Following it

The log has each population's mix after each promotion: drawn as every member's weight, record after record, it shows the population's progress at a glance (the study report's plot). A new best takes the weight from those it beats, and an old member that regains weight shows what was forgotten.

## The first benchmarks

- Letters from Whitechapel (`research/whitechapel/benchmark.toml`): the police's anchors fast4's, fast3's and fast1's Jack picks (`training/leagues/<league>/deploy/jack.pt`) and `evasive`; Jack's their police picks and `heuristic`; whole games.
- Connect Four (`research/connect_four/benchmark.toml`): anchors `random` and `greedy`.
