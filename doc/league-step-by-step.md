# The league, step by step: who does what, and what decides what

This guide follows one generation of the league from start to end. At each step it says who acts, which games are played, when those games stop, and what the result decides. The last sections show what each measurement decides at a glance, and how the research loop sits on top of the league.

The why behind each rule (AlphaStar's roles, PSRO's Nash mix, the thresholds) is in [the learning design](rl-review.md), sections 6 and 7. How to read the numbers is in [Reading a league](diagnostics.md). The examples are Whitechapel's (Jack against the police), but the league knows no game: in a symmetric game such as Connect Four there is one population that plays both seats.

## The cast

| Who | What it is | What it does |
|---|---|---|
| **Population** | The players trained and rated together: `player.jack` and `player.police`, or `player` alone in a symmetric game | Each population has its own learners, its own fixed pool and its own Nash mix |
| **Main** | The population's network to deploy | Trains every generation, always from its own last snapshot: it never resets |
| **Main exploiter** | A learner that hunts the other population's newest main | Trains against that main; joins once it beats it, then starts over from the base network |
| **League exploiter** | A learner that hunts the other population's whole Nash mix | Trains against the mix; always joins, and starts over one time in four |
| **Fixed pool** | Each population's fixed players: bots and earlier picks, set in the config | Never pruned, never changed: the yardstick that strength is measured on |
| **Benchmark** | A player the population is measured against and never trains with (the police's cheater) | Gives the upper line of the bounds plot |
| **Nash mix** | Per population, the mix of its players that does best against the other population's players, solved from the table of match results | Decides whom learners train against, who is pruned, and each player's rating |
| **The table** | Every pair's win rate, from the league's matches | What the Nash mix, ratings, worst cases and plots are computed from |

A **run** is one learner training its whole budget (decisions) from a saved network, against a weighted mix of opponents. Its **snapshot**, the network at its end, joins the population as a new player.

## How games are played: two stopping rules

No evaluation plays a fixed number of games. Every evaluation game in the framework goes through one engine (`train/matches/`) with one of two rules, both played a batch at a time with a cap.

| Rule | The question | Stops when | Answer |
|---|---|---|---|
| **Precision rule** | How often does player A beat player B? | The rate's noise (two standard errors) is at most a target, or at the cap | The rate, with its noise |
| **Paired rule** | Is player A better than player B? Both play the same games: the same opponents, seats and seeds | The difference is beyond the noise (**better** or **worse**), or the noise is below a margin with no difference beyond it (**level**), or at the cap (**level**: no difference worth finding) | better, worse or level, with both rates and the noise |

A lopsided pair is settled after few games; only close calls use many, and never more than the cap. The noise is counted opponent by opponent and seat by seat: each cell's own interval (Wilson's, so a batch of all wins or all losses never reads as certain), weighted by its share of the games. A pool mixes opponents a player nearly always beats with ones it rarely beats; pooled into one rate, that difference between opponents would count as noise. At 400 games each, the paired rule tells apart a difference of about 5 to 7 points, depending on the pool: a smaller gain shows over several generations, which is how the research loop judges a change (below).

## One generation, step by step

### Step 1. The start mix

**Who:** the league.
**Does:** it solves the Nash mix from the table as it stands and records it.
**Decides:** whom the main and league exploiter train against this generation, and the yardstick the main exploiter is judged by (step 3).

### Step 2. The mains train

**Who:** each population's main, side by side (`parallel-runs` at a time).
**Starts from:** its own last snapshot (the base network in generation 1).
**Trains against,** game by game, drawn from:

| Share | Opponents | Why |
|---|---|---|
| 35% | the other population's current main | keep up with the opponent that will be deployed |
| 50% | the other population's start mix (step 1) | the strongest opponents there are |
| 15% | **verification:** past mains and main exploiters it now does worse against than against the mix | don't forget how to beat old strategies; learn what the exploiters found. With nobody to verify against, this share goes to the current main |

**Plays no evaluation games itself:** it trains its whole budget, then is judged.

### Step 3. Each main run gets its verdict

**Who:** the league's run judge.
**Games:** the run's end network and its start network play the run's own opponents, with the run's weights, on the same games: **the paired rule** (`run-batch` 40, `run-margin` 0.05, `run-cap` 400).
**Recorded:** on the run's record (start rate, end rate, noise, result).
**Decides:** nothing in the league. It tells the people and the research loop whether training helped this run (the run diagnostics show it).

### Step 4. The new mains join, and the generation's verdict

**Who:** the league, then its pool judge, per population.
**Does:** each new main snapshot joins its population as a player. Then **the generation's verdict:** did the main get better?
- **Candidate:** the new main.
- **Incumbent:** the best earlier main, the one with the highest worst case (the deployment pick's rule, step 10).
- **Games:** both play the population's fixed pool on the same games, each pool player an equal share: **the paired rule** (`pool-batch` 40, `pool-margin` 0.05, `pool-cap` 400). In generation 1, with no earlier main, the new main plays the pool alone by the precision rule.
- **Recorded:** as the generation's verdict (candidate, incumbent, both records, the noise, the result, why it stopped). Its games are ordinary league matches, so the table, the strength plot, the standings and the deployment pick all count them.

**Decides:** nothing in the league: the main continues from its new snapshot next generation, whatever the verdict. The verdict tells the people (the strength plot, the summary) and the research loop, whose crew keeps or undoes a change by it (below).

### Step 5. The new mains meet everyone

**Who:** the league's matchmaker.
**Games:** every pair that hasn't yet played enough (the new mains against every opponent) plays **by the precision rule** (`cell-batch` 10, `cell-precision` 0.22, `cell-cap` 40: 10 games for a lopsided pair, 20 for an even one). The new main's games against its pool from step 4 count, so they are not played again.
**Decides:** the table the exploiters are measured with (step 6).

### Step 6. The exploiters train

**Who:** each population's main exploiter and league exploiter, side by side.

**The main exploiter:**
1. **Where it starts:** its last snapshot, unless it reset last time (then the base network).
2. **A probe:** its starting network plays the other population's new main, **by the precision rule** (the cell keys). Its yardstick is what its own population's start mix wins against that main (m, from the table).
3. **Struggling?** If it wins less than 0.4·m (`struggle-share`), half its games (`curriculum-share`) go to past mains it has a chance against, after probing each (weighted x(1 − x): those it beats about half the time teach the most). Otherwise all its games are against the new main.
4. **It trains** its whole budget.

**The league exploiter:** starts where its line left off (or the base network), and trains its whole budget against the other population's start mix.

### Step 7. Each exploiter run gets its verdict

As in step 3: end network against start network, on the run's opponents, **the paired rule**. Recorded on the run; decides nothing in the league.

### Step 8. The exploiters join, or not

**The main exploiter's check match:** its new snapshot plays the new main it hunted, **by the precision rule** (the cell keys).
- **It has exploited the main** if it wins at least m + 0.4·(1 − m) (`exploit-gap`): it closed 40% of the gap between its population's mix and always winning. In a fair game (m = 50%) that is 70%.
- **Joins and resets** to the base network if it exploited the main, or after 2 runs since its last reset (`exploiter-timeout`).
- **Otherwise** it doesn't join, and continues from its own weights next generation.

**The league exploiter** always joins, then resets to the base network with chance 0.25 (`league-reset-chance`), by a seeded draw that is recorded, so a resumed league decides the same.

### Step 9. Matches, the Nash mix, pruning

**Who:** the matchmaker, then the roster.
1. **Every new pair** (the joined exploiters against everyone) plays **by the precision rule** (the cell keys).
2. **The Nash mix is solved.** Every pair of players **in** the mix then plays on, **by the precision rule** to a tighter target (`support-precision` 0.13, `support-cap` 100: 20 to 60 games), because the mix and the ratings rest on those cells. The mix is solved again.
3. **Pruning:** each population is brought back towards 20 networks (`max-networks`). Only a network that has been **outside the Nash mix** now and at the start of each of the last 3 generations (`prune-after`) can go; the lowest rated goes first. Never pruned: the fixed pool, the latest main and each exploiter's latest snapshot.

**Decides:** who stays in the league, whom next generation's learners train against (step 1 of the next generation) and every player's rating.

### Step 10. The generation's results

**Who:** the league.
1. **The equilibrium** is solved once more and recorded.
2. **The benchmarks** play every player of their opponents, **by the precision rule** (the support keys): the bounds plot's upper line.
3. **The deployment pick,** per population: among its active mains, the one with the highest **worst case**, its lowest win rate against any opponent it has played. It's copied to `training/leagues/<name>/deploy/`.
4. **The report:** standings, the summary and its verdict ("still learning" or "stalling"), and the progress plots, in `training/leagues/<name>/report/`.

Every step is recorded as it happens, so a league that crashes resumes where it stopped, makes the same decisions and replays no game already on record.

## What each measurement decides, at a glance

| Measurement | Games (rule) | Decides inside the league | Read by |
|---|---|---|---|
| **Table cells** | each pair (precision) | the Nash mix, the ratings, worst cases | everything below |
| **Nash mix** | solved from the table; its pairs played to a tighter precision | whom mains and league exploiters train against; who is pruned (outside it for 3 generations) | the plots, the standings |
| **Main exploiter's probe** | its start against the new main (precision) | whether it trains with a curriculum | the league's log |
| **Main exploiter's check match** | its snapshot against the main (precision) | whether it joins and resets | the league's log |
| **Worst case** | from the table | the deployment pick; the incumbent of the generation's verdict | `deploy/pick.txt` |
| **Run verdict** | a run's end against its start (paired) | nothing | the run diagnostics, the research loop's diagnostician and crew |
| **Generation verdict** | the new main against the best earlier main on the fixed pool (paired) | nothing | the strength plot, the summary, the research loop's evaluator and the crew |
| **Change verdict** (the research loop) | the latest main against the pick from when a change was decided, on the fixed pool (paired) | nothing in the league; keeps or undoes the crew's change | the ledger, the crew, the human's note |
| **Benchmark rates** | the benchmark against every opponent (precision) | nothing | the bounds plot |

The league's own choices (whom to train against, who joins, who is pruned, what to deploy) are made by fixed rules from the table. The two verdicts never change the league: they say whether things are getting better, for the people and the research loop to act on.

## The research loop on top

The research loop (doc/universal-trainer.md) runs the league one generation at a time and decides what to change between them. One turn of it, after a generation:

| Step | Who | Does | Plays games? |
|---|---|---|---|
| 1. Train | the trainer | runs one generation of the league (steps 1 to 10 above), then stops | the league's games |
| 2. Evaluate | the evaluator | reads each population's generation verdict from the league: better, worse or level; and, for a change whose trial has ended, plays the change's verdict (below) | only a change's verdict |
| 3. Diagnose | the diagnostician (an agent) | reads the run diagnostics and the run verdicts, runs the probes it needs (doc/diagnostics.md, "The probes"), and writes findings | only its probes' |
| 4. Decide | the crew (an agent) | reads the verdicts, the findings and the ledger of ideas tried; decides the next unit and whether to change something (a config key, a reward, a network, code), and runs probes (the match probe to try a change on networks that exist) | only its probes' |
| 5. Gate | the gate | checks the change keeps the harness (the evaluation and the fixed keys untouched, shaping tests, lint, tests) | no |
| 6. Note, then apply | the reporter, the applier | writes the human a note; the change goes in before the next generation | no |

**Keep or undo: each change is judged once, over its whole trial.**
1. **When the crew decides a change,** the loop records each population's deployment pick at that moment: the player the change has to beat.
2. **The change trains** for the generations the crew gave it (its `judgedAfter`).
3. **At the end of its trial, the evaluator plays the change's verdict:** per population, the latest main against that recorded pick, on the population's fixed pool, on the same games, by the paired rule with the generation verdict's keys (`pool-*`). Gains too small to show in one generation add up over the trial: 2 points a generation over 3 generations is 6 points, which the test can see.
4. **The keep rule:** the change is **kept** if at least one population is **better** and none is **worse**; otherwise it is **discarded** and the crew reverts it. The verdicts it was judged by go on the ledger next to it.

A change decided during the warm-up, before any main, has no pick to beat: it is judged by the verdicts of its units, by the same keep rule.

**The crew doesn't pick mains, exploiters or the deployment:** the league's rules do (the table above). The crew changes how the league trains (budgets, PPO settings, rewards, networks, the league's shares and thresholds) and lets the next generation's verdict say whether it helped.
