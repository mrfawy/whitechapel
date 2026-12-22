# Training manual

How to run the training: set up a league, start it on the training machine, follow its progress, and take its result. It's written for someone who takes over the training. Why the training works this way (the networks, the league's roles, how progress is judged) is in [`rl-review.md`](rl-review.md); this manual points to its sections where they help.

Every command here runs from the repository's root: `make <task>`. `make help` lists them all.

## 1. The pieces

A training goes through three stages, and each leaves a folder behind:

```
warm-up  ──►  league  ──►  deployment picks
(curriculum)  (generations)   (deploy/player.jack.pt, deploy/player.police.pt)
```

The trainer works in **populations**: a population is a group of players trained and rated together. Whitechapel has two, `player.jack` and `player.police`, one for each side of the game (each side is a *seat*). A symmetric game, where both seats play by the same rules (Connect Four, the trainer's test game), has one population, `player`, which plays both seats and trains against itself. Config tables, flags, files and TensorBoard tags are named after the populations.

| Word | What it is | Where it lives (under `training/`) |
|---|---|---|
| **warm-up** (also *curriculum*) | each population's first network, made by copying its teacher's moves (rl-review section 5) | `curricula/<name>/player.jack.pt`, `player.police.pt`, and a verdict per population (`player.jack.txt`, `player.police.txt`) |
| **league** | self-play: each population's networks train against its opponents' players (the other population, or itself in a symmetric game), one *generation* after another (rl-review section 6) | `leagues/<name>/` |
| **generation** | one round of the league: per population a main and two exploiters each train one run, then everyone plays the new players | rows in `leagues/<name>/league.sqlite` |
| **main** | the network each population would deploy; the exploiters look for its weaknesses | `leagues/<name>/runs/<run>/last.pt` |
| **teacher** | what a population's new network copies in the warm-up: a scripted policy by name, or a checkpoint (usually an earlier league's pick) | named in the config's `[player.jack]`, `[player.police]` tables |
| **pool** | a population's fixed players: scripted policies and checkpoints in the league from its start, never pruned; the yardstick its opponents are measured against | the config's tables; checkpoints copied to `leagues/<name>/imports/` |
| **benchmark** | what a population is measured against and never plays: the upper line of its bounds plot (the police: the cheater, which knows where Jack is) | the config's tables |
| **deployment pick** | per population, the main hardest to beat by anything the league produced (rl-review section 8) | `leagues/<name>/deploy/` |

A league is one folder: everything it uses and makes is in `leagues/<name>/`, so it can be copied, archived or deleted as a whole.

**What happens in a generation,** step by step (who trains, which games are played and when they stop, what each result decides, and how mains and exploiters join, are pruned and picked): [The league, step by step](league-step-by-step.md).

## 2. Before you start

**On your machine** (once):
1. Install [uv](https://docs.astral.sh/uv/), make, rsync and ssh.
2. `make setup`: every package of the workspace (CPU torch, Tianshou, TensorBoard included) and the React client's dependencies.
3. Copy `.env.example` to `.env` and set what differs here. The keys:
   - `REMOTE`: the training machine's ssh host (default `srv`); `REMOTE_DIR`: the project's folder in its home (default `whitechapel`).
   - `TB_PORT`, `TB_HOST`: TensorBoard's port (default 6006) and host.
   - `TUNNEL_PORT`: the local port of `make tunnel` (default 6007).
4. `ssh srv` (or your `REMOTE`) must log in without a password: an `~/.ssh/config` entry and your key on that machine.

**The training machine** (`srv`: 4 cores, 8 threads, 14 GB, no GPU) needs uv in `~/.local/bin` and tmux: the code goes there with rsync (the research loop, section 9, also needs git there).
1. `make remote-push`: copies the code there.
2. `make remote-setup`: installs the packages there.

Long runs go on the training machine. Your own machine is for short checks, warm-ups, reading results and watching games.

## 3. Setting up a league

A league is described by `packages/train/config/league.toml`, and **one command runs all of it**: `make league` (here) or `make remote-league` (on the training machine) makes the warm-up if it isn't made, then runs the league's `generations` and stops. Each key is a flag of the league command without its dashes, and a table prefixes its keys with its name, its dots as dashes (`net` under `[player.jack.actor]` is `--player-jack-actor-net`). A key left out takes its default. `make league ARGS=--help` lists every key with its default.

The league the file describes now, `fast5`, starts both populations from `fast4`'s picks:

```toml
game = "whitechapel"        # the game, by the name it registers
name = "fast5"              # the league's folder: training/leagues/fast5/
parallel-runs = 1           # training runs at a time (srv: see below)
envs = 5                    # worker processes per training run, and for the league's games (srv: see below)

[player.jack]               # Jack's roles (each a policy name or a checkpoint .pt) and budgets
base = "training/leagues/fast4/deploy/jack.pt"      # starts from fast4's pick as it is: no warm-up
pool = [
    "evasive",
    "training/leagues/fast1/deploy/jack.pt",
    "training/leagues/fast3/deploy/jack.pt",
    "training/leagues/fast4/deploy/jack.pt",
]
main-budget = 150_000       # decisions per main's run
exploiter-budget = 100_000  # decisions per exploiter's run

[player.police]
base = "training/leagues/fast4/deploy/police.pt"
pool = [
    "heuristic",
    "random",
    "training/leagues/fast3/deploy/police.pt",
    "training/leagues/fast4/deploy/police.pt",
]
benchmark = "cheater"       # measured against, never a player
main-budget = 900_000
exploiter-budget = 300_000

[player.police.ppo]         # the police's PPO settings: long games, one outcome at the end
collect-steps = 32768       # decisions an update (about 110 police games)
buffer = 32768              # at least collect-steps
gae-lambda = 1.0
learning-rate = 1e-4
```

`fast5` sets no `generations`: the research loop runs it one generation at a time (section 9). A population that starts from a warm-up instead of a base names its teacher and its new network's shape, as `fast4`'s police did:

```toml
curriculum = "dagger-cheater-gnn2x128h128"  # the warm-up: training/curricula/<name>/

[player.police]
teacher = "cheater"         # what the warm-up copies ...
teacher-max-rounds = 4      # ... in up to 4 rounds, after the first on the new network's own games (DAgger); fewer if a round gains nothing

[player.police.actor]       # the warm-up's new police network: the network that plays
net = "gnn"                 # gnn, gat or mlp (rl-review section 3)
layers = 2                  # message-passing layers
hidden = 128                # width
head-width = 128            # the heads' width (left out: the small heads)
# head-layers = 3           # a wide head's hidden layers (left out: 2)

[player.police.critic]      # the network that judges positions while PPO trains
# hidden = 32               # a key left out takes the actor's value
```

**A symmetric game** has one population, so one table of each kind: `[player]`, `[player.ppo]`, `[player.actor]`, `[player.critic]`, and flags such as `--player-main-budget`. Its pool is both its own fixed players and its opponents' yardstick.

**Actor and critic:** PPO trains two networks per population. The actor chooses the moves, and it is the network that plays once training ends. The critic estimates how good a position is, and PPO uses it only to judge the actor's moves while training. Each has its own `[<population>.actor]` or `[<population>.critic]` table with the same keys. The critic takes the actor's shape unless its table says otherwise, so an empty `[<population>.critic]` means "the same as the actor". A checkpoint records both shapes, and the population it plays for, so a league, a showdown or the board loads it whatever the shapes are.

**The keys you'll set most:**

| Key | Default | What it does |
|---|---|---|
| `name` | | the league. A **new name starts a new league; the same name resumes it.** |
| `curriculum` | | the warm-up that makes the base networks of the populations without a `base`, made first if it isn't yet |
| `[player.jack.actor]`, `[player.police.actor]` | gnn, 3 layers, 64 wide | the warm-up's new actors, each population its own shape |
| `[player.jack.critic]`, `[player.police.critic]` | the actor's | the warm-up's new critics |
| `[player.jack]`, `[player.police]`: `teacher` | none | what the population's new network copies in the warm-up; a league that makes its warm-up needs one for every population without a `base` |
| `[player.jack]`, `[player.police]`: `teacher-max-rounds` | 1 | the most rounds the warm-up copies the teacher in: 1 from its own games; with more, each round after it from the new network's own games, which the teacher labels (DAgger, [imitation learning](imitation-learning.md)); the rounds stop sooner once one gains nothing beyond noise |
| `[player.jack]`, `[player.police]`: `pool` | none | the population's fixed players, in the league from its start |
| `[player.jack]`, `[player.police]`: `benchmark` | none | what the population is measured against and never plays |
| `[player.jack]`, `[player.police]`: `base` | the warm-up's | the population's base network, where every learner starts: an earlier league's pick, taken as it is; the population then has no warm-up (section 4) |
| `envs` | 7 | worker processes per training run, and for the league's games |
| `parallel-runs` | 2 | training runs at a time |
| `generations` | 0 (forever) | the league's length: it stops once this many are done, and a resumed league runs only the ones it lacks |
| `[player.jack]`, `[player.police]`: `main-budget` | 150,000 | decisions per main's training run, each population its own |
| `[player.jack]`, `[player.police]`: `exploiter-budget` | 50,000 | decisions per exploiter's training run, each population its own |
| `[player.jack.ppo]`, `[player.police.ppo]` | PPO's defaults | each population's PPO settings in its runs: `learning-rate` (3e-4), `gae-lambda` (0.95), `collect-steps` (2048) and `buffer` (4096, at least `collect-steps`), `clip`, `entropy`, ... (`make league ARGS=--help` lists them) |

**Each population's roles:** every role names policies the same way: a scripted policy by the name it is registered under (`make train ARGS=--help` lists them; registered doesn't mean used, as with the random bots), or a checkpoint `.pt`. A checkpoint plays only for its own population: a Jack pick can't be in the police's pool.
- **`teacher`:** the warm-up copies it, from its games against its opponents' pool. A warm-up is made once: a teacher changed later changes nothing, so a new teacher needs a new `curriculum` name.
- **`teacher-max-rounds`:** with more than 1, the warm-up copies the teacher in up to that many rounds (DAgger), fewer if a round gains nothing beyond noise. After the first round, the new network plays its own games and the teacher says what it would do in each of its positions, so the network also learns on the positions it reaches itself. That matters most for long games and for a teacher the network can't play exactly like (fast4's police copied the cheater, which knows where Jack is) ([imitation learning](imitation-learning.md)).
- **`pool`:** in the league when it starts, and never pruned. It is its opponents' first opponents, the yardstick their mains are measured against (the strength plots), and the lower line of the population's bounds plot. A running league keeps the players it started with.
- **`benchmark`:** never a player, so it can know what the population can't (the same bot may be its `teacher`: the warm-up is not a game the league counts). It plays every player of its opponents until its rate against each is precise (as the Nash mix's pairs), and is the upper line of the population's bounds plot. It can be set or changed at any time.

**Each population's PPO settings:** Jack's games and the police's can need different ones. A police game is about 290 decisions with one outcome at its end, a Jack game about 33, so 2048 decisions an update are about 62 Jack games but only 7 police games: a population with long games wants more decisions an update (`collect-steps`, and `buffer` with it) and a `gae-lambda` nearer 1, so the outcome reaches its early decisions.

**Each population's budgets:** both get the same by default. A population whose task is harder can get more. A budget of 0 freezes a population: `[player.jack]` with `main-budget = 0` and `exploiter-budget = 0` trains only the police. Jack's runs still happen: each is judged and its unchanged network joins as usual, and the matches, the Nash mix, the report and the picks go on as before. Set on a league that has run, it resumes from where it stopped.

**How many evaluation games:** none is a fixed count. Every evaluation plays a batch at a time until it has said enough, with a cap (rl-review section 6, "No evaluation has a fixed number of games"):

| Key | Default | What it does |
|---|---|---|
| `cell-batch` | 10 | games a pair plays at a time for its cell of the table (split between the seatings of a symmetric game), and the Nash mix's pairs and a benchmark's |
| `cell-precision`, `cell-cap` | 0.22, 40 | a pair plays until its win rate's noise (two standard errors) is within 0.22, what 20 games give at even odds: 10 games for a lopsided pair (90% either way), 20 for any other. Also the main exploiter's probes and checks |
| `support-precision`, `support-cap` | 0.13, 100 | a pair of players both in the Nash mix plays on until its noise is within 0.13 (what 60 games give at even odds: 20 to 60 games); also each benchmark against each opponent |
| `pool-batch`, `pool-margin`, `pool-cap` | 40, 0.05, 400 | the generation's verdict per population: its new main and the best earlier main on the fixed pool, the same games, until their difference is beyond the noise, or the noise is within the margin (level), or the cap (games each); the first generation's main alone until its noise is within the margin. The research loop judges by it, so a study fixes these keys |
| `run-batch`, `run-margin`, `run-cap` | 40, 0.05, 400 | each run's verdict: its end network and its start network on its opponents, the same games, by the same rule |

The other keys (shares of opponents, pruning) are the league's design; leave them and these at their defaults unless an experiment calls for a change (rl-review sections 6 and 7).

**On `srv`, fit the runs to its 15 GB** with `parallel-runs` (runs at a time) and `envs` (each run's workers, about 0.5 GB each; a league's run has no evaluation workers: it is judged after it, by the league's games). Two 64-wide learners (`gnn2x64h64`) with 3 workers each peak at 12 GB; one 128-wide police learner (`gnn2x128h128`) with 6 workers peaks at 10.9 GB, so a 128-wide league trains one run at a time with 5. A 256-wide police learner alone takes up to 6.4 GB. srv runs one league or network selection at a time.

**A fast league, to check the pipeline:** small networks for both populations (`net = "gnn"`, `layers = 2`, `hidden = 32`) and the default budgets. The warm-up takes about 20 minutes a population on 8 cores; on srv a generation of the small networks takes about 2 hours.

## 4. How each population starts

Every learner of a population starts from the population's **base network**, and every reset returns to it. Each population gets its base network one of two ways, chosen in its table:
- **a warm-up:** a new network copies the population's `teacher` (rl-review section 5); the league's `curriculum` names the warm-up, and makes it first if it isn't made;
- **an import:** `base` names an earlier league's pick, taken as it is, its shape included; the population has no warm-up.

Separately, any player of the population can join its **`pool`**: in the league from its start, never pruned, its opponents' first opponents and the yardstick their mains are measured against. A population's own pick usually goes in both its pool and its teacher or base. And its **`benchmark`** is measured against, never played.

| Scenario, for one population | Its table | What happens |
|---|---|---|
| A first league: start from a scripted bot | `teacher = "evasive"` | the warm-up copies the bot's own games (one round) |
| Go on from an earlier league, on a new network shape | `teacher = "<pick>.pt"`, and the new shape under `[<population>.actor]` | the warm-up copies the pick's games: the new network starts where the old one ended (fast2, fast3) |
| Go on from an earlier league's pick as it is | `base = "<pick>.pt"` | no warm-up for the population; its learners start from the pick itself, its shape too (fast4's Jack, both of fast5's populations) |
| Copy a teacher on the new network's own positions too | `teacher = "cheater"`, `teacher-max-rounds = 4` | the warm-up copies it in rounds, after the first on the new network's own games (DAgger, [imitation learning](imitation-learning.md); fast4's police) |
| Keep earlier players as fixed opponents and yardsticks | their checkpoints in the population's `pool` | imported into the league, never pruned |
| Measure against a ceiling that can't be reached fairly | `benchmark = "cheater"` | it plays every player of its opponents once; the upper line of the bounds plot |

**The rules:**
- **A `curriculum` is needed while any population has no `base`,** and makes only those populations' networks. With every population's `base` given there is nothing to warm up: leave `curriculum` out.
- **A population with a `base` ignores its `teacher`,** and its `[<population>.actor]` and `[<population>.critic]`: its shape is its base network's.
- **A warm-up is made once per population:** a population whose network exists in `training/curricula/<curriculum>/` is never made again, so a new teacher, shape or `teacher-max-rounds` needs a new `curriculum` name (section 10).
- **One teacher per population,** since copying two would blend their moves. Checkpoints can be any shape.
- **The warm-up's opponents are its opponents' pool,** in turn, one game each: a pool of strong players teaches how strong players move. A symmetric population's teacher plays from both seats in turn.

### Starting from an earlier league

**Steps** (with `fast5` as the old league, its picks as teachers or bases):

1. **Get the old league's picks:**
   ```bash
   make remote-best ARGS="--name fast5"
   ```
   This picks each population's deployment network on the training machine and copies them into `training/leagues/fast5/deploy/` (`player.jack.pt`, `player.police.pt`, and `pick.txt`, which says which runs they are and their worst cases). If the old league's folder is on your machine, `make league-best ARGS="--name fast5"` does it here. The picks of `fast1` to `fast4` are `deploy/jack.pt` and `deploy/police.pt`, and import as they are (section 10).
2. **Write `packages/train/config/league.toml`:**
   - a new `name`;
   - a **new `curriculum` name**, if any population has a warm-up (a warm-up already made is never made again, see section 10);
   - under `[player.jack]` and `[player.police]`, each population's pick as its `teacher` (a copy, on the new shape) or its `base` (as it is), and in its `pool`, e.g. `base = "training/leagues/fast5/deploy/player.police.pt"` (paths are relative to the repository's root);
   - the new networks' shapes under `[player.jack.actor]` and `[player.police.actor]` (and `[player.jack.critic]`, `[player.police.critic]` for a critic of another shape), for the populations with a warm-up;
   - `generations`, the league's length.
3. **Make the warm-up here** (optional, but it's faster here than on srv):
   ```bash
   make warmup
   rsync -a training/curricula/<curriculum> srv:whitechapel/training/curricula/
   ```
   The training machine then finds the networks made and starts the league from them. Skip this step and the league makes its warm-up there first.
4. **Copy the picks the config names** to the training machine, if they aren't there already (they are when the old league ran there):
   ```bash
   rsync -a training/leagues/fast5/deploy srv:whitechapel/training/leagues/fast5/
   ```
5. **Start it:** section 5.

**Check the warm-up's verdict** before the league gets far: `training/curricula/<curriculum>/player.police.txt` (and `player.jack.txt`, for a population with a warm-up), e.g.
```
imitate-import-fast1-police: PASSED, 85% against evasive, shortest_path, wander, import-fast1-jack (import-fast1-police 84%, pass at 80% of it), its moves 55% of the time
```
A copy passes at 80% of its teacher's win rate. A copy that fails isn't a good base network: the league would start below where the old one ended. A copy of the cheater can't pass (the cheater wins about every game): read its win rate next to the heuristic bot's instead.

## 5. Running it

**One command, start to end:** set `packages/train/config/league.toml`, then run `make remote-league` (or `make league` here). It makes the warm-up, runs the generations and stops. While it runs, after every generation, it rewrites two folders in `training/leagues/<name>/`:
- `report/`: `summary.txt` (the verdict and the standings) and the progress plots (section 6);
- `deploy/`: each population's pick so far (`player.jack.pt`, `player.police.pt` and `pick.txt`; a symmetric game's `player.pt`), ready to play (section 7).

At the end, the log's last line says where the pick and the report are.

**On the training machine:**

| Command | What it does |
|---|---|
| `make remote-push` | copies the code there. **Not while a league runs there:** the running league would load the new code midway. |
| `make remote-warmup` | copies `packages/train/config/` there, then makes only the league's warm-up, in a tmux session called `warmup`; its log is `training/curricula/<curriculum>/warm-up.log` |
| `make remote-league` | copies `packages/train/config/` there, then starts the league in a tmux session called `league` (its warm-up first, if it isn't made). If the league exists, it resumes it. |
| `make remote-stop` | stops it. `make remote-league` resumes it later. |
| `ssh -t srv tmux attach -t league` | watch it live; Ctrl-b d leaves it running |

**A heavy warm-up goes first, on its own:** with `teacher-max-rounds` above 1, each round trains on every round's recordings, held in memory (about 0.6 GB per police round), and the warm-up runs for hours. Make it with `make remote-warmup`, read its verdict (`training/curricula/<curriculum>/<population>.txt`), then `make remote-league`: the league finds it made, and starts in a fresh process without the warm-up's memory.

**The warm-up's rounds are saved as they finish,** in `training/curricula/<curriculum>/<population>-rounds/`: the network after the last round (`student.pt`), every decision recorded so far (`training.npz`, and the held-out decisions in `holdout.npz`) and each round's record (`rounds.json`: its epochs, its decisions and its agreement with the teacher). The finished warm-up leaves `<population>.pt` and its verdict, and the rounds' folder goes. So the rounds can also run one at a time, each in its own process, with a look at each before the next:
- `make league ARGS=--warm-up-round` runs the next round of each population still warming up, saves it and stops;
- `make league ARGS=--warm-up-finish` makes each population's network from its last finished round, with its verdict.

The research loop (section 9) runs a warm-up this way; `make warmup` runs the rounds in one go, until the warm-up's own rule ends them.

**After a crash or a reboot,** `make remote-league` again: the league records every step as it happens, resumes where it stopped and never redoes finished work. A warm-up interrupted during a round goes on from its last finished round.

**Taking over a league that is running or stopped:** keep its `name` and run `make remote-league`. It resumes with the settings in `packages/train/config/league.toml` as they are now, so make the file match the one the league started with: the league keeps that copy in `training/leagues/<name>/league.toml` on the training machine. To see which leagues exist there: `ssh srv ls whitechapel/training/leagues`. A league whose registry was written before populations (`fast1` to `fast4`) can't be resumed on this code: a new league goes on from its picks instead (section 4).

**A flag for one run only:** `ARGS`, e.g. `make remote-league ARGS="--generations 3"`. A flag typed wins over the file.

**On your machine** (short runs): `make league` runs the league in the foreground (it starts TensorBoard too), `make league-tmux` in a tmux session, `make league-stop` stops it.

**One run by hand** (one population against one fixed opponent, outside a league): `packages/train/config/train.toml` (`population = "player.police"`, its `opponent`, ...), then `make train`. Its keys are the run's settings, PPO's (`learning-rate`, `gae-lambda`, `clip`, ...) and the game's reward weights and discounts (`jack-distance`, `police-location`, `gamma-police`, ...); `make train ARGS=--help` lists them all with their defaults. Its checkpoints go to `training/checkpoints/<run>/`.

## 6. Checking progress

From quick to thorough:

**1. The standings:** `make remote-status` (or `make league-status` for a league on your machine; `ARGS="--name fast1"` for another league than the file's).
```
player.jack:   rating  weight   worst  role
           31%     43%     25%  main             league-fast5-g9-player.jack-vs-...   training/leagues/fast5/runs/.../last.pt
           ...
           10%      0%      0%  bot              evasive
```
- **rating:** the player's win rate against its opponents' Nash mix (the mix a perfect opponent would use against these players). A draw counts as half a win, here and in every win rate.
- **weight:** the player's share of its own population's Nash mix: the newest mains should hold most of it.
- **worst:** its lowest win rate against any opponent it has played. The deployment pick is the main with the highest one.
- **role:** `main`, `main_exploiter` or `league_exploiter` (trained in this league), `network` (a checkpoint imported from a pool, e.g. `import-fast3-jack`) or `bot` (a scripted policy). `player.jack`'s numbers are Jack's win rates; `player.police`'s are the police's.
- **The last line,** e.g. `0 generations, 9 matches`: generations finished and matches played so far. Before the first generation ends, only the pools are there, rated on a few games each, so their numbers are rough.

Reading one: if a population's Nash mix is a single player (its `weight` 100%), every rating of its opponents is a win rate against that one player. A symmetric game's population has one Nash mix, and its ratings are win rates against that mix of its own players.

**2. The report:** the league rewrites `training/leagues/<name>/report/` after every generation: the progress plots, and `summary.txt` with the summary, the verdict and the standings. `make remote-report` copies it (and `deploy/`) from the training machine into the same folder here; `make league-report` redraws it for a league here. The summary:
```
after 5 generations
player.jack: main against its fixed pool 53% [47%, 58%] in generation 5, 57% in generation 2 (no rise beyond noise); exploitability +2%; best of the last 3 generations 42% against player.police's Nash mix, best older player 42% (level with it)
player.police: main against its fixed pool 86% [83%, 89%] in generation 5, 89% in generation 2 (no rise beyond noise); exploitability +3%; best of the last 3 generations 58% against player.jack's Nash mix, best older player 58% (level with it)
verdict: stalling: no main rose beyond noise, and no population's last 3 generations rate above its older players
```
When a population has a benchmark (the police: the cheater, which knows where Jack is and never plays in the league), its line ends with the benchmark's rate against its opponents' Nash mix, e.g. `; its benchmark cheater 97% against player.jack's Nash mix`: the ceiling the population's players are measured against.

The verdict is **too early to tell** (fewer than 4 generations), **still learning** (a main rose beyond noise, or a population's players of the last 3 generations rate above its older ones beyond noise; a tie is not progress) or **stalling**. **Stop the league when the report says "stalling" several times in a row.** The plots beside it:

| File | Question it answers |
|---|---|
| `player.jack_bounds.png`, `player.police_bounds.png` | how close is the main to the best it could play? Its win rate against its opponents' Nash mix, between the best of its pool (the lower line) and its benchmark (the upper line) |
| `player.jack_strength.png`, `player.police_strength.png` | is the main getting stronger against a fixed pool (its opponents' pool)? |
| `exploitability.png` | how much is left to learn (falling towards 0 is good) |
| `player.jack_nash_by_role.png`, `player.police_nash_by_role.png` | do the league's networks, not the pool, hold the Nash mix? |
| `player.jack_nash_mix.png`, `player.police_nash_mix.png` | do newer players beat older ones (a diagonal is healthy)? |
| `payoff.png` | the first population's win rate (Jack's) for every pair: where the counters and cycles are |

How to read each plot, and the table of what they mean together, is rl-review section 7, "The league: is there still something to learn?".

**The runs' diagnoses:** `make league-diagnostics` (`ARGS="--name fast5"` for another league than the file's; for srv's league, after `make remote-pull`) writes `report/runs.txt`: for every judged training run, its verdict (its start and end networks' win rates on the same games, with the noise of their difference), how far it moved its policy (the share of its positions where its likeliest move changed), its entropy, critic loss and training returns early against late, and how its end network plays (won, the outcome and shaping parts of its returns, how much of them its critic explains, its decisions of each kind per game). Each run is diagnosed once and kept beside its checkpoints, so it can be run on a league that's running. How each number is made and what it points to is [Reading a league](diagnostics.md).

**3. TensorBoard:** the same plots after every generation (Images tab, `progress/…`, with a slider through the generations) and the scalars behind them (Scalars tab: `strength/<population>_main`, `psro/nash_conv`, `main/<population>_worst_case`, `train/<population>_<role>_rate`, …, e.g. `strength/player.police_main`).
- **The training machine's:** `make remote-league` starts it on srv's LAN address: http://192.168.10.72:6006. From outside the LAN, `make tunnel`, then http://localhost:6007.
- **Your machine's:** `make tensorboard` (http://localhost:6006), `make tensorboard-stop`. Its records are in `training/logs/tb/`: one folder per training run, one per league (`league-<name>`).

**4. The log:** `training/leagues/<name>/league.log`, e.g. `ssh srv tail -f whitechapel/training/leagues/<name>/league.log`. After each run, its verdict: its end network against its start network on the same games against its opponents, until the difference is clear:
```
generation 7: player.jack main league-fast5-g7-player.jack-vs-...: its end against its start:
  better: 45.0% against 31.0% (± 9.6%) over 80 games each; stopped: the signal was clear
```
And after each generation's mains, each population's verdict, its new main against the best earlier main on the fixed pool:
```
generation 7: player.police league-fast5-g7-player.police-... and league-fast5-g5-player.police-... on the fixed pool:
  level: 61.0% against 60.0% (± 4.9%) over 400 games each; stopped: level within the margin
```
**better** or **worse** is beyond the noise; **level** is a difference under the margin (5 points) or none found by the cap. Look at runs over several generations: better run after run, the runs learn; level, they're too short; worse run after run, training undoes something (rl-review section 7, "A run: did its training help?").

**Any win rate** over n games is uncertain by about ±1/√n: ±20% over 20 games, ±10% over 100, ±5% over 400. Differences inside that band mean nothing.

## 7. Taking the result

1. **The picks:** `make remote-best` writes each population's deployment pick to the league's `deploy/` on the training machine and copies it here, into `training/leagues/<name>/deploy/`. The picks are valid at any time, so this works while the league runs.
2. **Everything else** (all runs, warm-ups, logs; large): `make remote-pull`.
3. **Watch the picks play:** `make play ARGS="--jack training/leagues/<name>/deploy/player.jack.pt --police training/leagues/<name>/deploy/player.police.pt"`, or set `jack` and `police` in `packages/ui/config/play.toml`. With `mode = "police"` or `"jack"`, the pick suggests moves at a physical board.
4. **Compare leagues:** list them in `packages/train/config/showdown.toml` (`leagues = ["fast5", "fast6"]`), then `make showdown`: every league's pick of the first population (`player.jack`) plays every league's pick of its opponents (`player.police`) on the same 400 games. Against the same police, the better Jack wins more; against the same Jack, the better police let him win less. A symmetric game's picks play each other from both seats, the games split between them. The picks are `deploy/<population>.pt`, so a showdown compares leagues picked on this code. Compare leagues trained on the same warm-up for the same number of generations (rl-review section 8).

## 8. Network selection: which networks to play

Separate from leagues: a network selection compares candidate networks for every population by playing them against each other, before a league commits to one (rl-review "Where we are"). It's described by `packages/train/config/network_select.toml`:

- `name`: its folder, `training/network_selections/<name>/`. The same name resumes it; other candidates need a new name.
- `[player.jack.actor]` and `[player.police.actor]`: the candidates, every combination of the values listed (`layers = [2, 3]` with `hidden = [64, 128]` is 4 candidates), with the keys of `league.toml`'s tables. `[player.jack.critic]` and `[player.police.critic]` list critic values the same way and multiply the candidates; a critic key left out takes each candidate's actor value. A symmetric game's are `[player.actor]` and `[player.critic]`.
- `[player.jack]`, `[player.police]`: each population's `teacher`, which its candidates copy in the warm-up, and its `pool`, which its opponents' teacher plays while it is copied (as in a league).
- `[player.jack.ppo]`, `[player.police.ppo]`: each population's PPO settings in its candidates' runs (as in a league).
- `games`: per pairing of the payoff matrix. `budget`: decisions every candidate still in trains each round. `epsilon`: the share of each population's opponent mix spread evenly over its candidates.
- `finalists` and `drop-after`: a candidate clearly behind its population's best `drop-after` rounds in a row is dropped, down to `finalists` a population.
- `max-rounds`, `stable-below` and `stable-rounds`: when the rounds end. `seed`: the master seed.
- `envs` and `parallel`: worker processes per training run, and runs at a time. On srv, 4 and 1: a 256-wide police learner takes up to 6.4 GB, and two of them side by side ran srv's 14 GB out.

The cost grows with the candidates: each needs its warm-up copy (most of an hour on srv), round 0 plays every candidate against every candidate of its opponents, and every candidate trains in each round until it is dropped. List fewer values, or a smaller `budget`, to keep the first rounds short.

Its folder holds `report.txt`, the payoff matrix and mixes of each round (`rounds/`), each training (`training/`), and every candidate's checkpoint after every round it trained (`checkpoints/`). The report gives, per candidate:
- its win rate against its opponents' Nash mix, round by round;
- the mean over the rounds after training, with its margin. A single round is noisy, so the candidates are ranked by this mean;
- its Nash share, or when it was dropped;
- its training so far, and its minutes per round.

Under each population's table, one line answers the selection's question: which candidates the rounds can't tell from the best, and the cheapest of them to train. When nobody is clearly better, that cheapest one is the pick, e.g.
```
player.police: level with the best (player.police-3) on the mean of 4 rounds: player.police-1, player.police-2, player.police-3, player.police-4; the cheapest of them: player.police-1 (gnn2x64h64, 42 minutes a round)
```

| Command | What it does |
|---|---|
| `make network-select` | runs it here, or resumes it; `ARGS=--report` prints its report |
| `make remote-network-select` | copies `packages/train/config/` to the training machine and runs it there in tmux, session `network-select` |

Its report on the training machine: `training/network_selections/<name>/report.txt` there (`make remote-pull` copies the folders back).

## 9. The research loop

The research loop does what a person running the training does, for any game the trainer trains: it trains a league one unit at a time (a warm-up round or a generation), evaluates each unit, and has an agent (Claude Code, for now) decide what to change before the next, looking deeper with the run diagnostics and the probes when it needs to, each change a commit that must pass `make lint` and `make test-fast`. It writes a note after every unit and asks a person only when it needs to. It doesn't change how a league trains: each generation is the one `make league` would run. In plain words, with one shift step by step: [the research loop, simply](research-loop.md); its full design: [the universal trainer](universal-trainer.md).

Its settings are `packages/research/config/research.toml`: the study's name (`study`, now `takeover`) and the league it trains (`league` and `league-config`: `fast5`, as `packages/train/config/league.toml` describes it). `make research-status ARGS=--help` lists every key with its default.

**Setting it up on the training machine** (once): the loop works from a git clone of its own there, beside the league's folder (`whitechapel-research`, `RESEARCH_DIR` in the Makefile), whose `training/` is the league's. So that machine needs git, as well as uv and tmux.
1. `make remote-research-setup`: sends this branch there as a git bundle (the machine needs no access to GitHub), makes or updates the clone, installs it, and makes the study's research branch and its two working copies (the agents' and the trainer's). Run again, it updates the clone to this branch; the study's branch and working copies, once made, are kept.
2. Install Claude Code there and log in, once: `ssh srv`, then `curl -fsSL https://claude.ai/install.sh | bash`, then run `claude` once to log in.
3. `make remote-research`: starts the loop in a tmux session called `research` there. It runs until stopped, and resumes where it stopped.

**How a change is kept or undone:** the crew settles each change it tried, kept or discarded, with its reason, from the generation verdicts since the change, the trend before it and its probes; a discarded change it reverts. The ledger (`make remote-research-status`) shows each change with the crew's reason. Who does what in each generation and in each turn of the loop: [The league, step by step](league-step-by-step.md).

**Following it:** everything the study keeps is in `training/research/<study>/` on the training machine: its store (`study.sqlite`), its log (`research.log`), each unit's log, and a note after every unit in `notes/` (one file per unit, e.g. `fast5-generation-3.txt`). The league it trains reports as any league does (sections 6 and 7).

| Command | What it does |
|---|---|
| `make remote-research-status` | the last unit's messages, the questions waiting for an answer, and the ledger: each change tried and what became of it |
| `make remote-research-answer QUESTION=<id> TEXT="..."` | answers a question waiting; the crew (the agents that decide) reads it at its next decision |

`make research-setup`, `make research`, `make research-status` and `make research-answer` do the same on the machine they run on, from the root of the loop's clone.

## 10. Pitfalls

- **A warm-up is made once.** A population whose network exists in `curricula/<name>/` is never made again, even if its `[<population>.actor]` or `[<population>.critic]` changed. A new shape needs a new `curriculum` name.
- **A league's name is its identity.** The same name resumes the league with the settings the file has now; a new name starts from nothing. Don't reuse a name for a different league.
- **Don't `make remote-push` while a league runs there.** Stop it, push, then `make remote-league`.
- **One league or network selection at a time on srv,** a league with `envs = 3`, a network selection with `envs = 4` and `parallel = 1`.
- **Imports must exist on the machine that runs the league,** at the paths `league.toml` names (relative to the repository's root, where the commands run).
- **A league can't start from random weights:** each population's base network is a warm-up's or an earlier league's (`base`); a network with random weights doesn't learn against the league's opponents (rl-review section 10).
- **Leagues from before populations (`fast1` to `fast4`) only give their picks.** Their registries can't be opened on this code, so they can't be resumed, and `make remote-status`, `remote-report` and `remote-best` don't read them: their last standings and reports are in their `report/` folders. Their picks, `deploy/jack.pt` and `deploy/police.pt`, import as they are: a checkpoint that records no population is read as `player.<its side>`.
- **Compare at equal experience:** two leagues are compared after the same warm-up and the same number of generations, not after the same time.

## 11. Training in Docker (a GPU machine)

A cloud GPU machine takes only Docker images. One file, `Dockerfile`, makes them, with the same locked dependencies as everywhere else.
- `make docker-train TORCH=gpu` (or `TORCH=cpu`) builds the training image. Its entry point is the training commands, so `docker run --gpus all whitechapel-train:gpu league` does what `make league` does, with `config/` mounted at `/app/config`.
- The result folders (leagues, warm-ups, logs, checkpoints of runs by hand) are volumes at their usual places, so a league's records stay valid when copied back. TensorBoard listens on port 6006.
- Imports are checkpoints in those folders, e.g. an earlier league's picks under `training/leagues/<name>/deploy/`.
- **Here, in the CPU image:** `make docker-run ARGS=league` (settings from `packages/train/config/`, results in `training/`, owned by you; `TB_PORT` in `.env` if 6006 is taken).
- A learner trains on the GPU whenever the machine has one, and on the CPU otherwise; each run's log says which (`the learner trains on cuda`). The games and the opponents stay on the CPU, so more cores still help.

## 12. Commands at a glance

| Task | Command |
|---|---|
| Every task | `make help` |
| Copy the code to the training machine / install there | `make remote-push`, `make remote-setup` |
| Make a league's warm-up here | `make warmup` |
| Start or resume the league there / stop it | `make remote-league`, `make remote-stop` |
| Watch it live | `ssh -t srv tmux attach -t league` |
| Standings | `make remote-status` |
| Progress plots and verdict | `make remote-report` |
| TensorBoard there, through a tunnel | `make tunnel` → http://localhost:6007 |
| The deployment picks | `make remote-best` |
| Everything back | `make remote-pull` |
| Another league than `league.toml`'s | add `ARGS="--name <league>"` |
| Watch picks play | `make play ARGS="--jack <player.jack.pt> --police <player.police.pt>"` |
| Compare leagues | `make showdown` |
| A network selection there | `make remote-network-select` |
| The research loop there: set it up / start it | `make remote-research-setup`, `make remote-research` |
| Its state, and answering its questions | `make remote-research-status`, `make remote-research-answer QUESTION=<id> TEXT="..."` |
