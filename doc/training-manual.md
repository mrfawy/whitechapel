# Training manual

How to run the training: set up a league, start it on the training machine, follow its progress, and take its result. It's written for someone who takes over the training. Why the training works this way (the networks, the league's roles, how progress is judged) is in [`rl-review.md`](rl-review.md); this manual points to its sections where they help.

Every command here runs from the repository's root: `make <task>`. `make help` lists them all.

## How the training is organised

**A cycle: try hypotheses cheaply, then invest in the league, and back when it stalls.**

```
   hypotheses ──► experiments: short, fixed-budget runs compared side by side
        ▲               │  a set of settings that works
        │               ▼
   the league stalls ◄── the league: long training, generation after generation, with what worked
```

- **Experiments are a search over hypotheses:** a change (a shaper, a PPO setting, a network) is tried as a few short runs that differ in it alone, on the same budget, and compared. They are cheap, so many ideas can be tried.
- **The league is the long investment**, made with the settings that held up: days of generations, a warm-up first.
- **When the league stalls** (its verdicts level, its runs flat), training goes back to experiments: a few ideas tried cheaply, then the league again with what worked. The research loop automates this cycle ([the research loop, simply](research-loop.md); on its own branch for now).

**The layers.** Each layer uses the one below it and adds its own rules; none repeats another's work.

```
 research loop   between generations, agents read the verdicts, run experiments, change a config
 league          a warm-up (imitate runs), then generations of runs (ppo), matches, Nash mixes, pruning, picks
 experiments     a hypothesis as runs that differ in one thing; network selection; showdown (evaluations only)
 trainer         one run: one side, one run config, by its objective (ppo or imitate); evaluations; patience
 matches         any players against each other, on chosen seeds, in worker processes
 the game        rules, observations, rewards, through core's protocols (Whitechapel, Connect Four, the toy chase)
```

| Layer | What it adds | How to run it | Its doc |
|---|---|---|---|
| **trainer** | one run of one side: PPO (play the training opponents, learn, round after round) or imitation (copy a teacher in DAgger rounds); evaluated against its eval opponents; stops early only on no progress (patience) | `make train ARGS="--config <run config>"` | [Experiments](experiments.md), "The run config" |
| **experiments** | a hypothesis as a folder of run configs that differ in one setting, run and compared by their curves | the configs under `packages/train/config/experiments/<name>/` | [Experiments](experiments.md) |
| **network selection** | an experiment over network shapes: each candidate warmed up, trained the same budget, and played against the other side's candidates (a payoff matrix, Nash mixes) | `make network-select` | section 8 |
| **showdown** | runs of evaluations only (no training): players against players on the same games | `make showdown` | section 7 |
| **league** | many runs by its rules: the warm-up's imitate runs, then per generation the mains' and exploiters' ppo runs, matches between every player, the Nash mix, pruning, the deployment pick | `make league` (`make remote-league` on srv) | sections 1–6, [The league, step by step](league-step-by-step.md) |
| **diagnostics, probes** | beside the stack: they read what any layer made (a run's movement and critic, a league's standings) | `make league-diagnostics`, the probes | [Reading a league](diagnostics.md) |

A run is the one unit everything is made of: the league's warm-up and generations, an experiment, a selection's rounds are all runs of the trainer, filled with different values. A setting that wins an experiment copies into `league.toml` under the same name (`[police.ppo] learning-rate`, `[police.rewards] shaper`).

## 1. The league's pieces

A league goes through three stages, and each leaves a folder behind:

```
warm-up  ──►  league  ──►  deployment picks
(curriculum)  (generations)   (deploy/jack.pt, deploy/police.pt)
```

| Word | What it is | Where it lives (under `training/`) |
|---|---|---|
| **warm-up** (also *curriculum*) | each side's first network, made by copying its teacher's moves (rl-review section 5) | `curricula/<name>/jack.pt`, `police.pt`, and a verdict per side (`jack.txt`, `police.txt`) |
| **league** | self-play: each side's networks train against the other side's whole population, one *generation* after another (rl-review section 6) | `leagues/<name>/` |
| **generation** | one round of the league: per side a main and two exploiters each train one run, then everyone plays the new players | rows in `leagues/<name>/league.sqlite` |
| **main** | the network each side would deploy; the exploiters look for its weaknesses | `leagues/<name>/runs/<run>/last.pt` |
| **teacher** | what a side's new network copies in the warm-up: a scripted policy by name, or a checkpoint (usually an earlier league's pick) | named in the config's `[jack]`, `[police]` tables |
| **pool** | a side's fixed pool: scripted policies and checkpoints in the population from the league's start, never pruned; the yardstick the other side is measured against | the config's tables; checkpoints copied to `leagues/<name>/imports/` |
| **benchmark** | what a side is measured against and never plays: the upper line of its bounds plot (the police: the cheater, which knows where Jack is) | the config's tables |
| **deployment pick** | per side, the main hardest to beat by anything the league produced (rl-review section 8) | `leagues/<name>/deploy/` |

A league is one folder: everything it uses and makes is in `leagues/<name>/`, so it can be copied, archived or deleted as a whole.

## 2. Before you start

**On your machine** (once):
1. Install [uv](https://docs.astral.sh/uv/), make, rsync and ssh.
2. `make setup`: every package of the workspace (CPU torch, Tianshou, TensorBoard included) and the React client's dependencies.
3. Copy `.env.example` to `.env` and set what differs here. The keys:
   - `REMOTE`: the training machine's ssh host (default `srv`); `REMOTE_DIR`: the project's folder in its home (default `whitechapel`).
   - `TB_PORT`, `TB_HOST`: TensorBoard's port (default 6006) and host.
   - `TUNNEL_PORT`: the local port of `make tunnel` (default 6007).
4. `ssh srv` (or your `REMOTE`) must log in without a password: an `~/.ssh/config` entry and your key on that machine.

**The training machine** (`srv`: 4 cores, 8 threads, 14 GB, no GPU) needs uv in `~/.local/bin` and tmux, not git: the code goes there with rsync.
1. `make remote-push`: copies the code there.
2. `make remote-setup`: installs the packages there.

Long runs go on the training machine. Your own machine is for short checks, warm-ups, reading results and watching games.

## 3. Setting up a league

A league is described by `packages/train/config/league.toml`, and **one command runs all of it**: `make league` (here) or `make remote-league` (on the training machine) makes the warm-up if it isn't made (an imitate run per side), then runs the league's `generations` and stops. Each key is a flag of the league command without its dashes, and a table prefixes its keys (`net` under `[jack.actor]` is `--jack-actor-net`). A key left out takes its default. `make league ARGS=--help` lists every key with its default. A side's sub-tables are named as a training run's ([Experiments](experiments.md), "The run config"): `[<side>.rewards]`, `[<side>.ppo]`, `[<side>.auxiliary]`, `[<side>.imitate]`, `[<side>.actor]`, `[<side>.critic]`; the league fills every run's definition from its own keys.

```toml
name = "fast4"              # the league's folder: training/leagues/fast4/
generations = 10            # then it stops
curriculum = "dagger-cheater-gnn2x128h128"  # the warm-up: training/curricula/<name>/
parallel-runs = 1           # training runs at a time (srv: see below)
envs = 5                    # worker processes per training run (srv: see below)

[jack]                      # Jack's roles (each a policy name or a checkpoint .pt) and budgets
base = "training/leagues/fast3/deploy/jack.pt"      # starts from fast3's pick as it is: no warm-up
pool = ["evasive", "training/leagues/fast1/deploy/jack.pt", "training/leagues/fast3/deploy/jack.pt"]
main-budget = 150_000       # decisions per main's run
exploiter-budget = 100_000  # decisions per exploiter's run

[police]
pool = ["heuristic", "random", "training/leagues/fast3/deploy/police.pt"]
benchmark = "cheater"       # measured against, never a player
main-budget = 450_000
exploiter-budget = 150_000

[police.imitate]            # the warm-up, an imitate run:
teacher = "cheater"         # what it copies ...
max-rounds = 4              # ... in up to 4 rounds, after the first on the new network's own games (DAgger); fewer if a round gains nothing

[police.ppo]                # the police's PPO settings: long games, one outcome at the end
collect-steps = 8192        # decisions an update (about 28 police games)
buffer = 8192               # at least collect-steps
gae-lambda = 0.99

[police.actor]              # the warm-up's new police network: the network that plays
net = "gnn"                 # gnn, gat or mlp (rl-review section 3)
layers = 2                  # message-passing layers
hidden = 128                # width
head-width = 128            # the heads' width (left out: the small heads)
# head-layers = 3           # a wide head's hidden layers (left out: 2)

[police.critic]             # the network that judges positions while PPO trains
# hidden = 32               # a key left out takes the actor's value
```

**Actor and critic:** PPO trains two networks per side. The actor chooses the moves, and it is the network that plays once training ends. The critic estimates how good a position is, and PPO uses it only to judge the actor's moves while training. Each has its own `[<side>.actor]` or `[<side>.critic]` table with the same keys. The critic takes the actor's shape unless its table says otherwise, so an empty `[<side>.critic]` means "the same as the actor". A checkpoint records both shapes, so a league, a showdown or the board loads it whatever the shapes are.

**The keys you'll set most:**

| Key | Default | What it does |
|---|---|---|
| `name` | | the league. A **new name starts a new league; the same name resumes it.** |
| `curriculum` | | the warm-up that makes the base networks of the sides without a `base`, made first if it isn't yet |
| `[jack.actor]`, `[police.actor]` | gnn, 3 layers, 64 wide | the warm-up's new actors, each side its own shape |
| `[jack.critic]`, `[police.critic]` | the actor's | the warm-up's new critics |
| `[jack.actor]`, `[police.actor]`: `auxiliary` | false | the actor's auxiliary heads: in training only, it also learns what the side can't see, the targets its game declares (Whitechapel's police: Jack's spot; Jack declares none), trained by a step after each PPO update ([auxiliary heads](auxiliary-heads.md)). It applies to a side's `base` too: the league's copy of the base gets fresh heads (or loses them), every other weight as saved |
| `[jack.imitate]`, `[police.imitate]`: `teacher` | none | what the side's new network copies in the warm-up; a league that makes its warm-up needs both |
| `[jack.imitate]`, `[police.imitate]`: `max-rounds` | 1 | the most rounds the warm-up copies the teacher in: 1 from its own games; with more, each round after it from the new network's own games, which the teacher labels (DAgger, [imitation learning](imitation-learning.md)); the rounds stop sooner once one gains nothing beyond noise |
| `[jack]`, `[police]`: `pool` | none | the side's fixed pool, in the population from the league's start |
| `[jack]`, `[police]`: `benchmark` | none | what the side is measured against and never plays |
| `[jack]`, `[police]`: `base` | the warm-up's | the side's base network, where every learner starts: an earlier league's pick, taken as it is; the side then has no warm-up (section 4) |
| `envs` | 7 | worker processes per training run |
| `generations` | 0 (forever) | the league's length: it stops once this many are done, and a resumed league runs only the ones it lacks |
| `[jack]`, `[police]`: `main-budget` | 150,000 | decisions per main's training run, each side its own |
| `[jack]`, `[police]`: `exploiter-budget` | 50,000 | decisions per exploiter's training run, each side its own |
| `[rewards]`: `outcome`, `night-outcome` | 1, 0.25 | the whole game's rewards, in every run |
| `[jack.rewards]`, `[police.rewards]`: `shaper`, `gamma` | Jack's `home` and 0.99, the police's `pursuit` and 1 | each side's reward shaper (rl-review section 4) and discount, in its runs and its warm-up |
| `[jack.ppo]`, `[police.ppo]` | PPO's defaults | each side's PPO settings in its runs: `learning-rate` (3e-4), `gae-lambda` (0.95), `collect-steps` (2048) and `buffer` (4096, at least `collect-steps`), `clip`, `entropy`, ... (`make league ARGS=--help` lists them) |
| `[jack.auxiliary]`, `[police.auxiliary]` | the step's defaults | each side's auxiliary step, for an actor with auxiliary heads: `passes` (2) over each update's decisions in PPO's minibatches, its own Adam's `learning-rate` (3e-4), the targets' `weight` (1.0) and the guard's `clone-weight` (1.0), which keeps the policy where PPO left it. Its measures are in TensorBoard as `update/auxiliary/<target>/loss`, `.../one_of_n` and `update/auxiliary/kl` |

**Each side's roles:** every role names policies the same way: a scripted policy by the name it is registered under (`make train ARGS=--help` lists them; registered doesn't mean used, as with the random bots), or a checkpoint `.pt`.
- **`teacher`** (`[<side>.imitate]`): the warm-up copies it, from its games against the other side's pool. A warm-up is made once: a teacher changed later changes nothing, so a new teacher needs a new `curriculum` name.
- **`max-rounds`** (`[<side>.imitate]`): with more than 1, the warm-up copies the teacher in up to that many rounds (DAgger), fewer if a round gains nothing beyond noise. After the first round, the new network plays its own games and the teacher says what it would do in each of its positions, so the network also learns on the positions it reaches itself. That matters most for long games and for a teacher the network can't play exactly like (fast4's police copy the cheater, which knows where Jack is) ([imitation learning](imitation-learning.md)).
- **`pool`:** in the population when the league starts, and never pruned. It is the other side's first opponents, the yardstick the other side's mains are measured against (the strength plots), and the lower line of the side's bounds plot. A running league keeps the population it started with.
- **`benchmark`:** never a player, so it can know what the side can't (the same bot may be a side's `teacher`: the warm-up is not a game the league counts). It plays every player of the other side once (`pool-games` games each), and is the upper line of the side's bounds plot. It can be set or changed at any time.

**Each side's PPO settings:** the two sides' games can need different ones. A police game is about 290 decisions with one outcome at its end, a Jack game about 33, so 2048 decisions an update are about 62 Jack games but only 7 police games: a side with long games wants more decisions an update (`collect-steps`, and `buffer` with it) and a `gae-lambda` nearer 1, so the outcome reaches its early decisions.

**Each side's budgets:** both sides get the same by default, and a league run trains its role's budget unless its side's `[<side>.ppo] patience` stops it first: after that many evaluations in a row (every `eval-every` decisions) without a gain beyond noise ([Experiments](experiments.md)); the league keeps the run's last network either way (rl-review "Why whole budgets" says why stopping on no progress differs from stopping on success). A side whose task is harder can get more. A budget of 0 freezes a side: `[jack]` with `main-budget = 0` and `exploiter-budget = 0` trains only the police. Jack's runs still happen: each is evaluated and its unchanged network joins as usual, and the matches, the Nash mix, the report and the picks go on as before. Set on a league that has run, it resumes from where it stopped.

The other keys (shares of opponents, pruning, evaluation games) are the league's design; leave them at their defaults unless an experiment calls for a change (rl-review sections 6 and 7).

**On `srv`, fit the runs to its 15 GB** with `parallel-runs` (runs at a time) and `envs` (each run's workers, about 0.5 GB each, plus as many again for its evaluation games). Two 64-wide learners (`gnn2x64h64`) with 3 workers each peak at 12 GB; one 128-wide police learner (`gnn2x128h128`) with 6 workers peaks at 10.9 GB, so a 128-wide league trains one run at a time with 5. A 256-wide police learner alone takes up to 6.4 GB. srv runs one league or network selection at a time.

**A fast league, to check the pipeline:** small networks on both sides (`net = "gnn"`, `layers = 2`, `hidden = 32`) and the default budgets. The warm-up takes about 20 minutes a side on 8 cores; on srv a generation of the small networks takes about 2 hours.

## 4. How each side starts

Every learner of a side starts from the side's **base network**, and every reset returns to it. Each side gets its base network one of two ways, chosen per side in its table:
- **a warm-up:** an imitate run, whose new network copies the side's `[<side>.imitate] teacher` (rl-review section 5); the league's `curriculum` names the warm-up, and makes it first if it isn't made;
- **an import:** `base` names an earlier league's pick, taken as it is, its shape included; the side has no warm-up.

Separately, any player can join a side's **`pool`**: in the population from the league's start, never pruned, the other side's first opponents and the yardstick its mains are measured against. A side's own pick usually goes in both its pool and its teacher or base. And a side's **`benchmark`** is measured against, never played.

| Scenario, for one side | Its table | What happens |
|---|---|---|
| A first league: start from a scripted bot | `[<side>.imitate] teacher = "evasive"` | the warm-up copies the bot's own games (one round) |
| Go on from an earlier league, on a new network shape | `[<side>.imitate] teacher = "<pick>.pt"`, and the new shape under `[<side>.actor]` | the warm-up copies the pick's games: the new network starts where the old one ended (fast2, fast3) |
| Go on from an earlier league's pick as it is | `base = "<pick>.pt"` | no warm-up for the side; its learners start from the pick itself, its shape too (fast4's Jack) |
| Copy a teacher on the new network's own positions too | `[<side>.imitate] teacher = "cheater"`, `max-rounds = 4` | the warm-up copies it in rounds, after the first on the new network's own games (DAgger, [imitation learning](imitation-learning.md); fast4's police) |
| Keep earlier players as fixed opponents and yardsticks | their checkpoints in the side's `pool` | imported into the population, never pruned |
| Measure against a ceiling that can't be reached fairly | `benchmark = "cheater"` | it plays every player of the other side once; the upper line of the bounds plot |

**The rules:**
- **A `curriculum` is needed while any side has no `base`,** and makes only those sides' networks. With every side's `base` given there is nothing to warm up: leave `curriculum` out.
- **A side with a `base` ignores its `[<side>.imitate]` table,** and its `[<side>.actor]` and `[<side>.critic]`: its shape is its base network's. The one exception is the actor's `auxiliary`, which turns the base's auxiliary heads on or off (fast5's police).
- **A warm-up is made once per side:** a side whose network exists in `training/curricula/<curriculum>/` is never made again, so a new teacher, shape or `max-rounds` needs a new `curriculum` name (section 9).
- **One teacher per side,** since copying two would blend their moves. Checkpoints can be any shape.
- **The warm-up's opponents are the other side's pool,** in turn, one game each: a pool of strong players teaches how strong players move.

**The warm-up's keys:** a side's warm-up is an imitate run ([Experiments](experiments.md), "A run"), filled from the league's config:

| Key | Default | In the warm-up's run |
|---|---|---|
| `[<side>.imitate]`: `teacher` | none | what the new network copies |
| `[<side>.imitate]`: `max-rounds` | 1 | the most rounds it copies in (DAgger after the first) |
| the other side's `pool` | none | its training opponents (in turn) and its eval opponents, 100 evaluation games against each |
| `[<side>.actor]`, `[<side>.critic]` | gnn, 3 layers, 64 wide | the new network's shape |
| `[<side>.auxiliary]`: `weight` | 1.0 | its auxiliary heads' loss, for a shape with heads |
| `[rewards]`, `[<side>.rewards]` | the game's | the rewards its critic's returns follow |
| `seed` | 0 | its seed |

The run lives in `training/curricula/<curriculum>/runs/<run>/`; its last network is the side's base network (`<side>.pt`), its verdict `<side>.txt`.

### Starting from an earlier league

**Steps** (with `fast1` as the old league, its picks as teachers or bases):

1. **Get the old league's picks:**
   ```bash
   make remote-best ARGS="--name fast1"
   ```
   This picks each side's deployment network on the training machine and copies them into `training/leagues/fast1/deploy/` (`jack.pt`, `police.pt`, and `pick.txt`, which says which runs they are and their worst cases). If the old league's folder is on your machine, `make league-best ARGS="--name fast1"` does it here.
2. **Write `packages/train/config/league.toml`:**
   - a new `name`;
   - a **new `curriculum` name** (a warm-up already made is never made again, see section 9);
   - under `[jack]` and `[police]`, each side's pick as its `base` (as it is) or, under `[jack.imitate]` and `[police.imitate]`, its `teacher` (a copy, on the new shape), and in its `pool`, e.g. `teacher = "training/leagues/fast1/deploy/police.pt"` (paths are relative to the repository's root);
   - the new networks' shapes under `[jack.actor]` and `[police.actor]` (and `[jack.critic]`, `[police.critic]` for a critic of another shape);
   - `generations`, the league's length.
3. **Make the warm-up here** (optional, but it's faster here than on srv):
   ```bash
   make warmup
   rsync -a training/curricula/<curriculum> srv:whitechapel/training/curricula/
   ```
   The training machine then finds both networks made and starts the league from them. Skip this step and the league makes its warm-up there first.
4. **Copy the picks the config names** to the training machine, if they aren't there already (they are when the old league ran there):
   ```bash
   rsync -a training/leagues/fast1/deploy srv:whitechapel/training/leagues/fast1/
   ```
5. **Start it:** section 5.

**Check the warm-up's verdict** before the league gets far: `training/curricula/<curriculum>/police.txt` (and `jack.txt`, for a side with a warm-up), e.g.
```
imitate-import-fast1-police: PASSED, 85% against evasive, shortest_path, wander, import-fast1-jack (import-fast1-police 84%, pass at 80% of it), its moves 55% of the time
```
A copy passes at 80% of its teacher's win rate. A copy that fails isn't a good base network: the league would start below where the old one ended. A copy of the cheater can't pass (the cheater wins about every game): read its win rate next to the heuristic bot's instead.

## 5. Running it

**One command, start to end:** set `packages/train/config/league.toml`, then run `make remote-league` (or `make league` here). It makes the warm-up, runs the generations and stops. While it runs, after every generation, it rewrites two folders in `training/leagues/<name>/`:
- `report/`: `summary.txt` (the verdict and the standings) and the progress plots (section 6);
- `deploy/`: each side's pick so far (`jack.pt`, `police.pt` and `pick.txt`), ready to play (section 7).

At the end, the log's last line says where the pick and the report are.

**On the training machine:**

| Command | What it does |
|---|---|
| `make remote-push` | copies the code there. **Not while a league runs there:** the running league would load the new code midway. |
| `make remote-warmup` | copies `packages/train/config/` there, then makes only the league's warm-up, in a tmux session called `warmup`; its log is `training/curricula/<curriculum>/warm-up.log` |
| `make remote-league` | copies `packages/train/config/` there, then starts the league in a tmux session called `league` (its warm-up first, if it isn't made). If the league exists, it resumes it. |
| `make remote-stop` | stops it. `make remote-league` resumes it later. |
| `ssh -t srv tmux attach -t league` | watch it live; Ctrl-b d leaves it running |

**A heavy warm-up goes first, on its own:** with `max-rounds` above 1 the warm-up keeps every round's recording in memory (about 0.6 GB per police round) and runs for hours. Make it with `make remote-warmup`, read its verdict (`training/curricula/<curriculum>/<side>.txt`), then `make remote-league`: the league finds it made, and starts in a fresh process without the warm-up's memory.

**After a crash or a reboot,** `make remote-league` again: the league records every step as it happens, resumes where it stopped and never redoes finished work. A warm-up interrupted between its rounds starts again from its first round: only its finished network is saved as `<side>.pt` (the rounds' network is `<side>-student.pt`, which a restart overwrites).

**Taking over a league that is running or stopped:** keep its `name` and run `make remote-league`. It resumes with the settings in `packages/train/config/league.toml` as they are now, so make the file match the one the league started with: the league keeps that copy in `training/leagues/<name>/league.toml` on the training machine. To see which leagues exist there: `ssh srv ls whitechapel/training/leagues`.

**A flag for one run only:** `ARGS`, e.g. `make remote-league ARGS="--generations 3"`. A flag typed wins over the file.

**On your machine** (short runs): `make league` runs the league in the foreground (it starts TensorBoard too), `make league-tmux` in a tmux session, `make league-stop` stops it.

**One run by hand** (one side, outside a league): `packages/train/config/train.toml`, then `make train`; another file's run with `make train ARGS="--config <file>"`. A run config has two layers ([Experiments](experiments.md), "The run config"). The top says what the run is: the `game`, the `side` it trains, its `objective` (`ppo`: play and learn; `imitate`: copy a teacher, as a warm-up does), its opponents (`training-opponents` and `eval-opponents`, each a list of `spec` or `spec:weight`; `opponent` is short for one training opponent), `eval-games`, `episode`, `metric`, `envs`, `seed` (left out: a fresh one), its `run-label` (the start of its name) and the whole game's `[rewards]`. Then a table per side, with a league side's key paths: `[<side>] start` (the checkpoint it starts from), `[<side>.rewards]` (`shaper`, `gamma`), `[<side>.ppo]` (`budget`, `eval-every`, `patience`, and PPO's `learning-rate`, `gae-lambda`, `clip`, ...), `[<side>.imitate]` (`teacher`, `max-rounds`), `[<side>.auxiliary]`, `[<side>.actor]` and `[<side>.critic]`. `make train ARGS=--help` lists them all with their defaults. A PPO run stops once `patience` evaluations in a row (3 by default) gain nothing beyond noise over the last gain; 0 trains the whole budget. Its checkpoints go to `training/checkpoints/<run>/`, its curves (each eval opponent's apart) to TensorBoard. A few such runs that differ in one thing are an experiment: [Experiments](experiments.md).

## 6. Checking progress

From quick to thorough:

**1. The standings:** `make remote-status` (or `make league-status` for a league on your machine; `ARGS="--name fast1"` for another league than the file's).
```
jack:   rating  weight   worst  role
           31%     43%     25%  main             league-fast1-g9-jack-vs-...   training/leagues/fast1/runs/.../last.pt
           ...
           10%      0%      0%  bot              evasive
```
- **rating:** the player's win rate against the other side's Nash mix (the mix a perfect opponent would use against this population).
- **weight:** the player's share of its own side's Nash mix: the newest mains should hold most of it.
- **worst:** its lowest win rate against any opponent it has played. The deployment pick is the main with the highest one.
- **role:** `main`, `main_exploiter` or `league_exploiter` (trained in this league), `network` (a checkpoint imported from a pool, e.g. `import-fast3-jack`) or `bot` (a scripted policy). Jack's numbers are Jack's win rates; the police's are the police's.
- **The last line,** e.g. `0 generations, 9 matches`: generations finished and matches played so far. Before the first generation ends, only the pools are there, rated on a few games each, so their numbers are rough.

Reading one: if a side's Nash mix is a single player (its `weight` 100%), every rating of the other side is a win rate against that one player.

**2. The report:** the league rewrites `training/leagues/<name>/report/` after every generation: the progress plots, and `summary.txt` with the summary, the verdict and the standings. `make remote-report` copies it (and `deploy/`) from the training machine into the same folder here; `make league-report` redraws it for a league here. The summary:
```
after 5 generations
jack: main against its fixed pool 53% [47%, 58%] in generation 5, 57% in generation 2 (no rise beyond noise); exploitability +2%; best of the last 3 generations 42% against police's Nash mix, best older player 42% (level with it)
police: main against its fixed pool 86% [83%, 89%] in generation 5, 89% in generation 2 (no rise beyond noise); exploitability +3%; best of the last 3 generations 58% against jack's Nash mix, best older player 58% (level with it)
verdict: stalling: no main rose beyond noise, and no side's last 3 generations rate above its older players
```
When a side has a benchmark (the police: the cheater, which knows where Jack is and never plays in the league), its line ends with the benchmark's rate against the other side's Nash mix, e.g. `; the cheater bot, which knows what police can't, 97% against jack's Nash mix`: the ceiling the side's players are measured against.

The verdict is **too early to tell** (fewer than 4 generations), **still learning** (a main rose beyond noise, or a side's players of the last 3 generations rate above its older ones beyond noise; a tie is not progress) or **stalling**. **Stop the league when the report says "stalling" several times in a row.** The plots beside it:

| File | Question it answers |
|---|---|
| `jack_bounds.png`, `police_bounds.png` | how close is the main to the best it could play? Its win rate against the other side's Nash mix, between the best of its pool (the lower line) and its benchmark (the upper line) |
| `jack_strength.png`, `police_strength.png` | is the main getting stronger against a fixed pool (the other side's pool)? |
| `exploitability.png` | how much is left to learn (falling towards 0 is good) |
| `jack_nash_by_role.png`, `police_nash_by_role.png` | do the league's networks, not the pool, hold the Nash mix? |
| `jack_nash_mix.png`, `police_nash_mix.png` | do newer players beat older ones (a diagonal is healthy)? |
| `payoff.png` | Jack's win rate for every pair: where the counters and cycles are |

How to read each plot, and the table of what they mean together, is rl-review section 7, "The league: is there still something to learn?".

**The runs' diagnoses:** `make league-diagnostics` (`ARGS="--name fast4"` for another league than the file's; for srv's league, after `make remote-pull`) writes `report/runs.txt`: for every finished training run, its start and end evaluations, how far it moved its policy (the share of its positions where its likeliest move changed), its entropy, critic loss and training returns early against late, and how its end network plays (won, the outcome and shaping parts of its returns, how much of them its critic explains, its decisions of each kind per game). Each run is diagnosed once and kept beside its checkpoints, so it can be run on a league that's running. How each number is made and what it points to is [Reading a league](diagnostics.md).

**3. TensorBoard:** the same plots after every generation (Images tab, `progress/…`, with a slider through the generations) and the scalars behind them (Scalars tab: `strength/<side>_main`, `psro/nash_conv`, `main/<side>_worst_case`, `train/<side>_<role>_rate`, …).
- **The training machine's:** `make remote-league` starts it on srv's LAN address: http://192.168.10.72:6006. From outside the LAN, `make tunnel`, then http://localhost:6007.
- **Your machine's:** `make tensorboard` (http://localhost:6006), `make tensorboard-stop`. Its records are in `training/logs/tb/`: one folder per training run, one per league (`league-<name>`).

**4. The log:** `training/leagues/<name>/league.log`, e.g. `ssh srv tail -f whitechapel/training/leagues/<name>/league.log`. Each run logs its win rate at its start and end:
```
[g7 jack main]       0 decisions  win rate 31%
[g7 jack main] 150,000 decisions  win rate 45%
```
That difference is the run's **gain**. Two 100-game evaluations differ by up to about ±14 points by chance, so look at gains over several runs: steadily above that, the runs learn; around 0, they're too short; losses run after run, training undoes something (rl-review section 7, "A run: did its training help?").

**Any win rate** over n games is uncertain by about ±1/√n: ±20% over 20 games, ±10% over 100, ±5% over 400. Differences inside that band mean nothing.

## 7. Taking the result

1. **The picks:** `make remote-best` writes each side's deployment pick to the league's `deploy/` on the training machine and copies it here, into `training/leagues/<name>/deploy/`. The picks are valid at any time, so this works while the league runs.
2. **Everything else** (all runs, warm-ups, logs; large): `make remote-pull`.
3. **Watch the picks play:** `make play ARGS="--jack training/leagues/<name>/deploy/jack.pt --police training/leagues/<name>/deploy/police.pt"`, or set `jack` and `police` in `packages/ui/config/play.toml`. With `mode = "police"` or `"jack"`, the pick suggests moves at a physical board.
4. **Compare leagues:** list them in `packages/train/config/showdown.toml` (`leagues = ["fast1", "fast2"]`), then `make showdown`: every league's deployment Jack plays every league's deployment police on the same 400 games. Against the same police, the better Jack wins more; against the same Jack, the better police let him win less. Compare leagues trained on the same warm-up for the same number of generations (rl-review section 8).

## 8. Network selection: which networks to play

Separate from leagues: a network selection compares candidate networks for both sides by playing them against each other, before a league commits to one (rl-review "Where we are"). It's described by `packages/train/config/network_select.toml`:

- `name`: its folder, `training/network_selections/<name>/`. The same name resumes it; other candidates need a new name.
- `[jack.actor]` and `[police.actor]`: the candidates, every combination of the values listed (`layers = [2, 3]` with `hidden = [64, 128]` is 4 candidates), with the keys of `league.toml`'s tables. `[jack.critic]` and `[police.critic]` list critic values the same way and multiply the candidates; a critic key left out takes each candidate's actor value.
- `[jack]`, `[police]`: each side's `teacher`, which its candidates copy in the warm-up, and its `pool`, which the other side's teacher plays while it is copied (as in a league).
- `[jack.ppo]`, `[police.ppo]`: each side's PPO settings in its candidates' runs (as in a league).
- `games`: per pairing of the payoff matrix. `budget`: decisions every candidate still in trains each round. `epsilon`: the share of each side's opponent mix spread evenly over its candidates.
- `finalists` and `drop-after`: a candidate clearly behind its side's best `drop-after` rounds in a row is dropped, down to `finalists` a side.
- `max-rounds`, `stable-below` and `stable-rounds`: when the rounds end. `seed`: the master seed.
- `envs` and `parallel`: worker processes per training run, and runs at a time. On srv, 4 and 1: a 256-wide police learner takes up to 6.4 GB, and two of them side by side ran srv's 14 GB out.

The cost grows with the candidates: each needs its warm-up copy (most of an hour on srv), round 0 plays every Jack against every police candidate, and every candidate trains in each round until it is dropped. List fewer values, or a smaller `budget`, to keep the first rounds short.

Its folder holds `report.txt`, the payoff matrix and mixes of each round (`rounds/`), each training (`training/`), and every candidate's checkpoint after every round it trained (`checkpoints/`). The report gives, per candidate:
- its win rate against the other side's Nash mix, round by round;
- the mean over the rounds after training, with its margin. A single round is noisy, so the candidates are ranked by this mean;
- its Nash share, or when it was dropped;
- its training so far, and its minutes per round.

Under each side's table, one line answers the selection's question: which candidates the rounds can't tell from the best, and the cheapest of them to train. When nobody is clearly better, that cheapest one is the pick, e.g.
```
police: level with the best (police-3) on the mean of 4 rounds: police-1, police-2, police-3, police-4; the cheapest of them: police-1 (gnn2x64h64, 42 minutes a round)
```

| Command | What it does |
|---|---|
| `make network-select` | runs it here, or resumes it; `ARGS=--report` prints its report |
| `make remote-network-select` | copies `packages/train/config/` to the training machine and runs it there in tmux, session `network-select` |

Its report on the training machine: `training/network_selections/<name>/report.txt` there (`make remote-pull` copies the folders back).

## 9. Pitfalls

- **A warm-up is made once.** A side whose network exists in `curricula/<name>/` is never made again, even if its `[<side>.actor]` or `[<side>.critic]` changed. A new shape needs a new `curriculum` name.
- **A league's name is its identity.** The same name resumes the league with the settings the file has now; a new name starts from nothing. Don't reuse a name for a different league.
- **Don't `make remote-push` while a league runs there.** Stop it, push, then `make remote-league`.
- **One league or network selection at a time on srv,** a league with `envs = 3`, a network selection with `envs = 4` and `parallel = 1`.
- **Imports must exist on the machine that runs the league,** at the paths `league.toml` names (relative to the repository's root, where the commands run).
- **A league can't start from random weights:** each side's base network is a warm-up's or an earlier league's (`base`); a network with random weights doesn't learn against the league's opponents (rl-review section 10).
- **Compare at equal experience:** two leagues are compared after the same warm-up and the same number of generations, not after the same time.

## 10. Training in Docker (a GPU machine)

A cloud GPU machine takes only Docker images. One file, `Dockerfile`, makes them, with the same locked dependencies as everywhere else.
- `make docker-train TORCH=gpu` (or `TORCH=cpu`) builds the training image. Its entry point is the training commands, so `docker run --gpus all whitechapel-train:gpu league` does what `make league` does, with `config/` mounted at `/app/config`.
- The result folders (leagues, warm-ups, logs, checkpoints of runs by hand) are volumes at their usual places, so a league's records stay valid when copied back. TensorBoard listens on port 6006.
- Imports are checkpoints in those folders, e.g. an earlier league's picks under `training/leagues/<name>/deploy/`.
- **Here, in the CPU image:** `make docker-run ARGS=league` (settings from `packages/train/config/`, results in `training/`, owned by you; `TB_PORT` in `.env` if 6006 is taken).
- A learner trains on the GPU whenever the machine has one, and on the CPU otherwise; each run's log says which (`the learner trains on cuda`). The games and the opponents stay on the CPU, so more cores still help.

## 11. Commands at a glance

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
| Watch picks play | `make play ARGS="--jack <jack.pt> --police <police.pt>"` |
| Compare leagues | `make showdown` |
| One run of an experiment | `make train ARGS="--config packages/train/config/experiments/<experiment>/<run>.toml"` |
| A network selection there | `make remote-network-select` |
