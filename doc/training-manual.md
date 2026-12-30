# Training manual

How to run the training: set up a league, start it on the training machine, follow its progress, and take its result. It's written for someone who takes over the training. Why the training works this way (the networks, the league's roles, how progress is judged) is in the [learning design](learning-design.md); this manual points to its sections where they help.

Every command here runs from the repository's root: `make <task>`. `make help` lists them all. The league and training commands name their game, here `GAME=whitechapel` (its configs: `research/whitechapel/`), or a file, `CONFIG=<file>`.

## How the training is organised

**A cycle: a study's runs try ideas at a fixed length, each measured on the benchmark and built on only if it plays better, a league trains long from what was kept, and a stalled league sends training back to runs.**

```
   hypotheses ──► a study's runs (a network shape, a shaper): the constraints' length, measured on the benchmark
        ▲               │  the settings that won
        │               ▼
   the league stalls ◄── the league: long training, generation after generation, with what won
```

Everything is made of trainer runs: a warm-up (an imitate run whose network a league can start from), the league's generations, a study's jobs. A setting that is kept goes into `league.toml` under the same key (`[police.rewards] shaper`, `[police.actor]`), or into a league job a person adds to the study, whose picks may then be promoted to the benchmark's members (`benchmark promote`). The layers (game, matches, trainer, benchmark, league, research loop) and what each writes are in [architecture](architecture.md); a study is in [the queue](queue.md). This manual is about the league.

## 1. The league's pieces

A league starts each side from its base, trains generation after generation, and leaves its picks; each step leaves a folder behind:

```
bases  ──►  league  ──►  deployment picks
(a checkpoint, or new)  (generations)   (deploy/jack.pt, deploy/police.pt)
```

| Word | What it is | Where it lives (under `training/`) |
|---|---|---|
| **base** | where every learner of a side starts: a checkpoint (an earlier league's pick, or a warm-up's network) or a new network of the side's shape (`new`) | named in the config's `[jack]`, `[police]` tables; the league's copy in `leagues/<name>/base/` |
| **warm-up** | an imitate run: a new network copies a teacher's moves (learning design, section 4); its last network can be a side's base | `checkpoints/<run>/last.pt` |
| **league** | self-play: each side's networks train against the other side's whole population, one *generation* after another (learning design, section 5) | `leagues/<name>/` |
| **generation** | one round of the league: per side a main and two exploiters each train one run, then everyone plays the new players | rows in `leagues/<name>/league.sqlite` |
| **main** | the network each side would deploy; the exploiters look for its weaknesses | `leagues/<name>/runs/<run>/last.pt` |
| **teacher** | what a warm-up's new network copies: a scripted policy by name, or a checkpoint (usually an earlier league's pick) | named in the warm-up's `[<side>.imitate]` table |
| **pool** | a side's fixed pool: scripted policies and checkpoints in the population from the league's start; the yardstick the other side is measured against | the config's tables; checkpoints copied to `leagues/<name>/imports/` |
| **benchmark** | what a side is measured against and never plays: the upper line of its ratings plot (the police: the cheater, which knows where Jack is) | the config's tables |
| **deployment pick** | per side, the main hardest to beat by anything the league produced (learning design, section 7) | `leagues/<name>/deploy/` |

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

Long runs go on the training machine. Your own machine is for short checks, short warm-ups, reading results and watching games.

## 3. Setting up a league

A league is described by `research/whitechapel/league.toml`, and **one command runs all of it**: `make league GAME=whitechapel` (here) or `make remote-league GAME=whitechapel` (on the training machine) starts each side from its `base`, runs generations until the league stalls (its verdict, section 6) and stops. Each key is a flag of the league command without its dashes, and a table prefixes its keys (`net` under `[jack.actor]` is `--jack-actor-net`). A key left out takes its default. `make league GAME=whitechapel ARGS=--help` lists every key with its default. A side's sub-tables are named as a training run's ([runs](runs.md#the-run-config-two-layers)): `[<side>.rewards]`, `[<side>.ppo]`, `[<side>.auxiliary]`, `[<side>.actor]`, `[<side>.critic]`; the league fills every run's definition from its own keys.

```toml
name = "fast4"              # the league's folder: training/leagues/fast4/
parallel-runs = 1           # training runs at a time (srv: see below)
envs = 5                    # worker processes per training run (srv: see below)

[jack]                      # Jack's base, roles (each a policy name or a checkpoint .pt) and budgets
base = "training/leagues/fast3/deploy/jack.pt"      # starts from fast3's pick as it is
pool = ["evasive", "training/leagues/fast1/deploy/jack.pt", "training/leagues/fast3/deploy/jack.pt"]
main-budget = 150_000       # decisions per main's run
exploiter-budget = 100_000  # decisions per exploiter's run

[police]
base = "training/checkpoints/<warm-up run>/last.pt"  # a warm-up's network: a copy of the cheater
pool = ["heuristic", "random", "training/leagues/fast3/deploy/police.pt"]
benchmark = "cheater"       # measured against, never a player
main-budget = 450_000
exploiter-budget = 150_000

[police.ppo]                # the police's PPO settings: long games, one outcome at the end
collect-steps = 8192        # decisions an update (about 28 police games)
buffer = 8192               # at least collect-steps
gae-lambda = 0.99

```

A side whose base is a checkpoint keeps its shape (of its actor table only `auxiliary` applies, section 4). A side with `base = "new"` takes its shape from its `[<side>.actor]` and `[<side>.critic]` tables:

```toml
[jack.actor]                # a new Jack network: the network that plays
net = "gnn"                 # gnn, gat or mlp (learning design, section 2)
layers = 2                  # message-passing layers
hidden = 128                # width
head-width = 128            # the heads' width (left out: the small heads)
# head-layers = 3           # a wide head's hidden layers (left out: 2)

[jack.critic]               # the network that judges positions while PPO trains
# hidden = 32               # a key left out takes the actor's value
```

**Actor and critic:** PPO trains two networks per side. The actor chooses the moves, and it is the network that plays once training ends. The critic estimates how good a position is, and PPO uses it only to judge the actor's moves while training. Each has its own `[<side>.actor]` or `[<side>.critic]` table with the same keys. The critic takes the actor's shape unless its table says otherwise, so an empty `[<side>.critic]` means "the same as the actor". A checkpoint records both shapes, so a league, a run or the board loads it whatever the shapes are.

**The keys you'll set most:**

| Key | Default | What it does |
|---|---|---|
| `name` | | the league. A **new name starts a new league; the same name resumes it.** |
| `[jack]`, `[police]`: `base` | none: every league names it | where every learner of the side starts, and every reset returns to: a checkpoint, taken as it is, or `new`, a new network of the side's shape (section 4) |
| `[jack.actor]`, `[police.actor]` | gnn, 3 layers, 64 wide | a `new` base's actor, each side its own shape |
| `[jack.critic]`, `[police.critic]` | the actor's | a `new` base's critic |
| `[jack.actor]`, `[police.actor]`: `auxiliary` | false | the actor's auxiliary heads: in training only, it also learns what the side can't see, the targets its game declares (Whitechapel's police: Jack's spot; Jack declares none), trained by a step after each PPO update ([auxiliary heads](auxiliary-heads.md)). It applies to a side's `base` too: the league's copy of the base gets fresh heads (or loses them), every other weight as saved |
| `[jack]`, `[police]`: `pool` | none | the side's fixed pool, in the population from the league's start |
| `[jack]`, `[police]`: `benchmark` | none | what the side is measured against and never plays |
| `envs` | 7 | worker processes per training run |
| `train-eval-workers` | `envs` | worker processes per evaluation of a training run: each eval opponent's games are split among them, with the same results however many there are |
| `train-eval` | 100 | games per evaluation of a training run, shared by the run's mix; the last evaluation's are the snapshot's matches in the league's table |
| `worst-case-games` | 20 | games a player needs against an opponent for it to count in its worst case, the deployment pick's |
| `generations` | 0 (until it stalls) | a set length instead: it stops once this many are done, and a resumed league runs only the ones it lacks; for a test, or two leagues compared at equal experience |
| `[jack]`, `[police]`: `main-budget` | 150,000 | decisions per main's training run, each side its own |
| `[jack]`, `[police]`: `exploiter-budget` | 50,000 | decisions per exploiter's training run, each side its own |
| `[rewards]`: `outcome`, `night-outcome` | 1, 0.25 | the whole game's rewards, in every run |
| `[jack.rewards]`, `[police.rewards]`: `shaper`, `gamma` | Jack's `home` and 0.99, the police's `pursuit` and 1 | each side's reward shaper (learning design, section 3) and discount, in its runs |
| `[jack.ppo]`, `[police.ppo]` | PPO's defaults | each side's PPO settings in its runs: `learning-rate` (3e-4), `gae-lambda` (0.95), `collect-steps` (2048) and `buffer` (4096, at least `collect-steps`), `clip`, `entropy`, ... (`make league GAME=whitechapel ARGS=--help` lists them) |
| `[jack.auxiliary]`, `[police.auxiliary]` | the step's defaults | each side's auxiliary step, for an actor with auxiliary heads: `passes` (2) over each update's decisions in PPO's minibatches, its own Adam's `learning-rate` (3e-4), the targets' `weight` (1.0) and the guard's `clone-weight` (1.0), which keeps the policy where PPO left it. Its measures are in TensorBoard as `update/auxiliary/<target>/loss`, `.../one_of_n` and `update/auxiliary/kl` |

**Each side's roles:** every role names policies the same way: a scripted policy by the name it is registered under (`make train GAME=whitechapel ARGS=--help` lists them; registered doesn't mean used, as with the random bots), or a checkpoint `.pt`.
- **`pool`:** in the population when the league starts, as every player stays. It is the other side's first opponents, the yardstick the other side's mains are measured against (the strength plots), and the lower line of the side's ratings plot. A running league keeps the population it started with.
- **`benchmark`:** never a player, so it can know what the side can't (the same bot may teach a warm-up: an imitate run is not a game the league counts). It plays every player of the other side once (`pool-games` games each), is rated with the players from those games, and is the upper line of the side's ratings plot. It can be set or changed at any time.

**Each side's PPO settings:** the two sides' games can need different ones. A police game is about 290 decisions with one outcome at its end, a Jack game about 33, so 2048 decisions an update are about 62 Jack games but only 7 police games: a side with long games wants more decisions an update (`collect-steps`, and `buffer` with it) and a `gae-lambda` nearer 1, so the outcome reaches its early decisions.

**Each side's budgets:** both sides get the same by default, and a league run trains its role's whole budget, evaluated every `eval-every` decisions: a league side has no `patience` (a learner trains a fixed stretch between two snapshots, as in AlphaStar's league; what stops is the league, once it stalls), and the league keeps the run's last network. A side whose task is harder can get more. A budget of 0 freezes a side: `[jack]` with `main-budget = 0` and `exploiter-budget = 0` trains only the police. Jack's runs still happen: each is evaluated and its unchanged network joins as usual, and the matches, the ratings, the report and the picks go on as before. Set on a league that has run, it resumes from where it stopped.

The other keys (shares of opponents, evaluation games) are the league's design; leave them at their defaults unless a study's runs call for a change (learning design, sections 5 and 6).

**On `srv`, fit the runs to its 15 GB** with `parallel-runs` (runs at a time) and `envs` (each run's workers, about 0.5 GB each, plus `train-eval-workers`, left out as many again, while it plays its evaluation games). Two 64-wide learners (`gnn2x64h64`) with 3 workers each peak at 12 GB; one 128-wide police learner (`gnn2x128h128`) with 6 workers peaks at 10.9 GB, so a 128-wide league trains one run at a time with 5. A 256-wide police learner alone takes up to 6.4 GB. srv runs one league or runner at a time.

**A fast league, to check the pipeline:** `base = "new"` with small networks on both sides (`net = "gnn"`, `layers = 2`, `hidden = 32`) and the default budgets, or warm-ups of them, about 20 minutes a side on 8 cores; on srv a generation of the small networks takes about 2 hours.

## 4. How each side starts

Every learner of a side starts from the side's **base**, and every reset returns to it. Every league names each side's base in its table; there is no default:
- **a checkpoint:** an earlier league's pick, or a warm-up's network, taken as it is, its shape included. Of the side's `[<side>.actor]` table only `auxiliary` applies: it turns the base's auxiliary heads on or off (fast5's police);
- **`new`:** a new network of the shape of the side's `[<side>.actor]` and `[<side>.critic]` tables, drawn from the league's `seed`: self-play from scratch (Connect Four's league).

The league checks each base when it starts (a checkpoint that doesn't exist, or plays another side or game, is refused) and keeps its own copy in `base/<side>.pt`, so a resumed league needs neither the checkpoint nor the seed again.

Separately, any player can join a side's **`pool`**: in the population from the league's start, the other side's first opponents and the yardstick its mains are measured against. A side's own pick usually goes in both its pool and its base (or a warm-up's teacher). And a side's **`benchmark`** is measured against, never played.

| Scenario, for one side | What to do | What happens |
|---|---|---|
| Start from scratch | `base = "new"`, the shape under `[<side>.actor]` | the learners start from a new network (Connect Four's league) |
| Start from a copy of a scripted bot | a warm-up with `[<side>.imitate] teacher = "evasive"`, then `base = "<its last.pt>"` | the league starts from the copy |
| Go on from an earlier league, on a new network shape | a warm-up with `teacher = "<pick>.pt"` and the new shape under its `[<side>.actor]`, then `base = "<its last.pt>"` | the new network starts where the old one ended (fast2, fast3) |
| Go on from an earlier league's pick as it is | `base = "<pick>.pt"` | the learners start from the pick itself, its shape too (fast4's and fast5's Jack) |
| Copy a teacher on the new network's own positions too | a warm-up with `teacher = "cheater"` | it copies in rounds, after the first on the new network's own games (DAgger, [imitation learning](imitation-learning.md); fast4's police) |
| Keep earlier players as fixed opponents and yardsticks | their checkpoints in the side's `pool` | imported into the population |
| Measure against a ceiling that can't be reached fairly | `benchmark = "cheater"` | it plays every player of the other side once; the upper line of the ratings plot |

### Making a base with a warm-up

A warm-up is an imitate run ([runs](runs.md#how-a-run-trains-and-ends)) like any run by hand; `research/whitechapel/warm-up.toml` is one (Whitechapel's police copying the cheater against fast4's and fast3's Jacks, into a new 128-wide network, in up to 4 rounds):

```bash
make train CONFIG=research/whitechapel/warm-up.toml
```

Its network is `training/checkpoints/<run>/last.pt` (the run's name is in its log, `training/logs/train.log`): name it as the side's `base`. Its keys, in the run config:

| Key | Default | In the warm-up |
|---|---|---|
| `objective` | ppo | `imitate` |
| `[<side>.imitate]`: `teacher` | none | what the new network copies: a scripted policy by name or a checkpoint; one per side, since copying two would blend their moves |
| `[<side>.imitate]`: `patience` | 3 | it copies in rounds: the first from the teacher's own games, each after it from the new network's own games, which the teacher labels, so it also learns on the positions it reaches itself (DAgger). The rounds stop once this many in a row gain nothing beyond noise in their win rate, as a PPO run's evaluations stop it. The rounds on its own positions matter most for long games and for a teacher the network can't play exactly like (the cheater, which knows where Jack is) |
| `training-opponents` | none | whom the teacher plays, in turn, one game each: strong players teach how strong players move; also the eval opponents unless `eval-opponents` names others |
| `eval-games` | 100 | the games each round's evaluation plays, the teacher on the same games |
| `[<side>.actor]`, `[<side>.critic]` | gnn, 3 layers, 64 wide | the new network's shape |
| `[<side>.auxiliary]`: `weight` | 1.0 | its auxiliary heads' loss, for a shape with heads |

**Read its verdict before a league starts from it:** the log gives each round's win rate next to the teacher's on the same games, and how often the copy's likeliest move is the teacher's on held-out moves. A copy that wins about 80% of what its teacher wins is a fair base; one far below it would start the league below where its teacher is. A copy of the cheater can't come close (the cheater wins about every game): read its win rate next to the heuristic bot's instead.

**A heavy warm-up goes on the training machine, on its own:** it keeps every round's recording in memory (about 0.6 GB per police round) and runs for hours. Run it there as any run by hand (`ssh -t srv`, then `make train GAME=whitechapel ARGS=...` in a tmux session), then start the league in a fresh process. An interrupted warm-up starts again from its first round.

### Starting from an earlier league

**Steps** (with `fast1` as the old league, its picks as teachers or bases):

1. **Get the old league's picks:**
   ```bash
   make remote-best ARGS="--name fast1"
   ```
   This picks each side's deployment network on the training machine and copies them into `training/leagues/fast1/deploy/` (`jack.pt`, `police.pt`, and `pick.txt`, which says which runs they are and their worst cases). If the old league's folder is on your machine, `make league-best GAME=whitechapel ARGS="--name fast1"` does it here.
2. **Write `research/whitechapel/league.toml`:**
   - a new `name`;
   - under `[jack]` and `[police]`, each side's `base`: its pick as it is, or a warm-up's network that copied it on a new shape (section 4), and the pick in its `pool`, e.g. `base = "training/leagues/fast1/deploy/police.pt"` (paths are relative to the repository's root);
3. **For a side on a new shape, make its warm-up** (section 4): a run config with `[<side>.imitate] teacher` the pick and the new shape under `[<side>.actor]`; it runs faster here than on srv. Copy its `last.pt` to the training machine at the path the config names.
4. **Copy the picks the config names** to the training machine, if they aren't there already (they are when the old league ran there):
   ```bash
   rsync -a training/leagues/fast1/deploy srv:whitechapel/training/leagues/fast1/
   ```
5. **Start it:** section 5.

## 5. Running it

**One command, start to end:** set `research/whitechapel/league.toml`, then run `make remote-league GAME=whitechapel` (or `make league GAME=whitechapel` here). It makes each side's base, runs generations until the league stalls and stops. While it runs, after every generation, it rewrites two folders in `training/leagues/<name>/`:
- `report/`: `summary.txt` (the verdict and the standings) and the progress plots (section 6);
- `deploy/`: each side's pick so far (`jack.pt`, `police.pt` and `pick.txt`), ready to play (section 7).

At the end, the log's last line says where the pick and the report are.

**On the training machine:**

| Command | What it does |
|---|---|
| `make remote-push` | copies the code there. **Not while a league runs there:** the running league would load the new code midway. |
| `make remote-league GAME=whitechapel` | copies `research/` there, then starts the league in a tmux session called `league`. If the league exists, it resumes it. |
| `make remote-stop` | stops it. `make remote-league GAME=whitechapel` resumes it later. |
| `ssh -t srv tmux attach -t league` | watch it live; Ctrl-b d leaves it running |

**After a crash or a reboot,** `make remote-league GAME=whitechapel` again: the league records every step as it happens, resumes where it stopped and never redoes finished work.

**Taking over a league that is running or stopped:** keep its `name` and run `make remote-league GAME=whitechapel`. It resumes with the settings in `research/whitechapel/league.toml` as they are now, so make the file match the one the league started with: the league keeps that copy in `training/leagues/<name>/league.toml` on the training machine. To see which leagues exist there: `ssh srv ls whitechapel/training/leagues`.

**A flag for one run only:** `ARGS`, e.g. `make remote-league GAME=whitechapel ARGS="--generations 3"`. A flag typed wins over the file.

**On your machine** (short runs): `make league GAME=whitechapel` runs the league in the foreground (it starts TensorBoard too), `make league-tmux GAME=whitechapel` in a tmux session, `make league-stop` stops it.

**One run by hand** (one side, outside a league): `make train GAME=whitechapel`, recipe in the [how-to](howto.md#train-one-run); its keys are in [runs](runs.md#the-run-config-two-layers).

## 6. Checking progress

From quick to thorough:

**1. The standings:** `make remote-status GAME=whitechapel` (or `make league-status GAME=whitechapel` for a league on your machine; `ARGS="--name fast1"` for another league than the file's).
```
jack:   rating   worst  role
     412 ±48     25%  main              league-fast1-g9-jack-vs-...  training/leagues/fast1/runs/.../last.pt
         ...
    -310 ±90      0%  bot               evasive
```
- **rating:** the player's rating with its noise (two standard errors), on Elo's scale: fitted from every game the league has played at once, by the same model as the benchmark's, both sides on one scale with the first side's first pool player at 0. 400 points apart, the higher rated wins about 10 games in 11. A player without a game yet shows `-`. Best rated first.
- **worst:** its lowest win rate against any opponent it has played `worst-case-games` games against (20); `-` before it has one. The deployment pick is the main with the highest one.
- **role:** `main`, `main_exploiter` or `league_exploiter` (trained in this league), `network` (a checkpoint imported from a pool, e.g. `import-fast3-jack`) or `bot` (a scripted policy). Jack's numbers are Jack's win rates; the police's are the police's.
- **The last line,** e.g. `0 generations, 9 matches`: generations finished and matches played so far. Before the first generation ends, only the pools are there, rated on a few games each, so their noise is large.

Reading one: a rating ranks a player against the other side's whole population, and decides nothing in the league; its worst case says what the deployment pick reads, and the payoff table shows the counters a single rating hides.

**2. The report:** the league rewrites `training/leagues/<name>/report/` after every generation: the progress plots, and `summary.txt` with the summary, the verdict and the standings. `make remote-report GAME=whitechapel` copies it (and `deploy/`) from the training machine into the same folder here; `make league-report GAME=whitechapel` redraws it for a league here. The summary:
```
after 8 generations
jack: best main of the last 3 generations rated 405 ±45, best older main 398 ±40 (level with it); its main exploiters won 61% of their checks against it in the last 3 generations, 58% in the 3 before (no fall beyond noise); the latest exploited it
police: best main of the last 3 generations rated 690 ±50, best older main 702 ±44 (level with it); its main exploiters won 22% of their checks against it in the last 3 generations, 24% in the 3 before (no fall beyond noise)
verdict: stalling: no main of the last 3 generations rates above its older ones, and its main exploiters win no less against it; its main exploiter still exploits it: the main has more to learn than its recipe teaches it
```
When a side has a benchmark (the police: the cheater, which knows where Jack is and never plays in the league), its line ends with the benchmark's rating, e.g. `; the cheater bot, which knows what police can't, rated 1150 ±60`: the ceiling the side's players are measured against.

The verdict judges the mains alone, by what they meet: **too early to tell** (fewer than 6 generations), **still learning** (a side's mains of the last 3 generations rate above its older mains beyond noise, or its main exploiters won less against its main than in the 3 generations before, beyond noise; a tie is not progress) or **stalling**. The fixed pool and the exploiters' own ratings don't decide it ([learning design](learning-design.md), section 6). **A league stops by itself at its first "stalling"**; one with a set `generations` runs that many. The plots beside it:

| File | Question it answers |
|---|---|
| `jack_ratings.png`, `police_ratings.png` | is the side getting stronger, and how close to the best it could play? Each snapshot's rating by its generation, between the best of its pool (the lower line) and its benchmark (the upper line), a star on the deployment pick |
| `jack_strength.png`, `police_strength.png` | is the main getting stronger against a fixed pool (the other side's pool)? |
| `payoff.png` | Jack's win rate for every pair that has met (grey: never met): where the counters and cycles are |

How to read each plot, and the table of what they mean together, is in the learning design, section 6, ["The league: is there still something to learn?"](learning-design.md#the-league-is-there-still-something-to-learn).

**The runs' diagnoses:** `make league-diagnostics GAME=whitechapel` (`ARGS="--name fast4"` for another league than the file's; for srv's league, after `make remote-pull`) writes `report/runs.txt`: for every finished training run, its first and last evaluation (from its own record), its entropy, critic loss and training returns early against late (from TensorBoard), and the probes `moved`, `critic`, `rewards` and `kinds` on its last evaluation's traced games: how far it moved its policy from its start (the share of its positions where its likeliest move changed, and the KL), how much of its returns its critic explains, the outcome and shaping parts of its rewards, its decisions of each kind per game. Each probe's result is kept beside the run's trace, so a run is probed once and the command can be run on a league that's running. How each number is made and what it points to is [Reading a league](diagnostics.md).

**3. TensorBoard:** the same plots after every generation (Images tab, `progress/…`, with a slider through the generations) and the scalars behind them (Scalars tab: `strength/<side>_main`, `main/<side>_rating`, `main/<side>_worst_case`, `train/<side>_<role>_rate`, …).
- **The training machine's:** `make remote-league GAME=whitechapel` starts it on srv's LAN address: http://192.168.10.72:6006. From outside the LAN, `make tunnel`, then http://localhost:6007.
- **Your machine's:** `make tensorboard` (http://localhost:6006), `make tensorboard-stop`. Its records are in `training/logs/tb/`: one folder per training run, one per league (`league-<name>`).

**4. The log:** `training/leagues/<name>/league.log`, e.g. `ssh srv tail -f whitechapel/training/leagues/<name>/league.log`. Each run logs its win rate at its start and end:
```
[g7 jack main]       0 decisions  win rate 31%
[g7 jack main] 150,000 decisions  win rate 45%
```
That difference is the run's **gain**. Two 100-game evaluations differ by up to about ±14 points by chance, so look at gains over several runs: steadily above that, the runs learn; around 0, they're too short; losses run after run, training undoes something (learning design, section 6, ["A run: did its training help?"](learning-design.md#a-run-did-its-training-help)).

**Any win rate** over n games is uncertain by about ±1/√n: ±20% over 20 games, ±10% over 100, ±5% over 400. Differences inside that band mean nothing.

## 7. Taking the result

1. **The picks:** `make remote-best GAME=whitechapel` writes each side's deployment pick to the league's `deploy/` on the training machine and copies it here, into `training/leagues/<name>/deploy/`. The picks are valid at any time, so this works while the league runs.
2. **Everything else** (all runs, studies, logs; large): `make remote-pull`.
3. **Watch the picks play:** `make play ARGS="--jack training/leagues/<name>/deploy/jack.pt --police training/leagues/<name>/deploy/police.pt"`, or set `jack` and `police` in `packages/ui/config/play.toml`. With `mode = "police"` or `"jack"`, the pick suggests moves at a physical board.
4. **Compare leagues:** a run config with a budget of 0 evaluates one pick against others and trains nothing: `side = "jack"`, `[jack] start` one league's deploy pick, `eval-opponents` the other leagues' police picks (`"training/leagues/fast3/deploy/police.pt:1"`, ...), `eval-games`, and `[jack.ppo] budget = 0`; then `make train CONFIG=<file>`. Its log and TensorBoard give the win rate against each (`eval/<label>/win_rate`). Compare leagues trained from the same bases for the same number of generations (learning design, section 7).

## 8. A study: which setting to train with

Separate from leagues by hand: a game's study tries settings in run jobs of one length, each measured on the benchmark, before a league commits to one. Starting one is in the [how-to](howto.md#start-a-study); its queue and runner are in [the queue](queue.md).

- **On srv,** `envs = 3` in the run configs and a runner with `--parallel 1`: a 128-wide police learner with 6 workers peaked at 10.9 GB. A warm-up before a run is a job of its own, the run waiting for it: most of an hour for a 128-wide police.
- **Its result:** `make study-report ARGS="--game whitechapel"` on srv (every job's agents with their benchmark scores, and a plot), `make remote-queue ARGS="--game whitechapel list"`, and `training/research/whitechapel/` and the benchmark's log `training/benchmarks/whitechapel/` (`make remote-pull` copies them back). A kept shape goes into a new league: its agent as the side's `base`, or `base = "new"` with the shape under `[<side>.actor]`; a shaper as `[<side>.rewards] shaper`.

## 9. Pitfalls

- **A league keeps the base it started with.** Its copy in `base/<side>.pt` is made once; a `base` changed later changes nothing for a running league. A new base needs a new league name.
- **A league's name is its identity.** The same name resumes the league with the settings the file has now; a new name starts from nothing. Don't reuse a name for a different league.
- **Don't `make remote-push` while a league runs there.** Stop it, push, then `make remote-league GAME=whitechapel`.
- **One league or runner at a time on srv,** a league with `envs = 3`, a runner with `--parallel 1` over runs with `envs = 3` (a 128-wide police learner with 6 workers peaks at 10.9 GB).
- **Imports must exist on the machine that runs the league,** at the paths `league.toml` names (relative to the repository's root, where the commands run).
- **`new` needs a game a new network can learn in:** a network with random weights doesn't learn against strong opponents, so a side whose pool is strong starts from a warm-up's network or an earlier league's pick instead (learning design, section 9).
- **Compare at equal experience:** two leagues are compared from the same bases, each run until it stalls (each pushed to its limit) or both for the same `generations`, not after the same time.

## 10. Training in Docker (a GPU machine)

A cloud GPU machine takes only Docker images. One file, `Dockerfile`, makes them, with the same locked dependencies as everywhere else.
- `make docker-train TORCH=gpu` (or `TORCH=cpu`) builds the training image. Its entry point is the training commands, so `docker run --gpus all whitechapel-train:gpu league GAME=whitechapel` does what `make league GAME=whitechapel` does, with `research/` mounted at `/app/research`.
- The result folders (leagues, logs, checkpoints of runs by hand, warm-ups among them) are volumes at their usual places, so a league's records stay valid when copied back. TensorBoard listens on port 6006.
- Imports are checkpoints in those folders, e.g. an earlier league's picks under `training/leagues/<name>/deploy/`.
- **Here, in the CPU image:** `make docker-run ARGS="league GAME=whitechapel"` (settings from `research/`, results in `training/`, owned by you; `TB_PORT` in `.env` if 6006 is taken).
- A learner trains on the GPU whenever the machine has one, and on the CPU otherwise; each run's log says which (`the learner trains on cuda`). The games and the opponents stay on the CPU, so more cores still help.

## 11. Commands at a glance

| Task | Command |
|---|---|
| Every task | `make help` |
| Copy the code to the training machine / install there | `make remote-push`, `make remote-setup` |
| Make a base by a warm-up | `make train CONFIG=research/whitechapel/warm-up.toml` |
| Start or resume the league there / stop it | `make remote-league GAME=whitechapel`, `make remote-stop` |
| Watch it live | `ssh -t srv tmux attach -t league` |
| Standings | `make remote-status GAME=whitechapel` |
| Progress plots and verdict | `make remote-report GAME=whitechapel` |
| TensorBoard there, through a tunnel | `make tunnel` → http://localhost:6007 |
| The deployment picks | `make remote-best GAME=whitechapel` |
| Everything back | `make remote-pull` |
| Another league than `league.toml`'s | add `ARGS="--name <league>"` |
| Watch picks play | `make play ARGS="--jack <jack.pt> --police <police.pt>"` |
| Compare leagues | `make train CONFIG=<budget-0 run config>` (section 7) |
| One run by hand, another file's | `make train CONFIG=<run config>` |
| A study's jobs there | `make remote-queue ARGS="--game <game> add <config>"`, then `make remote-runner ARGS="--game <game>"` |
| A study's board / its progress | `make remote-queue ARGS="--game <game> list"`, `make study-report ARGS="--game <game>"` (where it runs) |
| How far an agent is from perfect play (yours alone, never the research agent's) | `make oracle ARGS="--game <game> <agent>"`, for a game with an oracle (Connect Four's `solver`); appended to `training/oracles/<game>/measurements.txt` |
