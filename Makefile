# The project's tasks, run from the repository's root; make help lists them.
# The training and play commands read their settings from their package's config/<command>.toml;
# ARGS adds flags for one run (make league ARGS="--envs 2", ARGS=--help lists them).
# What they produce goes to training/. This
# machine's settings (the training machine, TensorBoard's port and host) are in
# .env (see .env.example).
-include .env
export TB_PORT TB_HOST
REMOTE ?= srv
REMOTE_DIR ?= whitechapel
TUNNEL_PORT ?= 6007
TORCH ?= gpu
IMAGE ?= whitechapel
# make test-env: the Python version to test on
PY ?= 3.11

# every workspace package installed (uv sync --all-packages), CPU torch by default
UV := uv run --all-packages
TRAIN := $(UV) python
RUN := PYTHONHASHSEED=0 $(TRAIN) -u -m

.PHONY: help setup sync test test-fast test-env lint format run-server run-client play connect-four traces replay probe \
	tensorboard tensorboard-stop train league league-tmux league-attach league-stop league-diagnostics \
	league-status league-report league-best queue runner benchmark study-report \
	docker-up docker-server docker-train docker-run \
	remote-push remote-setup remote-league remote-status remote-stop remote-report remote-best remote-pull tunnel \
	remote-queue remote-runner

help: ## Show this help
	@grep -hE '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup: sync ## Install every Python package and the React client's dependencies
	cd packages/web && npm install

sync: ## Install every workspace package and the dev tools (CPU torch)
	uv sync --all-packages

test: ## Run the tests
	$(UV) pytest -q

test-fast: ## The tests without the slow statistical ones
	$(UV) pytest -q -m "not slow"

# core, the games, the toy games and telemetry, each workspace member with only its own dependencies
# (no torch, no trainer), on Python PY (CI runs it on every version they support): the toy brings
# core, whose tests play it, and is added to telemetry's, whose tests play it too; Connect Four
# without its networks extra
test-env: ## The games, core and telemetry alone, without torch or the trainer (PY=3.13 for another Python)
	uv run --isolated --package toy-chase --python $(PY) --with pytest \
		pytest -q -p no:cacheprovider packages/core/tests packages/toy/tests
	uv run --isolated --package thoth-telemetry --python $(PY) --with pytest --with-editable packages/toy \
		pytest -q -p no:cacheprovider packages/telemetry/tests
	uv run --isolated --package whitechapel-env --python $(PY) --with pytest \
		pytest -q -p no:cacheprovider packages/env/tests
	uv run --isolated --package connect-four --python $(PY) --with pytest \
		pytest -q -p no:cacheprovider packages/connectfour/tests

# xenon: no function above cyclomatic complexity 10 (radon's rank B), counting every
# decision but assert; the Python of pytest's testpaths
lint: ## Check the code (ruff, pyright and xenon); run before pushing
	$(UV) --group lint ruff check .
	$(UV) --group lint ruff format --check .
	$(UV) --group lint pyright
	$(UV) --group lint xenon --no-assert --max-absolute B packages/*/src packages/*/tests tests

format: ## Apply ruff's fixes and formatting
	$(UV) --group lint ruff check --fix .
	$(UV) --group lint ruff format .

run-server: ## The game server, on port 5000
	$(UV) gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 100 'whitechapel.api.app:createApp()'

run-client: ## The React client, on port 3000
	cd packages/web && npm run start

play: ## Watch a game on the pygame board, or get suggestions at a physical board (packages/ui/config/play.toml); a watched game ends as a trace in training/play/traces/ (ARGS=--no-record: not)
	$(TRAIN) -m whitechapel.ui.client --config packages/ui/config/play.toml $(ARGS)

connect-four: ## Connect Four on PettingZoo's board: watch two players, ARGS="--replay <trace> --game <n>", or ARGS="--play red --yellow <spec>" (ARGS=--help)
	$(TRAIN) -m connectfour.viewer $(ARGS)

# a run's traces: what they hold, and a traced game on the board; GAME only when set
traces: ## What traces hold: TRACE=<folder> a line per trace, TRACE=<trace> its games, GAME=<n> a game's decisions (no TRACE: the usage)
	@$(UV) traces $(TRACE) $(if $(GAME),--game $(GAME)) $(ARGS)

replay: ## Watch a traced game again on the board: TRACE=<trace> GAME=<n> (packages/ui/config/play.toml)
	$(TRAIN) -m whitechapel.ui.client --config packages/ui/config/play.toml \
		$(if $(TRACE),--replay $(TRACE),$(error make replay needs TRACE=<trace> GAME=<n>)) $(if $(GAME),--game $(GAME)) $(ARGS)

# a probe over traces, run by hand: its results go beside the traces
probe: ## A probe over traces: PROBE=<name> TRACE=<folder or trace>, or CONFIG=<file> TRACE=<path> for its [probes]; ARGS="--players heuristic" (nothing: the usage)
	@$(UV) probe $(if $(CONFIG),--config $(CONFIG)) $(PROBE) $(TRACE) $(ARGS)

tensorboard: ## Start TensorBoard in the background (port TB_PORT, 6006 unless set)
	@$(TRAIN) -m thoth.train.tasks.tensorboard start

tensorboard-stop: ## Stop the background TensorBoard
	@$(TRAIN) -m thoth.train.tasks.tensorboard stop

train: tensorboard ## One training run: a side's network by an objective, ppo or imitate (packages/train/config/train.toml)
	$(RUN) thoth.train.train --config packages/train/config/train.toml $(ARGS)

league: tensorboard ## The whole league (packages/train/config/league.toml): its generations, each side from its base; resumes where it stopped
	$(RUN) thoth.train.league --config packages/train/config/league.toml $(ARGS)

league-tmux: tensorboard ## The league in a detached tmux session, which survives logout
	@$(TRAIN) -m thoth.train.tasks.tmux_session start league make league ARGS="$(ARGS)"

league-attach: ## Watch the league's tmux session (detach: Ctrl-b d)
	tmux attach -t league

league-diagnostics: ## Diagnose every finished training run of the league (each once): training/leagues/<name>/report/runs.txt (after make remote-pull, for srv's league)
	$(RUN) thoth.train.league --config packages/train/config/league.toml --diagnose $(ARGS)

league-stop: ## Stop the league (make league or league-tmux resumes it)
	@$(TRAIN) -m thoth.train.tasks.tmux_session stop league

league-status: ## The league's players and ratings, best first
	@$(TRAIN) -m thoth.train.league --config packages/train/config/league.toml --status $(ARGS)

league-report: ## The league's progress plots (training/leagues/<name>/report/) and a verdict: learning or stalling
	@$(TRAIN) -m thoth.train.league --config packages/train/config/league.toml --report $(ARGS)

league-best: ## Each side's deployment pick to training/leagues/<name>/deploy/
	@$(TRAIN) -m thoth.train.league --config packages/train/config/league.toml --best $(ARGS)

# a game's study (its constraints: packages/research/config/<game>/): its board of jobs
# and the runners that take them; and a game's benchmark. Each names its game, ARGS="--game <game> ..."
queue: ## A study's board: ARGS="--game <game> add <config>... | next <job> | cancel <job> | list | show <job> | clear"
	@$(UV) queue $(ARGS)

runner: tensorboard ## Take a study's jobs as they come (ARGS="--game <game> [--parallel n] [--wait minutes]"): each recorded done or failed
	$(RUN) thoth.research.runner_command $(ARGS)

benchmark: ## A game's benchmark: ARGS="--game <game> <agent>... [--side s]", or propose|promote <agent>...
	$(RUN) thoth.train.benchmark $(ARGS)

study-report: ## A study's progress (training/research/<game>/report/): its jobs' agents on the benchmark, its promotions (ARGS="--game <game>")
	@$(UV) study-report $(ARGS)

# Docker (Dockerfile): the game server, and training with CUDA (TORCH=gpu) or CPU torch
docker-up: ## The whole game (server and client) with docker compose
	docker compose up --build

docker-server: ## Build the game server's image
	docker build --target server -t $(IMAGE)-server .

docker-train: ## Build the training image (TORCH=gpu or cpu)
	docker build --target train --build-arg TORCH=$(TORCH) -t $(IMAGE)-train:$(TORCH) .

docker-run: ## A task in the CPU training image (make docker-run ARGS=league); results in training/
	HOST_UID=$$(id -u) HOST_GID=$$(id -g) docker compose run --rm --service-ports train $(ARGS)

# The training machine: code goes there with
# rsync and results come back with rsync; it needs uv, not git.
# $(call on-remote,<task>): a task of this Makefile, run on the training machine, with ARGS
# (make remote-best ARGS="--name fast1": another league than packages/train/config/league.toml's)
on-remote = ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && make -s -C $(REMOTE_DIR) $(1) ARGS="$(ARGS)"'
TRAINING := $(REMOTE):$(REMOTE_DIR)/training
# code only: what training produces (training/) and the kept networks (models/) stay
# there, and a push never deletes them (rsync --delete leaves excluded paths alone);
# server/training/ holds the results of runs that started in the server/ layout until
# they are moved to training/ there
PUSH_EXCLUDES := --exclude .git --exclude .env --exclude .pytest_cache --exclude .ruff_cache --exclude __pycache__ \
	--exclude /.venv --exclude /training --exclude /models --exclude /server/training --exclude dist \
	--exclude packages/web/node_modules --exclude packages/web/build --exclude research
# each league's deploy/ and report/ folders, not its runs
PULL_LOOKS := rsync -azm --include '*/' --include 'deploy/***' --include 'report/***' --exclude '*' \
	$(TRAINING)/leagues training/

# it writes the commit it sends, which a study's jobs record there (the training machine has no git)
remote-push: ## Copy the code to the training machine (not while a league runs there)
	echo "$$(git rev-parse HEAD)$$(test -z "$$(git status --porcelain)" || echo ' dirty')" > .pushed-commit
	rsync -az --delete $(PUSH_EXCLUDES) ./ $(REMOTE):$(REMOTE_DIR)/

remote-setup: ## Install the packages there
	$(call on-remote,sync)

remote-league: ## Copy packages/train/config/ there, then start (or resume) its league in tmux; TensorBoard on its LAN address
	rsync -az packages/train/config/ $(REMOTE):$(REMOTE_DIR)/packages/train/config/
	$(call on-remote,league-tmux TB_HOST=0.0.0.0)

remote-status: ## The league's standings there
	@$(call on-remote,league-status)

remote-stop: ## Stop the league there (remote-league resumes it)
	$(call on-remote,league-stop)

remote-report: ## The league's progress plots there, copied to training/leagues/<name>/report/
	$(call on-remote,league-report)
	$(PULL_LOOKS)

remote-best: ## The league's deployment picks there, copied to training/leagues/<name>/deploy/
	$(call on-remote,league-best)
	$(PULL_LOOKS)

remote-queue: ## Copy the trainer's and the studies' configs there, then act on a study's queue there (ARGS as make queue's)
	rsync -az packages/train/config/ $(REMOTE):$(REMOTE_DIR)/packages/train/config/
	rsync -az packages/research/config/ $(REMOTE):$(REMOTE_DIR)/packages/research/config/
	@$(call on-remote,queue)

remote-runner: ## Copy the trainer's and the studies' configs there, then start a runner of a study there in tmux session runner (ARGS as make runner's)
	rsync -az packages/train/config/ $(REMOTE):$(REMOTE_DIR)/packages/train/config/
	rsync -az packages/research/config/ $(REMOTE):$(REMOTE_DIR)/packages/research/config/
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && \
		$(TRAIN) -m thoth.train.tasks.tmux_session start runner make runner ARGS="$(ARGS)" TB_HOST=0.0.0.0'

remote-pull: ## Copy every training result back: whole league folders, studies, benchmark logs, runs by hand, logs
	mkdir -p training
	ssh $(REMOTE) 'mkdir -p $(REMOTE_DIR)/training/research $(REMOTE_DIR)/training/benchmarks'  # there before the first study is
	rsync -az $(TRAINING)/leagues $(TRAINING)/research $(TRAINING)/benchmarks \
		$(TRAINING)/checkpoints $(TRAINING)/logs training/

tunnel: ## The training machine's TensorBoard at http://localhost:TUNNEL_PORT (Ctrl-C closes it)
	@echo "TensorBoard of $(REMOTE): http://localhost:$(TUNNEL_PORT)"
	ssh -N -L $(TUNNEL_PORT):localhost:6006 $(REMOTE)
