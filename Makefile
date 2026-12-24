# The project's tasks, run from the repository's root; make help lists them.
# The training and play commands read their settings from their package's config/<command>.toml;
# ARGS adds flags for one run (make league ARGS="--envs 2", ARGS=--help lists them).
# What they produce goes to training/ (doc/training-manual.md, section 1). This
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

.PHONY: help setup sync test test-fast test-env lint format run-server run-client play \
	tensorboard tensorboard-stop train league warmup warmup-tmux league-tmux league-attach league-stop league-diagnostics \
	league-status league-report league-best showdown network-select shaper-select \
	docker-up docker-server docker-train docker-run \
	remote-push remote-setup remote-warmup remote-league remote-status remote-stop remote-report remote-best remote-pull tunnel \
	remote-network-select remote-shaper-select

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

# core, the game and the toy game, each workspace member with only its own dependencies (no
# torch, no trainer), on Python PY (CI runs it on every version they support): the toy brings
# core, whose tests play it
test-env: ## The game and core alone, without torch or the trainer (PY=3.13 for another Python)
	uv run --isolated --package whitechapel-toy --python $(PY) --with pytest \
		pytest -q -p no:cacheprovider packages/core/tests packages/toy/tests
	uv run --isolated --package whitechapel-env --python $(PY) --with pytest \
		pytest -q -p no:cacheprovider packages/env/tests

# xenon: no function above cyclomatic complexity 10 (radon's rank B), counting every
# decision but assert (doc/guidelines.md, Readability); the Python of pytest's testpaths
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

play: ## Watch a game on the pygame board, or get suggestions at a physical board (packages/ui/config/play.toml)
	$(TRAIN) -m whitechapel.ui.client --config packages/ui/config/play.toml $(ARGS)

tensorboard: ## Start TensorBoard in the background (port TB_PORT, 6006 unless set)
	@$(TRAIN) -m whitechapel.train.tasks.tensorboard start

tensorboard-stop: ## Stop the background TensorBoard
	@$(TRAIN) -m whitechapel.train.tasks.tensorboard stop

train: tensorboard ## One training run: a side's network by an objective, ppo or imitate (packages/train/config/train.toml)
	$(RUN) whitechapel.train.train --config packages/train/config/train.toml $(ARGS)

league: tensorboard ## The whole league (packages/train/config/league.toml): its warm-up if it isn't made, then its generations; resumes where it stopped
	$(RUN) whitechapel.train.league --config packages/train/config/league.toml $(ARGS)

warmup: ## Only the league's warm-up (packages/train/config/league.toml); its log: training/curricula/<curriculum>/warm-up.log
	$(RUN) whitechapel.train.league --config packages/train/config/league.toml --warm-up $(ARGS)

warmup-tmux: ## The league's warm-up alone, in a detached tmux session (warmup), which survives logout
	@$(TRAIN) -m whitechapel.train.tasks.tmux_session start warmup make warmup ARGS="$(ARGS)"

league-tmux: tensorboard ## The league in a detached tmux session, which survives logout
	@$(TRAIN) -m whitechapel.train.tasks.tmux_session start league make league ARGS="$(ARGS)"

league-attach: ## Watch the league's tmux session (detach: Ctrl-b d)
	tmux attach -t league

league-diagnostics: ## Diagnose every finished training run of the league (each once): training/leagues/<name>/report/runs.txt (after make remote-pull, for srv's league)
	$(RUN) whitechapel.train.league --config packages/train/config/league.toml --diagnose $(ARGS)

league-stop: ## Stop the league (make league or league-tmux resumes it)
	@$(TRAIN) -m whitechapel.train.tasks.tmux_session stop league

network-select: tensorboard ## Which networks to play (packages/train/config/network_select.toml); resumes; ARGS=--report prints its report
	$(RUN) whitechapel.train.network_select --config packages/train/config/network_select.toml $(ARGS)

shaper-select: tensorboard ## Which reward shaper teaches a side best (packages/train/config/shaper_select.toml); resumes; ARGS=--report prints its report
	$(RUN) whitechapel.train.shaper_select --config packages/train/config/shaper_select.toml $(ARGS)

league-status: ## The league's players and ratings, best first
	@$(TRAIN) -m whitechapel.train.league --config packages/train/config/league.toml --status $(ARGS)

league-report: ## The league's progress plots (training/leagues/<name>/report/) and a verdict: learning or stalling
	@$(TRAIN) -m whitechapel.train.league --config packages/train/config/league.toml --report $(ARGS)

league-best: ## Each side's deployment pick to training/leagues/<name>/deploy/
	@$(TRAIN) -m whitechapel.train.league --config packages/train/config/league.toml --best $(ARGS)

showdown: ## The leagues' deployment picks against each other (packages/train/config/showdown.toml)
	$(RUN) whitechapel.train.showdown --config packages/train/config/showdown.toml $(ARGS)

# Docker (Dockerfile): the game server, and training with CUDA (TORCH=gpu) or CPU torch
docker-up: ## The whole game (server and client) with docker compose
	docker compose up --build

docker-server: ## Build the game server's image
	docker build --target server -t $(IMAGE)-server .

docker-train: ## Build the training image (TORCH=gpu or cpu)
	docker build --target train --build-arg TORCH=$(TORCH) -t $(IMAGE)-train:$(TORCH) .

docker-run: ## A task in the CPU training image (make docker-run ARGS=league); results in training/
	HOST_UID=$$(id -u) HOST_GID=$$(id -g) docker compose run --rm --service-ports train $(ARGS)

# The training machine (doc/training-manual.md, section 2): code goes there with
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

remote-push: ## Copy the code to the training machine (not while a league runs there)
	rsync -az --delete $(PUSH_EXCLUDES) ./ $(REMOTE):$(REMOTE_DIR)/

remote-setup: ## Install the packages there
	$(call on-remote,sync)

remote-league: ## Copy packages/train/config/ there, then start (or resume) its league in tmux; TensorBoard on its LAN address
	rsync -az packages/train/config/ $(REMOTE):$(REMOTE_DIR)/packages/train/config/
	$(call on-remote,league-tmux TB_HOST=0.0.0.0)

remote-status: ## The league's standings there
	@$(call on-remote,league-status)

remote-warmup: ## Copy packages/train/config/ there, then make the league's warm-up alone there in tmux session warmup (a heavy warm-up: its memory is gone before the league starts)
	rsync -az packages/train/config/ $(REMOTE):$(REMOTE_DIR)/packages/train/config/
	$(call on-remote,warmup-tmux)

remote-stop: ## Stop the league there (remote-league resumes it)
	$(call on-remote,league-stop)

remote-report: ## The league's progress plots there, copied to training/leagues/<name>/report/
	$(call on-remote,league-report)
	$(PULL_LOOKS)

remote-best: ## The league's deployment picks there, copied to training/leagues/<name>/deploy/
	$(call on-remote,league-best)
	$(PULL_LOOKS)

remote-network-select: ## Copy packages/train/config/ there, then run (or resume) make network-select there in tmux session network-select
	rsync -az packages/train/config/ $(REMOTE):$(REMOTE_DIR)/packages/train/config/
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && \
		$(TRAIN) -m whitechapel.train.tasks.tmux_session start network-select make network-select TB_HOST=0.0.0.0'

remote-shaper-select: ## Copy packages/train/config/ there, then run (or resume) make shaper-select there in tmux session shaper-select
	rsync -az packages/train/config/ $(REMOTE):$(REMOTE_DIR)/packages/train/config/
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && \
		$(TRAIN) -m whitechapel.train.tasks.tmux_session start shaper-select make shaper-select TB_HOST=0.0.0.0'

remote-pull: ## Copy every training result back: whole league folders, warm-ups, network and shaper selections, runs by hand, logs
	mkdir -p training
	ssh $(REMOTE) 'mkdir -p $(REMOTE_DIR)/training/shaper_selections'  # there before the first selection is
	rsync -az $(TRAINING)/leagues $(TRAINING)/curricula $(TRAINING)/network_selections $(TRAINING)/shaper_selections \
		$(TRAINING)/checkpoints $(TRAINING)/logs training/

tunnel: ## The training machine's TensorBoard at http://localhost:TUNNEL_PORT (Ctrl-C closes it)
	@echo "TensorBoard of $(REMOTE): http://localhost:$(TUNNEL_PORT)"
	ssh -N -L $(TUNNEL_PORT):localhost:6006 $(REMOTE)
