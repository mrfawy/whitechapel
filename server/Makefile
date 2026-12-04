# Server-side tasks: make -C server <task>, or make <task> at the top level.
# The training and play commands read their settings from config/<command>.toml;
# ARGS adds flags for one run (make league ARGS="--envs 2", ARGS=--help lists them).
# This machine's settings (TensorBoard's port and host) are in ../.env.
-include ../.env
export TB_PORT TB_HOST

TRAIN := uv run --group train python
RUN := PYTHONHASHSEED=0 $(TRAIN) -u -m
ALL_GROUPS := --group train --group ui --group server

.PHONY: help sync sync-train test test-fast lint format tensorboard tensorboard-stop train \
	league warmup league-tmux league-attach league-stop league-status league-report league-best showdown play \
	experiment experiment-tmux experiment-stop experiment-report

help: ## Show this help
	@grep -hE '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

sync: ## Install the game server's dependencies
	uv sync --group server

sync-train: ## Install the training dependencies (CPU torch, Tianshou, TensorBoard)
	uv sync --group train

test: ## Run the tests
	uv run $(ALL_GROUPS) pytest -q

test-fast: ## The tests without the slow statistical ones
	uv run $(ALL_GROUPS) pytest -q -m "not slow"

lint: ## Check the code (ruff and pyright); run before pushing
	uv run --group lint ruff check .
	uv run --group lint ruff format --check .
	uv run $(ALL_GROUPS) --group lint pyright

format: ## Apply ruff's fixes and formatting
	uv run --group lint ruff check --fix .
	uv run --group lint ruff format .

tensorboard: ## Start TensorBoard in the background (port TB_PORT, 6006 unless set)
	@$(TRAIN) -m tasks.tensorboard start

tensorboard-stop: ## Stop the background TensorBoard
	@$(TRAIN) -m tasks.tensorboard stop

train: tensorboard ## One side against a frozen opponent (config/train.toml)
	$(RUN) training.train --config config/train.toml $(ARGS)

league: tensorboard ## The warm-up if it isn't made, then the league (config/league.toml); resumes where it stopped
	$(RUN) training.league --config config/league.toml $(ARGS)

warmup: ## Only the league's warm-up (config/league.toml)
	$(RUN) training.league --config config/league.toml --warm-up $(ARGS)

league-tmux: tensorboard ## The league in a detached tmux session, which survives logout
	@$(TRAIN) -m tasks.tmux_session start league make league ARGS="$(ARGS)"

league-attach: ## Watch the league's tmux session (detach: Ctrl-b d)
	tmux attach -t league

league-stop: ## Stop the league (make league or league-tmux resumes it)
	@$(TRAIN) -m tasks.tmux_session stop league

experiment: tensorboard ## Which architectures to play: warm-ups, rounds of training, a payoff matrix (config/experiment.toml)
	$(RUN) training.experiment --config config/experiment.toml $(ARGS)

experiment-tmux: tensorboard ## The experiment in a detached tmux session, which survives logout
	@$(TRAIN) -m tasks.tmux_session start experiment make experiment ARGS="$(ARGS)"

experiment-stop: ## Stop the experiment (make experiment or experiment-tmux resumes it)
	@$(TRAIN) -m tasks.tmux_session stop experiment

experiment-report: ## The experiment's report so far (also training/experiments/<name>/report.txt)
	@$(TRAIN) -m training.experiment --config config/experiment.toml --report $(ARGS)

league-status: ## The league's players and ratings, best first
	@$(TRAIN) -m training.league --config config/league.toml --status $(ARGS)

league-report: ## The league's progress plots (training/leagues/<name>/report/) and a verdict: learning or stalling
	@$(TRAIN) -m training.league --config config/league.toml --report $(ARGS)

league-best: ## Each side's deployment pick to training/leagues/<name>/deploy/
	@$(TRAIN) -m training.league --config config/league.toml --best $(ARGS)

showdown: ## The leagues' deployment picks against each other (config/showdown.toml)
	$(TRAIN) -u -m training.showdown --config config/showdown.toml $(ARGS)

play: ## Watch a game on the pygame board, or get suggestions at a physical board (config/play.toml)
	uv run --group train --group ui python -m ui.client --config config/play.toml $(ARGS)
