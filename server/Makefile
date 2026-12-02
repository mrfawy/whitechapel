# Server-side tasks. Run from server/ (or via the top-level Makefile).
SHELL := bash
.SHELLFLAGS := -o pipefail -c

# A knob left empty passes nothing: the command's own default applies (the
# Python code is the one source of defaults; each command's --help lists them).
# $(call opt,--flag,$(KNOB)): the flag and its value, only when the knob is set.
opt = $(if $(strip $(2)),$(1) $(strip $(2)))

# training knobs (one training run by hand, doc/rl-review.md R6.1):
#   make train SIDE=jack OPPONENT=heuristic EPISODE=night PASS_AT=0.78
#   make train SIDE=police OPPONENT=random METRIC=arrest
#   uv run --group train python -m training.train --help
SIDE ?=  # the learner: jack or police
OPPONENT ?=  # the other side: a policy name or a checkpoint .pt
EPISODE ?=  # night or game
METRIC ?=  # win (the learner's win rate) or arrest (arrest rate)
TARGET ?=  # required gain over a random learner
PASS_AT ?=  # an absolute rate to reach instead of TARGET
DECISIONS ?=  # the budget, in learner decisions
EPOCH ?=  # decisions between evaluations
ENVS ?=  # worker processes per training run (also the curriculum's and the league's)
EVAL ?=  # games per evaluation
FIXED_SEED ?=  # set to replay one fixed game every episode (pipeline check)
INIT ?=  # start from this checkpoint (e.g. a warm-up stage's network)
JACK_DISTANCE ?=  # weight of Jack's distance shaping
NET ?=  # mlp, gnn or gat; also the network a curriculum starts with (a league's base networks are its result)
LAYERS ?=  # graph networks' message-passing layers (0 = the per-node head)
HIDDEN ?=  # network width

# league knobs: make league GENERATIONS=2 BUDGET=20000 (doc/rl-review.md R6.3)
# the league's name: its data is in training/leagues/<name>/ (a knob with a value has its
# comment above it: one on the same line would add trailing spaces to the value)
LEAGUE ?= default
GENERATIONS ?=  # how many to run (none: run forever; resumes where it stopped)
BUDGET ?=  # decisions per exploiter's run
MAIN_BUDGET ?=  # decisions per main's run
IMPORTS ?=  # checkpoints that join a new league's population (space-separated)
LEAGUE_ARGS ?=  # any other league options, e.g. --no-exploiters (see --help)
CURRICULUM ?=  # train both sides up this curriculum first (training/curricula/<name>/) and start the mains from it
# whose network a curriculum makes: jack, police or both (a side may have its own shape)
SIDE ?=
EVAL_GAMES ?=  # games per evaluation match


TB_PORT ?= 6006
# 0.0.0.0: reachable from other machines on the LAN
TB_HOST ?= localhost
LOGS := training/logs
TB_LOGDIR := $(LOGS)/tb
TB_URL := http://localhost:$(TB_PORT)

.PHONY: help sync sync-train test test-fast lint format tensorboard tensorboard-stop train league league-status league-report league-tmux league-attach league-stop league-best curriculum showdown play

help: ## Show this help
	@grep -hE '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

sync: ## Install the game server dependencies
	uv sync --group server

sync-train: ## Install the training dependencies (CPU torch, Tianshou, TensorBoard)
	uv sync --group train

test: ## Run the tests (with every group they need: training, the pygame board, the web server)
	uv run --group train --group ui --group server pytest -q

test-fast: ## The tests without the slow statistical ones (marked slow)
	uv run --group train --group ui --group server pytest -q -m "not slow"

lint: ## Check the code: ruff (lint and format) and pyright; run before pushing
	uv run --group lint ruff check .
	uv run --group lint ruff format --check .
	uv run --group train --group ui --group server --group lint pyright

format: ## Apply ruff's fixes and formatting
	uv run --group lint ruff check --fix .
	uv run --group lint ruff format .

tensorboard: ## Start TensorBoard in the background (does nothing if it is already up)
	@mkdir -p $(TB_LOGDIR)
	@if curl -sf -o /dev/null $(TB_URL); then \
		echo "TensorBoard already running: $(TB_URL)"; \
	else \
		nohup uv run --group train tensorboard --logdir $(TB_LOGDIR) --port $(TB_PORT) --host $(TB_HOST) \
			> $(LOGS)/tensorboard.log 2>&1 & echo $$! > $(LOGS)/tensorboard.pid; \
		for i in $$(seq 60); do curl -sf -o /dev/null $(TB_URL) && break; sleep 1; done; \
		curl -sf -o /dev/null $(TB_URL) \
			&& echo "TensorBoard: $(TB_URL)" \
			|| { echo "TensorBoard did not start, see $(LOGS)/tensorboard.log"; exit 1; }; \
	fi

tensorboard-stop: ## Stop the background TensorBoard
	@-pkill -f "tensorboard --logdir $(TB_LOGDIR)"; echo "TensorBoard stopped"

train: tensorboard ## Train one side against a frozen opponent (watch it in TensorBoard); see the knobs above
	PYTHONHASHSEED=0 uv run --group train python -u -m training.train \
		$(call opt,--side,$(SIDE)) $(call opt,--opponent,$(OPPONENT)) $(call opt,--episode,$(EPISODE)) \
		$(call opt,--metric,$(METRIC)) $(call opt,--target,$(TARGET)) $(call opt,--pass-at,$(PASS_AT)) \
		$(call opt,--decisions,$(DECISIONS)) $(call opt,--epoch,$(EPOCH)) \
		$(call opt,--eval-episodes,$(EVAL)) $(call opt,--fixed-seed,$(FIXED_SEED)) $(call opt,--init,$(INIT)) \
		$(call opt,--jack-distance,$(JACK_DISTANCE)) $(call opt,--net,$(NET)) $(call opt,--layers,$(LAYERS)) \
		$(call opt,--hidden,$(HIDDEN)) 2>&1 | tee $(LOGS)/train.log

curriculum: ## The warm-up: Jack's, then the police's network copies its sensible bot or its IMPORTS (CURRICULUM=<name>; a side already done is kept)
	@test -n "$(CURRICULUM)" || { echo "set CURRICULUM=<name>"; exit 1; }
	PYTHONHASHSEED=0 uv run --group train python -u -m training.curriculum --name $(CURRICULUM) \
		$(call opt,--net,$(NET)) $(call opt,--layers,$(LAYERS)) $(call opt,--hidden,$(HIDDEN)) \
		$(call opt,--side,$(SIDE)) $(call opt,--imports,$(IMPORTS)) \
		2>&1 | tee -a $(LOGS)/curriculum-$(CURRICULUM).log

league: tensorboard ## Run the self-play league (forever by default; resumes after a crash); CURRICULUM's networks are its base networks
	$(if $(strip $(CURRICULUM)),$(MAKE) curriculum CURRICULUM=$(CURRICULUM) NET=$(NET) \
		LAYERS=$(LAYERS) HIDDEN=$(HIDDEN) IMPORTS='$(IMPORTS)')
	PYTHONHASHSEED=0 uv run --group train python -u -m training.league --name $(LEAGUE) \
		$(call opt,--generations,$(GENERATIONS)) $(call opt,--envs,$(ENVS)) $(call opt,--budget,$(BUDGET)) \
		$(call opt,--main-budget,$(MAIN_BUDGET)) $(call opt,--eval-games,$(EVAL_GAMES)) $(call opt,--imports,$(IMPORTS)) \
		$(call opt,--curriculum,$(CURRICULUM)) $(LEAGUE_ARGS) \
		2>&1 | tee -a $(LOGS)/league-$(LEAGUE).log

league-tmux: ## Run the league in a detached tmux session (survives logout); same knobs as league
	@if tmux has-session -t league-$(LEAGUE) 2>/dev/null; then \
		echo "already running: make league-attach LEAGUE=$(LEAGUE)"; \
	else \
		tmux new-session -d -s league-$(LEAGUE) "PATH='$$PATH' make -C $(CURDIR) league LEAGUE=$(LEAGUE) \
			$(if $(strip $(GENERATIONS)),GENERATIONS=$(GENERATIONS)) $(if $(strip $(ENVS)),ENVS=$(ENVS)) \
			$(if $(strip $(BUDGET)),BUDGET=$(BUDGET)) $(if $(strip $(MAIN_BUDGET)),MAIN_BUDGET=$(MAIN_BUDGET)) \
			$(if $(strip $(EVAL_GAMES)),EVAL_GAMES=$(EVAL_GAMES)) \
			$(if $(strip $(IMPORTS)),IMPORTS='$(IMPORTS)') $(if $(strip $(LEAGUE_ARGS)),LEAGUE_ARGS='$(LEAGUE_ARGS)') \
			$(if $(strip $(CURRICULUM)),CURRICULUM=$(CURRICULUM)) $(if $(strip $(NET)),NET=$(NET)) \
			$(if $(strip $(LAYERS)),LAYERS=$(LAYERS)) $(if $(strip $(HIDDEN)),HIDDEN=$(HIDDEN)) \
			TB_HOST=$(TB_HOST)"; \
		echo "league $(LEAGUE) running in tmux session league-$(LEAGUE): make league-attach (detach: Ctrl-b d)"; \
	fi

league-attach: ## Attach to the league's tmux session (detach again with Ctrl-b d)
	tmux attach -t league-$(LEAGUE)

# Ctrl-C reaches the whole foreground job (make, uv, the league and its workers);
# killing the session alone leaves them running. [.] keeps pkill from matching itself.
league-stop: ## Stop the league in its tmux session (Ctrl-C); make league / league-tmux resumes it later
	@if tmux has-session -t league-$(LEAGUE) 2>/dev/null; then \
		tmux send-keys -t league-$(LEAGUE) C-c; \
		for i in $$(seq 30); do tmux has-session -t league-$(LEAGUE) 2>/dev/null || break; sleep 1; done; \
		tmux kill-session -t league-$(LEAGUE) 2>/dev/null; \
	fi; \
	pkill -f "training[.]league --name $(LEAGUE) " 2>/dev/null; \
	echo "league $(LEAGUE) stopped"

league-best: ## Copy each side's deployment pick to training/leagues/<LEAGUE>/deploy/ (jack.pt, police.pt, pick.txt)
	@uv run --group train python -m training.league --name $(LEAGUE) --best

league-status: ## The league's players and ratings, best first
	@uv run --group train python -m training.league --name $(LEAGUE) --status

league-report: ## The league's progress plots as PNGs in training/leagues/<LEAGUE>/report/, and a verdict: still learning or stalling
	@uv run --group train python -m training.league --name $(LEAGUE) --report

# play knobs: make play JACK=training/checkpoints/<run>/best.pt NIGHT=1 SEED=3
#             make play MODE=police SUGGEST=training/leagues/fast1/deploy/police.pt
# watch (JACK vs POLICE) | police (you play the police at a board) | jack (you play Jack)
MODE ?= watch
SUGGEST ?=  # assist modes: the policy that suggests your moves (a bot name or a checkpoint .pt)
JACK ?=  # watch: Jack's policy, a bot name or a checkpoint .pt
POLICE ?=  # watch: the police policy
SEED ?=  # the game's seed (watch: drawn and printed when not set)
NIGHT ?=  # watch: set to 1 to stop after night 1 (as in stage 0)
DELAY ?=  # watch: seconds between moves
GREEDY ?=  # watch: set to 1, trained policies always take their most likely action

# showdown knobs: make showdown LEAGUES="mx2 gat1" GAMES=400
LEAGUES ?=
GAMES ?=  # games per pair

showdown: ## Every league's deployment Jack against every league's deployment police (LEAGUES GAMES)
	@test -n "$(LEAGUES)" || { echo 'set LEAGUES="<league> <league>"'; exit 1; }
	uv run --group train python -u -m training.showdown --leagues $(LEAGUES) $(call opt,--games,$(GAMES))

play: ## The pygame client: watch a game (bots or checkpoints), or assist the police / Jack at a physical board; see the knobs above
	uv run --group train --group ui python -m ui.client --mode $(MODE) \
		$(if $(filter watch,$(MODE)),$(call opt,--jack,$(JACK)) $(call opt,--police,$(POLICE)) \
			$(call opt,--delay,$(DELAY)) $(if $(strip $(NIGHT)),--single-night) $(if $(strip $(GREEDY)),--greedy)) \
		$(if $(filter police,$(MODE)),$(call opt,--police,$(SUGGEST))) \
		$(if $(filter jack,$(MODE)),$(call opt,--jack,$(SUGGEST))) \
		$(call opt,--seed,$(SEED))
