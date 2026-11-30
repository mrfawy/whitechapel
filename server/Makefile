# Server-side tasks. Run from server/ (or via the top-level Makefile).
SHELL := bash
.SHELLFLAGS := -o pipefail -c

# training knobs (one rung of the ladders, doc/rl-review.md R6.1):
#   make train SIDE=jack OPPONENT=heuristic EPISODE=night PASS_AT=0.78
#   make train SIDE=police OPPONENT=random METRIC=arrest
SIDE ?= jack  # the learner: jack or police
OPPONENT ?= random  # the other side: a policy name or a checkpoint .pt
EPISODE ?= night  # night or game
METRIC ?= win  # win (the learner's win rate) or arrest (arrest rate)
TARGET ?=  # required gain over a random learner (default 0.20)
PASS_AT ?=  # an absolute rate to reach instead of TARGET
DECISIONS ?= 300000
EPOCH ?= 20000
ENVS ?= 7
EVAL ?= 100
FIXED_SEED ?=  # set to replay one fixed game every episode (pipeline check)
INIT ?=  # start from this checkpoint (the previous rung's graduate)
JACK_DISTANCE ?=  # weight of Jack's distance shaping (default: RewardConfig)
NET ?=  # mlp, gnn or gat (default: gnn); also the network a curriculum and a league start new players with
LAYERS ?=  # gnn message-passing layers (default: 2; 0 = the per-node head)
HIDDEN ?=  # network width (default: mlp 256, gnn 64)

# league knobs: make league GENERATIONS=2 BUDGET=20000 (doc/rl-review.md R6.3)
LEAGUE ?= default  # its data is in training/leagues/<name>/
GENERATIONS ?= 0  # 0: run forever (resumes where it stopped)
BUDGET ?=  # decisions per best response (default 50000)
IMPORTS ?=  # checkpoints that join a new league's population (space-separated)
LEAGUE_ARGS ?=  # any other league options, e.g. --start-jack <ckpt> --no-exploiters (see --help)
CURRICULUM ?=  # train both sides up this curriculum first (training/curricula/<name>/) and start the mains from it
EVAL_GAMES ?=  # games per evaluation match (default 20)

# watch knobs: make watch JACK=training/checkpoints/<run>/best.pt NIGHT=1 SEED=3
JACK ?= shortest_path
POLICE ?= random
SEED ?=
NIGHT ?=  # set to 1 to stop after night 1 (as in stage 0)
DELAY ?= 0.6  # seconds after every action (Jack's and each officer's)
GREEDY ?=  # set to 1: trained policies always take their most likely action

TB_PORT ?= 6006
TB_HOST ?= localhost  # 0.0.0.0: reachable from other machines on the LAN
LOGS := training/logs
TB_LOGDIR := $(LOGS)/tb
TB_URL := http://localhost:$(TB_PORT)

.PHONY: help sync sync-train test tensorboard tensorboard-stop train stage0 league league-status league-tmux league-attach league-stop league-best curriculum compare showdown play watch

help: ## Show this help
	@grep -hE '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

sync: ## Install the game server dependencies
	uv sync --group server

sync-train: ## Install the training dependencies (CPU torch, Tianshou, TensorBoard)
	uv sync --group train

test: ## Run the tests (with every group they need: training, the pygame board, the web server)
	uv run --group train --group ui --group server pytest -q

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
		--side $(SIDE) --opponent $(OPPONENT) --episode $(EPISODE) --metric $(METRIC) \
		--decisions $(DECISIONS) --epoch $(EPOCH) --envs $(ENVS) --eval-episodes $(EVAL) \
		$(if $(strip $(TARGET)),--target $(TARGET)) $(if $(strip $(PASS_AT)),--pass-at $(PASS_AT)) \
		$(if $(strip $(FIXED_SEED)),--fixed-seed $(FIXED_SEED)) $(if $(strip $(INIT)),--init $(INIT)) \
		$(if $(strip $(JACK_DISTANCE)),--jack-distance $(JACK_DISTANCE)) \
		$(if $(strip $(NET)),--net $(NET)) $(if $(strip $(LAYERS)),--layers $(LAYERS)) \
		$(if $(strip $(HIDDEN)),--hidden $(HIDDEN)) 2>&1 | tee $(LOGS)/train.log

stage0: ## J0: Jack vs random police, one night (the first rung)
	$(MAKE) train SIDE=jack OPPONENT=random EPISODE=night METRIC=win

curriculum: tensorboard ## Train Jack, then the police, up their curricula (CURRICULUM=<name>; resumes where it stopped)
	@test -n "$(CURRICULUM)" || { echo "set CURRICULUM=<name>"; exit 1; }
	PYTHONHASHSEED=0 uv run --group train python -u -m training.curriculum --name $(CURRICULUM) --envs $(ENVS) \
		$(if $(strip $(NET)),--net $(NET)) \
		2>&1 | tee -a $(LOGS)/curriculum-$(CURRICULUM).log

league: tensorboard ## Run the self-play league (forever by default; resumes after a crash); with CURRICULUM, both mains start from it
	$(if $(strip $(CURRICULUM)),$(MAKE) curriculum CURRICULUM=$(CURRICULUM) ENVS=$(ENVS) NET=$(NET) TB_HOST=$(TB_HOST))
	PYTHONHASHSEED=0 uv run --group train python -u -m training.league --name $(LEAGUE) \
		--generations $(GENERATIONS) --envs $(ENVS) $(if $(strip $(NET)),--net $(NET)) \
		$(if $(strip $(BUDGET)),--budget $(BUDGET)) $(if $(strip $(EVAL_GAMES)),--eval-games $(EVAL_GAMES)) \
		$(if $(strip $(IMPORTS)),--imports $(IMPORTS)) \
		$(if $(strip $(CURRICULUM)),--start-jack training/curricula/$(CURRICULUM)/jack.pt \
			--start-police training/curricula/$(CURRICULUM)/police.pt) $(LEAGUE_ARGS) \
		2>&1 | tee -a $(LOGS)/league-$(LEAGUE).log

league-tmux: ## Run the league in a detached tmux session (survives logout); same knobs as league
	@if tmux has-session -t league-$(LEAGUE) 2>/dev/null; then \
		echo "already running: make league-attach LEAGUE=$(LEAGUE)"; \
	else \
		tmux new-session -d -s league-$(LEAGUE) "PATH='$$PATH' make -C $(CURDIR) league LEAGUE=$(LEAGUE) GENERATIONS=$(GENERATIONS) \
			ENVS=$(ENVS) $(if $(strip $(BUDGET)),BUDGET=$(BUDGET)) $(if $(strip $(EVAL_GAMES)),EVAL_GAMES=$(EVAL_GAMES)) \
			$(if $(strip $(IMPORTS)),IMPORTS='$(IMPORTS)') $(if $(strip $(LEAGUE_ARGS)),LEAGUE_ARGS='$(LEAGUE_ARGS)') \
			$(if $(strip $(CURRICULUM)),CURRICULUM=$(CURRICULUM)) $(if $(strip $(NET)),NET=$(NET)) \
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

league-best: ## Copy each side's deployment pick to training/deploy/<LEAGUE>/ (jack.pt, police.pt, pick.txt)
	@uv run --group train python -m training.league --name $(LEAGUE) --best

league-status: ## The league's players and ratings, best first
	@uv run --group train python -m training.league --name $(LEAGUE) --status

# compare knobs: make compare SIDE=jack STAGE=nights-random NETS="gnn gat" SEEDS="0 1" BUDGET=60000
STAGE ?= nights-random  # a warm-up stage of SIDE (training/curriculum/stages.py)
NETS ?= gnn gat
SEEDS ?= 0 1

compare: tensorboard ## Compare network architectures on one warm-up stage (SIDE STAGE NETS SEEDS BUDGET ENVS)
	PYTHONHASHSEED=0 uv run --group train python -u -m training.compare --side $(SIDE) --stage $(STAGE) \
		--nets $(NETS) --seeds $(SEEDS) $(if $(strip $(BUDGET)),--budget $(BUDGET)) --envs $(ENVS) \
		2>&1 | tee -a $(LOGS)/compare-$(SIDE)-$(STAGE).log

# play knobs: make play MODE=police SUGGEST=training/deploy/mx/police.pt
MODE ?= watch  # watch (JACK vs POLICE) | police (you play the police at a board) | jack (you play Jack)
SUGGEST ?=  # assist modes: the policy that suggests your moves (a bot name or a checkpoint .pt)

# showdown knobs: make showdown LEAGUES="mx2 gat1" GAMES=400
LEAGUES ?=
GAMES ?= 400

showdown: ## Every league's deployment Jack against every league's deployment police (LEAGUES GAMES)
	@test -n "$(LEAGUES)" || { echo 'set LEAGUES="<league> <league>"'; exit 1; }
	uv run --group train python -u -m training.showdown --leagues $(LEAGUES) --games $(GAMES)

play: ## The pygame client: watch, or assist the police / Jack at a physical board (MODE, SUGGEST, JACK, POLICE, SEED, DELAY)
	uv run --group train --group ui python -m ui.client --mode $(MODE) \
		$(if $(filter watch,$(MODE)),--jack $(JACK) --police $(POLICE) --delay $(DELAY)) \
		$(if $(filter police,$(MODE)),$(if $(strip $(SUGGEST)),--police $(SUGGEST))) \
		$(if $(filter jack,$(MODE)),$(if $(strip $(SUGGEST)),--jack $(SUGGEST))) \
		$(if $(strip $(SEED)),--seed $(SEED))

watch: ## Watch one game on the pygame board (bots or checkpoints); knobs JACK POLICE SEED NIGHT DELAY GREEDY
	uv run --group train --group ui python -m training.watch --jack $(JACK) --police $(POLICE) \
		--delay $(DELAY) $(if $(strip $(SEED)),--seed $(SEED)) $(if $(strip $(NIGHT)),--single-night) \
		$(if $(strip $(GREEDY)),--greedy)
