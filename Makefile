# The project's tasks; make help lists them, the server's too. Any server task
# runs from here as well (make league is make -C server league). The training
# and play commands read their settings from server/config/<command>.toml; this
# machine's settings are in .env (see .env.example).
-include .env
REMOTE ?= srv
REMOTE_DIR ?= whitechapel
TUNNEL_PORT ?= 6007
TORCH ?= gpu
IMAGE ?= whitechapel

.PHONY: help setup run-server run-client docker-up docker-server docker-train docker-run \
	remote-push remote-setup remote-league remote-status remote-stop remote-report remote-best remote-pull tunnel \
	remote-experiment remote-experiment-stop remote-experiment-report

help: ## Show this help
	@grep -hE '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) server/Makefile | awk 'BEGIN {FS = ":.*## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup: ## Install the game server's and the React client's dependencies
	$(MAKE) -C server sync
	cd client && npm install

run-server: ## The game server, on port 5000
	cd server && uv run --group server gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 100 app:app

run-client: ## The React client, on port 3000
	cd client && npm run start

# Docker (server/Dockerfile): the game server, and training with CUDA (TORCH=gpu) or CPU torch
docker-up: ## The whole game (server and client) with docker compose
	docker compose up --build

docker-server: ## Build the game server's image
	docker build --target server -t $(IMAGE)-server server/

docker-train: ## Build the training image (TORCH=gpu or cpu)
	docker build --target train --build-arg TORCH=$(TORCH) -t $(IMAGE)-train:$(TORCH) server/

docker-run: ## A server task in the CPU training image (make docker-run ARGS=league); results in server/training/
	HOST_UID=$$(id -u) HOST_GID=$$(id -g) docker compose run --rm --service-ports train $(ARGS)

# The training machine (doc/training-manual.md, section 2): code goes there with
# rsync and results come back with rsync; it needs uv, not git.
# $(call on-remote,<task>): a server task, run on the training machine, with ARGS
# (make remote-best ARGS="--name fast1": another league than server/config/league.toml's)
on-remote = ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && make -s -C $(REMOTE_DIR)/server $(1) ARGS="$(ARGS)"'
TRAINING := $(REMOTE):$(REMOTE_DIR)/server/training
# code only: what training produces stays there, and a push never deletes it
PUSH_EXCLUDES := --exclude .git --exclude .env --exclude .pytest_cache --exclude __pycache__ --exclude server/.venv \
	--exclude server/training/logs --exclude server/training/checkpoints --exclude server/training/leagues \
	--exclude server/training/curricula --exclude server/training/experiments --exclude client/node_modules --exclude client/build --exclude research
# each league's deploy/ and report/ folders, not its runs
PULL_LOOKS := rsync -azm --include '*/' --include 'deploy/***' --include 'report/***' --exclude '*' \
	$(TRAINING)/leagues server/training/

remote-push: ## Copy the code to the training machine (not while a league runs there)
	rsync -az --delete $(PUSH_EXCLUDES) ./ $(REMOTE):$(REMOTE_DIR)/

remote-setup: ## Install the training dependencies there
	$(call on-remote,sync-train)

remote-league: ## Copy server/config/ there, then start (or resume) its league in tmux; TensorBoard on its LAN address
	rsync -az server/config/ $(REMOTE):$(REMOTE_DIR)/server/config/
	$(call on-remote,league-tmux TB_HOST=0.0.0.0)

remote-status: ## The league's standings there
	@$(call on-remote,league-status)

remote-stop: ## Stop the league there (remote-league resumes it)
	$(call on-remote,league-stop)

remote-report: ## The league's progress plots there, copied to server/training/leagues/<name>/report/
	$(call on-remote,league-report)
	$(PULL_LOOKS)

remote-best: ## The league's deployment picks there, copied to server/training/leagues/<name>/deploy/
	$(call on-remote,league-best)
	$(PULL_LOOKS)

remote-experiment: ## Copy server/config/ there, then start (or resume) its experiment in tmux; TensorBoard on its LAN address
	rsync -az server/config/ $(REMOTE):$(REMOTE_DIR)/server/config/
	$(call on-remote,experiment-tmux TB_HOST=0.0.0.0)

remote-experiment-stop: ## Stop the experiment there (remote-experiment resumes it)
	$(call on-remote,experiment-stop)

remote-experiment-report: ## The experiment's report there, its records copied to server/training/experiments/
	@$(call on-remote,experiment-report)
	@rsync -azm --include '*/' --include '*.json' --include '*.txt' --include '*.log' --exclude '*' \
		$(TRAINING)/experiments server/training/

remote-pull: ## Copy every training result back: whole league folders, warm-ups, experiments, runs by hand, logs
	rsync -az $(TRAINING)/leagues $(TRAINING)/curricula $(TRAINING)/experiments $(TRAINING)/checkpoints $(TRAINING)/logs server/training/

tunnel: ## The training machine's TensorBoard at http://localhost:TUNNEL_PORT (Ctrl-C closes it)
	@echo "TensorBoard of $(REMOTE): http://localhost:$(TUNNEL_PORT)"
	ssh -N -L $(TUNNEL_PORT):localhost:6006 $(REMOTE)

# every other task is the server's
%:
	$(MAKE) -C server $@

Makefile .env: ;
