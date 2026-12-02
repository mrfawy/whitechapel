server-setup:
	cd server && uv sync --group server
client-setup:
	cd client && npm install

setup: server-setup client-setup
run-server: 
	cd server && uv run --group server gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 100 app:app


run-client: 
	cd client && npm run start
test-server:
	cd server && uv run pytest

# Docker images (server/Dockerfile): the game server, and training with CUDA
# (TORCH=gpu, for a GPU machine) or CPU torch (TORCH=cpu)
TORCH ?= gpu
IMAGE ?= whitechapel
docker-up:
	docker compose up --build
docker-server:
	docker build --target server -t $(IMAGE)-server server/
docker-train:
	docker build --target train --build-arg TORCH=$(TORCH) -t $(IMAGE)-train:$(TORCH) server/
# a training command in the CPU training image, its results in server/training/ and owned by you:
# make docker-run ARGS="league LEAGUE=… CURRICULUM=… NET=gat"
ARGS ?= help
docker-run:
	HOST_UID=$$(id -u) HOST_GID=$$(id -g) docker compose run --rm --service-ports train $(ARGS)

# training (details and knobs: make -C server help)
tensorboard:
	$(MAKE) -C server tensorboard
tensorboard-stop:
	$(MAKE) -C server tensorboard-stop
train:
	$(MAKE) -C server train
play:
	$(MAKE) -C server play
league:
	$(MAKE) -C server league
league-status:
	$(MAKE) -C server league-status
league-tmux:
	$(MAKE) -C server league-tmux
league-attach:
	$(MAKE) -C server league-attach
league-stop:
	$(MAKE) -C server league-stop
league-best:
	$(MAKE) -C server league-best
league-report:
	$(MAKE) -C server league-report

# the training machine (doc/rl-review.md, "How to run"): code goes there with
# rsync, results come back with rsync; it needs uv, not git
REMOTE ?= srv
REMOTE_DIR ?= whitechapel
TUNNEL_PORT ?= 6007
LEAGUE ?= default
# code only: what training produces stays on the remote and is never deleted by a push
PUSH_EXCLUDES := --exclude .git --exclude .pytest_cache --exclude __pycache__ \
	--exclude server/.venv \
	--exclude server/training/logs --exclude server/training/checkpoints --exclude server/training/leagues --exclude server/training/curricula \
	--exclude client/node_modules --exclude client/build --exclude research

remote-push: ## Copy the project's code to $(REMOTE):~/$(REMOTE_DIR)
	rsync -az --delete $(PUSH_EXCLUDES) ./ $(REMOTE):$(REMOTE_DIR)/

remote-setup: ## Install the training dependencies on $(REMOTE) (uv, from the lockfile)
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -C server sync-train'

remote-league: ## Start (or resume) league LEAGUE on $(REMOTE) in tmux; TensorBoard on its LAN address, port 6006
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -C server league-tmux LEAGUE=$(LEAGUE) TB_HOST=0.0.0.0 \
		$(if $(strip $(GENERATIONS)),GENERATIONS=$(GENERATIONS)) $(if $(strip $(BUDGET)),BUDGET=$(BUDGET)) $(if $(strip $(MAIN_BUDGET)),MAIN_BUDGET=$(MAIN_BUDGET)) \
		$(if $(strip $(EVAL_GAMES)),EVAL_GAMES=$(EVAL_GAMES)) $(if $(strip $(ENVS)),ENVS=$(ENVS)) \
		$(if $(strip $(IMPORTS)),IMPORTS="$(IMPORTS)") $(if $(strip $(LEAGUE_ARGS)),LEAGUE_ARGS="$(LEAGUE_ARGS)") \
		$(if $(strip $(CURRICULUM)),CURRICULUM=$(CURRICULUM)) $(if $(strip $(NET)),NET=$(NET)) \
		$(if $(strip $(LAYERS)),LAYERS=$(LAYERS)) $(if $(strip $(HIDDEN)),HIDDEN=$(HIDDEN))'

remote-status: ## League LEAGUE's standings on $(REMOTE)
	@ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -s -C server league-status LEAGUE=$(LEAGUE)'

remote-stop: ## Stop league LEAGUE on $(REMOTE) (it resumes with remote-league)
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -C server league-stop LEAGUE=$(LEAGUE)'

remote-report: ## League LEAGUE's progress plots on $(REMOTE), copied to server/training/leagues/LEAGUE/report/
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -s -C server league-report LEAGUE=$(LEAGUE)'
	@if ssh $(REMOTE) test -d $(REMOTE_DIR)/server/training/leagues/$(LEAGUE)/report; then \
		mkdir -p server/training/leagues/$(LEAGUE) && \
		rsync -az $(REMOTE):$(REMOTE_DIR)/server/training/leagues/$(LEAGUE)/report server/training/leagues/$(LEAGUE)/ && \
		echo "plots in server/training/leagues/$(LEAGUE)/report/"; \
	fi

remote-best: ## Pick league LEAGUE's deployment networks on $(REMOTE) and copy them to server/training/leagues/LEAGUE/deploy/
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -s -C server league-best LEAGUE=$(LEAGUE)'
	mkdir -p server/training/leagues/$(LEAGUE)
	rsync -az $(REMOTE):$(REMOTE_DIR)/server/training/leagues/$(LEAGUE)/deploy server/training/leagues/$(LEAGUE)/
	@cat server/training/leagues/$(LEAGUE)/deploy/pick.txt

remote-pull: ## Copy the training results back from $(REMOTE): whole league folders, warm-ups, runs by hand, logs
	rsync -az $(REMOTE):$(REMOTE_DIR)/server/training/leagues $(REMOTE):$(REMOTE_DIR)/server/training/curricula \
		$(REMOTE):$(REMOTE_DIR)/server/training/checkpoints $(REMOTE):$(REMOTE_DIR)/server/training/logs server/training/

tunnel: ## Forward $(REMOTE)'s TensorBoard to http://localhost:$(TUNNEL_PORT)
	@echo "TensorBoard of $(REMOTE): http://localhost:$(TUNNEL_PORT)  (Ctrl-C to close the tunnel)"
	ssh -N -L $(TUNNEL_PORT):localhost:6006 $(REMOTE)
