server-setup:
	cd server && uv sync --group server
client-setup:
	cd client && npm install

setup: server-setup client-setup
run-server: 
	cd server && uv run gunicorn -b 0.0.0.0 --worker-class eventlet -w 1 app:app


run-client: 
	cd client && npm run start
test-server:
	cd server && uv run pytest

# training (details and knobs: make -C server help)
tensorboard:
	$(MAKE) -C server tensorboard
tensorboard-stop:
	$(MAKE) -C server tensorboard-stop
train:
	$(MAKE) -C server train
train-stage0:
	$(MAKE) -C server stage0
watch:
	$(MAKE) -C server watch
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

# the training machine (doc/rl-review.md, "How to run"): code goes there with
# rsync, results come back with rsync; it needs uv, not git
REMOTE ?= srv
REMOTE_DIR ?= whitechapel
TUNNEL_PORT ?= 6007
LEAGUE ?= default
# code only: what training produces stays on the remote and is never deleted by a push
PUSH_EXCLUDES := --exclude .git --exclude .pytest_cache --exclude __pycache__ \
	--exclude server/.venv --exclude server/venv --exclude server/league \
	--exclude server/training/logs --exclude server/training/checkpoints --exclude server/training/leagues --exclude server/training/deploy --exclude server/training/curricula \
	--exclude client/node_modules --exclude client/build --exclude research --exclude Dockerfile

remote-push: ## Copy the project's code to $(REMOTE):~/$(REMOTE_DIR)
	rsync -az --delete $(PUSH_EXCLUDES) ./ $(REMOTE):$(REMOTE_DIR)/

remote-setup: ## Install the training dependencies on $(REMOTE) (uv, from the lockfile)
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -C server sync-train'

remote-league: ## Start (or resume) league LEAGUE on $(REMOTE) in tmux; TensorBoard on its LAN address, port 6006
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -C server league-tmux LEAGUE=$(LEAGUE) TB_HOST=0.0.0.0 \
		$(if $(strip $(GENERATIONS)),GENERATIONS=$(GENERATIONS)) $(if $(strip $(BUDGET)),BUDGET=$(BUDGET)) \
		$(if $(strip $(EVAL_GAMES)),EVAL_GAMES=$(EVAL_GAMES)) $(if $(strip $(ENVS)),ENVS=$(ENVS)) \
		$(if $(strip $(IMPORTS)),IMPORTS="$(IMPORTS)") $(if $(strip $(LEAGUE_ARGS)),LEAGUE_ARGS="$(LEAGUE_ARGS)") \
		$(if $(strip $(CURRICULUM)),CURRICULUM=$(CURRICULUM)) $(if $(strip $(NET)),NET=$(NET))'

remote-status: ## League LEAGUE's standings on $(REMOTE)
	@ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -s -C server league-status LEAGUE=$(LEAGUE)'

remote-stop: ## Stop league LEAGUE on $(REMOTE) (it resumes with remote-league)
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -C server league-stop LEAGUE=$(LEAGUE)'

remote-best: ## Pick league LEAGUE's deployment networks on $(REMOTE) and copy them to server/training/deploy/LEAGUE/
	ssh $(REMOTE) 'export PATH=$$HOME/.local/bin:$$PATH && cd $(REMOTE_DIR) && make -s -C server league-best LEAGUE=$(LEAGUE)'
	mkdir -p server/training/deploy
	rsync -az $(REMOTE):$(REMOTE_DIR)/server/training/deploy/$(LEAGUE) server/training/deploy/
	@cat server/training/deploy/$(LEAGUE)/pick.txt

remote-pull: ## Copy the training results back from $(REMOTE): league registries, checkpoints, TensorBoard logs
	rsync -az $(REMOTE):$(REMOTE_DIR)/server/training/leagues $(REMOTE):$(REMOTE_DIR)/server/training/checkpoints \
		$(REMOTE):$(REMOTE_DIR)/server/training/logs server/training/

tunnel: ## Forward $(REMOTE)'s TensorBoard to http://localhost:$(TUNNEL_PORT)
	@echo "TensorBoard of $(REMOTE): http://localhost:$(TUNNEL_PORT)  (Ctrl-C to close the tunnel)"
	ssh -N -L $(TUNNEL_PORT):localhost:6006 $(REMOTE)

docker-build:
	docker-compose build
docker-run: #docker-build
	docker-compose up
