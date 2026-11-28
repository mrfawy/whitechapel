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

# the training machine (doc/rl-review.md, "How to run")
REMOTE ?= srv
TUNNEL_PORT ?= 6007
tunnel: ## Forward the remote machine's TensorBoard to http://localhost:$(TUNNEL_PORT)
	@echo "TensorBoard of $(REMOTE): http://localhost:$(TUNNEL_PORT)  (Ctrl-C to close the tunnel)"
	ssh -N -L $(TUNNEL_PORT):localhost:6006 $(REMOTE)

docker-build:
	docker-compose build
docker-run: #docker-build
	docker-compose up
