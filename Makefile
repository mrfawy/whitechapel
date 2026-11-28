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

docker-build:
	docker-compose build
docker-run: #docker-build
	docker-compose up
