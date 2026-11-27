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

docker-build:
	docker-compose build
docker-run: #docker-build
	docker-compose up
