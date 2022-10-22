server-setup:
	cd server ; python3 -m venv venv ; source venv/bin/activate ; pip install -r requirements.txt
client-setup:
	cd client && npm install

setup: server-setup client-setup
run-server: 
	cd server && source venv/bin/activate && gunicorn -b 0.0.0.0 --worker-class eventlet -w 1 app:app
	#cd server && source venv/bin/activate &&  python app.py


run-client: 
	cd client && npm run start
test-server:
	cd server && python -m pytest

docker-build:
	docker-compose build
docker-run: #docker-build
	docker-compose up
