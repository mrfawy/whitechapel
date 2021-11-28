run-server: 
	cd server && source venv/bin/activate && gunicorn -b 0.0.0.0 --worker-class eventlet -w 1 app:app
	#cd server && python app.py 


run-client: 
	cd client && npm run start
test-server:
	cd server && python -m pytest
