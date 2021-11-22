run-server: 
	cd server && python app.py 
run-client: 
	cd client && npm run start
test-server:
	cd server && python -m pytest
