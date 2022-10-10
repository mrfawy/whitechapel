FROM python:3.9 
COPY ./requirements.txt .
RUN pip install -r requirements.txt
#/app is mounted from local files server directory
WORKDIR /app
CMD ["flask", "run","--host=0.0.0.0"] 
EXPOSE 5000
