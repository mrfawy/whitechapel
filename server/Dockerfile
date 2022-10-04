FROM python:3.9 
ADD . /
WORKDIR /
RUN pip install -r requirements.txt
CMD ["flask", "run","--host=0.0.0.0"] 
EXPOSE 5000
