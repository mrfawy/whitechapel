FROM python:3.11-slim
RUN pip install --no-cache-dir uv
# keep the virtualenv outside /app: docker-compose mounts ./server over /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH"
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --group server
CMD ["flask", "run", "--host=0.0.0.0"]
EXPOSE 5000
