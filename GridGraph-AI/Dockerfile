# NOT BUILT/TESTED in the development sandbox (no Docker available there).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends default-jre-headless && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONPATH=/app/src
EXPOSE 8501
CMD ["python", "scripts/launch_dashboard.py", "--server.address=0.0.0.0"]
