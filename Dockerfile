FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
ENV PYTHONPATH=src MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db MLFLOW_DISABLE_AGENT_HINT=1
# mount a trained registry: docker run -v $PWD/mlflow.db:/app/mlflow.db -v $PWD/mlruns:/app/mlruns -p 8000:8000 fraud-api
EXPOSE 8000
CMD ["uvicorn", "fraud.serve:app", "--host", "0.0.0.0", "--port", "8000"]
