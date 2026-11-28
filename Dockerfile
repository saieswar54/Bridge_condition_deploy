FROM python:3.12-slim

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app.py monitor_drift.py ./
COPY models/bridge ./models/bridge
COPY data/processed/X_train.csv ./data/processed/X_train.csv
COPY reports/bridge_metrics.json reports/bridge_evaluation.json reports/bridge_model_comparison.csv ./reports/

EXPOSE 8501

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
