# Bridge Condition Predictor

A complete machine learning demo for classifying bridge condition as **Poor** or **Good** from bridge age, daily traffic, material, and maintenance level. The project trains and compares five classifiers, serves single and CSV batch predictions in Streamlit, logs predictions, and reports feature drift.

## Project contents

- `bridge_1.csv` — training data and drift reference data.
- `train_model.py` — validates the data, compares five models with stratified cross validation, selects a champion, evaluates it on a held-out test split, and writes model metadata and reports.
- `app.py` — Streamlit prediction and monitoring dashboard.
- `monitor_drift.py` — inference logging and numerical/categorical drift checks.
- `Dockerfile` and `docker-compose.yml` — container build, launch, health check, and persistent monitoring reports.
- `.github/workflows/ci.yml` — syntax, training, checks, Docker build, and container health check on GitHub Actions.

## Run locally in VS Code

1. Install Python 3.11 or newer and open this folder in VS Code.
2. In the VS Code terminal, create and activate an environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Train the model and create the evaluation reports:

   ```powershell
   python train_model.py
   ```

4. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

The app opens at <http://localhost:8501>. You can use the Single & Batch Prediction tab to classify one bridge or upload a CSV with `age_of_bridge`, `traffic_volume`, `material_type`, and `maintenance_level` columns. The drift tab can compare logged predictions with the bundled training data.

## Run with Docker

Start Docker Desktop and wait for its engine to become ready. From this folder:

```powershell
docker compose up --build
```

Open <http://localhost:8501>. Docker trains the model during the image build. Prediction and drift reports persist in a named volume. Stop the app with `Ctrl+C`, or use `docker compose down`.

To send drift alerts to a Slack, Discord, or Teams compatible webhook, set `DRIFT_WEBHOOK_URL` in a local `.env` file before starting Compose. Keep webhook URLs private and out of Git.

## Checks

```powershell
python -m compileall -q app.py monitor_drift.py train_model.py
pytest -q
```

The GitHub Actions workflow runs these checks, builds the Docker image, and starts the container to verify its health endpoint. It does not publish images or require repository secrets.

## GitHub setup

The matching repository is [`saieswar54/Bridge_condition_deploy`](https://github.com/saieswar54/Bridge_condition_deploy). Work on a feature branch and open a pull request so the CI workflow can validate changes before they reach `main`.
