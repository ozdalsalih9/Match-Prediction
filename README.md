# Match Prediction

An educational football match prediction platform that combines historical match data, team form, ELO-style ratings, ClubElo signals, injury context, machine learning classifiers, expected-goals regression, and Poisson/Dixon-Coles score modeling.

The project is designed for analysis and learning. It does not include betting, gambling, odds placement, or financial advice.

## Screenshots

### Match Comparison and Prediction

![Match prediction dashboard](docs/assets/match-prediction-dashboard.png)

### Fixture Prediction Detail

![Fixture detail](docs/assets/fixture-detail.png)

### Fixture Board

![Fixture board](docs/assets/fixture-board.png)

## Features

- Team search and head-to-head comparison
- Home/draw/away probability prediction
- Exact score scenario prediction with top scorelines
- Expected goals for home and away teams
- Fixture board with daily tabs
- Finished-match validation badges:
  - green check for correct predictions
  - red cross for incorrect predictions
- ClubElo rating and power-score integration
- Injury-aware prediction context when API-Football injury snapshots are available
- FastAPI backend and React/Vite frontend
- Local LLM explanation support through Ollama with a deterministic fallback

## Architecture

```text
frontend/                 React + TypeScript + Vite UI
backend/                  FastAPI API, SQLAlchemy models, ML pipeline
backend/app/ml/           Feature engineering, training, evaluation, prediction
backend/app/services/     Orchestration for predictions, fixtures, ratings
backend/app/data/         CSV/archive import utilities
models/                   Local joblib model artifacts, ignored by Git
docs/assets/              README screenshots
```

## Machine Learning Overview

The system uses two complementary prediction pipelines.

### 1. Match Result Classifier

The result model predicts three mutually exclusive outcomes:

- `H`: home win
- `D`: draw
- `A`: away win

Implemented model families include:

- Logistic Regression with `StandardScaler`
- HistGradientBoostingClassifier
- RandomForestClassifier
- XGBoost with CUDA support
- LightGBM if installed
- CatBoost if installed
- DummyClassifier as a reporting baseline

The current deployed result model is a CUDA-backed XGBoost classifier trained with the `all_features` feature set.

### 2. Score and Expected Goals Model

The score pipeline predicts:

- expected home goals
- expected away goals

Those expected goals are converted into scoreline probabilities using a Poisson matrix. A Dixon-Coles correction can adjust low-score outcomes such as `0-0`, `1-0`, `0-1`, and `1-1`.

Implemented score model families include:

- HistGradientBoostingRegressor with Poisson loss
- RandomForestRegressor
- XGBRegressor with CUDA support

At inference time, the score model can be blended with time-weighted recent goal expectations and calibrated with rating-gap signals.

## Feature Engineering

Features are generated chronologically. For every historical match, only information available before that match is used. After the row is created, the match result is applied to the rolling state. This reduces look-ahead leakage.

Feature groups include:

- Recent form: last 5, 6, 9, and 10 match windows
- Points, goals for, goals against, goal difference
- Win, draw, and loss rates
- Current season and previous season performance
- Home and away venue performance
- Rest days
- Head-to-head win/draw/loss rates
- League table position difference
- Internal ELO ratings
- Pi-style home/away team ratings
- Poisson-derived expected goals and outcome probabilities
- Draw-specific signals such as absolute rating and form gaps
- ClubElo ratings, power scores, rating gaps, and derived ClubElo probabilities
- Injury penalties and missing-player counts when snapshots are available

## ClubElo Integration

ClubElo is used in three places:

1. As model features:
   - home and away ClubElo rating
   - rating difference and absolute rating difference
   - home and away power score
   - power-score difference and absolute difference

2. As derived ML signals:
   - ClubElo-implied home probability
   - ClubElo-implied away probability
   - ClubElo-implied draw probability
   - rating-gap bucket
   - power-gap bucket
   - ClubElo/internal-ELO consensus difference

3. As inference calibration:
   - large and moderate ClubElo gaps can shift home/draw/away probabilities toward the stronger team
   - expected goals can also be adjusted when a strong rating mismatch is detected

## Time-Aware Training

The project avoids random train/test splitting. Training uses a chronological strategy:

- older seasons are used for training
- the next most recent season is used for validation
- the latest season is used for testing

If season coverage is too small, the fallback is a chronological ratio split.

The trainer can compare time-decay settings:

- no decay
- 180-day half-life
- 365-day half-life
- 730-day half-life

When decay is enabled, older matches receive lower sample weight through exponential decay.

## GPU Training

The training pipeline supports CUDA through XGBoost.

Example:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m app.ml.train --dataset-name clubelo-gpu-improvement --device cuda --gpu-only --force-deploy
```

Score model training can also use GPU-capable XGBoost regressors:

```powershell
python -m app.ml.train_score --dataset-name football-data-score-gpu --device cuda --gpu-only --force-deploy
```

Notes:

- scikit-learn estimators run on CPU.
- `--gpu-only` skips CPU-only model families and trains only CUDA-capable estimators.
- The feature-building phase is still CPU/IO-bound because it reads the database and constructs chronological state.

## Evaluation Metrics

### Result Classification Metrics

- Accuracy
- Macro F1
- Weighted F1
- Per-class precision, recall, and F1
- Draw precision, recall, and F1
- Log loss
- Brier score
- Ranked Probability Score
- Per-class Brier score
- Calibration bins
- Confusion matrix
- Predicted and true class distributions

The default probability-model selection focuses on probability quality, especially Ranked Probability Score, Brier score, and log loss.

### Score Prediction Metrics

- Home MAE
- Away MAE
- Overall MAE
- Home RMSE
- Away RMSE
- Overall RMSE
- Exact score accuracy
- Top-3 score hit rate
- Top-5 score hit rate
- Outcome Brier score
- Selected Dixon-Coles `rho`

## Current Model Snapshot

Latest deployed result model:

- Model: `XGBoost(cuda)`
- Feature set: `all_features`
- Training device: `cuda`
- GPU-only training: `true`
- Dataset name: `clubelo-gpu-improvement`
- Accuracy: `0.5175`
- Macro F1: `0.3864`
- Weighted F1: `0.4396`
- Brier score: `0.5900`
- Ranked Probability Score: `0.2017`
- Log loss: `1.3835`

The deployed model artifact is stored locally under `models/`, which is intentionally ignored by Git.

## Accuracy and Calibration Improvements

The project improves predictive quality through:

- chronological train/validation/test splitting instead of random splitting
- validation-based model selection
- comparing multiple model families and feature sets
- exponential time-decay sample weighting
- ClubElo-derived probability and rating-gap features
- inference-time ClubElo calibration for rating mismatches
- injury context features and injury-based probability shifts
- draw-specific feature engineering
- optional draw decision threshold tuning
- probability calibration experiments for logistic models
- separate score modeling with Poisson/Dixon-Coles correction
- fallback probability and score models when artifacts are missing

## Setup

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API:

```text
http://localhost:8000
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Frontend:

```text
http://localhost:5173
```

## Environment Variables

Create a `.env` file from `.env.example`.

Important variables:

- `DATABASE_URL`
- `MODEL_PATH`
- `SCORE_MODEL_PATH`
- `FOOTBALL_DATA_API_TOKEN`
- `API_FOOTBALL_API_KEY`
- `ENABLE_API_FOOTBALL_INJURY_REFRESH_ON_TRAIN`
- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`
- `ENABLE_LLM`
- `BACKEND_CORS_ORIGINS`

Do not commit `.env`. It is ignored by Git.

## Data Import

Football-Data CSV import:

```powershell
cd backend
python -m app.data.import_csv --csv ..\data\raw\football-data\E0.csv --league EPL --season 2023-2024
```

Archive import:

```powershell
python -m app.data.import_archives `
  C:\path\to\france.zip `
  C:\path\to\laliga.zip `
  C:\path\to\seriea.zip `
  C:\path\to\bundesliga.zip `
  C:\path\to\premierleague.zip
```

Demo data:

```powershell
python -m app.data.seed_demo
```

## Training

Train result classifier:

```powershell
cd backend
python -m app.ml.train --dataset-name football-data-csv
```

Train result classifier with CUDA XGBoost only:

```powershell
python -m app.ml.train --dataset-name clubelo-gpu-improvement --device cuda --gpu-only --force-deploy
```

Train score model:

```powershell
python -m app.ml.train_score --dataset-name football-data-score
```

## Testing

Backend:

```powershell
cd backend
pytest
```

Frontend:

```powershell
cd frontend
npm run test
npm run build
```

## API Endpoints

- `GET /health`
- `GET /teams/search?q=`
- `GET /teams/{id}`
- `GET /matches/recent/{team_id}`
- `GET /compare?home=&away=`
- `POST /predict`
- `GET /fixtures/upcoming`
- `GET /fixtures/predictions`
- `GET /model/metrics`
- `GET /ratings/clubelo`

## Disclaimer

This system does not produce certain outcomes. It only provides data-driven estimates based on historical data, engineered features, and machine learning models. It is not a betting product and should not be used as financial advice.
