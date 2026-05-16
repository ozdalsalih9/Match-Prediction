# Backend

FastAPI backend; SQLite veritabanı, Football-Data CSV import, feature engineering, ML prediction ve Poisson skor tahmini içerir.

## Çalıştırma

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API: `http://localhost:8000`

## Komutlar

CSV import:

```powershell
python -m app.data.import_csv --csv ..\data\raw\football-data\E0.csv --league EPL --season 2023-2024
```

Demo veri:

```powershell
python -m app.data.seed_demo
```

Zip arşiv import:

```powershell
python -m app.data.import_archives `
  C:\Users\musta\Downloads\france.zip `
  C:\Users\musta\Downloads\laliga.zip `
  C:\Users\musta\Downloads\seriea.zip `
  C:\Users\musta\Downloads\bundesliga.zip `
  C:\Users\musta\Downloads\premierleague.zip `
  C:\Users\musta\Downloads\superlig.zip
```

Model eğitimi:

```powershell
python -m app.ml.train --dataset-name football-data-csv
```

Training artık time-aware çalışır:

- Walk-forward/chronological split
- Exponential time decay sample weight
- Varsayılan decay karşılaştırması: no-decay, 180, 365, 730 gün
- Logistic Regression, RandomForest, LightGBM varsa LightGBM, yoksa HistGradientBoosting
- CatBoost kuruluysa opsiyonel aday
- Metrikler: accuracy, log_loss, brier_score, calibration, confusion matrix
- DummyClassifier baseline olarak raporlanır, fakat `--allow-dummy-selection` verilmedikçe kaydedilecek tahmin modeli seçilmez.
- Varsayılan model seçim metriği `brier_score`; `--selection-metric log_loss` veya `--selection-metric accuracy` kullanılabilir.

Test:

```powershell
pytest
```

## Endpointler

- `GET /teams/search?q=`
- `GET /teams/{id}`
- `GET /matches/recent/{team_id}`
- `GET /compare?home=&away=`
- `POST /predict`
- `GET /model/metrics`
