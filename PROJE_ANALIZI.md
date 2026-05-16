# Proje Analizi

Bu proje, bahis veya gambling entegrasyonu içermeyen, analiz ve eğitim amaçlı bir futbol maç tahmin MVP'sidir. Sistem geçmiş maç verilerini, takım formunu, ELO/ClubElo benzeri güç göstergelerini ve makine öğrenmesi modelini kullanarak maç sonucu olasılıkları üretir; ayrıca en olası skorları ve kısa açıklama metni döndürür.

## Genel Özet

- Backend tarafında FastAPI ile REST API kurulmuş.
- Veritabanı olarak SQLite, ORM olarak SQLAlchemy kullanılmış.
- Football-Data.co.uk formatındaki CSV ve ZIP arşivlerinden maç verisi import edilebiliyor.
- Feature engineering katmanı; son maç formu, sezon performansı, ELO, Pi rating, head-to-head, dinlenme günü, venue performansı, Poisson sinyalleri ve ClubElo özellikleri üretiyor.
- Scikit-learn tabanlı modellerle maç sonucu sınıflandırması yapılıyor.
- Poisson modeliyle skor olasılıkları hesaplanıyor.
- React + Vite + TypeScript frontend, takım arama, karşılaştırma ve tahmin sonuçlarını gösteriyor.
- Yerel LLM açıklaması için Ollama uyumlu opsiyonel entegrasyon var; kapalıysa deterministik template fallback kullanılıyor.

## Kullanılan Teknolojiler

### Backend

- Python
- FastAPI
- Uvicorn
- SQLAlchemy
- Pydantic
- SQLite
- python-dotenv
- NumPy
- Pandas
- scikit-learn
- joblib
- httpx
- pytest

### Frontend

- React
- TypeScript
- Vite
- lucide-react
- CSS

### Veri ve Modelleme

- Football-Data.co.uk CSV formatı
- ClubElo API/cache entegrasyonu
- ELO rating
- Pi rating
- Poisson skor modeli
- Logistic Regression
- RandomForest
- HistGradientBoosting
- Opsiyonel LightGBM
- Opsiyonel CatBoost
- Dummy baseline karşılaştırması
- Walk-forward/chronological validation yaklaşımı

## Mimari

Proje iki ana uygulamadan oluşuyor:

- `backend/`: FastAPI API, veritabanı modelleri, import scriptleri, ML pipeline, rating servisleri ve testler.
- `frontend/`: React tabanlı kullanıcı arayüzü.

Destekleyici dizinler:

- `data/`: Ham veri ve cache alanı. Mevcut ClubElo cache örneği `data/cache/clubelo/ranking_2026-05-10.csv`.
- `models/`: Eğitilmiş model artifact dosyaları. Varsayılan artifact `models/match_result_model.joblib`.
- `config/`: Takım adı eşleştirme dosyaları. ClubElo ile yerel takım isimlerini eşleştirmek için `team_name_mapping.json` kullanılıyor.

## Backend Yapısı

### API Giriş Noktası

`backend/app/main.py` FastAPI uygulamasını oluşturuyor, CORS ayarlarını ekliyor ve route modüllerini bağlıyor. Uygulama startup aşamasında SQLite tablolarını oluşturuyor ve `model_runs` için basit migration mantığı çalıştırıyor.

Aktif route grupları:

- `/health`
- `/teams/search`
- `/teams/{team_id}`
- `/matches/recent/{team_id}`
- `/compare`
- `/predict`
- `/model/metrics`
- `/ratings/clubelo`

### Veritabanı Modelleri

Ana tablolar:

- `teams`: Takım bilgileri ve normalize takım adı.
- `matches`: Lig, sezon, tarih, ev/deplasman takımı, skor ve sonuç.
- `standings`: Lig/sezon bazlı puan durumu modeli.
- `team_form`: Takım form snapshot alanı.
- `predictions`: Üretilen tahminlerin saklanması.
- `model_runs`: Eğitim çalıştırmaları ve metrikleri.
- `external_team_ratings`: ClubElo gibi dış rating snapshotları.
- `news`: Mock haber/etki yapıları için destekleyici model.

### Veri Import Akışı

Football-Data.co.uk CSV parser minimum şu kolonları bekliyor:

- `Date`
- `HomeTeam`
- `AwayTeam`
- `FTHG`
- `FTAG`
- `FTR`

CSV import:

```powershell
cd backend
python -m app.data.import_csv --csv ..\data\raw\football-data\E0.csv --league EPL --season 2023-2024
```

ZIP import:

```powershell
cd backend
python -m app.data.import_archives C:\path\to\archive.zip
```

Import sırasında takımlar normalize ediliyor, tekrar eden maçlar unique constraint ile engelleniyor ve sezon bilgisi gerektiğinde maç tarihlerinden çıkarılıyor.

### Feature Engineering

`backend/app/ml/features.py` projenin en kritik parçalarından biri. Maç tahmini için şu sinyal grupları hazırlanıyor:

- Son 5, 6, 9 ve 10 maç formu
- Gol atma/yeme trendleri
- Sezon içi puan ve gol verileri
- Önceki sezon istatistikleri
- Ev/deplasman venue performansı
- Lokal ELO farkı
- Pi rating tabanlı saldırı/savunma sinyalleri
- Head-to-head oranları
- Lig pozisyon farkı
- Dinlenme günü
- Poisson beklenen gol ve sonuç olasılıkları
- Beraberlik odaklı ek featurelar
- ClubElo rating ve 0-100 power score farkları

Feature üretimi kronolojik çalışıyor. Eğitim verisi hazırlanırken her maç için sadece o maçtan önce bilinen bilgiler kullanılıyor; maç uygulandıktan sonra state güncelleniyor. Bu yaklaşım veri sızıntısı riskini azaltıyor.

## Makine Öğrenmesi Akışı

`backend/app/ml/train.py` eğitim pipeline'ını yönetiyor.

Öne çıkan noktalar:

- Random split yerine kronolojik/walk-forward split kullanılıyor.
- En yeni iki sezon validation ve test olarak ayrılabiliyor.
- Veri azsa kronolojik oran bazlı fallback split var.
- Time decay sample weight desteği var.
- Half-life seçenekleri: no-decay, 180, 365, 730 gün.
- Birden fazla feature set deneniyor.
- Model adayları karşılaştırılıyor.
- Dummy baseline raporlanıyor fakat varsayılan olarak deploy adayı seçilmiyor.
- Metrikler `model_runs` tablosuna ve model artifact içine yazılıyor.
- Kayıtlı model daha iyi değilse yeni model candidate artifact olarak saklanabiliyor.

Desteklenen model aileleri:

- Logistic Regression + StandardScaler
- Logistic Regression + sigmoid calibration
- HistGradientBoosting
- RandomForest
- Opsiyonel LightGBM
- Opsiyonel CatBoost
- DummyClassifier baseline

Model seçimi için desteklenen deployment modları:

- `best_probability_model`
- `best_accuracy_model`
- `best_macro_f1_model`
- `best_draw_balanced_model`

## Tahmin Akışı

`POST /predict` çağrısı şu adımları izliyor:

1. Ev sahibi ve deplasman takım id'leri doğrulanıyor.
2. `build_matchup_features` ile güncel matchup featureları üretiliyor.
3. `match_result_model.joblib` varsa model olasılıkları hesaplanıyor.
4. Model yoksa ELO/form tabanlı fallback olasılık hesabı kullanılıyor.
5. Poisson modeliyle en olası skorlar üretiliyor.
6. Mock haber etkileri payload içine ekleniyor.
7. Ollama entegrasyonu açıksa LLM açıklaması deneniyor.
8. LLM yoksa template açıklama dönüyor.
9. Tahmin veritabanına kaydediliyor.

Dönen ana bilgiler:

- Ev sahibi kazanır olasılığı
- Beraberlik olasılığı
- Deplasman kazanır olasılığı
- Tahmin edilen sonuç etiketi: `H`, `D`, `A`
- ClubElo rating/power farkları
- En olası skorlar
- Açıklama metni
- Model mi fallback mi kullanıldığı
- Eğitim/analiz amaçlı disclaimer

## ClubElo Entegrasyonu

`backend/app/ratings/clubelo.py` ve `backend/app/services/rating_service.py` ClubElo entegrasyonunu yönetiyor.

Özellikler:

- Belirli tarih için ClubElo ranking çekilebiliyor.
- Yanıt CSV olarak cache'leniyor.
- Cache varsa tekrar ağ çağrısı yapılmadan okunuyor.
- Ratingler `external_team_ratings` tablosuna kaydediliyor.
- ClubElo ratingleri 0-100 power score'a normalize ediliyor.
- Yerel takım adları ile ClubElo takım adları `config/team_name_mapping.json` üzerinden eşleştirilebiliyor.

Endpoint:

```http
GET /ratings/clubelo?date=2026-05-10
```

## Frontend Yapısı

Frontend React + Vite + TypeScript ile yazılmış.

Ana parçalar:

- `App.tsx`: Ana state yönetimi; ev sahibi, deplasman ve lig filtresi.
- `TeamSearchPage.tsx`: Takım seçimi ve lig/turnuva filtre sekmeleri.
- `ComparePage.tsx`: Karşılaştırma ve tahmin çağrılarını paralel çalıştırır.
- `TeamSearch.tsx`: Takım arama bileşeni.
- `ComparePanel.tsx`: İki takımın form, ELO, ClubElo ve H2H karşılaştırması.
- `PredictionCard.tsx`: Sonuç olasılıkları, model durumu, açıklama ve skor tahminleri.
- `ProbabilityBar.tsx`: Olasılık bar görselleştirmesi.
- `ScorePredictions.tsx`: En olası skorlar.
- `client.ts`: Backend API client.

Frontend varsayılan backend adresi:

```text
http://localhost:8000
```

Farklı backend için:

```powershell
$env:VITE_API_BASE_URL="http://localhost:8000"
npm run dev
```

## Mevcut Çalışma Durumu

Yerel SQLite veritabanında mevcut sayımlar:

- `teams`: 1560
- `matches`: 159381
- `predictions`: 63
- `model_runs`: 9
- `external_team_ratings`: 630

En yoğun lig örnekleri:

- `SP1`: 12664 maç
- `E0`: 11913 maç
- `F1`: 11827 maç
- `I1`: 11696 maç
- `D1`: 10080 maç
- `T1`: 9768 maç

Son kayıtlı model çalıştırması:

- Model tipi: `current_plus_clubelo:RandomForestDefault`
- Dataset: `football-json-plus-tournaments`
- Accuracy: `0.5577`
- Log loss: `1.3778`
- Brier score: `0.5542`
- Tarih: `2026-05-10 16:36:11`
- Artifact: `models/match_result_model.joblib`

## Testler

Backend tarafında pytest testleri mevcut:

- ClubElo entegrasyonu
- Feature engineering
- Evaluation metrikleri
- ELO güncellemesi
- Poisson skor tahmini
- CSV parser
- Prediction fallback/model davranışı

Çalıştırma:

```powershell
cd backend
pytest
```

Frontend tarafında TypeScript kontrolü test scripti olarak tanımlı:

```powershell
cd frontend
npm run test
```

Build:

```powershell
cd frontend
npm run build
```

## Güçlü Taraflar

- Eğitim pipeline'ı zamana duyarlı tasarlanmış; random split kaynaklı iyimser skor riskini azaltıyor.
- Model yoksa API tamamen kırılmıyor, fallback tahmin üretiyor.
- ClubElo verisi cache'leniyor ve ağ kesintisine karşı daha dayanıklı.
- Model artifact içinde feature kolonları, metrikler, split özeti ve varyant karşılaştırmaları saklanıyor.
- Frontend basit ama uçtan uca kullanılabilir bir MVP akışı sunuyor.
- API ve ML katmanı modüler ayrılmış.
- Test kapsamı temel parser, modelleme ve tahmin yardımcılarını kapsıyor.

## Riskler ve İyileştirme Alanları

- Frontend ve README çıktılarında bazı Türkçe karakterler terminalde bozuk görünebiliyor; dosya encoding ve terminal code page ayarları kontrol edilmeli.
- Frontend dependency versiyonları `latest` olarak tanımlanmış. Üretilebilir buildler için sabit major/minor versiyonlara çekilmesi daha sağlıklı olur.
- SQLite MVP için yeterli, fakat yüksek veri hacmi ve eşzamanlı kullanım için PostgreSQL gibi bir veritabanına geçiş gerekebilir.
- Model metrikleri tek başına doğruluk üzerinden yorumlanmamalı; probability calibration, draw recall ve lig/turnuva kırılımları ayrıca izlenmeli.
- Haber entegrasyonu şu an mock provider ile çalışıyor; gerçek haber kaynağı bağlanacaksa güvenilir kaynak, rate limit ve veri lisansı netleştirilmeli.
- LLM açıklamaları deterministik tahmin yerine yorum katmanı olarak tutulmalı; model kararını değiştirmemeli.
- `frontend/dist`, `node_modules`, log dosyaları ve pycache çıktıları repo/dizin içinde mevcut. Git yönetimi kullanılacaksa `.gitignore` kapsamı ve temizlik gözden geçirilmeli.

## Çalıştırma Özeti

Backend:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

Model eğitimi:

```powershell
cd backend
python -m app.ml.train --dataset-name football-data-csv
```

ClubElo import için backend çalışırken API endpoint'i çağrılır:

```http
GET http://localhost:8000/ratings/clubelo?date=2026-05-10
```

## Sonuç

Proje, futbol maç sonucu tahmini için backend, veri import, feature engineering, model eğitimi, skor olasılığı ve React arayüzünü kapsayan uçtan uca bir MVP durumunda. Kodun odağı doğru biçimde "kesin sonuç" iddiası yerine olasılıksal ve eğitim amaçlı analiz üretmek. Mevcut yapı, daha sağlam veri kaynağı yönetimi, versiyon sabitleme, daha detaylı model izleme ve production veritabanı ile büyütülebilir.
