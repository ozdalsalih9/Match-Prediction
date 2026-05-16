# Model Egitiminde Kullanilan ML Teknikleri, Araclar ve Prediction Metrikleri

Bu proje futbol maclari icin iki tamamlayici tahmin hatti kullanir:

1. Mac sonucu tahmini: ev sahibi galibiyeti, beraberlik, deplasman galibiyeti olasiliklari ureten cok sinifli siniflandirma modeli.
2. Skor tahmini: ev/deplasman gol beklentisi ureten regresyon modelleri ve bu beklentileri skor olasiliklarina ceviren Poisson/Dixon-Coles modeli.

Sistem bahis veya kesin sonuc amacli degildir; yalnizca veri tabanli analiz ve egitim amacli tahmin uretir.

## Veri ve Ozellik Muhendisligi

Ana veri kaynagi SQLite veritabanindaki mac gecmisidir. Import akisi Football-Data CSV dosyalarini, turnuva arsivlerini ve mevcut takim/mac tablolarini kullanabilecek sekilde tasarlanmistir.

Model egitimindeki feature setleri `backend/app/ml/features.py` icinde tanimlanir. Baslica ozellik gruplari sunlardir:

- Son form: son 5, 6, 9 ve 10 mactaki puan, atilan gol, yenilen gol, averaj, galibiyet/beraberlik/maglubiyet oranlari.
- Sezon performansi: mevcut sezon puani, gol sayilari, mac basi puan ve onceki sezon istatistikleri.
- Saha etkisi: ev sahibi avantajı, ev/deplasman galibiyet ve beraberlik oranlari, saha bazli gol ortalamalari.
- Rating sinyalleri: dahili ELO, Pi rating, ClubElo rating ve power score farklari.
- H2H sinyalleri: iki takim arasindaki gecmis ev sahibi/beraberlik/deplasman oranlari.
- Poisson tabanli sinyaller: beklenen ev/deplasman golleri, toplam gol, gol farki ve buradan turetilen sonuc olasiliklari.
- Beraberlik odakli sinyaller: rating/form/puan farklarinin mutlak degerleri, lig beraberlik orani ve takimlarin son maclardaki beraberlik oranlari.
- Sakatlik etkisi: API-Football snapshotlari varsa eksik oyuncu sayisi, sakatlik cezasi ve iki takim arasindaki sakatlik etki farki.

Feature hesaplama kronolojiktir: her mac icin ozellikler, o mactan once bilinen maclardan uretilir; ardindan mac sonucu state'e islenir. Bu yapi veri sizmasini azaltmak icin onemlidir.

## Mac Sonucu Modeli

Mac sonucu modeli `backend/app/ml/train.py` tarafinda egitilir. Hedef siniflar:

- `H`: ev sahibi kazanir
- `D`: beraberlik
- `A`: deplasman kazanir

Deneylerde birden fazla model ailesi ve feature set karsilastirilir:

- `LogisticRegression` + `StandardScaler`
- `HistGradientBoostingClassifier`
- `RandomForestClassifier`
- `DummyClassifier` baseline
- LightGBM kuruluysa `LGBMClassifier`
- CatBoost kuruluysa `CatBoostClassifier`

Varsayilan deploy secimi olasilik kalitesine odaklanir. `best_probability_model` modunda secim sirasi pratikte `rps`, `brier_score`, `log_loss` metrikleriyle yapilir. Alternatif olarak accuracy, macro F1 veya beraberlik dengesi odakli deployment modlari da desteklenir.

### Zaman Duyarli Egitim

Random split kullanilmaz. `chronological_split` fonksiyonu veri yeterliyse son iki sezonu ayirir:

- en yeni sezondan bir onceki sezon validation
- en yeni sezon test
- onceki sezonlar train

Sezon sayisi yetersizse kronolojik %70/%15/%15 fallback split uygulanir.

Model varyantlari zaman agirliklariyla da denenir:

- decay yok
- 180 gun half-life
- 365 gun half-life
- 730 gun half-life

Half-life kullanildiginda eski maclarin egitim agirligi exponansiyel olarak azalir.

### Kalibrasyon ve Karar Kurali

Logistic Regression varyantlarinda sigmoid tabanli cok sinifli olasilik kalibrasyonu denenir. Kalibrasyon validation set uzerinde fit edilir ve test set metriklerinde ayrica raporlanir.

Beraberlik tahminlerini iyilestirmek icin opsiyonel bir karar kurali vardir. Ev sahibi ve deplasman olasiliklari birbirine yakin, beraberlik olasiligi ise belirli esigin ustundeyse tahmin `D` olarak degistirilebilir. Bu esikler validation set uzerinde aranir.

## Skor Tahmini Modeli

Skor modeli `backend/app/ml/train_score.py` icinde egitilir. Burada siniflandirma yerine iki ayri regresyon modeli kullanilir:

- ev sahibi beklenen golu
- deplasman beklenen golu

Deneylenen regresyon modelleri:

- `HistGradientBoostingRegressor(loss="poisson")`
- `RandomForestRegressor`

Regresyon ciktisi 0.05 ile 5.0 arasina clamp edilir. Ardindan `backend/app/ml/poisson.py` icindeki Poisson skor matrisi kullanilarak 0-0, 1-0, 1-1 gibi skor olasiliklari hesaplanir.

Dusuk skorlu futbol maclarindaki bagimliligi daha iyi temsil etmek icin Dixon-Coles duzeltmesi uygulanabilir. `rho` parametresi validation set uzerinde su adaylardan secilir:

- -0.14
- -0.10
- -0.08
- -0.05
- 0.0

Inference sirasinda skor modeli varsa modelden gelen xG, yakin gecmisin time-weighted gol beklentisiyle harmanlanir. Ayrica ClubElo veya ELO farki cok buyukse xG ve sonuc olasiliklari rating farkina gore kalibre edilir.

## Kullanilan Araclar ve Kutuphaneler

Backend:

- Python
- FastAPI
- SQLAlchemy
- SQLite
- pandas
- numpy
- scikit-learn
- joblib
- httpx
- pytest

Frontend:

- React
- TypeScript
- Vite
- lucide-react

Opsiyonel ML kutuphaneleri:

- LightGBM
- CatBoost

Model artifactlari `joblib` ile `models/` klasorune yazilir:

- `models/match_result_model.joblib`
- `models/score_model.joblib`

## Prediction Akisi

1. API istegi `POST /predict` veya fixture tahmin endpointlerinden gelir.
2. Takimlar icin hedef tarihe kadar olan gecmisle feature row uretilir.
3. Mac sonucu modeli varsa `predict_proba` ile `H/D/A` olasiliklari alinir.
4. Model yoksa ELO ve form sinyalinden uretilen fallback olasiliklari kullanilir.
5. ClubElo/power farki ve sakatlik etkisi icin inference kalibrasyonu uygulanabilir.
6. En olasi sonuc veya beraberlik karar kuraliyla nihai label secilir.
7. Skor modeli varsa xG tahmini yapilir; yoksa time-weighted Poisson fallback kullanilir.
8. xG degerlerinden Poisson/Dixon-Coles skor matrisi uretilir.
9. Skor olasiliklari, ana sonuc modelinin `H/D/A` olasiliklariyla kismi olarak harmanlanir.

## Raporlanan Metrikler

Mac sonucu siniflandirma metrikleri:

- `accuracy`: dogru tahmin orani.
- `macro_f1`: siniflari esit agirlikla degerlendiren F1.
- `weighted_f1`: sinif desteklerine gore agirlikli F1.
- `per_class precision/recall/f1`: her sinif icin ayri performans.
- `draw_precision`, `draw_recall`, `draw_f1`: beraberlik sinifina ozel metrikler.
- `log_loss`: olasilik tahminlerinin cezalandirildigi skor; dusuk daha iyi.
- `brier_score`: olasilik kalibrasyonu icin hata skoru; dusuk daha iyi.
- `rps` / Ranked Probability Score: sirali sonuc olasiliklarinda kalibrasyon ve siralama kalitesini olcer; dusuk daha iyi.
- `per_class_brier_score`: her sinif icin Brier hatasi.
- `calibration`: olasilik binleri ile gerceklesme oranlarinin karsilastirilmasi.
- `confusion_matrix`: gercek ve tahmin siniflarinin matrisi.
- `predicted_class_distribution` ve `true_class_distribution`: tahmin ve gercek sinif dagilimlari.

Skor tahmini metrikleri:

- `home_mae`, `away_mae`, `overall_mae`: gol tahmini mutlak hata ortalamasi.
- `home_rmse`, `away_rmse`, `overall_rmse`: buyuk hatalari daha fazla cezalandiran hata skoru.
- `exact_score_accuracy`: en yuksek olasilikli skorun gercek skora esit olma orani.
- `top3_score_hit_rate`: gercek skorun ilk 3 skor tahmini icinde olma orani.
- `top5_score_hit_rate`: gercek skorun ilk 5 skor tahmini icinde olma orani.
- `outcome_brier_score`: skor matrisinden turetilen `H/D/A` olasiliklarinin Brier skoru.
- `rho`: secilen Dixon-Coles duzeltme parametresi.

## Mevcut Artifact Ozeti

Son kayitli mac sonucu modeli:

- Model: `RandomForestDefault`
- Feature set: `current_plus_clubelo`
- Deployment modu: `best_probability_model`
- Half-life: decay yok
- Test accuracy: `0.5577`
- Test macro F1: `0.4493`
- Test weighted F1: `0.4949`
- Draw precision: `0.9250`
- Draw recall: `0.0695`
- Draw F1: `0.1294`
- Log loss: `1.3778`
- Brier score: `0.5542`
- RPS: `0.1892`

Son kayitli skor modeli:

- Model: `HistGradientBoostingPoisson`
- Feature set: `all_features`
- Half-life: `365`
- Rho: `0.0`
- Overall MAE: `0.9048`
- Overall RMSE: `1.1310`
- Exact score accuracy: `0.1255`
- Top-3 score hit rate: `0.3230`
- Top-5 score hit rate: `0.4974`
- Outcome Brier score: `0.5863`

Split ozeti iki modelde de walk-forward yaklasimi kullanildigini gosterir: en yeni sezona yakin veriler validation/test olarak ayrilir, daha eski sezonlar egitimde kullanilir.

## Kisitlar ve Dikkat Edilecek Noktalar

- Futbol sonuc tahmini dogal olarak yuksek varyanslidir; iyi kalibre edilmis olasiliklar bile kesin sonuc anlamina gelmez.
- Beraberlik sinifi zor bir siniftir. Mevcut artifact'te beraberlik precision yuksek, recall dusuktur; yani model beraberlik dediginde genelde secici davranir fakat gercek beraberliklerin buyuk kismini yakalamaz.
- Sakatlik ozellikleri sadece veritabaninda guncel snapshot varsa anlamli sinyal uretir.
- ClubElo ve diger dis rating verileri eksikse ilgili featurelar 0.0 fallback ile devam eder.
- Model secimi test setine gore degil, validation performansina gore yapilir; test metrikleri son raporlama icindir.
