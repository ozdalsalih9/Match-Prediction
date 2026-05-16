# Data

`raw/football-data/` Football-Data.co.uk CSV dosyaları içindir.

MVP scraping yapmaz. CSV, API veya RSS gibi açık ve uygun kullanım şartlarına sahip kaynaklar tercih edilmelidir.

Minimum CSV kolonları:

- `Date`
- `HomeTeam`
- `AwayTeam`
- `FTHG`
- `FTAG`
- `FTR`

Zip dosyaları doğrudan import edilebilir. Betting odds kolonları ve maç sonrası istatistikler leakage/ürün kapsamı nedeniyle MVP model eğitiminde kullanılmaz.
