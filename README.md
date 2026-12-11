# Brazil Fuel Price Radar · PySpark + Databricks

**English** | [Português](README.pt-BR.md)

> Independent study on public data from ANP (Brazil's oil, gas and biofuels regulator), not affiliated with any fuel distributor.
> Brands are as declared to ANP; trademarks belong to their owners.

A data pipeline and predictive model built on **ANP's weekly retail fuel price survey**: 3 million station-level price records from January 2023 to June 2026, each tagged with the station's brand.

## Business questions

1. **Will the municipal fuel price rise next week?** A classifier that flags rises of at least 0.5% in the municipal median price.
2. **Does the price of crude oil help anticipate that rise?** Brent crude in BRL enters as a signal, and the model is measured with and without it.
3. **How much of the oil barrel reaches the pump, and what if it rises or falls?** Week-by-week pass-through, plus conditional scenarios for gasoline and diesel.
4. **Does Brazil's post-pandemic food inflation follow COVID and the wars?** An event study with the exchange rate, oil, diesel and food prices.

## Key features

- **Medallion architecture in Unity Catalog:** Bronze (raw text) → Silver (typed, deduplicated, with a quarantine table) → Gold (weekly market, brand and national tables, model features), with Delta Liquid Clustering on the large tables.
- **One package, two environments:** the same `src/anp_precos` code runs locally (in memory or Parquet) and on Databricks (Delta). Only the `Lago` class knows where to write.
- **Time-aware validation:** train / validation / test split by week with a 1-week embargo at each boundary; nothing is shuffled.
- **Honest uncertainty:** municipality-level bootstrap for the brand premium, week-level bootstrap for the AUC gain, and block bootstrap for pass-through intervals.
- **CI on GitHub Actions:** `ruff check` and the full `pytest` suite on Linux (Java 17, Python 3.12).

## Tech stack

PySpark 4 · Delta Lake · Unity Catalog · Databricks serverless · MLflow · scikit-learn (HistGradientBoosting, logistic regression) · SciPy · pandas · NumPy · Matplotlib · pytest · ruff · GitHub Actions

## Results

All numbers below come from the committed outputs in [`reports/`](reports/) (`qualidade.json`, `premio_ipiranga_por_produto.csv`, `metricas_modelo.json`, `repasse_e_eventos.json`, `cenarios_bomba.csv`, `eventos.csv`).

### Data quality

| Stage | Rows |
|---|---:|
| Bronze (as received from ANP) | 3,038,685 |
| Quarantine (empty `;;;;` lines in the 2025-01 semester file) | 9,114 |
| Duplicates removed (same station, product and day) | 20 |
| **Silver (valid)** | **3,029,551** |

Three source pitfalls the pipeline handles and the tests cover: ANP renamed brands mid-series (`VIBRA ENERGIA` → `VIBRA`, `ALESAT` → `ALE`), the 2025-02 semester writes the CNG unit as `R$ / m3` instead of `R$ / m³`, and some quoted fields contain `;` and line breaks.

### Ipiranga's price premium over competitors in the same municipality

| Product | Municipalities | Premium, typical municipality | 95% CI (municipality bootstrap) | Above / equal / below |
|---|---:|---:|---|---|
| Diesel S10 | 405 | +1.0% | +0.7% to +1.6% | 61% / 10% / 29% |
| Diesel | 362 | +1.1% | +0.8% to +1.5% | 61% / 7% / 32% |
| Gasoline with additives | 392 | +1.0% | +0.8% to +1.4% | 64% / 8% / 27% |
| Ethanol | 388 | +0.9% | +0.4% to +1.6% | 61% / 16% / 23% |
| Regular gasoline | 408 | +0.3% | +0.2% to +0.6% | 60% / 18% / 22% |
| CNG | 55 | 0.0% | 0.0% to 0.0% | 38% / 31% / 32% |

The premium is small on regular gasoline, the product consumers compare most, and larger on diesel and gasoline with additives. It varies widely by state (above 2.5% on gasoline in São Paulo; Espírito Santo and Acre sit below the market): see `reports/figuras/premio_uf_*.png`.

![Premium by state](reports/figuras/premio_uf_gasolina.png)

### Model: will the price rise ≥ 0.5% next week?

Test set: the last 26 weeks (December 2025 to June 2026), never used for any decision. Share of rises in the test set: 24%.

| Model | ROC AUC | Average precision | Precision in top 10% |
|---|---:|---:|---:|
| Gradient boosting with oil in BRL | **0.724** | **0.494** | **62%** |
| Gradient boosting without oil | 0.690 | 0.382 | 49% |
| Logistic regression without oil | 0.683 | 0.437 | 53% |
| Logistic regression with oil | 0.652 | 0.387 | 46% |
| Persistence (last week's change) | 0.518 | 0.300 | 42% |

"Oil in BRL" is three features: the change in Brent × USD/BRL over 1, 4 and 8 weeks, measured up to the previous week (the EIA publishes Brent spot with about a one-week lag). Both models were retrained without them, with the same split, seed and hyperparameters.

- **Oil helps the boosting model.** AUC rises from 0.739 to 0.752 on validation and from 0.690 to 0.724 on test. Resampling whole weeks, the gain is +0.013 on validation (90% interval +0.004 to +0.024) and +0.034 on test (+0.004 to +0.068). A rerun on Databricks reproduced the validation gain, but its test interval touched zero, so the decision to keep the feature rests on validation.
- **The test gain depends on one episode.** The test window contains the 2026 Iran war, when Brent went from about US$ 70 to more than US$ 120 between February and March 2026. In much of the test period the 8-week oil change is outside anything seen in training, so the calmer validation gain is the conservative estimate.
- **Logistic regression gets worse with oil** (0.683 to 0.652 on test, and also on validation). The effect is non-linear, so the linear baseline in the table is the logistic model without oil.
- **Oil tells you when, not where.** It is the same for every municipality in a given week. Test AUC by product, with and without oil: gasoline with additives 0.698 / 0.640; regular gasoline 0.698 / 0.654; diesel S10 0.733 / 0.697; ethanol 0.715 / 0.692; diesel 0.759 / 0.738; CNG 0.678 / 0.677.
- **Pass-through takes weeks.** Last week's national change matters most (permutation importance), followed by the local change, price dispersion in the municipality and oil over 4 and 8 weeks. The 1-week oil change barely matters, and week-of-year still hurts: 2.5 years of training data are not enough to learn seasonality.

![Permutation importance](reports/figuras/importancia_features.png)

### Does the barrel reach the pump?

Weekly average retail price in Brazil (ANP) against Brent in BRL per liter, from 2017 to November 2026.

![Barrel and pump](reports/figuras/barril_e_bomba.png)

Cumulative pass-through per 1% rise in oil in BRL (90% block-bootstrap interval in parentheses):

| Product | Period | 4 weeks | 8 weeks | 16 weeks |
|---|---|---:|---:|---:|
| Regular gasoline | to May 2023 (import parity) | 0.17% | 0.23% | 0.30% (0.20 to 0.44) |
| Regular gasoline | May 2023 onward | 0.09% | 0.07% | 0.06% (−0.13 to 0.18) |
| Diesel S10 | to May 2023 (import parity) | 0.16% | 0.22% | 0.33% (0.21 to 0.48) |
| Diesel S10 | May 2023 onward | 0.25% | 0.29% | 0.35% (−0.02 to 0.62) |

- Until May 2023, gasoline and diesel passed through about 30% of an oil price rise within four months.
- After Petrobras dropped import-parity pricing, gasoline pass-through fell to 6% and is indistinguishable from zero. Diesel stayed near 35% and got faster, but with a wide interval (183 weeks and few large shocks).
- The estimate is an OLS regression of weekly pump-price changes on oil changes in the same week and the 16 previous weeks. It does not separate tax changes or pricing decisions.

![Pass-through](reports/figuras/repasse_do_barril.png)

### Scenarios: what if oil rises or falls?

Starting point: week of 2026-11-09, Brent at US$ 92.8, USD/BRL at 5.59, gasoline at R$ 6.48 and diesel S10 at R$ 7.29 per liter. Pump price 16 weeks after the oil jump (90% interval):

| Scenario | Oil in BRL | Gasoline, current pass-through | Diesel S10, current pass-through | Gasoline, if import parity returned |
|---|---:|---|---|---|
| Oil and USD stay where they are | 0% | R$ 6.41 (6.33 to 6.47) | R$ 7.05 (6.82 to 7.20) | R$ 6.25 (6.13 to 6.32) |
| Escalation: Brent back to 12-month peak (US$ 127) | +37% | R$ 6.53 (6.17 to 6.76) | R$ 7.88 (7.01 to 8.55) | R$ 6.87 (6.64 to 7.14) |
| Escalation with USD at series high (R$ 6.19) | +52% | R$ 6.57 (6.09 to 6.89) | R$ 8.17 (6.99 to 9.10) | R$ 7.09 (6.79 to 7.47) |
| Relief: Brent back to 12-month low (US$ 61) | −34% | R$ 6.25 (5.88 to 6.80) | R$ 6.09 (5.36 to 7.18) | R$ 5.51 (5.12 to 5.75) |

- **The risk is in diesel.** In a new escalation it rises about 8% (R$ 0.59 per liter); gasoline, less than 1%.
- **Pricing policy matters as much as oil.** The same escalation gives +0.8% on gasoline with today's pass-through and +6% if import parity returned.
- **These are conditional calculations, not forecasts.** Assumptions come from the series itself, oil jumps once and stays, pass-through is symmetric, and taxes, price trends and policy changes are left out.

![Scenarios](reports/figuras/cenarios_bomba.png)

### COVID, wars and food

Change over the six months after the month before each shock:

| Event | USD/BRL | Oil in BRL | Diesel S10 | World food (BRL) | Food in Brazil | Headline IPCA |
|---|---:|---:|---:|---:|---:|---:|
| COVID (Mar 2020) | +26% | +1% | −10% | +23% | +4.4% | +0.2% |
| Ukraine (Feb 2022) | −3% | +26% | +36% | −1% | +8.6% | +4.2% |
| Gaza (Oct 2023) | +1% | −8% | −4% | +4% | +5.0% | +2.5% |
| Iran, 12-day war (Jun 2025) | −6% | −7% | −1% | −9% | −1.2% | +1.1% |
| Iran, Strait of Hormuz (Mar 2026) | −1% | +27% | +13% | +2% | +3.0% | +2.1% |

- **COVID:** over 12 months food rose 15.0% in Brazil vs. 5.2% headline inflation. Diesel was falling; the rise came with the dollar and with world food prices in BRL (+48% in 12 months), not fuel.
- **Correlation exists but is modest.** Monthly food inflation tracks the diesel change of one and two months earlier (0.24 and 0.23) and world food prices (0.27 and 0.32 in USD). A two-channel regression (world food in BRL and diesel) explains 23% of monthly variation (15% adjusted), and about a third of the food-inflation acceleration from pre-COVID (0.23%/month) to March 2020–December 2022 (0.93%/month).
- **It is descriptive.** An event is a date and shocks overlap; the table shows what happened after each one, not the cause. ANP did not survey prices in September 2020, so that month's diesel value is interpolated.

![Events and food](reports/figuras/eventos_e_alimentos.png)

## Architecture

```text
ANP (zip) ─► UC Volume /Volumes/workspace/anp/bruto (unzipped in the volume)
   bronze_precos           raw text + source file
   silver_precos           typed, 1 row per station/product/day  ─┐ liquid clustering
   silver_quarentena       rejected rows + reason                 │ (product, week)
   gold_mercado_semanal    state × municipality × product × week ─┘
   gold_bandeira_semanal   national median by brand
   gold_nacional_semanal   national median and changes
   gold_features           features + target  ◄── gold_brent_semanal
   └─► scikit-learn + SciPy + MLflow (model, metrics, charts)

Brent (EIA) and USD/BRL (Central Bank of Brazil) ─► referencias/*.csv ─► UC Volume
   bronze_brent, bronze_dolar ─► silver_referencias_diarias ─► gold_brent_semanal

Weekly pump prices (ANP), IPCA (IBGE), world food prices (IMF) ─► referencias/*.csv ─► UC Volume
   silver_bomba_brasil ─► gold_repasse_semanal (pass-through, scenarios)
                       ─► gold_macro_mensal    (event study)
```

## Design decisions

- **Defensive parsing:** BOM, `;` separator, decimal comma, quoted fields with line breaks, and a header check on every file (`enforceSchema=false`).
- **ANSI mode on:** every parse uses `try_cast`/`try_to_timestamp`, and bad rows go to quarantine with a reason instead of failing the job or becoming silent nulls.
- **Exact median:** `percentile_approx(x, 0.5)` returns the lower median, which would bias the premium in small municipality × week groups, so the pipeline uses the exact `median`.
- **A missing week is not the previous week:** ANP does not visit every municipality every week; changes are computed only when the previous week actually exists.
- **Fair premium:** Ipiranga is compared only with competitors in the same municipality and week, and only when there are at least 2 competitors. `RAIZEN MIME` counts as Raízen.
- **No look-ahead on oil:** week *t* gets the oil change measured up to *t−1*, which is what the pipeline could actually produce when predicting *t+1*.
- **Bad reference data stops the load:** malformed rows, NaN, out-of-range values or empty files fail the pipeline, and if oil is missing in more than 10% of `gold_features` weeks, the Gold step fails instead of writing a null feature.
- **Adversarial reviews before publishing:** the issues they found (lower median, old brand names, the CNG `m3` unit, random-sample early stopping, a look-ahead in the oil feature, NaN passing validation, weak tests) were fixed and covered by tests.

## Getting started

### Databricks (Free Edition)

1. **Workspace → Create → Git folder** with this repository's URL.
2. Run `notebooks/00_preparar_unity_catalog` (creates the `anp` schema and the `bruto` volume). Upload the ANP zips (`ca-YYYY-SS.zip`, from the [ANP open-data page](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/serie-historica-de-precos-de-combustiveis)) to *Catalog → workspace → anp → Volumes → bruto*, then run the notebook's last cell to unzip them. Brent and USD/BRL need no upload: the notebooks copy `referencias/*.csv` from the repo.
3. Run `01_bronze_silver_gold`, then `02_analise_e_modelo` (logs to the MLflow experiment `/Users/<you>/anp-alta-de-preco`).
4. Run `03_repasse_e_cenarios`. It only uses `referencias/` and depends only on notebook 00.

Catalog and schema are notebook widgets (`catalogo`, `esquema`; defaults `workspace` and `anp`). No credentials or environment variables are required.

### Local

Requires Python 3.11+ and Java 17.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
python scripts/rodar_local.py --origem data/raw/csv   # unzipped ANP CSVs in this folder
python scripts/rodar_local.py --etapas repasse        # pass-through, scenarios and events only
python scripts/baixar_referencias.py                  # optional: refresh the series in referencias/
```

On Windows the script defaults to `--modo memoria` (in-memory checkpoints), because Spark needs Hadoop's `winutils.exe` to write to disk there. On Linux and macOS the default is `--modo parquet`. The full local run over 3 million rows takes about 5 minutes (stage timings in `reports/metricas_modelo.json`).

## Data sources

- [ANP, historical fuel price series](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/serie-historica-de-precos-de-combustiveis) (open data). These files are **not** in the repository (`data/` is in `.gitignore`).
- Brent spot (Europe Brent FOB, US$/barrel): U.S. Energy Information Administration, via [FRED series DCOILBRENTEU](https://fred.stlouisfed.org/series/DCOILBRENTEU).
- USD/BRL PTAX (sell): Central Bank of Brazil, [SGS series 1](https://www3.bcb.gov.br/sgspub/).
- Weekly average retail fuel prices in Brazil: ANP, [historical price survey](https://www.gov.br/anp/pt-br/assuntos/precos-e-defesa-da-concorrencia/precos/precos-revenda-e-de-distribuicao-combustiveis/serie-historica-do-levantamento-de-precos).
- Headline IPCA and food & beverages IPCA: IBGE, via Central Bank of Brazil SGS series 433 and 1635.
- World food price index: IMF, via [FRED series PFOODINDEXM](https://fred.stlouisfed.org/series/PFOODINDEXM).
- 2026 event dates: [World Bank](https://blogs.worldbank.org/en/opendata/strait-of-hormuz-disruption-sends-oil-prices-surging), [CNBC](https://www.cnbc.com/2026/04/21/oil-price-iran-war-middle-east.html) and [Diário de Pernambuco](https://www.diariodepernambuco.com.br/economia/2026/03/11709805-petrobras-reajusta-preco-do-diesel-nas-refinarias-em-116-para-rs-365-por-litro.html).

All data are real public data; reuse is subject to each provider's terms. The reference series (about 350 KB) are committed in `referencias/` so the pipeline runs the same locally, in CI and on Databricks. Five are stored as published; the ANP weekly series is converted from `.xlsx` to CSV by `scripts/baixar_referencias.py` (Spark does not read `.xlsx`), which validates the content before writing.

## Limitations and next steps

- The model's test-set gain from oil depends largely on one extreme episode (the 2026 Iran war); the validation gain is the more reliable estimate.
- The 1/4/8-week oil horizons were fixed before looking at any model metric, but after an exploratory pass-through analysis that used the whole series, including the test period.
- Row order coming out of Spark changes the boosting result in the third decimal (about 0.001 AUC between identical runs).
- Pass-through and scenarios do not separate tax changes (the 2022 cuts, the 2023 reinstatement) or pricing decisions, and the event study is descriptive.
- Next: the open branch `fracao-explicada-alimentos` adds uncertainty and sensitivity analysis to the share of the food-inflation acceleration explained by the two channels.

## License

[MIT](LICENSE)
