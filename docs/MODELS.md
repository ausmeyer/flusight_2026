# Model design and changes

The prospective study window is the 2026–27 FluSight season. The implementations are in `src/mighte/core.py`, `src/mighte/panel_ar.py`, and the target-specific modules under `src/mighte/`. The feature definitions and ensemble weights remain fixed. Report results separately before and after the change below.

All hospitalization components derive both predictors and training labels from Base's reconstructed and historically adjusted hospitalization series. Raw hospitalization observations update that series and provide the observed outcomes for dashboard display and accuracy scoring.

**Hospitalization spread change planned for the 2027-01-02 reference date.** Through 2026-12-26 the four rolling folds could include recent outcomes predicted by models fitted years earlier. Wide intervals early in 2026–27 prompted a comparison on revised 2023/24–2025/26 data and the switch to weekly center refits. The early 2026–27 forecasts informed the design and cannot independently validate the change.

## Boosted components

MIGHTE-Base hospitalization, the wastewater-only component and the NSSP-only component preserve the selected **joint-base / no-donor / corrected conditional Gaussian NLL** recipe. The ED component applies the same recipe to percentage-point ED history (observed NSSP plus the ILINet-based proxy described in [DATA.md](DATA.md)), with wastewater as the external predictor. It is a separate fit; it is not trained as an auxiliary response in the hospitalization model.

- Own-history lags: 1, 2, 3, 4, 5, 6, 8, 12, 26, 52 weeks; differences, percentage changes, rolling means/spreads, seasonal harmonics, regime indicators, location indicators, and lagged national summaries.
- No individual donor-state features. The legacy `donor_lags` field also enters the shared national lag-set definition, so it is retained in the ported runtime record; it does not enable donor features.
- Wastewater: within-site weekly median log10(PMMoV-normalized influenza A + 1e-5), then an equal-site national median; at least ten sites. Level and 1-, 2-, 4-week lags; lookup ends one week before the observation anchor and allows at most one further week of staleness.
- NSSP hospitalization covariate: national influenza ED percentage level and 1-, 2-, 4-week lags with availability indicators. The ED target's own history replaces this covariate block in its model.
- Hospitalization Gaussian response: log1p(y[t+h]) − log1p(y[t]); direct pooled horizons h=1..4. Integration uses only the observed anchor value.
- ED Gaussian response: logit(p[t+h]) − logit(p[t]), where p is the ED proportion. Predictor histories remain in percentage points. Input proportions are clipped to [0.00005, 0.99995] before taking log-odds; the lower boundary is half the observed 0.01-percentage-point reporting increment. The boundary is fixed in `ed_target_transform`, recorded with each fit, and does not alter raw truth. Quantiles use the inverse logit after adding the anchor log-odds; output quantiles are not floored at the input boundary.
- LightGBM runs with `deterministic` (Stage 1 also column-wise); otherwise results change under heavy CPU load. These settings reproduce the study's stored forecasts.
- Stage 1: 250 LightGBM L2 boosting rounds. Stage 2: 120 rounds of conditional Gaussian log-sigma NLL on out-of-sample Stage 1 errors. No model-scale spread cap. Numerical clipping only protects exponential calculations.
- Hospitalization spread (Base, wastewater-only, NSSP-only and the fallback) uses the four preceding October–September seasons plus the current season to date. At each eligible Saturday, one Stage 1 model fits all training rows with target dates through that Saturday and forecasts leads of one to four weeks. Only leads with targets through the current anchor enter Stage 2. Each component saves row indices and centers in `weekly-refits.npz` and shares that training set across its 100 Stage 2 fits. The production center fits and medians are unchanged.
- These historical errors use the current run's revised, interpolated and adjusted history ([DATA.md](DATA.md)). The date cutoff applies to training labels. Preprocessing is performed once per run, so the errors approximate past forecasts without recreating historical data vintages or the issued 100-fit medians.
- ED spread: each fit uses its own four rolling folds, the study recipe. Weekly refits lowered ED interval coverage below nominal in 2023/24–2025/26, so ED keeps the original.
- Each fit samples 80% of observed seasons without replacement; 100 fits. The output is the pointwise median of their quantiles, exactly as in the chosen study implementation. Missing bags fail the run rather than silently changing the model.
- Seed: 20260429 + 100000. Season selection also incorporates the anchor timestamp; tree seeds match the study's joint-base profile.

The operational port matches target observations by exact calendar date, and inputs are reindexed to complete weekly grids before constructing lags. It rejects in-sample fallback when out-of-fold spread fitting cannot be completed. Regression fixtures check the original rolling-fold recipe and verify that weekly refits preserve hospitalization medians.

## MIGHTE-Base-Ordinal

A separate pooled five-class LightGBM classifier supplies the hospitalization rate-change probabilities within the MIGHTE-Base submission. It uses the same hospitalization, seasonality, wastewater level/lags 1, 2, 4 and national NSSP level/lags 1, 2, 4 feature table as Base, with identical source availability rules. Each of 100 season-resampled fits minimizes multiclass log loss for 250 boosting rounds. Final probabilities are the arithmetic mean across fits. This component does not use or categorize Base's quantitative forecasts. See [ORDINAL.md](ORDINAL.md) for the label construction and audit.

MIGHTE-Base also includes a separate direct peak-height regression when `peak_height` is enabled. It uses completed-season maxima from Base's reconstructed and historically adjusted hospitalization series as labels, the same series for predictors plus surveillance lags, and Gaussian spread learned from whole-season forward predictions. See [PEAK_HEIGHT.md](PEAK_HEIGHT.md) for the seasonal window, fitting and preview workflow.

With `peak_timing` enabled, MIGHTE-Base includes a binary past-peak classifier and a conditional two-stage forecast of future peak timing, using the same reconstructed history, seasonal predictors and wastewater/NSSP lags. See [PEAK_TIMING.md](PEAK_TIMING.md) for the construction and probability support.

## MIGHTE-Linear

Direct partially pooled Gaussian autoregression of log1p changes. Shared features include origin log level; differences at 1, 2, 3, 4, 8, 12, 26, 52 weeks; rolling moments; cross-state hospitalization summaries; seasonal harmonics and regime indicators. Before standardization, the mean design centers origin log level within each location using only eligible complete training rows at that forecast origin. Test rows use those same training centers. The mean design includes location intercepts, horizon interactions and ridge-shrunk state deviations for centered current level and the two most recent differences. A linear log-scale model retains the original uncentered current level, absolute change, rolling spread, national spread, horizon and season indicators; integration also retains the observed uncentered anchor level. Five coordinate iterations alternate penalized mean and scale fits, followed by a final scale fit. All penalties and iteration limits are preserved in `config/settings.json`. No June–August exclusion or new recalibration is introduced.

## MIGHTE-Nsemble

At every location, horizon and quantile: `(WW-only + NSSP-only + centered Linear) / 3`. The Linear component is the same fit used for the MIGHTE-Linear submission. All three components must contain identical keys. This uses the internal unrounded quantiles; integer rounding occurs only on final hospitalization output. It does not include the combined-covariate Base model and never adapts weights from recent WIS.

## Target conventions

The anchor is reference Saturday minus seven days. Horizons 0–3 correspond to anchor leads 1–4. Prospective runs require fresh inputs from the scheduled release day (normally Wednesday, with dated holiday exceptions). Missing inputs use the fallback described in [DATA.md](DATA.md); no location or horizon is omitted. National forecasts are model outputs, not a sum of state quantiles. Training proxies/interpolated gaps are never scored as observed truth.

ED forecasts use a Gaussian working distribution for changes in log-odds and are exported as proportions bounded to [0,1] by the inverse link. This replaces log1p of percentage points, whose additive offset was one percentage point. The boundary convention handles rounded zeros; it is not an estimated correction for reporting or backfill. A bounded link and a successful numerical fit do not establish interval calibration, which requires observed forecast outcomes. The pipeline flags ED quantiles above 0.25 and weekly admission quantiles above 30% of population for review without truncating them. Hospitalization forecasts must be nonnegative integers.

The first center fit estimates an L2 conditional mean on transformed changes. Because the working conditional distribution is Gaussian, that location parameter also defines its median. The concise metadata therefore describes median and spread without claiming joint optimization of both parameters or adding bagging details to the public synopsis.
