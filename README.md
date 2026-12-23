# From Scores to Cost-Optimal and Fair Decisions in Credit Default Prediction

Code, results and paper for a study of how evaluation practice changes the conclusions a lender draws from credit
default models, and a leakage-free decision pipeline that turns model scores into **calibrated, cost-optimal and
fair** accept/refuse decisions.

Case study: V. Chang et al., *Annals of Operations Research* 354:247–271 (2024/25),
[doi:10.1007/s10479-024-06134-x](https://doi.org/10.1007/s10479-024-06134-x), on the Taiwan credit card data;
second benchmark: Statlog German Credit. Paper: [`paper/main.pdf`](paper/main.pdf) (IEEE conference format).

![Architecture of the proposed pipeline](figures/fig_architecture.png)

## Research questions and answers

| RQ | Question | Answer (both data sets, 5x2 CV) |
|---|---|---|
| RQ1 | How much does over-sampling before the train/test split inflate the test AUC? | 77–94% of test defaulters are copied into training; random-forest AUC 0.76–0.78 → 0.96–0.98 |
| RQ2 | How much do the leading classifiers, including a glass-box model, differ in AUC and in the lender's cost? | Little: at most 0.005 AUC (0.002 after tuning) and 11 per 1,000 clients in cost; the glass-box EBM matches gradient boosting |
| RQ3 | Does over-sampling the training data improve ranking, and how does it change the PDs? | Ranking unchanged (\|ΔAUC\| ≤ 0.006); mean PD 0.22 → 0.42; isotonic calibration repairs it |
| RQ4 | Do calibrated PDs make 1/(1+k) as good as direct cost tuning, and how much does it save over fixed and F1 thresholds? | Yes, practically the same decisions; up to 34% lower expected cost than the published F1 threshold |
| RQ5 | At what extra cost do deterministic group thresholds reduce equalized-odds gaps, and which gaps exceed sampling noise? | Taiwan age gap 0.155 → 0.034 for +0.7 per 1,000 clients (→ 0.022, noise level, for +8.8); small-group gaps are mostly noise; the German age gap persists |

## Contributions

1. **Leakage audit** of a widely cited published study, with an exact-copy leakage share.
2. **Cost-optimal fair thresholding (CFT):** building on the known result that fair cost-optimal decisions are group
   thresholds (Corbett-Davies et al. 2017; Menon & Williamson 2018), a deterministic, auditable rule that minimizes the
   lender's cost under an equalized-odds budget (`src/decide.py`), priced against Fairlearn's randomized post-processing and the cost-optimal randomized rule (B7).
3. **Within-class permutation test** for fairness gaps (following DiCiccio et al. 2020), which shows which gaps exceed
   sampling noise.
4. **Ablation** over two data sets and tuned models: calibration and the cost-based rule matter more than the classifier.

## Repository layout

```
├── reproduce.sh            one command: data → experiments → figures/tables → paper
├── requirements.txt        direct dependencies (pinned); requirements-lock.txt = full environment
├── data/                   README with sources; raw files are downloaded, not committed
├── notebooks/            the project as ordinary notebooks (00 setup → 06 figures), outputs saved
├── src/
│   ├── download_data.py    fetch UCI 350 (Taiwan) and UCI 144 (German)
│   ├── common.py           paths, loading/cleaning, ECE, plotting defaults
│   ├── datasets.py         data registry: load("taiwan" | "german") → X, y, protected groups
│   ├── engine.py           the 12 classifiers and the leakage-free fold job (inner OOF + calibration)
│   ├── decide.py           cost, Bayes threshold, CFT, fairness gaps
│   ├── study_a.py          Taiwan: RQ1 leakage, RQ2 benchmark, RQ3 calibration, RQ4 costs, explanations, RQ5 fairness
│   ├── study_ext.py        German data, nested hyperparameter tuning, EOD noise floor
│   ├── study_abl.py        preprocessing ablation (no scaling, undocumented codes kept)
│   ├── study_rev.py        review checks: permutation test, 5x2cv F-test, raw cost-tuned threshold, group calibration
│   ├── study_b7.py         B7 (cost-weighted randomized equalized odds, LP) and the cost-EOD frontier
│   ├── summary_stats.py    trivial baselines (refuse/accept all) and 95% CIs
│   ├── paper_figs.py       paper figures (IEEE style)
│   └── make_tables.py      ablation table for the paper
├── results/                every number of the paper as JSON (A1–A5 Taiwan, E1 German, E2 tuning, E3 old noise floor (superseded by R1), E4 ablation, E5 baselines and CIs, R1 review checks, R7 B7 and frontier)
├── figures/                PNG previews of all figures
├── paper/                  LaTeX source (main.tex, refs.bib, figures/, tables/) and main.pdf
└── DECISIONS.md            log of every design decision, with the reason
```

## Notebooks (start here)

[`notebooks/`](notebooks/) holds the whole project as ordinary Jupyter notebooks: the code of each script in `src/`
split into cells, run top to bottom, with the outputs (logs, tables, figures) saved under each cell. They can be read on
GitHub without running anything. Run order 00 → 06; each notebook starts with `%run ./00_setup_data_models_decisions.ipynb`.
With the cached predictions in `results/*.joblib` the whole set runs in about 25 minutes; the numbers match the
committed `results/` (identical, or within 4e-6 relative floating-point noise).

| Notebook | Script(s) | Content |
|---|---|---|
| [`00_setup_data_models_decisions`](notebooks/00_setup_data_models_decisions.ipynb) | `common`, `datasets`, `download_data`, `engine`, `decide` | data, models, metrics, calibrators, decision rules, CFT |
| [`01_taiwan_study_RQ1_to_RQ5`](notebooks/01_taiwan_study_RQ1_to_RQ5.ipynb) | `study_a` | leakage, benchmark, calibration, costs, explanations, fairness (Taiwan) |
| [`02_german_and_tuning`](notebooks/02_german_and_tuning.ipynb) | `study_ext` | German data, nested tuning, EOD noise floor |
| [`03_permutation_test_and_B7`](notebooks/03_permutation_test_and_B7.ipynb) | `study_rev`, `study_b7` | permutation test, 5x2cv F-test, B7 and the cost-EOD frontier |
| [`04_preprocessing_ablation`](notebooks/04_preprocessing_ablation.ipynb) | `study_abl` | pre-processing ablation |
| [`05_baselines_and_confidence_intervals`](notebooks/05_baselines_and_confidence_intervals.ipynb) | `summary_stats` | trivial baselines, 95% CIs |
| [`06_paper_figures_and_tables`](notebooks/06_paper_figures_and_tables.ipynb) | `paper_figs`, `make_tables` | the paper's figures and ablation table |

## Reproduce

```bash
# 1. environment (Python 3.12; uv or plain venv + pip)
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
# 2. everything (data download, all experiments, figures, tables, PDF)
bash reproduce.sh --fresh
```

Without `--fresh` the study scripts reuse cached cross-validation predictions in `results/*.joblib` if present.

| Setting | Value |
|---|---|
| Protocol | 5x2 repeated stratified CV (seed 42); inner 3-fold OOF predictions for calibration and every threshold |
| Leakage test | 5 random 75/25 splits (seeds 42, 1, 2, 3, 4), three protocols |
| Models | LR, DT, KNN, RF, NB, LightGBM, AdaBoost, GB, LDA, MLP (library defaults) + XGBoost, EBM |
| Tuning | nested random search, 20 candidates per model, inner log-loss (LR, RF, GB, LGBM, XGB, EBM) |
| Costs | missed defaulter = k, refused good client = 1; k ∈ {1, 2, 3, 5, 10}, main k = 5 |
| Fairness | EOD; CFT with ε ∈ {0.05, 0.02} and a frontier over ε = 0.01–0.10; Fairlearn ThresholdOptimizer; B7 cost-optimal randomized LP (SciPy linprog); within-class permutation test (1,000 draws) |
| Tests | Friedman; Wilcoxon–Holm; combined 5x2cv F-test (main); 5x2cv t-test |
| Software | Python 3.12.16, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, InterpretML 0.7.8, Fairlearn 0.15.0, SHAP 0.54.1 |
| Hardware | AMD Ryzen 7 5800H (16 threads), 14 GB RAM, 8 parallel jobs: about 1 hour for `--fresh` |

## Data

Taiwan credit card clients (UCI 350) and Statlog German Credit (UCI 144), both CC BY 4.0; see
[`data/README.md`](data/README.md).

## Authors

- Muhammad Talha Maaz ([@TalhaMaaz](https://github.com/TalhaMaaz))
- Takreem Atif ([@TakreemAtif](https://github.com/TakreemAtif))
- Dr. Ijaz Hussain (instructor)
