# Decisions log

## Paper choice (3 Dec 2026)
- **D1 Constraint.** The assignment requires a base paper published in 2024–2026. Yeh & Lien (2009), and the other
  two projects in `projecvt/` (heart disease 2019, student dropout 2022), do not qualify.
- **D2 Chosen paper.** Bhandary & Ghosh, "Credit Card Default Prediction: An Empirical Analysis on Predictive
  Performance Using Statistical and Machine Learning Methods", *J. Risk Financial Manag.* 18(1):23, published
  9 Jan 2025, DOI 10.3390/jrfm18010023 (verified via Crossref and OpenAlex; ~50 citations in OpenAlex, Dec 2026).
  Reasons: inside the date window; open access (CC BY 4.0), so the full text could be read and is saved in `papers/`;
  uses the public UCI dataset 350, so results are reproducible and our tested code from `../credit_default_project/`
  can be reused; and it has clear, checkable gaps that match the teacher's checklist.
- **D3 Alternatives considered** (found via Crossref search for 2024+ journal articles):
  - Liu, Zhang & Xiong, *Journal of Forecasting* 2024, DOI 10.1002/for.3080, Bayesian networks on six datasets.
    More prestigious publisher (Wiley), but a harder method to reproduce. Kept as the backup if the teacher rejects MDPI.
  - Lin & Wang, *Risks* 2025, DOI 10.3390/risks13120238, SHAP stability. Also MDPI, and a narrower scope.
  - Wahab et al., *IoT and Cyber-Physical Systems* 2024, DOI 10.1016/j.iotcps.2024.09.001. Less relevant venue.
  - Conference papers (Atlantis Press, SciTePress) were excluded: the assignment asks for a journal.
- **D4 Journal standing.** JRFM is an MDPI journal indexed in Scopus (CiteScore 5.0 for 2025, as reported by MDPI);
  impact-factor figures from aggregators disagree, so we do not quote one.
- **D5 Claims about the paper were checked, not assumed.** Table 5 metrics were recomputed from the Table 4
  confusion matrices (all match to ≤ 0.0001; each matrix sums to 6,000 = the 20% test split). Correlations
  (|r| > 0.2 only for PAY_0, PAY_2–PAY_5), 35 duplicate rows (ignoring ID), and the undocumented codes
  (EDUCATION 0/5/6: 345 rows; MARRIAGE 0: 54 rows) were computed from the UCI file.
- **D6 Today's deliverable** is a discussion brief only (no slides), as requested. The full experiments, paper and
  presentation follow this weekend.

## Paper choice, revised (3 Dec 2026): stronger journal, more citations
- **D7 Superseded D2.** The user asked for a stronger journal and more citations than the MDPI paper (29 Crossref /
  53 OpenAlex citations). Its brief and code are kept in `alternatives/jrfm2025/`.
- **D8 New base paper.** Chang, Xu, Akinloye, Benson & Hall, "Prediction of bank credit worthiness through credit risk
  analysis: an explainable machine learning study", *Annals of Operations Research* 354:247–271 (2025; online
  8 Jul 2024), DOI 10.1007/s10479-024-06134-x, open access. Citations: 99 (Springer page) / 148 (OpenAlex) in Dec
  2026. Springer reports JIF 4.4 (2023) and CiteScore 9.8 (2024). Chosen from an OpenAlex search of 2024–2026 credit
  articles ranked by citations. Its data are the same UCI Taiwan dataset (verified from its descriptive statistics),
  so everything is reproducible and our code carries over.
- **D9 Other strong candidates kept as backups:** Emmanuel, Sun & Wang, *Journal of Big Data* 11:23 (2024), DOI
  10.1186/s40537-024-00882-0 (Springer, 105–135 citations; stacking + information-gain feature selection on the
  Australian, German and Taiwan data; feature selection applied to the full dataset before splitting). Hurlin, Pérignon &
  Saurin, "The Fairness of Credit Scoring Models", *Management Science* 2024, DOI 10.1287/mnsc.2022.03888 (elite
  journal, 127 citations; fairness is its own topic, so our fairness novelty would overlap).
- **D10 The paper's text could only be read in the browser** (Springer blocks scripted downloads). Table 2 was
  transcribed from the Springer table page.
- **D11 Pilot settings.** Models at library defaults (the paper reports no settings). Random over-sampling is done by
  copying defaulters with replacement until the classes are equal. "As described" protocol = over-sample all
  30,000 rows, then a random 75/25 split; 5 seeds (42, 1, 2, 3, 4). Main evaluation = 5×2 repeated stratified CV,
  with 3-fold inner out-of-fold predictions for calibration and thresholds. Fairness uses GB (the paper's chosen
  model) + isotonic calibration with a balanced-accuracy threshold; ThresholdOptimizer is fitted on out-of-fold
  training scores.

## Research direction (7 Dec 2026)
- **D12 Teacher approved N1–N3** (leakage-free testing + calibration; cost threshold; EBM/SHAP/fairness mitigation).
- **D13 Two-part plan, chosen after the citing-paper review** (vault: "Chang - Literature review of citing papers").
  Part A = course IEEE paper = N1–N3 on the Taiwan data (`src/study_a.py`). Part B = journal paper = fair,
  profit-aware accept / review / reject decisions on 5–6 credit data sets, built on Part A's code
  (`src/datasets.py` registry, `src/decide.py` decision rules).
- **D14 Part A settings.** 5x2 repeated stratified CV (enables Dietterich's 5x2cv t-test); calibrators and thresholds
  fitted on inner 3-fold out-of-fold training predictions only; random over-sampling (ROS) only inside training folds;
  cost model: missed defaulter = k, refused good client = 1, k in {1, 2, 3, 5, 10}, main k = 5; fairness model = GB
  (the paper's choice) + isotonic; sensitive attributes sex, age < 25 (Kozodoi et al. 2022), age bands (<30, 30-45, >45),
  marital status. Our mitigation = per-group cost-optimal thresholds under an equalized-odds budget (eps 0.05, 0.02),
  compared with fairlearn's ThresholdOptimizer. Models at library defaults, as the paper reports no settings.
- **D15 Environment.** The earlier shared venv and dataset symlink were removed in the clean-up; the project now has
  its own `.venv` (Python 3.12, uv) and a copy of UCI dataset 350 in `data/raw/`.
- **D16 Data copy.** The UCI download was too slow (about 9 KB/s, no resume), so `data/raw/taiwan_uci350.csv` was
  made from OpenML 42477 (same 30,000 rows in the same order; x1–x23 renamed to the UCI names). Checked against the
  pilot run on the UCI Excel file: same default count (6,636), mean LIMIT_BAL (167,484.3) and mean AGE (35.486). The UCI zip later finished downloading: all 30,000 x 25 cells are identical to the CSV.
  `common.load_raw` reads the Excel file if present, else the CSV.
- **D17 Compute.** Part A runs on the lab PC (dcis-bil-pc-04, 8 cores, 30 GB; no internet, so the Python 3.12
  environment was copied from the laptop). Code in `~/credit2025` there; results copied back here.

- **D18 Course paper drafted (11 Dec 2026).** `paper/main.tex` on the IEEE conference template (IEEEtran, June 2024),
  references in `paper/refs.bib` (journal metadata checked against Crossref). Built with TinyTeX (TeX Live 2026,
  user install in `~/.TinyTeX`, no sudo): `cd paper && latexmk -pdf main.tex`. The A5 figure now shows sex,
  age < 25 and marital status (`study_a.py --plots-only` redraws it from `results/A5_fairness.json`).
  Author block and AI-use statement are placeholders (TODO in main.tex).

- **D19 Paper reframed as a standalone conference paper (12 Dec 2026).** New title "From Scores to Decisions in
  Credit Default Prediction: Leakage-Free Evaluation, Calibrated Cost-Based Thresholds and Cost-Optimal Fairness".
  The general problem (evaluation practice vs what a lender needs; Basel, IFRS 9, EU AI Act) leads, and Chang et al.
  is the case study. Internal labels N1–N3 and A1–A5 removed from the paper (kept only in code, results and notes).
  The fair group-threshold rule is named **cost-optimal fair thresholding (CFT)**: deterministic, unlike Fairlearn's
  randomized thresholds. Added: gap statement, practice checklist, data/code availability statement, 3 regulatory
  references. Figure labels "paper"/"Ours" renamed to "published"/"case study"/"CFT"; `--plots-only` now also
  redraws A1. No results changed (re-run from cache, JSON byte-identical). Paper is 8 pages (page 8 = references).

- **D20 Second data set + tuning (12 Dec 2026).** To answer the two obvious reviewer objections (one data set, default
  settings). New `src/study_ext.py`; `datasets.py` now also loads **Statlog German Credit** (UCI 144, DOI
  10.24432/C5NC77; `data/raw/german/`, downloaded from UCI): 1,000 applicants, 30% bad, 20 inputs → 48 one-hot;
  documented cost matrix = k = 5; protected: sex (A92 = female, 310), age < 25 (149); unaware drops age, personal
  status, foreign worker. `engine.make/fold_job` accept `params`.
  - **E1** whole pipeline on German → `results/E1_german.json` (leakage, 5×2 CV benchmark, ROS, costs incl. Platt
    and refuse-all, fairness with CFT and Fairlearn, proxy AUC).
  - **E2** nested random search (20 candidates; LR full grid of 10; inner 3-fold log-loss on a different split from
    the calibration OOF) for LR, RF, GB, LGBM, XGB, EBM on both data sets → `results/E2_tuning.json`,
    `figures/E2_tuning.*`. ~45 min on 16 cores (laptop).
  - **E3** EOD noise floor (group labels shuffled within test folds, 200×) → `results/E3_eod_noise_floor.json`.
  - Findings: leakage, ties, ROS→PD shift and cost-rule advantage all replicate; tuning narrows Taiwan top-5 to
    0.782–0.784 AUC (LGBM first, +0.002 vs GB/EBM, significant but negligible); German changes within noise; CFT
    fails to beat noise on German (age < 25 floor 0.068); Taiwan marital gap 0.082 vs floor 0.069 = mostly noise.
  - Paper: new subsections "Generalization to the German Credit data" and "Effect of hyperparameter tuning",
    Tables V–VI, noise floor in methods; abstract/intro/discussion/conclusion updated. Now 9 pages (refs on 8–9).
  - Caches (`results/*.joblib`) are git-ignored and shipped only in the optional cache zip.

- **D21 Final paper evaluation (12 Dec 2026).** Reviewer-style check in `paper/REVIEW.md`: 480 numbers verified
  against results JSON (0 mismatches), derived % recomputed, 39/39 references cited, regulatory refs checked on
  EUR-Lex/BIS/IFRS sites. Fixed: tuned-tie overclaim (tuned LGBM +0.002 AUC is significant), grammar, German
  details in limitations/methods, results roadmap. Open: page limit (9 pages now), authors, AI-use statement, code link.

- **D22 Page length (12 Dec 2026).** Paper delivered as is (9 pages) to the instructor first; cut pages only if he
  asks (options ready in `paper/REVIEW.md`). Next: presentation.

- **D23 Restructure to the instructor's required format (18 Dec 2026).** The instructor specified the paper
  structure (and the IEEE template `projecvt/template.pdf`): PGS introduction (problem / gaps / solution, ~1,000 words,
  ~40 citations) with RQs and a system-architecture figure; related-work comparison table; mathematical problem
  formulation; data-set details; base methods; proposed method + metrics; experiment parameters table; results by RQ;
  ablation (incl. preprocessing); failure analysis; conclusion stating support/rejection per RQ; future work; at least
  3 truly novel contributions. Done: `paper/main.tex` rewritten (old version in `paper/archive/`), title without
  subtitle (template rule), TikZ architecture `paper/figures/arch.tex`, new single-column figures in 8 pt Times
  (`src/paper_figs.py`), CFT as Algorithm 1, 27 new verified references (66 total; checked via Crossref/OpenAlex,
  including the closest prior work Wang 2026, Xin 2026, Khalili 2026, Ellis 2026), new preprocessing ablation
  (`src/study_abl.py` → `results/E4_preproc_ablation.json`), generated ablation table (`src/make_tables.py`).
  Repository prepared for GitHub: README, `reproduce.sh`, `src/download_data.py`, `data/README.md`, direct
  `requirements.txt` + `requirements-lock.txt`, `.gitignore` excludes internal notes. Draft = 9 pages; final must be
  6 pages after the instructor's feedback. Submission: Monday 21 Dec 2026.

- **D24 Instructor style study (18 Dec 2026).** Read the instructor's two 2026 J. Supercomputing papers (CuraSage,
  BERTopic TTM) in full via PIEAS access; the ASOC survey was blocked and the FIT 2026 papers are not online yet. Both papers
  share one skeleton: notation table, family-level related-work table (strength / weakness / how addressed), basic methods
  + selection rationale, Algorithm 1, configuration table, trivial and ablation baselines, mean ± SD [95% CI] +
  significance table, stratified analysis, candid Limitations + Future work subsections, GitHub link. Gap list in
  `study_vault/Instructor paper style analysis.md`.

- **D25 Instructor-style changes applied (18 Dec 2026).** Added to the paper:
  - a Fig. 1 walk-through in the introduction;
  - contributions as a list ("A novel ... Unlike ...");
  - a notation table;
  - the trivial baseline B0 (refuse / accept all) and a selection rationale for the baselines;
  - 95% t intervals over the folds;
  - a computational-cost note;
  - Limitations and Future work as subsections.

  New script `src/summary_stats.py` writes `results/E5_summary.json`. Honest new finding: at k = 10 the proposed rule is only 9% cheaper than
  refusing everyone, and the published 0.27 threshold is dearer than refusing everyone. To stay at 9 pages:
  - related-work table rows were shortened to one line each;
  - the verdict table was compacted;
  - figures were made about 8% shorter;
  - repeated text was trimmed.

## D26 (18 Dec 2026): minor review issues fixed for the course submission
An external review listed six major and eight minor issues. For Monday's course submission only the minor ones were fixed; the major ones are deferred to the journal version (see the publication plan outside this repo).
- "removes the age disparity" became "reduces the age gap from 0.155 to 0.034" (abstract, RQ5, contribution (ii), verdict table).
- "solved exactly" became exact over a grid of 42 candidate thresholds per group (Sec. III-D, Alg. 1).
- Metrics: Wilcoxon on ten overlapping folds is anti-conservative and its minimum p is 0.002, so rankings rest on the 5x2cv test; Holm covers each best-versus-others family.
- Threshold transfer was checked and stated (`summary_stats.py`, `E5_summary.json`): KS 0.013 and refusal rate 39.9% vs 39.8% (Taiwan); KS 0.056 and 73.7% vs 76.7% (German).
- Disparate treatment is now stated in the CFT description.
- Introduction in the present tense.
- Fig. 1 has fewer words per box.
- Kamiran et al. (2012), on reject-option classification, added to Future Work.
- All cited references were checked against Crossref, DataCite and arXiv.
The paper is still 9 pages.

## D27 (19 Dec 2026): review items 1–6 applied (text only), still 9 pages
1. RQ2 corrected: the leading models differ by at most 0.005 AUC (0.002 after tuning), not "tied / within 0.002". Their costs at k = 5 differ by at most 11 per 1,000 clients (EBM 548.5, GB 554.5, LGBM 559.3), far less than the decision components change. The abstract, the RQ2 answer and the verdict ("Rejected (small gaps)") were updated.
2. Chang et al. softened to "consistent with this protocol effect" and "matching the row published for LR". One sentence added: the case study was chosen because its protocol is common, not to single it out.
3. Fairlearn claim qualified to "in most settings". The age-band exception at ε = 0.02 is stated (CFT 42.9 at EOD 0.026 vs Fairlearn 31.6 at 0.031).
4. The RQ4 headline now leads with "1/(1+k) on calibrated PDs equals direct cost tuning" and adds the k = 10 caveat (only 9% cheaper than refusing everyone).
5. Corbett-Davies et al. 2017, Menon & Williamson 2018 and DiCiccio et al. 2020 are cited (checked on Crossref and PMLR). Contributions (ii) and (iii) are reworded, and Related Work states that the paper is an integrated, priced audit, not a new optimality result.
6. The noise floor is described as a reference value, not a formal test.

To stay at 9 pages:
- the four result figures were made about 5% shorter;
- captions were shortened;
- the computational-cost paragraph was folded into the hardware row of Table IV;
- repeated sentences were removed (German AUC list, recall at 0.5, the RQ1 sentence that repeated RQ3, the tuned-GB cost).

## D28 (19 Dec 2026): research questions rewritten
- Each RQ now asks for a measurable outcome: AUC inflation; the AUC and cost gaps between the leading classifiers; ranking and PDs under ROS; 1/(1+k) against direct cost tuning and against fixed/F1 thresholds; the extra cost of deterministic group thresholds and which gaps exceed noise.
- The RQ5 answer and all verdict-table hypotheses now match the new wording. RQ5's verdict is "Partly (large groups)".
- Still 9 pages.

## D29 (19 Dec 2026): review Groups A and B applied (new script `src/study_rev.py`, `results/R1_review_checks.json`)

**Group B, new checks from the cached predictions:**
- **Permutation test** (review major 2). Group labels are shuffled within each class, B = 1,000; one draw is the mean test EOD over the ten folds. This replaces the 200-permutation mean "noise floor" (old E3 kept, superseded).
  - Taiwan: sex 0.027 (p = 0.001), age < 25 0.155 (p = 0.001) and age bands 0.063 (p = 0.001) are real; marital 0.082 is not (p = 0.15).
  - CFT ε = 0.05 leaves a small real age gap (0.034, p = 0.016); ε = 0.02 reaches noise level (0.022, p = 0.59).
  - German: the sex gap is noise (0.045, p = 0.76); the age gap is real (0.099, p = 0.014) and stays real after CFT (0.079, p = 0.002). The old text said "close to the noise floor"; corrected.
  - Table VI now marks significant gaps with * and gives the 95th percentile of B5's null. Fig. 5 shades B5's 95th percentile.
- **Raw cost-tuned threshold** (review item 9). It gives practically the cost of 1/(1+k) on isotonic PDs: within 1.0 per 1,000 (Taiwan) and 2.6 (German) for GB, LGBM and LR at every k, with p ≥ 0.07. So calibration removes the tuning, not cost.
- **CFT test violation rate.** For age < 25 the test EOD exceeds ε in 20% (ε = 0.05) and 50% (ε = 0.02) of the folds; for the marital "other" group in 80%.
- **Calibration within groups.** Taiwan PDs are calibrated within groups (ECE ≤ 0.03). German PDs underestimate the risk of applicants under 25 (mean PD 0.348 vs default rate 0.409).
- **Other cost ratios.** The Taiwan age result holds at k = 2 (0.097 → 0.018, +1.2) and k = 10 (0.221 → 0.040, +7.0).
- **Combined 5x2cv F-test** (Alpaydın 1999) is now the main test, with Wilcoxon and the t-test kept as secondary.
  - RQ2: EBM vs GB p = 0.16; EBM vs the others p ≤ 0.024; German p ≥ 0.46; tuned LGBM vs GB 0.018 and vs EBM 0.011; tuned EBM vs GB 0.52; German tuned p ≥ 0.19.
  - RQ4: Taiwan differences p ≤ 0.04. German k = 1 p = 0.034. German k = 10 F1 vs Bayes is not significant (p = 0.14), although Wilcoxon gives 0.002; the paper now says so.
  - Ablation stars use the F-test; no star changed.

**Group A, text:**
- README matches the paper.
- Acknowledgment / AI-use statement added (merged with Data and Code). The authors must approve the wording.
- "Limitations and threats to validity": selection bias from accepted applicants only.
- Abstract shortened.
- Table I: Gunnarsson, Khalili and Hurlin replaced by Corbett-Davies, Menon–Williamson and DiCiccio.

**To stay at 9 pages:**
- Removed citations: Guo 2017, Niculescu-Mizil 2005, Baesens 2003, Brown 2012, Dastile 2020 (redundant or old).
- Settings table rows merged; several sentences tightened.

## D30 (21 Dec 2026): B7 and the cost–EOD frontier (review major 3; new script `src/study_b7.py`, `results/R7_b7_frontier.json`)

- **B7, cost-weighted randomized equalized odds.** Hardt et al.'s post-processing LP with the lender's cost as the objective, over the same candidate thresholds as CFT plus "refuse all" and "accept all", solved with SciPy `linprog` (HiGHS). Test decisions are sampled (random_state SEED + f), as for Fairlearn.
- **Bound check passed.** On the OOF training predictions the LP cost is never above CFT's (max difference 0.0 in every setting), as the theory says.
- **B7's fairness does not transfer to the test folds.** It sits exactly on the training budget, so its test EOD is at or above ε (Taiwan age < 25: 0.032 for ε = 0.02). For small groups it does not reduce the gap at all (Taiwan marital ≥ 0.096; German age ≥ 0.111, sex ≥ 0.056).
- **Price of determinism (CFT − B7 test cost at the same ε).** Taiwan sex and age < 25: at most 7.5 per 1,000, p ≥ 0.34 (F-test). Age bands at ε = 0.02: 42.9 vs 2.5 (EOD 0.026 vs 0.027; p = 0.43) — the one setting where randomization is much cheaper. Marital ε = 0.02: +154 (p = 0.032), but B7 does not reduce that gap.
- **Frontier, ε = 0.01–0.10.** CFT reaches a gap at least as small as Fairlearn's at lower cost in five of six settings; for the age bands it costs 9.9 at EOD 0.032 against Fairlearn's 31.6 at 0.031. This replaces the "in most settings" wording and the age-band exception.
- **Paper changes.** B7 defined with the fairness baselines; settings row "B6, B7"; contribution (ii), RQ5 text and answer, failure analysis (1), abstract ("as cheaply as the randomized cost-optimal rule" for age < 25: CFT 0.7 vs B7 0.8) updated. Fig. 5 now shows the CFT and B7 frontiers as points (test EOD is not monotone in ε, so no lines). Table VI unchanged (no room for B7 columns at 9 pages).
- **To stay at 9 pages:** removed the Fig. 1 walk-through sentence, a redundant sentence in the intro, the PAY_0 value coding, "The introduction reviewed four strands", and shortened two clauses.
- **Not done (journal version):** confidence intervals next to every p-value, Fig. 1 / Table I simplification, a third data set.

## D31 (21 Dec 2026): final 6-page version (instructor's limit, references included)

- The user confirmed the instructor's rule: final paper 6 pages in total, references included, all sections kept. The 9-page draft is commit 06858f2 (local copy: `paper/archive/main_9pages.tex`, git-ignored).
- **References 64 → 39.** No longer cited (BibTeX drops them; `refs.bib` unchanged): aljawazneh2026, bahadori2026, brier1950, buecker2022, bussmann2021, choi2026, chouldechova2017, dietterich1998, duricova2026, engan2026, fuster2022, grinsztajn2022, gunnarsson2021, hurlin2026, kamiran2012, kapoor2023, kaufman2012, khalili2026, pleiss2017, rudin2019, singh2026, verbraken2014, yeh2009, zhangjw2026, zhou2025.
- **Floats:** notation table removed (symbols defined in text); verdict table replaced by one sentence per RQ in the Conclusion; settings, data and related-work tables condensed (Table I merges Corbett-Davies/Menon and the three audit studies); Algorithm 1 compacted to 4 steps; four result figures 8–10% shorter; float and display spacing tightened.
- **Text:** every section shortened (~30%); all five RQ answers, all key numbers and the review fixes (F-test, permutation test, B7, frontier, disparate treatment, threats to validity, AI statement) kept. Number check: every number in the 6-page text appears in the verified 9-page text (except 399 = 345 + 54 merged rows).
- Build: 6 pages, exit 0, no overfull hbox, no undefined references.

## D32 (22 Dec 2026): guide-based revision, 7 pages, and walkthrough notebooks

- **Base text:** the authors' human-rewritten v2 (British spelling, seven fixes of 22 Dec) replaces the previous 6-page text; `src/paper_figs.py` and `src/make_tables.py` now print the v2 wording ("Equalised-odds difference", "No standardisation", "Pre-processing removed").
- **Instructor's writing guides** (PIEAS research-writing slides, Cheng's paper-writing notes, Branson's "Anatomy of a research paper", the publication-process and peer-review slides) applied: concrete opening example in the introduction (RF AUC 0.98 only because of copies; 0.76 without); hypotheses H1–H5 stated and answered in the Conclusion; section pointers on every contribution; a Discussion subsection relating the findings to Lessmann, van den Goorbergh and Kozodoi and stating implications for lenders and auditors; notation table restored; ethics statement (public anonymised data, no human participants); abstract cut from 11 to 8 sentences; 17 passive phrases made active; numbers that repeat the tables removed from the text.
- **Length:** the instructor allows up to 8 pages; the paper is 7, with template-default float/caption/equation spacing restored and tables at 8 pt (no tightening hacks). Removed citations (redundant): zhang2025, nori2019, holm1979; Table I row Xu 2025 removed (still cited in the text). 36 references.
- **Not added:** a funding / conflict-of-interest line (to be confirmed by the authors).
- **Notebooks (revised 22 Dec):** the scripts of `src/` converted into ordinary notebooks (`notebooks/00–06`, code in cells, executed top to bottom with outputs saved). Rerun from the cached predictions: 11 of 12 result files identical, `A1_protocols.json` within 3.7e-6 relative (floating-point); the committed results were kept.

