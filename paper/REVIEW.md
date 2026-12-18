# Final evaluation of the paper (12 Dec 2026)

Reviewed as a conference reviewer would. Paper: *From Scores to Decisions in Credit Default Prediction* (`main.tex`, 9 pages).

## Verdict
**Weak accept → accept** at a solid applied ML / data mining conference. Sound and honest; novelty is moderate (combination + quantification + a simple new method); main blocker is **length**.

| Criterion | Score (1–5) | Note |
|---|---|---|
| Relevance | 5 | credit scoring, regulation (Basel, IFRS 9, EU AI Act) |
| Technical soundness | 4.5 | leakage-free nested protocol, 5×2cv tests, 2 data sets, tuning, noise floor |
| Novelty | 3 | parts are known; new = combined effect measured, CFT, noise floor |
| Evidence ↔ claims | 5 | every number checked against `results/*.json` (480 numbers, 0 mismatches) |
| Clarity | 4 | clear story; some paragraphs number-heavy |
| Reproducibility | 4 | fixed seeds, scripts, caches; code only "on request" (5 if public repo) |
| Format | 3 | IEEE template OK, fonts embedded, no overfull boxes; **9 pages** |

## Checks done
- **Numbers:** all 480 decimal numbers in the text/tables found in the result files; all derived % recomputed (34%, 31%, 54/38%, 42/39%, 76%, 77%, 89%, 27/22%, 41/28%).
- **References:** 39 in `refs.bib`, all 39 cited; journal entries checked earlier (Crossref); German data DOI checked (DataCite); EU AI Act Annex III 5(b) text checked on EUR-Lex; Basel II (June 2004) and IFRS 9 (July 2014) dates checked on BIS / IFRS sites.
- **Build:** 0 errors, 0 overfull hboxes, all fonts embedded, US letter (template default).

## Fixed in this pass
- Grammar: "CFT … equalize" → "equalizes".
- Contradiction: Discussion/Conclusion said the top models are tied "with or without tuning", but tuned LGBM is *significantly* ahead of GB/EBM (by 0.002 AUC) → reworded to "tied, or separated by at most 0.002 AUC".
- "Weighted metrics hid costs on both data sets" → weighted metrics were only analysed on Taiwan; sentence split.
- Limitations now give German numbers too (77% refused at k = 5; under-25 default rate 41% vs 28%).
- Methods now say which extra rules German uses (Platt, refuse-all) and what the unaware model drops per data set.
- Results section got a one-line roadmap (IV-A–E Taiwan, IV-F German, IV-G tuning).
- Fig. 5 caption mentions the noise floor; availability statement cites both data sets.
- Intro: "single benchmark" → "common benchmark".

## Weaknesses a reviewer would still raise
1. **Novelty is incremental:** leakage, calibration, 1/(1+k) and group thresholds are each known. Defence: the paper measures their *combined* effect, proposes deterministic CFT priced in the lender's cost, and a noise floor. Keep that framing.
2. **CFT vs Hardt et al.:** Hardt's post-processing can also minimise any loss; our difference = deterministic, budgeted, cost-weighted. Already stated; don't overclaim.
3. **Old public data** (2005 Taiwan, 1994 German); German is small → fairness on German is noise-dominated (stated).
4. **Disparate treatment:** group thresholds use the protected attribute (stated in limitations).
5. **Explanations section is thin** (one shape function, one client) — weakest section, first candidate to cut.
6. **Length.**

## Length: what to cut (choose by the page limit)
| Option | Saves (approx.) | Cost to the paper |
|---|---|---|
| Fig. 4 (explanations) → drop, keep 2 sentences | 0.4 page | low |
| Table II (ROS) → 2 sentences (Table V already has the PD shift) | 0.25 | low |
| Fig. 1 → single-column (AUC panel only) | 0.3 | low |
| Table III → drop the LR and ROS rows | 0.1 | low |
| Related Work → trim each subsection by ~30% | 0.2 | low |
| Explanations subsection → 3 sentences | 0.15 | medium |
| Fig. 3 → single-column (right panel only) | 0.3 | medium |
- **If the limit is 8 pages incl. references:** first two or three rows are enough.
- **If the limit is 6 pages:** all rows, plus shorter Results prose; consider moving the German/tuning details into Table V/VI only.

## Still open (authors' decisions)
- Author names, e-mails; acknowledgment / AI-use statement (TODOs in `main.tex`).
- Code availability: public repository link, or keep "on request".
- Page limit of the course/venue.

## Format check (2026-12-12)
- Fixed: Type 3 fonts in figures (matplotlib `pdf.fonttype` 42, `src/common.py`); now 0 Type 3 fonts.
- Fixed: Fig. 1 legend covered bars, so it now sits above the panels.
- Fixed: ref [9] author name now prints "C.-H. Lien".
- Rerun from cache: A1–A5 JSON byte-identical.
- Known, not changed: Tables III/IV print on p. 7 but are cited on pp. 4–5. Moving Fig. 4 later only trades distance (tested), so fixing this needs a smaller Fig. 4 (see cut options).
