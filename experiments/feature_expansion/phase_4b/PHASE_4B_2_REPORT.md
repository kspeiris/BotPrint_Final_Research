# BotPrint Phase 4B.2 — Corrected Model Training and Comparative Evaluation

## Result

**Phase 4B.2 status: PASS.** This phase trained and evaluated development-only Candidate B and Candidate C models. It did not perform fresh validation, integration or candidate promotion. Candidate A remains a restoration/parity reference; no directly comparable Candidate A OOF predictive score is claimed.

## Cohort and protocol

- Approved development sessions: **299**
- Unrestricted unordered pairs: **44551** (300 positive, 44251 negative)
- Within-fold OOF pair universe: **8791** (300 positive, 8491 negative)
- Cross-fold endpoint pairs not evaluated: **35760**
- Outer folds: 5; inner folds: 3; seed: 20261222
- Locked 420-session validation cohort opened: **no**
- Phase 4 observations used for fitting or selection: **no**

Run/batch collection units were used as the five hard outer-fold groups. Matched-profile and coordination groups were verified to remain within one run, so all related sessions remain together. The five run IDs and five batch IDs are one-to-one in the approved cohort, making this grouped design feasible and directly preserving collection dependencies.

## Actual pooled OOF results

| Candidate | Eligible pairs | Coverage of 44,551 | TP | FP | TN | FN | Precision | Recall | F1 | Balanced accuracy | FPR | FNR | MCC | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B genuine F12 | 8791 | 0.1973 | 262 | 105 | 8386 | 38 | 0.7139 | 0.8733 | 0.7856 | 0.9305 | 0.0124 | 0.1267 | 0.7815 | 0.7326 | 0.9904 |
| C minimal F12 | 8791 | 0.1973 | 235 | 151 | 8340 | 65 | 0.6088 | 0.7833 | 0.6851 | 0.8828 | 0.0178 | 0.2167 | 0.6783 | 0.6875 | 0.9842 |

The candidate-specific and common eligible pair IDs were equal in every outer fold: **True**. Therefore the table is a genuine identical-cohort comparison, not a copied comparison based on equal row counts. Candidate B used the verified 12-source F12 contract and 42 inputs. Candidate C used exactly twelve `abs_diff__` inputs.

## Fold stability and selection

Candidate B outer-fold positive F1: `[0.8387, 0.7967, 0.8302, 0.8, 0.6982]`; mean `0.7928`, SD `0.0559`.

Candidate C outer-fold positive F1: `[0.5455, 0.705, 0.7925, 0.7195, 0.6667]`; mean `0.6858`, SD `0.0908`.

Each fold selected `C` from `[0.01, 0.1, 1.0, 10.0]`, class weighting from `[None, 'balanced']`, and a threshold from the predeclared grid `[np.float64(0.05), np.float64(0.1), np.float64(0.15), np.float64(0.2), np.float64(0.25), np.float64(0.3), np.float64(0.35), np.float64(0.4), np.float64(0.45), np.float64(0.5), np.float64(0.55), np.float64(0.6), np.float64(0.65), np.float64(0.7), np.float64(0.75), np.float64(0.8), np.float64(0.85), np.float64(0.9), np.float64(0.95)]` using pooled inner-fold positive F1, then lower FPR, higher recall, threshold closeness to 0.50 and deterministic lower-threshold/regularization tie-breaks. The full search table is saved in `phase_4b_2_hyperparameter_search.csv`.

## Parity, leakage and integrity

- Candidate B/C training–inference parity: **PASS**
- Training/testing session overlap: **0 in every candidate/fold**
- Common-cohort membership verification: **True**
- Canonical contract hash verification: **pass**
- Original artefact SHA-256 integrity: **PASS**
- Automated tests: **21/21 passed** (12 Phase 4B.1 contract/parity regression tests plus 9 Phase 4B.2 grouped-training/parity tests).

Executed commands:

```text
.venv/bin/python experiments/feature_expansion/phase_4b/grouped_nested_evaluation.py
.venv/bin/python experiments/feature_expansion/phase_4b/training_inference_parity.py
.venv/bin/python -m unittest discover -s experiments/feature_expansion/phase_4b/tests -v
```

Every saved model is under `models/phase_4b_2/` and marked `development_only_phase_4b_2_not_for_deployment_or_fresh_validation`. No final candidate freeze was created.

## Answer to the research questions

1. Candidate B actual grouped OOF results are the first row above; Candidate C results are the second row.
2. The better candidate on identical eligible pairs is **B** by positive F1.
3. Candidate B's additional transformations change positive F1 by **+0.1005** relative to Candidate C.
4. FPR difference B − C is **-0.0054**; positive recall difference B − C is **+0.0900**.
5. Stability is reported by the fold means and standard deviations above; pair dependence remains a limitation because pairs share session endpoints, so naive independent-pair confidence intervals are not used.
6. The evaluated proportion of the unrestricted pair universe is **0.1973** (8791 / 44551).
7. All mandatory Phase 4B.2 leakage, contract, parity and integrity gates passed: **True**.
8. Phase 4B.2 is ready to advance to the separately scoped computational benchmarking and leave-one-batch-out evaluation work: **True**. It is not a declaration that full Phase 4B is complete.

## Execution artefacts

See `reports/phase_4b_2_experimental_protocol.json`, `reports/phase_4b_2_execution.json`, `reports/phase_4b_2_leakage_audit.json`, `reports/phase_4b_2_parity.json`, `reports/phase_4b_2_artefact_integrity.json`, `reports/phase_4b_2_fold_manifest.json`, the Phase 4B.2 CSV outputs and `models/phase_4b_2/`.
