# Frozen research model artifacts

These files are the existing BotPrint research artifacts. They are versioned
for reproducibility and local runtime use; this repository change does not
retrain, retune, or promote a model. The local SQLite service database is not
stored here.

| Artifact | Research role | SHA-256 |
| --- | --- | --- |
| `research_v2/human_bot_interval_logistic.joblib` | V2 session-level Human/Bot baseline | `df94188297cc7480a3baa2ff1383c8fc84c7f45113f8440803071c27428f0280` |
| `research_v2/matched_pair_interval_logistic.joblib` | V2 controlled matched-pair baseline | `9685117228147e6c253cc69bf45e8babc05ec9a370fbeb6e711e7a80b61e8a43` |
| `research_v2_1/integrated_interval.joblib` | V2.1 integrated interval candidate | `3820567eb3a3384c37faf13658073468fadd5109bb43e62107ddc5ea23e3be21` |
| `research_v2_2/session_primary_with_evidence.joblib` | Frozen session-level model used by the local prototype | `06dbd82677b13b664720e3b65bbdc3e6d2c3bc525399ea1034d44b91ab8baeaf` |
| `research_v3/v3_pair_logistic_development.joblib` | V3 temporal pair development candidate | `15beee547ee99d3be460eaba684c6c3a1a08f8ca8f94cc50385d3d01ce5e1fda` |
| `research_v3_1/v3_1_pair_logistic_development.joblib` | V3.1 temporal pair development candidate | `6b64de8b2f121d5b4b0f10a66e26eeca2682633e19b0abf9cffc4076cdeed779` |

The V2.2 metadata and V2/V3/V3.1 model metadata are retained beside their
artifacts. Candidate status and validation limits are described in the
[Phase 5 report](../experiments/feature_expansion/phase_5/PHASE_5_FINAL_RESEARCH_REPORT.md).

Verify the model files from the repository root with:

```sh
shasum -a 256 models/research_v2/human_bot_interval_logistic.joblib \
  models/research_v2/matched_pair_interval_logistic.joblib \
  models/research_v2_1/integrated_interval.joblib \
  models/research_v2_2/session_primary_with_evidence.joblib \
  models/research_v3/v3_pair_logistic_development.joblib \
  models/research_v3_1/v3_1_pair_logistic_development.joblib
```

Only model artifacts and their small metadata files are versioned under this
directory. Runtime databases, events, exports, and generated model outputs
remain ignored.
