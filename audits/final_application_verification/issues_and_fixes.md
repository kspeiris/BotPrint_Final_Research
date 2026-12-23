# Issues, fixes and limitations

## Audit-harness issue fixed

- `run_api_audit.py` initially contained a bracket typo in the post-restart SQLite count expression. This was an audit-runner defect, not an application defect. It was corrected, and the initial and recovery API audits were rerun successfully.
- The first notebook command used a relative virtual-environment path from the notebook directory. The command was corrected to `../../../.venv/bin/jupyter`; notebook execution then passed with 22 cells, 10 code cells and zero errors.

## Remaining issues / limits

- `BotPrint-Selenium` is locally functional, but its plain Vite runtime has no `/api/collect` endpoint. Local archive/retry behaviour was exercised; remote delivery is BLOCKED until an authorized Apps Script/Netlify collector is configured. No external credentials or writes were used.
- The Selenium production build reports a non-blocking Vite warning for a 767.63 kB minified JavaScript chunk (217.17 kB gzip). This did not cause browser errors or failed requests.
- The three-session coordination demonstration delivered 34 events per session and executed the detector, but the current run produced zero accepted edges/groups. This is an honest functional result, not a failure of the runtime path and not evidence of detection accuracy.
- The Phase 5 research record still documents robustness perturbation testing as `NOT_EXECUTED` because no named perturbation set existed in the frozen protocol. No post-hoc conditions were invented in this application audit.

No application source, model, threshold, feature contract, grouping policy, dataset or validation algorithm was changed by this audit.
