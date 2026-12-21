# Actual Chromium coordination demonstration

`scripts/coordination_demo.py` is a reproducible functional demonstration of
the separate coordination path. It creates a temporary SQLite database, starts
an isolated research backend, opens multiple real Chromium pages against the
independent demo website, sends synchronized actions through the standalone
SDK, finishes each session, and reads the research result from the backend.

It does not touch the normal local database, the historical validation
databases, the trained model, or any participant files.

## Run

```sh
./.venv/bin/python scripts/coordination_demo.py \
  --output benchmarks/dashboard/coordination_demo_latest \
  --backend-port 8011 \
  --group-size 3
```

The output directory contains:

* `result.json` — SDK acknowledgement statuses, page errors, candidate groups
  and detector output;
* `backend.log` — isolated backend diagnostics.

## Verified run

The current run used three Chromium pages. Each session ended with `queued: 0`,
`dropped: 0` and 34 delivered events. The research adapter reported three
eligible sessions, three candidate pairs, two accepted edges and one
complete-link group. The accepted scores were above the frozen `0.85`
threshold. The result is a functional integration demonstration, not an
independent accuracy experiment and not evidence of real-world coordination.

The statistical output continues to identify the ML class and temporal
coordination evidence separately. A live prediction is never used as a label.
