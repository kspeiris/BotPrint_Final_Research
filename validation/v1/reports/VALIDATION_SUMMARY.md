# BotPrint V2.2 controlled browser validation

120 assigned sessions, 120 eligible. See exclusions.json for failed checks.
The frozen model SHA-256 was 06dbd82677b13b664720e3b65bbdc3e6d2c3bc525399ea1034d44b91ab8baeaf.
The primary classifier achieved 50.0% accuracy and 0.333 macro F1.
Coordinated FPR was 0.0%, FNR 100.0%, coverage 100.0%.
sessions.json gives separate all, eligible and non-abstaining results by profile and matched block.
Matrix rows are Individual and Coordinated. Columns are Individual, Coordinated, Human, Inconclusive and Missing.
Undefined precision is null. Macro F1 averages the two assigned classes with zero for unsupported F1.

![Session predictions](confusion.png)

## Candidate evidence

A link means two sessions share a nonempty candidate group in one global UUID-sorted inference batch.
This measures group co-membership including transitive links. Each independent bot is its own truth cluster.
Of 7140 unordered pairs, 78 of 224 predicted links matched 120 true links.
Precision was 0.3482142857142857, recall 0.65, F1 0.453.
False links included 95 independent pairs, 18 mixed pairs and 33 across coordinated groups.
Mean largest truth fraction per candidate was 0.5547142857142857. Mean best recovered fraction per true group was 80.0%.
0 true groups had no recovered pair. 3 had all five together, possibly with outsiders.
6 candidates merged multiple coordinated groups.

Removing one whole matched block and its incident links at a time gave F1 from 0.432 to 0.510.
This sensitivity range holds predictions fixed. Twelve dependent blocks and a shared candidate graph limit uncertainty estimates.
No independent-pair confidence interval is implied.

![Click timing](timing.png)

Median checkpoint spread was 534.0 ms independent and 1.0 ms synchronized.
See sync.json for all five checkpoints per group and shift.json for quartiles.
This controlled experiment supports no estimate of real-world accuracy or performance on humans.
Reserve fresh untouched test data if these observations inform development.
