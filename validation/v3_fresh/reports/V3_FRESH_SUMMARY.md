# V3 fresh held-out evaluation

This report evaluates the provisional V3 pair model on 120 newly generated Chromium sessions collected after the V3 design was implemented. The raw SDK events are in the separate `events.sqlite` database. Ground truth is retained in `manifest.json` and is excluded from feature extraction.

V2.2 coordinated session recall was 0.0%. V3 graph-derived coordinated session recall was 38.3%, with 6 individual sessions incorrectly included in candidate groups.

V3 direct pairwise precision was 0.7647058823529411, recall was 0.10833333333333334, and F1 was 0.1897810218978102. Group co-membership precision was 0.7727272727272727, recall was 0.14166666666666666, and F1 was 0.23943661971830985.

The timestamp audit measured a median click spread of 316.5 ms for independent groups and 81.5 ms for coordinated groups. Coordinated timing is visibly tighter, while the current pair policy misses most coordinated relationships.

The workload contains 60 independent and 60 coordinated automated sessions. It has no genuine human observations. The V3 policy was fitted using Validation V1, so this result evaluates held-out workload generalization for this provisional policy. It does not establish real-world accuracy or justify production replacement.
