# Phase 1 Feature Recovery Audit

## Scope and integrity

The audit inspected the supplied historical XLSX (`Events` and `Events_V2`),
completed V3.1 and V4 bot event exports, existing processed feature tables,
collector source code, feature registries, manifests and validation reports.
The derived audit wrote only under `experiments/feature_expansion/`.

Critical artefact SHA-256 checksums were captured before and after execution.
All tracked artefacts were unchanged: **True**.

## Actual recovered-session counts

* Human session rows analysed: **35**.
* Independent-bot session rows analysed: **267**.
* Coordinated-bot session rows analysed: **347**.
* Feature rows are source-scoped. Overlapping source exports are intentionally
  not silently merged; see `reports/source_inventory.json`.

## Answers to the Phase 1 questions

1. **Additional features recoverable:** 38 of 40 candidate features have at least one recoverable value. The conservative status breakdown is in the table below; this is not a claim of predictive improvement.
2. **Human and bot support:** exact session coverage is in `feature_reliability_report.csv`; human/independent/coordinated counts are recorded separately for every feature.
3. **Comparable across environments:** interval, event-frequency and session-duration features are the strongest cross-environment candidates. Mouse and scroll measures require collector harmonisation and remain conditional.
4. **Bot-only evidence:** features with no human support are marked `BOT_ONLY` and cannot support a human-versus-bot claim.
5. **Excluded or deferred:** quality flags, unknown-unit measures, legacy acceleration and features with no usable observations are `EXPLORATORY_ONLY` or `UNRECOVERABLE` until their collection contract is resolved.
6. **Confounding risks:** V1 uses a different/partly undocumented collector; V2/V3.1/V4 document px/ms speed semantics; page workflows, sampling throttles, session completeness and participant identity differ. Stored acceleration uses speed/dt and is not a valid change-in-speed formula.
7. **Phase 2 candidates:** interval variability, click/key frequency, session duration, event-type entropy, navigation/dwell and recovered mouse speed/acceleration after collector-specific standardisation.
8. **Controlled ablation sufficiency:** the dataset is sufficient for a bot-only exploratory ablation. It is **not sufficient** for an independent human-generalisation claim or a clean cross-collector ablation without new harmonisation/validation.
9. **Preserved artefacts:** raw XLSX/ZIP, processed datasets, V2.2 model files, existing reports, statistical engine, SDK, dashboard and final validation data were checksum-verified and left unchanged.
10. **Unresolvable with existing data:** participant-wise independence, V1 speed/scroll units, collector-equivalent sampling, genuine-human false-alarm performance and real-world coordination validity cannot be established from these files alone.

## Conservative status summary

* `RELIABLE`: mouse_distance_px, mouse_direction_change_mean_rad, mouse_direction_change_sd_rad, mouse_straightness, mouse_pause_count, mouse_pause_ratio, scroll_delta_abs_mean_raw, scroll_delta_abs_sd_raw, scroll_direction_change_count, scroll_frequency_hz, click_frequency_hz, click_interval_mean_ms, click_interval_median_ms, click_interval_sd_ms, click_interval_cv, typing_frequency_hz, interkey_interval_mean_ms, interkey_interval_median_ms, interkey_interval_sd_ms, interkey_interval_cv, navigation_transition_count, unique_page_count, idle_mean_ms, idle_p95_ms, session_duration_recovered_ms, event_type_entropy
* `CONDITIONALLY_RELIABLE`: mouse_speed_mean_px_s, mouse_speed_median_px_s, mouse_speed_sd_px_s, mouse_speed_p95_px_s, acceleration_abs_mean_px_s2, acceleration_abs_median_px_s2, acceleration_abs_sd_px_s2, deceleration_abs_mean_px_s2, scroll_speed_mean_px_s, scroll_speed_median_px_s, page_dwell_mean_ms, page_dwell_sd_ms
* `BOT_ONLY`: none
* `EXPLORATORY_ONLY` / `UNRECOVERABLE`: timestamp_valid_ratio, event_sequence_contiguous

## Feature-level evidence

```text
                   feature_name                 status  human_session_coverage  independent_bot_session_coverage  coordinated_bot_session_coverage  missing_value_percentage                                                                                                            distribution_confounding
          mouse_speed_mean_px_s CONDITIONALLY_RELIABLE                      33                               266                               243                 16.486903                                                                           coordinate sampling and page workflow differ by collector
        mouse_speed_median_px_s CONDITIONALLY_RELIABLE                      33                               266                               243                 16.486903                                                                           coordinate sampling and page workflow differ by collector
            mouse_speed_sd_px_s CONDITIONALLY_RELIABLE                      33                               266                               243                 16.486903                                                                           coordinate sampling and page workflow differ by collector
           mouse_speed_p95_px_s CONDITIONALLY_RELIABLE                      33                               266                               243                 16.486903                                                                           coordinate sampling and page workflow differ by collector
              mouse_distance_px               RELIABLE                      33                               266                               243                 16.486903                                                                           coordinate sampling and page workflow differ by collector
mouse_direction_change_mean_rad               RELIABLE                      33                               239                               204                 26.656394                                                                           coordinate sampling and page workflow differ by collector
  mouse_direction_change_sd_rad               RELIABLE                      33                               239                               204                 26.656394                                                                           coordinate sampling and page workflow differ by collector
             mouse_straightness               RELIABLE                      33                               266                               243                 16.486903                                                                           coordinate sampling and page workflow differ by collector
              mouse_pause_count               RELIABLE                      33                               266                               243                 16.486903                                                                           coordinate sampling and page workflow differ by collector
              mouse_pause_ratio               RELIABLE                      33                               266                               243                 16.486903                                                                           coordinate sampling and page workflow differ by collector
    acceleration_abs_mean_px_s2 CONDITIONALLY_RELIABLE                      33                               240                               204                 26.502311 coordinate sampling and page workflow differ by collector; stored legacy acceleration is speed/dt, not change-of-speed acceleration
  acceleration_abs_median_px_s2 CONDITIONALLY_RELIABLE                      33                               240                               204                 26.502311 coordinate sampling and page workflow differ by collector; stored legacy acceleration is speed/dt, not change-of-speed acceleration
      acceleration_abs_sd_px_s2 CONDITIONALLY_RELIABLE                      33                               240                               204                 26.502311 coordinate sampling and page workflow differ by collector; stored legacy acceleration is speed/dt, not change-of-speed acceleration
    deceleration_abs_mean_px_s2 CONDITIONALLY_RELIABLE                      32                               237                               204                 27.118644 coordinate sampling and page workflow differ by collector; stored legacy acceleration is speed/dt, not change-of-speed acceleration
      scroll_delta_abs_mean_raw               RELIABLE                      27                               266                               334                  3.389831     coordinate sampling and page workflow differ by collector; V1 scroll units are not documented; V2/V3.1/V4 dictionary says px/ms
        scroll_delta_abs_sd_raw               RELIABLE                      27                               266                               334                  3.389831                                                                           coordinate sampling and page workflow differ by collector
  scroll_direction_change_count               RELIABLE                      27                               266                               334                  3.389831                                                                           coordinate sampling and page workflow differ by collector
            scroll_frequency_hz               RELIABLE                      33                               266                               347                  0.462250                                                                           coordinate sampling and page workflow differ by collector
         scroll_speed_mean_px_s CONDITIONALLY_RELIABLE                       3                               225                               198                 34.360555     coordinate sampling and page workflow differ by collector; V1 scroll units are not documented; V2/V3.1/V4 dictionary says px/ms
       scroll_speed_median_px_s CONDITIONALLY_RELIABLE                       3                               225                               198                 34.360555     coordinate sampling and page workflow differ by collector; V1 scroll units are not documented; V2/V3.1/V4 dictionary says px/ms
             click_frequency_hz               RELIABLE                      33                               266                               347                  0.462250                                                                                                   No additional confounder recorded
         click_interval_mean_ms               RELIABLE                      29                               266                               310                  6.779661                                                                                                   No additional confounder recorded
       click_interval_median_ms               RELIABLE                      29                               266                               310                  6.779661                                                                                                   No additional confounder recorded
           click_interval_sd_ms               RELIABLE                      29                               266                               310                  6.779661                                                                                                   No additional confounder recorded
              click_interval_cv               RELIABLE                      29                               266                               297                  8.782743                                                                                                   No additional confounder recorded
            typing_frequency_hz               RELIABLE                      33                               266                               347                  0.462250                                                                                                   No additional confounder recorded
      interkey_interval_mean_ms               RELIABLE                      28                               266                               337                  2.773498                                                                                                   No additional confounder recorded
    interkey_interval_median_ms               RELIABLE                      28                               266                               337                  2.773498                                                                                                   No additional confounder recorded
        interkey_interval_sd_ms               RELIABLE                      28                               266                               337                  2.773498                                                                                                   No additional confounder recorded
           interkey_interval_cv               RELIABLE                      28                               266                               337                  2.773498                                                                                                   No additional confounder recorded
    navigation_transition_count               RELIABLE                      35                               267                               347                  0.000000                                                                       V1 has no navigation event contract and largely uses one page
              unique_page_count               RELIABLE                      35                               267                               347                  0.000000                                                                       V1 has no navigation event contract and largely uses one page
             page_dwell_mean_ms CONDITIONALLY_RELIABLE                       2                               266                               239                 21.879815                                                                       V1 has no navigation event contract and largely uses one page
               page_dwell_sd_ms CONDITIONALLY_RELIABLE                       2                               266                               239                 21.879815                                                                       V1 has no navigation event contract and largely uses one page
                   idle_mean_ms               RELIABLE                      35                               267                               347                  0.000000                                                                                                   No additional confounder recorded
                    idle_p95_ms               RELIABLE                      35                               267                               347                  0.000000                                                                                                   No additional confounder recorded
  session_duration_recovered_ms               RELIABLE                      33                               266                               347                  0.462250                                                                                                   No additional confounder recorded
             event_type_entropy               RELIABLE                      35                               267                               347                  0.000000                                                                                                   No additional confounder recorded
          timestamp_valid_ratio       EXPLORATORY_ONLY                      35                               267                               347                  0.000000                                                                                                   No additional confounder recorded
      event_sequence_contiguous       EXPLORATORY_ONLY                       3                               267                               239                 21.571649                                                                                                   No additional confounder recorded
```

No model was trained, no final-validation performance was used for feature
selection, no values were imputed, and no ground-truth field was passed into a
recovered feature calculation.
