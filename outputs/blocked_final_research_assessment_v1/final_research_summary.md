# Final Experimental Research Assessment

## Recommended Title
Lightweight Failure-Risk Estimation and Boundary Refinement Analysis for Cross-Modality Ovarian Tumor Ultrasound Segmentation

## Primary Contribution
Lightweight image-level failure-risk ranking and its limitations under cross-modality distribution shift.

## Experimental Scope
- B-mode holdout: 469 images, 432 blocks
- CEUS holdout: 100 images, 76 blocks
- Total holdout images: 569
- Frozen source-trained models
- No CEUS-specific adaptation

## Hypothesis Assessment

### RQ1
Cross-modality segmentation degrades
Evidence: Observed Dice change: -0.140574
Assessment: Descriptively supported

### RQ2 — B-mode
Errors are concentrated near predicted boundaries
Evidence: 56.90% errors in 10.91% area
Assessment: Descriptively supported

### RQ2 — CEUS
Errors are concentrated near predicted boundaries
Evidence: 41.62% errors in 14.42% area
Assessment: Descriptively supported

### RQ3 — B-mode
spearman_advantage
Evidence: 0.284214; 95% CI [0.207915, 0.361659]
Assessment: Positive interval

### RQ3 — B-mode
aurc_reduction
Evidence: 0.059663; 95% CI [0.040375, 0.080722]
Assessment: Positive interval

### RQ3 — B-mode
recall_advantage_at_20pct_review
Evidence: -0.022222; 95% CI [-0.208333, 0.159091]
Assessment: Includes zero

### RQ3 — CEUS
spearman_advantage
Evidence: 0.030819; 95% CI [-0.188292, 0.243202]
Assessment: Includes zero

### RQ3 — CEUS
aurc_reduction
Evidence: 0.003956; 95% CI [-0.033198, 0.037712]
Assessment: Includes zero

### RQ3 — CEUS
recall_advantage_at_20pct_review
Evidence: 0.076923; 95% CI [-0.136403, 0.333333]
Assessment: Includes zero

### RQ4 — B-mode
Always-refine improves mean Dice
Evidence: Gain 0.001733; 95% CI [-0.001232, 0.004537]
Assessment: Includes zero

### RQ4 — CEUS
Always-refine improves mean Dice
Evidence: Gain 0.018076; 95% CI [0.010201, 0.026608]
Assessment: Positive interval

### RQ5 — B-mode
Benefit selection outperforms uncertainty
Evidence: Difference -0.000159; 95% CI [-0.001122, 0.000836]
Assessment: Includes zero

### RQ5 — CEUS
Benefit selection outperforms uncertainty
Evidence: Difference 0.000544; 95% CI [-0.001340, 0.002420]
Assessment: Includes zero

### RQ6
Frozen policy reliably identifies severe failures
Evidence: Missed severe failures: 36
Assessment: Reliability not established

### RQ7
Bypassing refinement reduces latency
Evidence: 27.37% reduction versus always-refine
Assessment: Observed in calibration benchmark

## Defensible Contributions
1. A similarity-screened and blocked evaluation protocol for ovarian ultrasound segmentation.
2. Quantification of observed B-mode to CEUS segmentation performance degradation.
3. A lightweight 8,019-parameter boundary error-risk CNN with positive B-mode image-level ranking evidence.
4. Quantification of segmentation error concentration near predicted boundaries.
5. Evaluation of a lightweight residual boundary refiner, including improvement and harmful correction cases.
6. Empirical distinction between failure-risk ranking and refinement-benefit prediction.
7. Computational benchmarking of baseline, refinement and assessment pipelines.

## Limitations
1. Patient-level independence was not verified.
2. Similarity blocks are provisional image similarity groups, not confirmed patient groups.
3. Earlier exploratory experiments used images from the same overall dataset.
4. The reallocated holdouts are not untouched external validation datasets.
5. Single random seed for the main frozen training pipeline.
6. CEUS holdout contains only 100 images in 76 provisional blocks.
7. Post-hoc comparisons were not adjusted for multiple comparisons.
8. Fixed-budget refinement bootstrap intervals are conditional on observed selection actions.
9. The learned risk scores were not established as calibrated error probabilities.
10. Benefit-aware selective refinement superiority was not established.
11. The frozen policy disables refinement and misses severe segmentation failures.
12. Local boundary correction cannot reliably recover completely mislocalized predictions.
13. Qualitative examples are outcome-selected and are not representative random samples.
14. Latency was measured on one RTX 2050 using calibration images.
15. Clinical safety and clinical effectiveness were not established.
16. Literature novelty and external generalizability require further verification.

## Conclusion
The experiments support lightweight failure-risk ranking in B-mode ultrasound under the current similarity-blocked evaluation protocol. Cross-modality ranking superiority was not established. Always-refine showed positive CEUS improvement evidence, but benefit-aware selective refinement was not reliably superior. The conservative policy disabled refinement and retained important failure-detection limitations.