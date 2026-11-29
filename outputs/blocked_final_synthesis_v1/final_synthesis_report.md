# Experiment G — Final Ablation Synthesis

## Working title
Lightweight Failure-Risk Estimation and Boundary Refinement Analysis for Cross-Modality Ovarian Tumor Ultrasound Segmentation

## Purpose and scope
This is an **analysis-only synthesis** of the frozen final research assessment and the completed computational-efficiency Experiments E and F. It does not train a model, run image inference, change thresholds, or modify checkpoints. The report distinguishes measured findings from claims that remain unestablished.

## Executive conclusion
The strongest evidence is for (1) an observed B-mode/CEUS segmentation performance gap, (2) concentration of segmentation errors near predicted boundaries, and (3) a positive B-mode image-level risk-ranking advantage over uncertainty on the reported Spearman and AURC comparisons. These findings do **not** establish patient-level generalization, CEUS risk-ranking superiority, reliable severe-failure detection, or benefit-aware selective-refinement superiority.

The 5-channel Risk CNN has slightly fewer parameters and convolution operations than the 6-channel model, but Experiment F does not establish a statistically significant latency advantage, and measured full-pipeline GPU memory is effectively identical. Therefore, the 5-channel variant should not be described as a demonstrated end-to-end efficiency improvement.

## 1. Evaluation scope and protocol

| Modality | Holdout images | Provisional similarity blocks | Patient-level independence |
|---|---:|---:|---|
| B-mode | 469 | 432 | Unverified |
| CEUS | 100 | 76 | Unverified |
| **Total** | **569** | **508** | **Unverified** |

The final assessment reports no CEUS-specific adaptation. The blocks are provisional image-similarity groups, not confirmed patient groups. The reallocated holdouts are not untouched external validation cohorts. No external validation or clinical safety/effectiveness assessment was performed.

## 2. Baseline cross-modality performance

| metric   |    B-mode |      CEUS |   absolute_change |   relative_change_pct | interpretation   |
|:---------|----------:|----------:|------------------:|----------------------:|:-----------------|
| Dice     |  0.788331 |  0.647757 |         -0.140574 |              -17.8318 | Lower in CEUS    |
| IoU      |  0.687939 |  0.519123 |         -0.168817 |              -24.5395 | Lower in CEUS    |
| HD95     | 27.2313   | 54.8582   |         27.6269   |              101.453  | Higher in CEUS   |

Baseline Dice was 0.788331 for B-mode and 0.647757 for CEUS (absolute difference -0.140574). The observed difference is substantial descriptively, but should not be presented as external-domain generalization because patient-level independence and external validation are not established.

## 3. Boundary error concentration

| modality   |   selected_area_pct |   captured_error_pct |   error_concentration_ratio |   mean_image_error_coverage_pct |   boundary_oracle_dice |
|:-----------|--------------------:|---------------------:|----------------------------:|--------------------------------:|-----------------------:|
| B-mode     |             10.9112 |              56.8975 |                      5.2146 |                         79.6638 |                 0.9129 |
| CEUS       |             14.4154 |              41.6179 |                      2.887  |                         53.4974 |                 0.7872 |

The boundary-focused region contains a disproportionate share of errors in both modalities, more strongly in B-mode. This supports the descriptive claim that errors are concentrated near the predicted boundary; it does not prove that a local refiner can recover grossly mislocalized or missed structures.

## 4. Failure-risk estimation

| modality   | metric                                  |   estimate |   ci_low |   ci_high | assessment        | ci_excludes_zero   |
|:-----------|:----------------------------------------|-----------:|---------:|----------:|:------------------|:-------------------|
| B-mode     | spearman_advantage                      |    0.28421 |  0.20791 |   0.36166 | Positive interval | Yes                |
| B-mode     | aurc_reduction                          |    0.05966 |  0.04037 |   0.08072 | Positive interval | Yes                |
| B-mode     | failure_auroc_advantage                 |    0.03491 | -0.05965 |   0.13011 | Includes zero     | No                 |
| B-mode     | failure_ap_advantage                    |   -0.02159 | -0.20697 |   0.15329 | Includes zero     | No                 |
| B-mode     | recall_advantage_at_20pct_review        |   -0.02222 | -0.20833 |   0.15909 | Includes zero     | No                 |
| B-mode     | accepted_dice_advantage_at_20pct_review |    0.00302 | -0.00964 |   0.015   | Includes zero     | No                 |
| CEUS       | spearman_advantage                      |    0.03082 | -0.18829 |   0.2432  | Includes zero     | No                 |
| CEUS       | aurc_reduction                          |    0.00396 | -0.0332  |   0.03771 | Includes zero     | No                 |
| CEUS       | failure_auroc_advantage                 |    0.0317  | -0.13879 |   0.20205 | Includes zero     | No                 |
| CEUS       | failure_ap_advantage                    |   -0.01957 | -0.20467 |   0.20486 | Includes zero     | No                 |
| CEUS       | recall_advantage_at_20pct_review        |    0.07692 | -0.1364  |   0.33333 | Includes zero     | No                 |
| CEUS       | accepted_dice_advantage_at_20pct_review |    0.00973 | -0.01875 |   0.04096 | Includes zero     | No                 |

**B-mode:** the learned risk score has positive block-bootstrap intervals for Spearman advantage (0.2842) and AURC reduction (0.0597) relative to uncertainty. However, the reported failure AUROC advantage, failure AP advantage, and severe-failure recall advantage at a 20% review budget all have intervals that include zero.

**CEUS:** the Spearman and AURC advantage intervals include zero. The current evidence therefore does not establish a reliable cross-modality ranking advantage.

The risk outputs should be described as ranking scores, not calibrated probabilities of segmentation failure. The fixed-budget recall results are mixed and do not support a claim of improved severe-failure detection.

## 5. Selective review and refinement

### Always-refine

| Modality | Mean Dice gain | 95% interval | Assessment |
|---|---:|---:|---|
| B-mode | 0.001733 | [-0.001232, 0.004537] | Includes zero |
| CEUS | 0.018076 | [0.010201, 0.026608] | Positive interval |

### Selective methods

| modality   | method               |   mean_gain |   ci_low |   ci_high |   meaningful_harm |   harm_pct_of_refined | assessment        |
|:-----------|:---------------------|------------:|---------:|----------:|------------------:|----------------------:|:------------------|
| B-mode     | Always_Refine        |     0.00173 | -0.00123 |   0.00454 |               142 |               30.2772 | Includes zero     |
| B-mode     | Benefit_Predictor_25 |     0.00089 | -0.00088 |   0.00263 |                46 |               39.3162 | Includes zero     |
| B-mode     | Uncertainty_Only_25  |     0.00105 | -0.00064 |   0.00268 |                37 |               31.6239 | Includes zero     |
| B-mode     | Risk_Only_25         |     0.00065 | -0.00124 |   0.00246 |                49 |               41.8803 | Includes zero     |
| B-mode     | Oracle_25            |     0.00747 |  0.0061  |   0.00892 |                 0 |                0      | Positive interval |
| CEUS       | Always_Refine        |     0.01808 |  0.0102  |   0.02661 |                28 |               28      | Positive interval |
| CEUS       | Benefit_Predictor_25 |     0.00341 | -7e-05   |   0.0069  |                 8 |               32      | Includes zero     |
| CEUS       | Uncertainty_Only_25  |     0.00287 | -0.00046 |   0.0063  |                 9 |               36      | Includes zero     |
| CEUS       | Risk_Only_25         |     0.00254 | -0.00099 |   0.00616 |                10 |               40      | Includes zero     |
| CEUS       | Oracle_25            |     0.00679 |  0.004   |   0.00973 |                 0 |                0      | Positive interval |

Direct comparisons of Benefit Predictor against uncertainty include zero in both modalities. The direct comparison against Risk-only includes zero in B-mode; the CEUS Benefit-minus-Risk interval is narrowly positive (0.000009 to 0.001879). This isolated small difference does not establish general benefit-aware superiority. The benefit predictor also has weak B-mode fit (R² -0.0369) and near-zero CEUS R² (0.0052).

**Benefit-prediction diagnostics**

| metric             |   B-mode |    CEUS |
|:-------------------|---------:|--------:|
| mae                |  0.023   | 0.0314  |
| rmse               |  0.0311  | 0.04022 |
| r2                 | -0.03688 | 0.00525 |
| spearman           |  0.02725 | 0.39808 |
| benefit_ap         |  0.46336 | 0.70842 |
| benefit_prevalence |  0.35394 | 0.56    |
| sign_accuracy      |  0.50959 | 0.66    |

**Direct refinement-policy comparisons**

| modality   | comparison                |   mean_difference |    ci_low |   ci_high | assessment        |
|:-----------|:--------------------------|------------------:|----------:|----------:|:------------------|
| B-mode     | Benefit_minus_Uncertainty |         -0.000159 | -0.001122 |  0.000836 | Includes zero     |
| B-mode     | Benefit_minus_Risk        |          0.000245 | -0.000787 |  0.001231 | Includes zero     |
| CEUS       | Benefit_minus_Uncertainty |          0.000544 | -0.00134  |  0.00242  | Includes zero     |
| CEUS       | Benefit_minus_Risk        |          0.000873 |  9e-06    |  0.001879 | Positive interval |

Thus, benefit-aware selective refinement superiority is not established. The oracle selection results are diagnostic upper bounds and must not be described as deployable model performance.

### Fixed review budgets and selective coverage

| modality   | method       |   target_review_budget |   flagged |   accepted |   review_rate |   true_positive |   false_positive |   false_negative |   true_negative |   recall |   precision |   specificity |   accepted_dice |   accepted_failure_rate |
|:-----------|:-------------|-----------------------:|----------:|-----------:|--------------:|----------------:|-----------------:|-----------------:|----------------:|---------:|------------:|--------------:|----------------:|------------------------:|
| B-mode     | Learned_Risk |                   0.1  |        46 |        423 |        0.0981 |              11 |               35 |               34 |             389 |   0.2444 |      0.2391 |        0.9175 |          0.8029 |                  0.0804 |
| B-mode     | Uncertainty  |                   0.1  |        46 |        423 |        0.0981 |              13 |               33 |               32 |             391 |   0.2889 |      0.2826 |        0.9222 |          0.8065 |                  0.0757 |
| B-mode     | Learned_Risk |                   0.2  |        93 |        376 |        0.1983 |              17 |               76 |               28 |             348 |   0.3778 |      0.1828 |        0.8208 |          0.8147 |                  0.0745 |
| B-mode     | Uncertainty  |                   0.2  |        93 |        376 |        0.1983 |              18 |               75 |               27 |             349 |   0.4    |      0.1935 |        0.8231 |          0.8116 |                  0.0718 |
| B-mode     | Learned_Risk |                   0.25 |       117 |        352 |        0.2495 |              20 |               97 |               25 |             327 |   0.4444 |      0.1709 |        0.7712 |          0.8231 |                  0.071  |
| B-mode     | Uncertainty  |                   0.25 |       117 |        352 |        0.2495 |              24 |               93 |               21 |             331 |   0.5333 |      0.2051 |        0.7807 |          0.8206 |                  0.0597 |
| B-mode     | Learned_Risk |                   0.5  |       234 |        235 |        0.4989 |              37 |              197 |                8 |             227 |   0.8222 |      0.1581 |        0.5354 |          0.8677 |                  0.034  |
| B-mode     | Uncertainty  |                   0.5  |       234 |        235 |        0.4989 |              35 |              199 |               10 |             225 |   0.7778 |      0.1496 |        0.5307 |          0.8428 |                  0.0426 |
| CEUS       | Learned_Risk |                   0.1  |        10 |         90 |        0.1    |               4 |                6 |               22 |              68 |   0.1538 |      0.4    |        0.9189 |          0.6602 |                  0.2444 |
| CEUS       | Uncertainty  |                   0.1  |        10 |         90 |        0.1    |               4 |                6 |               22 |              68 |   0.1538 |      0.4    |        0.9189 |          0.6631 |                  0.2444 |
| CEUS       | Learned_Risk |                   0.2  |        20 |         80 |        0.2    |               9 |               11 |               17 |              63 |   0.3462 |      0.45   |        0.8514 |          0.6805 |                  0.2125 |
| CEUS       | Uncertainty  |                   0.2  |        20 |         80 |        0.2    |               7 |               13 |               19 |              61 |   0.2692 |      0.35   |        0.8243 |          0.6708 |                  0.2375 |
| CEUS       | Learned_Risk |                   0.25 |        25 |         75 |        0.25   |              12 |               13 |               14 |              61 |   0.4615 |      0.48   |        0.8243 |          0.6952 |                  0.1867 |
| CEUS       | Uncertainty  |                   0.25 |        25 |         75 |        0.25   |               8 |               17 |               18 |              57 |   0.3077 |      0.32   |        0.7703 |          0.6746 |                  0.24   |
| CEUS       | Learned_Risk |                   0.5  |        50 |         50 |        0.5    |              17 |               33 |                9 |              41 |   0.6538 |      0.34   |        0.5541 |          0.7197 |                  0.18   |
| CEUS       | Uncertainty  |                   0.5  |        50 |         50 |        0.5    |              18 |               32 |                8 |              42 |   0.6923 |      0.36   |        0.5676 |          0.73   |                  0.16   |

| modality   |   target_coverage |   Learned_Risk |   Oracle |   Uncertainty |   learned_advantage |
|:-----------|------------------:|---------------:|---------:|--------------:|--------------------:|
| B-mode     |              0.25 |         0.9148 |   0.9554 |        0.8347 |              0.0801 |
| B-mode     |              0.5  |         0.8673 |   0.9259 |        0.8424 |              0.0249 |
| B-mode     |              0.75 |         0.8231 |   0.883  |        0.8206 |              0.0025 |
| B-mode     |              1    |         0.7883 |   0.7883 |        0.7883 |              0      |
| CEUS       |              0.25 |         0.8059 |   0.901  |        0.7937 |              0.0122 |
| CEUS       |              0.5  |         0.7197 |   0.8274 |        0.73   |             -0.0104 |
| CEUS       |              0.75 |         0.6952 |   0.7573 |        0.6746 |              0.0206 |
| CEUS       |              1    |         0.6478 |   0.6478 |        0.6478 |              0      |

The observed fixed-budget recall patterns are mixed. For example, at a 20% review budget, B-mode learned-risk recall is 0.3778 versus 0.4000 for uncertainty, whereas CEUS learned-risk recall is 0.3462 versus 0.2692. The corresponding block-bootstrap comparisons in the final assessment include zero. Selective coverage results are descriptive and should not be interpreted as proof of a reliable clinical triage policy.

### Image-weighted versus block-weighted sensitivity

| modality   | method               |   image_weighted_dice |   block_weighted_dice |   image_weighted_gain |   block_weighted_gain |   weighting_difference |
|:-----------|:---------------------|----------------------:|----------------------:|----------------------:|----------------------:|-----------------------:|
| B-mode     | Baseline             |               0.78833 |               0.78759 |               0       |               0       |               -0.00075 |
| B-mode     | Always_Refine        |               0.79006 |               0.79014 |               0.00173 |               0.00255 |                7e-05   |
| B-mode     | Frozen_Policy        |               0.78833 |               0.78759 |               0       |               0       |               -0.00075 |
| B-mode     | Benefit_Predictor_25 |               0.78922 |               0.7887  |               0.00089 |               0.00111 |               -0.00053 |
| B-mode     | Uncertainty_Only_25  |               0.78938 |               0.78876 |               0.00105 |               0.00117 |               -0.00062 |
| B-mode     | Risk_Only_25         |               0.78898 |               0.7885  |               0.00065 |               0.00092 |               -0.00048 |
| CEUS       | Baseline             |               0.64776 |               0.62443 |               0       |               0       |               -0.02333 |
| CEUS       | Always_Refine        |               0.66583 |               0.64412 |               0.01808 |               0.01969 |               -0.02171 |
| CEUS       | Frozen_Policy        |               0.64776 |               0.62443 |               0       |               0       |               -0.02333 |
| CEUS       | Benefit_Predictor_25 |               0.65117 |               0.62754 |               0.00341 |               0.00311 |               -0.02363 |
| CEUS       | Uncertainty_Only_25  |               0.65063 |               0.62718 |               0.00287 |               0.00275 |               -0.02345 |
| CEUS       | Risk_Only_25         |               0.6503  |               0.62687 |               0.00254 |               0.00244 |               -0.02343 |

The CEUS block-weighted Dice is lower than its image-weighted Dice, indicating that aggregation choice matters. Because blocks are provisional similarity groups rather than confirmed patients, block weighting is a sensitivity analysis, not a patient-level estimate.

### Qualitative cases

| modality   | category                |   image_id |   baseline_dice |   refined_dice |   dice_gain |   corrected_pixels |   introduced_errors |   net_error_reduction |   correction_precision |
|:-----------|:------------------------|-----------:|----------------:|---------------:|------------:|-------------------:|--------------------:|----------------------:|-----------------------:|
| B-mode     | Missed severe failure   |        356 |          0      |         0.0007 |      0.0007 |                  3 |                  66 |                   -63 |                 0.0435 |
| B-mode     | Detected severe failure |        675 |          0.175  |         0.1517 |     -0.0234 |                 43 |                2266 |                 -2223 |                 0.0186 |
| B-mode     | Successful refinement   |        451 |          0.763  |         0.8681 |      0.105  |               1781 |                 133 |                  1648 |                 0.9305 |
| B-mode     | Harmful refinement      |        210 |          0.7387 |         0.6457 |     -0.093  |                206 |                1472 |                 -1266 |                 0.1228 |
| B-mode     | Successful segmentation |       1225 |          0.9863 |         0.9823 |     -0.004  |                 22 |                 157 |                  -135 |                 0.1229 |
| CEUS       | Missed severe failure   |        118 |          0.0201 |         0.0412 |      0.0211 |                272 |                1701 |                 -1429 |                 0.1379 |
| CEUS       | Detected severe failure |        120 |          0.0102 |         0.0519 |      0.0417 |                589 |                2033 |                 -1444 |                 0.2246 |
| CEUS       | Successful refinement   |          6 |          0.2466 |         0.3803 |      0.1337 |               1345 |                 605 |                   740 |                 0.6897 |
| CEUS       | Harmful refinement      |          2 |          0.7227 |         0.6734 |     -0.0492 |                 49 |                1217 |                 -1168 |                 0.0387 |
| CEUS       | Successful segmentation |         50 |          0.9744 |         0.9718 |     -0.0027 |                230 |                 345 |                  -115 |                 0.4    |

These ten cases were outcome-selected to illustrate missed failures, detected failures, successful refinement, harmful refinement, and successful segmentation. They are examples, not a random or representative sample.

### Frozen policy and severe failures

The final frozen policy is `No_Refinement`. It flagged 75/469 B-mode images and 53/100 CEUS images. It missed 30 of 45 B-mode severe failures and 6 of 26 CEUS severe failures. This is not sufficient evidence for reliable severe-failure screening.

## 6. Computational-efficiency ablation: 6-channel vs 5-channel

### Model complexity (Experiment E)

| model                            |   input_channels |   parameters |   full_pipeline_parameters |   risk_cnn_conv_flops |   unet_plus_risk_conv_flops |   checkpoint_file_mb |
|:---------------------------------|-----------------:|-------------:|---------------------------:|----------------------:|----------------------------:|---------------------:|
| Full_Risk_CNN_6ch                |                6 |         8019 |                    1972116 |            1025507328 |                  8029995008 |               0.0362 |
| Risk_CNN_without_uncertainty_5ch |                5 |         7875 |                    1971972 |            1006632960 |                  8011120640 |               0.0359 |

The 5-channel Risk CNN reduces its own parameter count by approximately 1.80% and its convolution FLOPs by approximately 1.84%. The complete U-Net-plus-Risk-CNN convolution FLOPs decrease by only approximately 0.235% because the U-Net is shared and dominates the computation.

### Repeated paired latency (Experiment F)

| scope                    |   images |   blocks |   repeats_per_image_per_method |   full_mean_ms |   no_u_mean_ms |   paired_mean_difference_full_minus_no_u_ms |   relative_mean_latency_reduction_no_u_pct |
|:-------------------------|---------:|---------:|-------------------------------:|---------------:|---------------:|--------------------------------------------:|-------------------------------------------:|
| Risk_CNN_only_GPU        |       40 |       36 |                             10 |        21.1125 |        20.894  |                                      0.2185 |                                     1.0351 |
| Full_pipeline_wall_clock |       40 |       36 |                             10 |        84.2914 |        84.2711 |                                      0.0203 |                                     0.0241 |

### Block-bootstrap confidence intervals

| scope                    |   observed_mean_difference_ms |   mean_difference_ci_low_ms |   mean_difference_ci_high_ms | mean_difference_ci_excludes_zero   |   observed_no_u_latency_reduction_pct |   reduction_ci_low_pct |   reduction_ci_high_pct |   valid_repetitions |
|:-------------------------|------------------------------:|----------------------------:|-----------------------------:|:-----------------------------------|--------------------------------------:|-----------------------:|------------------------:|--------------------:|
| Risk_CNN_only_GPU        |                        0.2185 |                     -0.1082 |                       0.5677 | False                              |                                1.0351 |                -0.5174 |                  2.6566 |                5000 |
| Full_pipeline_wall_clock |                        0.0203 |                     -0.7214 |                       0.8544 | False                              |                                0.0241 |                -0.8604 |                  1.0044 |                5000 |

For Risk-CNN-only timing, the observed mean Full-minus-No-U difference is 0.2185 ms with 95% block-bootstrap CI [-0.1082, 0.5677] ms. For the full pipeline, the corresponding difference is 0.0203 ms with CI [-0.7214, 0.8544] ms. Both intervals include zero.

### GPU memory

| scope             | method                           |   resident_before_inference_mb |   peak_allocated_mb |   incremental_peak_allocated_mb |   peak_reserved_mb |
|:------------------|:---------------------------------|-------------------------------:|--------------------:|--------------------------------:|-------------------:|
| Risk_CNN_only_GPU | Full_Risk_CNN_6ch                |                         3.5366 |             12.6621 |                          9.1255 |                 24 |
| Risk_CNN_only_GPU | Risk_CNN_without_uncertainty_5ch |                         3.5361 |             12.6616 |                          9.1255 |                 24 |
| Full_pipeline     | Full_Risk_CNN_6ch                |                         9.9136 |             49.7666 |                         39.853  |                 62 |
| Full_pipeline     | Risk_CNN_without_uncertainty_5ch |                         9.9131 |             49.7661 |                         39.853  |                 62 |

Full-pipeline peak allocated memory differs by approximately 0.000488 MB, which is negligible at the reported precision. The memory results do not establish a practical memory advantage.

### Earlier policy-level latency assessment

| metric                       |   value |
|:-----------------------------|--------:|
| Baseline latency (ms)        | 23.6439 |
| Always-refine latency (ms)   | 36.6043 |
| Frozen policy latency (ms)   | 26.5852 |
| Full assessment latency (ms) | 42.1231 |
| Latency reduction (%)        | 27.3714 |
| Speedup                      |  1.3769 |
| Overhead vs baseline (%)     | 12.4401 |

The earlier policy-level benchmark reported a 27.37% latency reduction for the frozen no-refinement policy relative to always-refine, with a 12.44% overhead relative to baseline. This is a separate policy-level calibration benchmark; it should not be conflated with the 6-channel versus 5-channel architecture comparison in Experiments E/F.

Experiment F used 40 calibration images from 36 provisional blocks, 10 repeats per image and method, randomized within-pair execution order, and 5,000 block-bootstrap repetitions. The first-call timings are descriptive only and are not fresh-process cold-start measurements. Timing is device-specific to one RTX 2050.

## 7. Claim-evidence audit

| claim                                             | evidence_status                    | basis_and_qualification                                                                                                                  |
|:--------------------------------------------------|:-----------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|
| Similarity-screened blocked evaluation            | Supported with qualification       | Evaluation used provisional image-similarity blocks; these are not verified patient groups.                                              |
| B-mode-to-CEUS segmentation performance gap       | Descriptively supported            | Baseline Dice 0.788331 vs 0.647757; IoU 0.687939 vs 0.519123; HD95 27.231 vs 54.858.                                                     |
| Boundary-localized error concentration            | Descriptively supported            | B-mode: 56.90% errors in 10.91% selected area; CEUS: 41.62% in 14.42%.                                                                   |
| Risk ranking advantage over uncertainty in B-mode | Supported for ranking metrics only | Spearman advantage and AURC reduction have positive block-bootstrap intervals; AUROC/AP and 20% severe-recall differences include zero.  |
| Risk ranking advantage over uncertainty in CEUS   | Not established                    | Spearman and AURC block-bootstrap intervals include zero.                                                                                |
| Benefit-aware selection superiority               | Not established                    | Benefit Predictor vs Uncertainty intervals include zero in both modalities.                                                              |
| Always-refine improvement                         | Modality-dependent evidence        | B-mode mean gain interval includes zero; CEUS mean gain interval is positive.                                                            |
| Reliable severe-failure flagging                  | Not established                    | Frozen no-refinement policy missed 30/45 B-mode and 6/26 CEUS severe failures.                                                           |
| 5-channel end-to-end efficiency advantage         | Not established                    | Experiment F paired block-bootstrap intervals include zero for Risk-CNN-only and full-pipeline latency; memory is effectively identical. |
| Patient-level generalization                      | Not established                    | Patient-level independence was not verified.                                                                                             |
| External clinical generalization or safety        | Not established                    | No untouched external cohort or clinical safety/effectiveness evaluation was performed.                                                  |

## 8. Recommended manuscript positioning

The most defensible framing is a study of lightweight image-level failure-risk ranking and its limitations under a similarity-blocked, cross-modality ovarian ultrasound segmentation evaluation. The paper can report the boundary-error concentration analysis and the modality-dependent risk-ranking evidence. It should explicitly report the negative or inconclusive findings for severe-failure recall, benefit prediction, selective refinement, and end-to-end efficiency.

Avoid claiming:
- verified patient-level independence or patient-level generalization;
- untouched external validation;
- reliable CEUS risk ranking;
- reliable severe-failure detection;
- superiority of benefit-aware selective refinement;
- statistically established 5-channel latency or memory improvement;
- clinical safety or effectiveness.

## 9. Priority work before submission

1. Verify actual patient identifiers and rebuild all partitions at patient level if the metadata permits.
2. Add an untouched external dataset or independent institution cohort; do not relabel the current reallocated holdout as external validation.
3. Repeat the principal training/evaluation pipeline across multiple random seeds.
4. Pre-specify primary endpoints and address multiplicity across post-hoc comparisons.
5. Evaluate risk-score calibration and severe-failure sensitivity at clinically meaningful review budgets.
6. Benchmark latency across fresh processes, repeated sessions, and more than one device if efficiency is a paper claim.
7. Obtain clinical review before making any clinical workflow or safety claims.

## 10. Reproducibility and integrity

- Final assessment protocol: `blocked_final_evaluation_v1`
- Experiment F device: NVIDIA GeForce RTX 2050
- Experiment F precision: FP32; TF32 enabled: False
- Experiment F calibration partition: blocked_policy_calibration
- Experiment F holdout used: False
- New training: False
- Threshold modified: False
- Checkpoint modified: False
- Frozen protocol modified: False

**Experiment G is post-hoc synthesis only. No training, inference, threshold change, or checkpoint modification was performed.**
