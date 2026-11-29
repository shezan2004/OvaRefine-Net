# Experiment G — Final Ablation Synthesis (analysis-only)
# Integrates the frozen final research assessment and Experiments E/F.
# No model training, image inference, threshold changes, or checkpoint writes.

from pathlib import Path
import argparse
import json
import math
import textwrap

import numpy as np
import pandas as pd


def find_project_root(explicit_root=None):
    if explicit_root:
        root = Path(explicit_root).expanduser().resolve()
        if not (root / "outputs").is_dir():
            raise FileNotFoundError(f"No outputs folder under project root: {root}")
        return root

    candidates = [
        Path("E:\Ten Semester\cvpr\CVPR_Project\Ovarian_Boundary_VSCode_Starter"),
        Path.cwd(),
        Path.cwd().parent,
    ]
    for candidate in candidates:
        if (candidate / "outputs").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find the project outputs folder. Set PROJECT_ROOT in this "
        "script or run: python Cell_93H_Experiment_G_Final_Ablation_Synthesis.py "
        "--project-root <path-to-Ovarian_Boundary_VSCode_Starter>."
    )


def require_files(paths):
    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(
            "Experiment G cannot proceed because these source artifacts are missing:\n"
            + "\n".join(missing)
        )


def read_csv(path):
    return pd.read_csv(path)


def metric_row(df, key_col, key, value_col=None):
    rows = df[df[key_col].astype(str) == str(key)]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one row for {key_col}={key}; found {len(rows)}")
    row = rows.iloc[0]
    if value_col is None:
        return row
    return float(row[value_col])


def fmt(x, digits=4):
    if pd.isna(x):
        return "NA"
    return f"{float(x):.{digits}f}"


def make_markdown_table(df, digits=4):
    view = df.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: "NA" if pd.isna(x) else f"{x:.{digits}f}")
    return view.to_markdown(index=False)


def run_synthesis(project_root):
    outputs = project_root / "outputs"
    final_dir = outputs / "blocked_final_research_assessment_v1"
    exp_e_dir = outputs / "blocked_risk_ablation_efficiency_v1_seed42"
    exp_f_dir = outputs / "blocked_risk_ablation_efficiency_validation_v1_seed42"
    result_dir = outputs / "blocked_final_synthesis_v1"

    if result_dir.exists():
        raise FileExistsError(
            f"Experiment G output already exists: {result_dir}\n"
            "Nothing was overwritten. Rename/archive the old folder or change RESULT_DIR."
        )

    final_names = [
        "final_research_summary.md", "final_research_metadata.json",
        "final_hypothesis_assessment.csv", "final_segmentation_results.csv",
        "final_risk_analysis.csv", "final_benefit_prediction.csv",
        "final_refinement_analysis.csv", "final_boundary_analysis.csv",
        "final_equal_review_budget.csv", "final_selective_coverage.csv",
        "final_block_weighted_sensitivity.csv", "final_direct_comparisons.csv",
        "final_domain_degradation.csv", "final_efficiency_analysis.csv",
        "final_flagging_analysis.csv", "final_qualitative_results.csv"
    ]
    e_names = [
        "model_complexity.csv", "latency_summary.csv",
        "relative_efficiency_comparison.csv"
    ]
    f_names = [
        "benchmark_environment.json", "paired_latency_summary.csv",
        "paired_latency_block_bootstrap_ci.csv", "memory_summary.csv",
        "experiment_e_vs_f_comparison.csv", "first_call_latency.csv",
        "randomized_order_balance.csv", "repeated_latency_measurements.csv",
        "per_image_paired_latency.csv"
    ]
    require_files(
        [final_dir / n for n in final_names]
        + [exp_e_dir / n for n in e_names]
        + [exp_f_dir / n for n in f_names]
    )

    # -----------------------------------------------------
    # Load frozen source artifacts
    # -----------------------------------------------------
    meta = json.loads((final_dir / "final_research_metadata.json").read_text(encoding="utf-8"))
    final_summary = (final_dir / "final_research_summary.md").read_text(encoding="utf-8")

    hypothesis = read_csv(final_dir / "final_hypothesis_assessment.csv")
    segmentation = read_csv(final_dir / "final_segmentation_results.csv")
    risk = read_csv(final_dir / "final_risk_analysis.csv")
    benefit = read_csv(final_dir / "final_benefit_prediction.csv")
    refinement = read_csv(final_dir / "final_refinement_analysis.csv")
    boundary = read_csv(final_dir / "final_boundary_analysis.csv")
    review = read_csv(final_dir / "final_equal_review_budget.csv")
    selective = read_csv(final_dir / "final_selective_coverage.csv")
    block_sensitivity = read_csv(final_dir / "final_block_weighted_sensitivity.csv")
    direct = read_csv(final_dir / "final_direct_comparisons.csv")
    domain = read_csv(final_dir / "final_domain_degradation.csv")
    flagging = read_csv(final_dir / "final_flagging_analysis.csv")
    qualitative = read_csv(final_dir / "final_qualitative_results.csv")
    policy_efficiency = read_csv(final_dir / "final_efficiency_analysis.csv")

    complexity = read_csv(exp_e_dir / "model_complexity.csv")
    e_latency = read_csv(exp_e_dir / "latency_summary.csv")
    e_efficiency = read_csv(exp_e_dir / "relative_efficiency_comparison.csv")

    f_env = json.loads((exp_f_dir / "benchmark_environment.json").read_text(encoding="utf-8"))
    f_latency = read_csv(exp_f_dir / "paired_latency_summary.csv")
    f_boot = read_csv(exp_f_dir / "paired_latency_block_bootstrap_ci.csv")
    f_memory = read_csv(exp_f_dir / "memory_summary.csv")
    e_vs_f = read_csv(exp_f_dir / "experiment_e_vs_f_comparison.csv")
    first_call = read_csv(exp_f_dir / "first_call_latency.csv")
    order_balance = read_csv(exp_f_dir / "randomized_order_balance.csv")
    raw_latency = read_csv(exp_f_dir / "repeated_latency_measurements.csv")
    per_image = read_csv(exp_f_dir / "per_image_paired_latency.csv")

    # -----------------------------------------------------
    # Validate data provenance, counts, and expected schema
    # -----------------------------------------------------
    assert meta["protocol"] == "blocked_final_evaluation_v1"
    assert meta["patient_level_independence_verified"] is False
    assert meta["external_validation_performed"] is False
    assert meta["new_model_trained"] is False
    assert meta["new_image_inference"] is False
    assert meta["thresholds_modified"] is False

    assert f_env["experiment"].startswith("Experiment F")
    assert f_env["holdout_used"] is False
    assert f_env["training_performed"] is False
    assert f_env["threshold_modified"] is False
    assert f_env["checkpoint_modified"] is False
    assert f_env["frozen_protocol_modified"] is False
    assert f_env["calibration_images"] == 40
    assert f_env["calibration_blocks"] == 36
    assert f_env["repeated_rounds"] == 10
    assert f_env["bootstrap_repetitions"] == 5000

    assert int(meta["source_images"]) == 469
    assert int(meta["ceus_images"]) == 100
    assert int(meta["total_holdout_images"]) == 569
    assert int(meta["source_blocks"]) == 432
    assert int(meta["ceus_blocks"]) == 76

    assert set(segmentation["method"]) >= {"Baseline", "Always_Refine", "Frozen_Policy"}
    assert set(risk["modality"]) == {"B-mode", "CEUS"}
    assert set(refinement["modality"]) == {"B-mode", "CEUS"}
    assert set(boundary["modality"]) == {"B-mode", "CEUS"}
    assert set(f_latency["scope"]) == {"Risk_CNN_only_GPU", "Full_pipeline_wall_clock"}
    assert set(f_boot["scope"]) == set(f_latency["scope"])
    assert len(raw_latency) == 1600
    assert len(per_image) == 80
    assert raw_latency.groupby(["scope", "method"]).size().eq(400).all()
    assert raw_latency.groupby(["scope", "repeat", "image_id", "method"]).size().eq(1).all()
    assert f_boot["valid_repetitions"].eq(5000).all()

    # -----------------------------------------------------
    # Table 1 — Dataset and evaluation scope
    # -----------------------------------------------------
    dataset_table = pd.DataFrame([
        {"modality": "B-mode", "holdout_images": 469, "provisional_similarity_blocks": 432,
         "patient_level_independence": "Unverified", "modality_adaptation": "None"},
        {"modality": "CEUS", "holdout_images": 100, "provisional_similarity_blocks": 76,
         "patient_level_independence": "Unverified", "modality_adaptation": "None"},
        {"modality": "Total", "holdout_images": 569, "provisional_similarity_blocks": 508,
         "patient_level_independence": "Unverified", "modality_adaptation": "None"}
    ])

    # -----------------------------------------------------
    # Table 2 — Baseline cross-modality performance
    # -----------------------------------------------------
    base = segmentation[segmentation["method"] == "Baseline"].iloc[0]
    domain_table = domain.copy()
    domain_table["interpretation"] = domain_table["metric"].map({
        "Dice": "Lower in CEUS",
        "IoU": "Lower in CEUS",
        "HD95": "Higher in CEUS"
    }).fillna("Observed modality difference")

    # -----------------------------------------------------
    # Table 3 — Boundary error concentration
    # -----------------------------------------------------
    boundary_table = boundary[[
        "modality", "selected_area_pct", "captured_error_pct",
        "error_concentration_ratio", "mean_image_error_coverage_pct",
        "boundary_oracle_dice"
    ]].copy()

    # -----------------------------------------------------
    # Table 4 — Risk ranking and failure detection
    # -----------------------------------------------------
    risk_table = risk.copy()
    risk_table["ci_excludes_zero"] = np.where(
        (risk_table["ci_low"] > 0) | (risk_table["ci_high"] < 0), "Yes", "No"
    )

    # -----------------------------------------------------
    # Table 5 — Refinement and benefit-selection evidence
    # -----------------------------------------------------
    refinement_table = refinement[[
        "modality", "method", "mean_gain", "ci_low", "ci_high",
        "meaningful_harm", "harm_pct_of_refined", "assessment"
    ]].copy()
    direct_table = direct.copy()
    benefit_table = benefit.copy()
    review_table = review.copy()
    selective_table = selective.copy()
    block_sensitivity_table = block_sensitivity.copy()
    qualitative_table = qualitative[[
        "modality", "category", "image_id", "baseline_dice", "refined_dice",
        "dice_gain", "corrected_pixels", "introduced_errors",
        "net_error_reduction", "correction_precision"
    ]].copy()
    policy_efficiency_table = policy_efficiency.copy()

    # -----------------------------------------------------
    # Table 6 — Architecture complexity and Experiment E/F
    # -----------------------------------------------------
    complexity_table = complexity[[
        "model", "input_channels", "parameters", "full_pipeline_parameters",
        "risk_cnn_conv_flops", "unet_plus_risk_conv_flops", "checkpoint_file_mb"
    ]].copy()

    latency_table = f_latency.copy()
    bootstrap_table = f_boot.copy()
    memory_table = f_memory.copy()
    e_latency_table = e_latency.copy()

    # -----------------------------------------------------
    # Claim-evidence audit: conservative wording only
    # -----------------------------------------------------
    claims = [
        ["Similarity-screened blocked evaluation", "Supported with qualification",
         "Evaluation used provisional image-similarity blocks; these are not verified patient groups."],
        ["B-mode-to-CEUS segmentation performance gap", "Descriptively supported",
         "Baseline Dice 0.788331 vs 0.647757; IoU 0.687939 vs 0.519123; HD95 27.231 vs 54.858."],
        ["Boundary-localized error concentration", "Descriptively supported",
         "B-mode: 56.90% errors in 10.91% selected area; CEUS: 41.62% in 14.42%."],
        ["Risk ranking advantage over uncertainty in B-mode", "Supported for ranking metrics only",
         "Spearman advantage and AURC reduction have positive block-bootstrap intervals; AUROC/AP and 20% severe-recall differences include zero."],
        ["Risk ranking advantage over uncertainty in CEUS", "Not established",
         "Spearman and AURC block-bootstrap intervals include zero."],
        ["Benefit-aware selection superiority", "Not established",
         "Benefit Predictor vs Uncertainty intervals include zero in both modalities."],
        ["Always-refine improvement", "Modality-dependent evidence",
         "B-mode mean gain interval includes zero; CEUS mean gain interval is positive."],
        ["Reliable severe-failure flagging", "Not established",
         "Frozen no-refinement policy missed 30/45 B-mode and 6/26 CEUS severe failures."],
        ["5-channel end-to-end efficiency advantage", "Not established",
         "Experiment F paired block-bootstrap intervals include zero for Risk-CNN-only and full-pipeline latency; memory is effectively identical."],
        ["Patient-level generalization", "Not established",
         "Patient-level independence was not verified."],
        ["External clinical generalization or safety", "Not established",
         "No untouched external cohort or clinical safety/effectiveness evaluation was performed."]
    ]
    claim_table = pd.DataFrame(claims, columns=["claim", "evidence_status", "basis_and_qualification"])

    # -----------------------------------------------------
    # Derived concise metrics
    # -----------------------------------------------------
    risk_b = risk[(risk["modality"] == "B-mode") & (risk["metric"].isin(["spearman_advantage", "aurc_reduction"]))]
    risk_c = risk[(risk["modality"] == "CEUS") & (risk["metric"].isin(["spearman_advantage", "aurc_reduction"]))]

    b_flag = flagging[flagging["modality"] == "B-mode"].iloc[0]
    c_flag = flagging[flagging["modality"] == "CEUS"].iloc[0]

    def get_f(scope):
        return f_latency[f_latency["scope"] == scope].iloc[0]

    def get_ci(scope):
        return f_boot[f_boot["scope"] == scope].iloc[0]

    risk_f = get_f("Risk_CNN_only_GPU")
    risk_ci = get_ci("Risk_CNN_only_GPU")
    pipe_f = get_f("Full_pipeline_wall_clock")
    pipe_ci = get_ci("Full_pipeline_wall_clock")

    bmode_base = segmentation[segmentation["method"] == "Baseline"].iloc[0]
    always_b = refinement[(refinement["modality"] == "B-mode") & (refinement["method"] == "Always_Refine")].iloc[0]
    always_c = refinement[(refinement["modality"] == "CEUS") & (refinement["method"] == "Always_Refine")].iloc[0]

    # -----------------------------------------------------
    # Generate report
    # -----------------------------------------------------
    title = meta.get("recommended_title", "Final Ablation Synthesis")
    report = f"""# Experiment G — Final Ablation Synthesis

## Working title
{title}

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

{make_markdown_table(domain_table, 6)}

Baseline Dice was {fmt(float(base['bmode_dice']), 6)} for B-mode and {fmt(float(base['ceus_dice']), 6)} for CEUS (absolute difference {fmt(float(base['dice_change']), 6)}). The observed difference is substantial descriptively, but should not be presented as external-domain generalization because patient-level independence and external validation are not established.

## 3. Boundary error concentration

{make_markdown_table(boundary_table, 4)}

The boundary-focused region contains a disproportionate share of errors in both modalities, more strongly in B-mode. This supports the descriptive claim that errors are concentrated near the predicted boundary; it does not prove that a local refiner can recover grossly mislocalized or missed structures.

## 4. Failure-risk estimation

{make_markdown_table(risk_table, 5)}

**B-mode:** the learned risk score has positive block-bootstrap intervals for Spearman advantage ({fmt(float(risk_b[risk_b['metric']=='spearman_advantage']['estimate'].iloc[0]), 4)}) and AURC reduction ({fmt(float(risk_b[risk_b['metric']=='aurc_reduction']['estimate'].iloc[0]), 4)}) relative to uncertainty. However, the reported failure AUROC advantage, failure AP advantage, and severe-failure recall advantage at a 20% review budget all have intervals that include zero.

**CEUS:** the Spearman and AURC advantage intervals include zero. The current evidence therefore does not establish a reliable cross-modality ranking advantage.

The risk outputs should be described as ranking scores, not calibrated probabilities of segmentation failure. The fixed-budget recall results are mixed and do not support a claim of improved severe-failure detection.

## 5. Selective review and refinement

### Always-refine

| Modality | Mean Dice gain | 95% interval | Assessment |
|---|---:|---:|---|
| B-mode | {fmt(float(always_b['mean_gain']), 6)} | [{fmt(float(always_b['ci_low']), 6)}, {fmt(float(always_b['ci_high']), 6)}] | {always_b['assessment']} |
| CEUS | {fmt(float(always_c['mean_gain']), 6)} | [{fmt(float(always_c['ci_low']), 6)}, {fmt(float(always_c['ci_high']), 6)}] | {always_c['assessment']} |

### Selective methods

{make_markdown_table(refinement_table, 5)}

Direct comparisons of Benefit Predictor against uncertainty include zero in both modalities. The direct comparison against Risk-only includes zero in B-mode; the CEUS Benefit-minus-Risk interval is narrowly positive ({fmt(float(direct[(direct['modality']=='CEUS') & (direct['comparison']=='Benefit_minus_Risk')]['ci_low'].iloc[0]), 6)} to {fmt(float(direct[(direct['modality']=='CEUS') & (direct['comparison']=='Benefit_minus_Risk')]['ci_high'].iloc[0]), 6)}). This isolated small difference does not establish general benefit-aware superiority. The benefit predictor also has weak B-mode fit (R² {fmt(float(benefit[benefit['metric']=='r2']['B-mode'].iloc[0]), 4)}) and near-zero CEUS R² ({fmt(float(benefit[benefit['metric']=='r2']['CEUS'].iloc[0]), 4)}).

**Benefit-prediction diagnostics**

{make_markdown_table(benefit_table, 5)}

**Direct refinement-policy comparisons**

{make_markdown_table(direct_table, 6)}

Thus, benefit-aware selective refinement superiority is not established. The oracle selection results are diagnostic upper bounds and must not be described as deployable model performance.

### Fixed review budgets and selective coverage

{make_markdown_table(review_table, 4)}

{make_markdown_table(selective_table, 4)}

The observed fixed-budget recall patterns are mixed. For example, at a 20% review budget, B-mode learned-risk recall is 0.3778 versus 0.4000 for uncertainty, whereas CEUS learned-risk recall is 0.3462 versus 0.2692. The corresponding block-bootstrap comparisons in the final assessment include zero. Selective coverage results are descriptive and should not be interpreted as proof of a reliable clinical triage policy.

### Image-weighted versus block-weighted sensitivity

{make_markdown_table(block_sensitivity_table, 5)}

The CEUS block-weighted Dice is lower than its image-weighted Dice, indicating that aggregation choice matters. Because blocks are provisional similarity groups rather than confirmed patients, block weighting is a sensitivity analysis, not a patient-level estimate.

### Qualitative cases

{make_markdown_table(qualitative_table, 4)}

These ten cases were outcome-selected to illustrate missed failures, detected failures, successful refinement, harmful refinement, and successful segmentation. They are examples, not a random or representative sample.

### Frozen policy and severe failures

The final frozen policy is `No_Refinement`. It flagged {int(b_flag['flagged'])}/{int(b_flag['images'])} B-mode images and {int(c_flag['flagged'])}/{int(c_flag['images'])} CEUS images. It missed {int(b_flag['missed_severe_failures'])} of {int(b_flag['severe_failures'])} B-mode severe failures and {int(c_flag['missed_severe_failures'])} of {int(c_flag['severe_failures'])} CEUS severe failures. This is not sufficient evidence for reliable severe-failure screening.

## 6. Computational-efficiency ablation: 6-channel vs 5-channel

### Model complexity (Experiment E)

{make_markdown_table(complexity_table, 4)}

The 5-channel Risk CNN reduces its own parameter count by approximately 1.80% and its convolution FLOPs by approximately 1.84%. The complete U-Net-plus-Risk-CNN convolution FLOPs decrease by only approximately 0.235% because the U-Net is shared and dominates the computation.

### Repeated paired latency (Experiment F)

{make_markdown_table(latency_table[[
    'scope','images','blocks','repeats_per_image_per_method',
    'full_mean_ms','no_u_mean_ms','paired_mean_difference_full_minus_no_u_ms',
    'relative_mean_latency_reduction_no_u_pct'
]], 4)}

### Block-bootstrap confidence intervals

{make_markdown_table(bootstrap_table[[
    'scope','observed_mean_difference_ms','mean_difference_ci_low_ms',
    'mean_difference_ci_high_ms','mean_difference_ci_excludes_zero',
    'observed_no_u_latency_reduction_pct','reduction_ci_low_pct',
    'reduction_ci_high_pct','valid_repetitions'
]], 4)}

For Risk-CNN-only timing, the observed mean Full-minus-No-U difference is {fmt(float(risk_ci['observed_mean_difference_ms']), 4)} ms with 95% block-bootstrap CI [{fmt(float(risk_ci['mean_difference_ci_low_ms']), 4)}, {fmt(float(risk_ci['mean_difference_ci_high_ms']), 4)}] ms. For the full pipeline, the corresponding difference is {fmt(float(pipe_ci['observed_mean_difference_ms']), 4)} ms with CI [{fmt(float(pipe_ci['mean_difference_ci_low_ms']), 4)}, {fmt(float(pipe_ci['mean_difference_ci_high_ms']), 4)}] ms. Both intervals include zero.

### GPU memory

{make_markdown_table(memory_table, 4)}

Full-pipeline peak allocated memory differs by approximately {fmt(abs(float(memory_table[memory_table['scope']=='Full_pipeline']['peak_allocated_mb'].iloc[0]) - float(memory_table[memory_table['scope']=='Full_pipeline']['peak_allocated_mb'].iloc[1])), 6)} MB, which is negligible at the reported precision. The memory results do not establish a practical memory advantage.

### Earlier policy-level latency assessment

{make_markdown_table(policy_efficiency_table, 4)}

The earlier policy-level benchmark reported a 27.37% latency reduction for the frozen no-refinement policy relative to always-refine, with a 12.44% overhead relative to baseline. This is a separate policy-level calibration benchmark; it should not be conflated with the 6-channel versus 5-channel architecture comparison in Experiments E/F.

Experiment F used 40 calibration images from 36 provisional blocks, 10 repeats per image and method, randomized within-pair execution order, and 5,000 block-bootstrap repetitions. The first-call timings are descriptive only and are not fresh-process cold-start measurements. Timing is device-specific to one RTX 2050.

## 7. Claim-evidence audit

{make_markdown_table(claim_table, 4)}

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

- Final assessment protocol: `{meta['protocol']}`
- Experiment F device: {f_env['device']}
- Experiment F precision: {f_env['precision']}; TF32 enabled: {f_env['tf32_enabled']}
- Experiment F calibration partition: {f_env['calibration_partition']}
- Experiment F holdout used: {f_env['holdout_used']}
- New training: {f_env['training_performed']}
- Threshold modified: {f_env['threshold_modified']}
- Checkpoint modified: {f_env['checkpoint_modified']}
- Frozen protocol modified: {f_env['frozen_protocol_modified']}

**Experiment G is post-hoc synthesis only. No training, inference, threshold change, or checkpoint modification was performed.**
"""

    # -----------------------------------------------------
    # Save integrated outputs
    # -----------------------------------------------------
    result_dir.mkdir(parents=True, exist_ok=False)
    dataset_table.to_csv(result_dir / "table_dataset_protocol.csv", index=False)
    domain_table.to_csv(result_dir / "table_cross_modality_performance.csv", index=False)
    boundary_table.to_csv(result_dir / "table_boundary_error_concentration.csv", index=False)
    risk_table.to_csv(result_dir / "table_risk_estimation.csv", index=False)
    refinement_table.to_csv(result_dir / "table_refinement.csv", index=False)
    direct_table.to_csv(result_dir / "table_direct_refinement_comparisons.csv", index=False)
    benefit_table.to_csv(result_dir / "table_benefit_prediction.csv", index=False)
    review_table.to_csv(result_dir / "table_equal_review_budget.csv", index=False)
    selective_table.to_csv(result_dir / "table_selective_coverage.csv", index=False)
    block_sensitivity_table.to_csv(result_dir / "table_block_weighted_sensitivity.csv", index=False)
    qualitative_table.to_csv(result_dir / "table_qualitative_cases.csv", index=False)
    policy_efficiency_table.to_csv(result_dir / "table_policy_level_efficiency.csv", index=False)
    flagging.to_csv(result_dir / "table_frozen_policy_flagging.csv", index=False)
    hypothesis.to_csv(result_dir / "table_hypothesis_assessment.csv", index=False)
    complexity_table.to_csv(result_dir / "table_model_complexity.csv", index=False)
    e_latency_table.to_csv(result_dir / "table_experiment_e_latency.csv", index=False)
    latency_table.to_csv(result_dir / "table_experiment_f_paired_latency.csv", index=False)
    bootstrap_table.to_csv(result_dir / "table_experiment_f_bootstrap_ci.csv", index=False)
    memory_table.to_csv(result_dir / "table_experiment_f_memory.csv", index=False)
    claim_table.to_csv(result_dir / "claim_evidence_matrix.csv", index=False)
    order_balance.to_csv(result_dir / "randomized_order_balance.csv", index=False)
    e_vs_f.to_csv(result_dir / "experiment_e_vs_f_comparison.csv", index=False)
    (result_dir / "final_synthesis_report.md").write_text(report, encoding="utf-8")

    synthesis_meta = {
        "experiment": "Experiment G — Final Ablation Synthesis",
        "analysis_only": True,
        "source_final_protocol": meta["protocol"],
        "source_final_protocol_sha256": meta["protocol_sha256"],
        "experiment_f_device": f_env["device"],
        "holdout_used_for_new_inference": False,
        "new_training": False,
        "new_image_inference": False,
        "threshold_modified": False,
        "checkpoint_modified": False,
        "frozen_protocol_modified": False,
        "patient_level_independence_verified": False,
        "external_validation_performed": False,
        "output_files": sorted(p.name for p in result_dir.iterdir())
    }
    (result_dir / "experiment_g_metadata.json").write_text(
        json.dumps(synthesis_meta, indent=2), encoding="utf-8"
    )

    print("=" * 76)
    print("EXPERIMENT G — FINAL ABLATION SYNTHESIS COMPLETED")
    print("=" * 76)
    print("Project root:", project_root)
    print("Final holdout images:", meta["total_holdout_images"])
    print("B-mode images/blocks:", meta["source_images"], meta["source_blocks"])
    print("CEUS images/blocks:", meta["ceus_images"], meta["ceus_blocks"])
    print("Experiment F calibration images/blocks:", f_env["calibration_images"], f_env["calibration_blocks"])
    print("Experiment F raw latency rows:", len(raw_latency))
    print("Risk CNN-only CI includes zero:", not bool(risk_ci["mean_difference_ci_excludes_zero"]))
    print("Full-pipeline CI includes zero:", not bool(pipe_ci["mean_difference_ci_excludes_zero"]))
    print("Patient-level independence: UNVERIFIED")
    print("External validation: NOT PERFORMED")
    print("Training/inference/checkpoint changes: NONE")
    print("Saved:", result_dir)
    print("Report:", result_dir / "final_synthesis_report.md")

    return result_dir


def main():
    parser = argparse.ArgumentParser(description="Experiment G final ablation synthesis")
    parser.add_argument("--project-root", default=None, help="Path to Ovarian_Boundary_VSCode_Starter")
    args = parser.parse_args()
    root = find_project_root(args.project_root)
    run_synthesis(root)


if __name__ == "__main__":
    main()
