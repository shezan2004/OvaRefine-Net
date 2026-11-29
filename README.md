# Failure-Aware Selective Boundary Refinement for Cross-Modality Ovarian Tumor Ultrasound Segmentation

VS Code research project — **Phase 1: reproducible, lightweight source-modality segmentation baseline**. This project is original code, independent of the legacy `MMOTU_DS2Net` implementation. The MMOTU dataset is included under `data/MMOTU/`, and experiment outputs and trained checkpoints are included under `outputs/`. The Python virtual environment is not included.

## Research pipeline

1. **Dataset audit:** MMOTU 2D B-mode (`OTU_2d`: 1,469 images) and CEUS (`OTU_3d` folder name: 170 images). Verify actual patient-level groups and licenses.
2. **Source-only baseline:** train small U-Net on labeled `OTU_2d/train.txt`; validate on `OTU_2d/val.txt`.
3. **Failure analysis:** save predictions; compute Dice, IoU, boundary HD95, identify boundary failures on source-validation (define thresholds BEFORE CEUS testing).
4. **Uncertainty and failure-risk model:** measure softmax uncertainty, boundary instability, structural signals; train a **small** risk predictor using out-of-fold source predictions (avoid training on the same fitted predictions).
5. **Selective refinement:** refine only boundary neighborhoods predicted to benefit; leave confident masks untouched; optionally flag likely failures. Include an always-refine and never-refine baseline.
6. **Locked cross-modality test:** evaluate B-mode -> unseen CEUS; no tuning on CEUS test labels. Include memory, latency and failure-rate metrics, plus 3+ random seeds.

Do not claim the project diagnoses malignancy. It predicts an **ovarian tumor segmentation mask**.

## 1. Environment setup (VS Code, Windows PowerShell)

Extract this ZIP. Open **the extracted `Ovarian_Boundary_VSCode_Starter` folder** in VS Code: File > Open Folder. Open Terminal > New Terminal.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a GPU-compatible Windows PyTorch build using the command from https://pytorch.org/get-started/locally/ (Windows > Pip > Python > CUDA compatible with driver). Then:

```powershell
pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('GPU available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

In VS Code select the `.venv` Python interpreter: Ctrl+Shift+P > `Python: Select Interpreter`.

If Windows PowerShell prevents venv activation, in the current terminal only run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, and retry. A valid alternative is using `.venv\Scripts\python.exe` explicitly without activation.

**Recommended starting parameters for RTX 2050 4 GB:** 256×256, batch size 2, mixed precision when CUDA is detected, zero DataLoader workers on Windows. On out-of-memory, reduce batch size to 1 and image size to 192.

## 2. MMOTU dataset source and layout

The dataset files in `data/MMOTU/` originate from the MMOTU project. See the upstream project for provenance and dataset terms:
https://github.com/cv516Buaa/MMOTU_DS2Net

The upstream project also links the original dataset download:
https://drive.google.com/drive/folders/1c5n0fVKrM9-SZE1kacTXPt1pt844iAs1?usp=sharing

Expected layout:
```text
Ovarian_Boundary_VSCode_Starter/
├── data/
│   └── MMOTU/
│       ├── OTU_2d/
│       │   ├── images/          e.g. case123.JPG
│       │   ├── annotations/     e.g. case123_binary.PNG
│       │   ├── train.txt
│       │   └── val.txt
│       └── OTU_3d/              # CEUS in the original repo, NOT volumetric 3D CT
│           ├── images/
│           ├── annotations/
│           ├── train.txt
│           └── val.txt
├── src/
├── requirements.txt
└── README.md
```

Original repo's `configs/_base_/datasets/mmotu.py` uses `data/MMOTU/OTU_2d`; this project follows the same convention. Actual filenames above are only illustrative. Do not edit the original annotation masks.

## 3. Check the dataset BEFORE training

```powershell
python -m src.inspect_dataset --data-root data/MMOTU
```

Confirm: nonzero counts, paired image/mask for every split, no filename overlap between train/val, actual pixel values (`0/1` or `0/255` etc). The starter interprets any nonzero grayscale mask pixel as tumor. If `255` is an **ignore** label in your copy, change this rule before training.

**Critical:** image-file overlap is not sufficient to rule out patient leakage. Obtain patient/scan grouping if available; if group labels are unavailable, document this limitation and do not claim patient-independent evaluation. Original split provenance must be checked. Reserve CEUS as a locked target-modality test set. Do not use CEUS labels for model selection.

## 4. Start the first baseline training

```powershell
python -m src.train_baseline --data-root data/MMOTU --epochs 30 --batch-size 2 --image-size 256 --seed 42
```

First try a smoke run with `--epochs 1` to test everything; then use 30 epochs. The 30-epoch default is a starting setting, not a target score. Source validation Dice picks the best checkpoint; early stopping avoids unnecessary epochs.

Produces:

- `outputs/baseline/best.pth` — best model checkpoint
- `outputs/baseline/history.csv` — per-epoch train/validation losses and metrics
- `outputs/baseline/settings.json` — exact run parameters

The first model is NOT your final proposed novelty. It supplies masks and a performance/cost baseline for the failure-aware method.

## 5. Evaluate your baseline and inspect outputs

```powershell
python -m src.evaluate_baseline --data-root data/MMOTU --subset OTU_2d --split val.txt --checkpoint outputs/baseline/best.pth
```

Check `outputs/evaluation/OTU_2d/metrics.json`, `per_image_metrics.csv` and sample images. Each example image shows **original | ground truth | predicted mask**.

`HD95` is in **resized image pixels**, not millimeters, because physical pixel spacing is not supplied by the starter. `forward_ms_mean` is model-only forward latency, not end-to-end clinical latency. `peak_cuda_memory_MB` is PyTorch's allocated GPU memory, not complete system memory.

**Only after the method is finalized and frozen**, run external-modality testing (if `OTU_3d/val.txt` and masks exist):

```powershell
python -m src.evaluate_baseline --data-root data/MMOTU --subset OTU_3d --split val.txt --checkpoint outputs/baseline/best.pth
```

The original repository's separate use of `OTU_3d` as CEUS should not be misinterpreted as 3D medical volumes. Confirm test partitioning and subject overlap before reporting research results.

## 6. Research experiment checklist (subsequent steps)

| Phase | Implementation | Results to save |
|---|---|---|
| A | Dataset integrity, patient IDs, label semantics and split policy | Audit + split manifest |
| B | Lightweight U-Net baseline | Dice, IoU, HD95, runtime, VRAM |
| C | Out-of-fold failure labels and boundary uncertainty | Risk ROC-AUC/PR-AUC, calibration and failure recall |
| D | Boundary refinement model and accept/refine/flag decision | Failure reduction, Dice/HD95, % refined, runtime |
| E | Baselines/ablations | Never refine, always refine, random refine, uncertainty-only, full method |
| F | Locked B-mode -> CEUS generalization | Final test metrics + 3 seeds + confidence intervals |

Research discipline: failure thresholds, risk labels, refinement thresholds and budgets should be selected on the source development data and fixed before CEUS evaluation. If patient IDs are not available, disclose grouping uncertainty. Included outputs are experimental artifacts and do not establish clinical validity.

## Relationship to supplied 22-paper literature review

The spreadsheet contains **22 records**. Most address ovarian cancer **classification, radiomics, histopathology, genomics or clinical prediction**; they are not direct segmentation comparators. DS2Net/MMOTU is the direct dataset and cross-modality segmentation reference. Segmentation methodology should be compared against actual segmentation papers, not classification accuracy/AUC numbers. Verify DOI, paper claims and dataset accessibility from originals before citing them.

## If something fails

- `Missing folder` -> you extracted the code ZIP but did not place MMOTU images under `data/MMOTU/`.
- `Missing image-mask pairs` -> verify exact filenames; original code expects `.JPG` images and `_binary.PNG` masks.
- `GPU available: False` -> current PyTorch installation doesn't have working CUDA support; use the official installation selector.
- CUDA out of memory -> use `--batch-size 1 --image-size 192`.
- Python launcher not found -> install Python 3.11 (64-bit), ensure `py` launcher is installed, then repeat.
- Patient-level split unavailable -> do not treat image-level splits as proof of clinical generalization.
