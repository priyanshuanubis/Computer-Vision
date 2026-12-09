# PPE-Guard: Construction Safety & Hazard-Zone Auditing (STAI211 CO6)

**Course:** STAI211 — Computer Vision (End-Term Examination, March 2026)  
**Problem Statement:** Real-time Personal Protective Equipment (PPE) compliance detection and worker-to-forklift proximity hazard auditing in 2K construction site imagery using **Anchor-Free Object Detection (YOLO11n / YOLOv8n)** + **Zero-Shot Box-Prompted Instance Segmentation (MobileSAM)**.

---

## 1. Why This Problem?
Standard 2D PPE detectors face two structural failure modes on real construction sites:
1. **Tiny-Object Scale Collapse:** On 2K images (median `2048 x 1360`), downsampling to `640 x 640` shrinks **38.79%** of all annotations below `32 x 32` pixels (`COCO-Small`), and **95.7%** of `no_goggle` instances (`median = 16.8 px`).
2. **Rectangular Bounding-Box Proximity False Alarms:** A diagonal forklift boom and a nearby worker often have overlapping rectangular bounding boxes (`bbox_iou > 0`) even when their actual pixel silhouettes have safe physical clearance.

**PPE-Guard** resolves both with a two-stage **Detect-then-Prompt-Segment** architecture:
- **Stage 1 (`YOLO11n` + Global/`2x2` Overlapping Tiling):** Detects 12 PPE compliance/violation and hazard classes (`helmet`, `no_helmet`, `vest`, `no_vest`, `gloves`, `no_gloves`, `goggles`, `no_goggle`, `boots`, `no_boots`, `Person`, `forklift`).
- **Stage 2 (Box-Prompted `MobileSAM`):** Uses Stage-1 `Person` and `forklift` boxes as geometric prompts to extract pixel-accurate silhouettes **without requiring pixel-mask training labels**, measuring exact Euclidean pixel clearance.

---

## 2. Public Dataset & Observed EDA / Bias Audit
- **Source:** [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) (CC BY 4.0) — `1,000` images (`800` train / `200` val), `14,863` bounding boxes (`11,902` train / `2,961` val), `0` unlabeled images.
- **Measured Findings (`results/eda_summary.json`):**
  - **Scale Asymmetry:** `21.9x` median scale gap between `no_helmet` (`16.7 px` @ 640) and `forklift` (`366.9 px` @ 640); `1,677` boxes are `< 10 x 10 px` @ 640.
  - **Class Imbalance:** `7.2:1` ratio (`boots`: 2,484 vs `no_goggle`: 347); positive PPE labels outnumber violations `2.4x–3.3x`.
  - **Illumination Skew:** Mean HSV luminance = `129.83/255`; only `0.2%` low-light (`<70`) and `0.2%` overexposed (`>180`).
  - **Leakage Audit:** `0` exact MD5 duplicates; `1` cross-split perceptual near-duplicate (`dHash Hamming = 4`).

---

## 3. Repository Structure
```text
├── configs/
│   └── construction_ppe.yaml          # Dataset config (12 classes)
├── src/
│   ├── download_data.py               # Reproducible dataset downloader
│   ├── eda_bias_audit.py              # Scale, luminance, imbalance & dHash leakage audit
│   ├── eval_utils.py                  # 101-pt AP, scale-stratified recall, class-aware NMS
│   ├── train_detectors.py             # Controlled YOLOv8n vs. YOLO11n training
│   ├── run_ablations.py               # Architecture, resolution/2x2 tiling & threshold sweeps
│   ├── yolo_sam_pipeline.py           # Hybrid YOLO + Box-Prompted MobileSAM + GrabCut baseline
│   ├── failure_and_stress_analysis.py # TIDE-style error taxonomy + 5 domain-shift stress tests
│   └── generate_presentation.py       # Generates architecture diagram & 16:9 PPTX deck
├── presentation/
│   └── PPE_Guard_STAI211.pptx         # Ready-to-present End-Term viva deck
├── results/
│   ├── eda_summary.json               # Full observed EDA & leakage JSON
│   └── figures/                       # EDA, bias & architecture PNG figures
├── VIVA_DEFENSE_QA.md                 # Examiner interrogation Q&A guide (25% rubric)
└── requirements.txt
```

---

## 4. Reproducing Experiments
```bash
pip install -r requirements.txt

# 1. Download dataset & run EDA + bias/leakage audit
python src/download_data.py
python src/eda_bias_audit.py

# 2. Train controlled YOLOv8n vs. YOLO11n baselines
python src/train_detectors.py --epochs 10 --imgsz 416

# 3. Run architecture, 2x2 tiled inference & operating-point ablations
python src/run_ablations.py

# 4. Run YOLO + Box-Prompted MobileSAM hazard audit & stress tests
python src/yolo_sam_pipeline.py
python src/failure_and_stress_analysis.py

# 5. Regenerate presentation deck
python src/generate_presentation.py
```
