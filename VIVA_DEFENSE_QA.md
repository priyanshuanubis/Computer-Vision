# STAI211 Viva-Voce & Examiner Interrogation Defense Guide (25% Rubric)

This document prepares technical, mathematically grounded answers for the STAI211 CO6 viva-voce across all five evaluation rubrics.

---

### Q1. Why did you choose an anchor-free single-stage detector (YOLO11n) instead of Faster R-CNN or RT-DETR?
- **Scale & Anchor Sensitivity:** Our EDA measured a **21.9x median scale ratio** between `no_helmet` (`16.7 px` @ 640) and `forklift` (`366.9 px` @ 640). Anchor-based detectors require manual anchor-box aspect/scale tuning, whereas YOLO11n's anchor-free decoupled head predicts `(l, t, r, b)` distances directly from P3/P4/P5 feature grid centers.
- **Efficiency on Edge CPU:** YOLO11n has **2.60M parameters (6.5 GFLOPs)** and runs in **~25.6 ms/image at 416px** (`~64.6 ms` at 640px) on a 6-core Ryzen 5 5600U CPU—making real-time edge deployment feasible without GPU servers, unlike Faster R-CNN's heavy RPN + RoIAlign second stage.
- **C3k2 + C2PSA Attention:** Compared to YOLOv8n's C2f blocks, YOLO11n introduces C2PSA (Cross-Stage Partial with Spatial Attention) at the deep P5 stage, helping suppress background clutter around small PPE items.

### Q2. Explain the loss functions used during training: why CIoU + Distribution Focal Loss (DFL)?
- **CIoU (Complete IoU) Loss** improves upon standard IoU/GIoU by jointly optimizing: (1) overlap area, (2) normalized center-point distance, and (3) aspect-ratio consistency—critical for elongated objects like `Person` and `vest`.
- **Distribution Focal Loss (DFL)** models each box coordinate `(l, t, r, b)` as a discrete probability distribution over bins rather than a single Dirac-delta point estimate. Under partial occlusion (e.g., a worker's boots behind scaffolding), DFL captures boundary uncertainty cleanly.

### Q3. Why combine YOLO with MobileSAM instead of training YOLOv8-seg or U-Net directly?
- **Annotation Constraint:** The public `Construction-PPE` dataset only provides bounding-box annotations (no polygon masks). Supervised segmentation (`YOLOv8-seg`, `U-Net`) cannot be trained without costly pixel-level labeling.
- **Why Not SAM "Everything" Mode?** Unprompted SAM is class-agnostic and over-segments background textures (scaffolding, concrete joints, shadows) while running slowly on CPU.
- **Box-Prompted Synergy:** Stage-1 YOLO provides semantic class labels and tight geometric box prompts `[x1, y1, x2, y2]` for `Person` and `forklift`, allowing `MobileSAM` (TinyViT encoder + 2-way transformer mask decoder) to produce zero-shot, class-aware silhouettes.

### Q4. How does MobileSAM encode YOLO's bounding-box prompts?
- A bounding box is represented by two corner points: top-left `(x1, y1)` and bottom-right `(x2, y2)`.
- SAM's prompt encoder maps each corner's `(x, y)` coordinates through random Fourier positional encodings and adds a learned embedding distinguishing "top-left corner" from "bottom-right corner".
- These sparse prompt tokens attend bidirectionally to the image embeddings inside the lightweight **two-way transformer mask decoder** to predict the binary foreground mask.

### Q5. What did your Data Literacy & Bias Audit uncover?
From `src/eda_bias_audit.py` on all `1,000` images (`14,863` boxes):
1. **Scale Bias Across Compliance Pairs:** `95.7%` of `no_goggle` (`median 16.8 px`) and `60.9%` of `no_helmet` (`16.7 px`) are COCO-Small at 640px, whereas `goggles` (`42.1 px`) and `helmet` (`33.4 px`) are significantly larger—because compliant PPE is often captured in staged close-ups while violations occur in wide-angle site shots.
2. **Illumination Bias:** Mean HSV Value is `129.83/255`, with only `0.2%` low-light (`<70`) and `0.2%` overexposed (`>180`) frames—creating high domain-shift risk for night shifts, tunnels, and rain.
3. **Class Imbalance:** `7.2:1` count ratio (`boots`: 2,484 vs `no_goggle`: 347); positive PPE classes outnumber violations `2.4x–3.3x`.
4. **Leakage Audit:** `0` exact MD5 duplicates, and `1` cross-split perceptual near-duplicate (`dHash Hamming distance = 4`) flagged between `train` and `val`.

### Q6. Why does 2x2 overlapping tiled inference help small PPE items, and what is the trade-off?
- Resizing a `2048 x 1360` image directly to `640 x 640` applies a `3.2x` linear downscale (`~10.2x` area reduction), erasing `no_goggle` and distant `no_helmet` features before stride-8 P3 even sees them.
- Cropping `2x2` overlapping tiles (`20%` overlap) preserves native pixel density inside each tile (`~1126 x 748` -> `640`), recovering small-object recall, at the cost of `5x` forward passes (1 global + 4 tiles) fused via **class-aware NMS**.

### Q7. How do you distinguish a true forklift hazard from a rectangular bounding-box false alarm?
- Rectangular bounding boxes overestimate non-convex shapes (such as an angled forklift mast/boom). Two non-touching objects can have `bbox_iou > 0`.
- Using `MobileSAM` masks `M_person` and `M_forklift`, we compute `cv2.distanceTransform` to obtain the exact **minimum Euclidean pixel clearance** (`sam_min_clearance_px`) between silhouettes, suppressing false alarms when `bbox_overlap_alarm == True` but `sam_min_clearance_px > danger_dist_px`.

### Q8. What are the primary failure modes in your TIDE-style error taxonomy?
1. **Compliance-Pair Confusion (`helmet <-> no_helmet`, `vest <-> no_vest`):** Baseball caps, hoods, or high-vis orange shirts mimic PPE at low resolution.
2. **Scale-Induced False Negatives:** Distant `no_goggle` and `no_helmet` instances falling below `10 x 10 px` at `640 x 640`.
3. **Domain-Shift Degradation:** Low-light and harsh glare outside the `99.6%` daytime training distribution (mitigated at inference using LAB-space **CLAHE**).
