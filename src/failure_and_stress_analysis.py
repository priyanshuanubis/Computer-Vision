"""TIDE-style failure decomposition and synthetic domain-shift stress testing."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from eval_utils import (
    CLASS_NAMES,
    COMPLIANCE_CONFUSION_PAIRS,
    box_iou_matrix,
    evaluate_predictions,
)
from run_ablations import load_val_ground_truth


def decompose_errors(
    gt_by_image: dict[str, np.ndarray],
    pred_by_image: dict[str, np.ndarray],
    conf_thresh: float = 0.25,
) -> dict:
    """Categorize predictions and misses into TIDE-style error buckets."""
    counts = {
        "true_positive": 0,
        "localization_error": 0,      # right class, 0.1 <= IoU < 0.5
        "compliance_pair_confusion": 0,  # e.g., helmet <-> no_helmet
        "cross_class_confusion": 0,   # wrong unrelated class, IoU >= 0.5
        "duplicate_detection": 0,     # IoU >= 0.5 with already-matched GT
        "background_fp": 0,           # IoU < 0.1 with all GT
        "missed_gt_fn": 0,
    }

    for img_id, gt in gt_by_image.items():
        preds = pred_by_image.get(img_id, np.zeros((0, 6), dtype=np.float32))
        preds = preds[preds[:, 1] >= conf_thresh]
        preds = preds[np.argsort(-preds[:, 1])] if len(preds) else preds

        matched_gt = np.zeros(len(gt), dtype=bool)
        if len(gt) == 0:
            counts["background_fp"] += len(preds)
            continue

        ious = box_iou_matrix(preds[:, 2:6], gt[:, 1:5]) if len(preds) else np.zeros((0, len(gt)))
        for i, p in enumerate(preds):
            p_cls = int(p[0])
            best_j = int(np.argmax(ious[i]))
            best_iou = float(ious[i, best_j])
            gt_cls = int(gt[best_j, 0])

            if best_iou < 0.10:
                counts["background_fp"] += 1
            elif p_cls == gt_cls:
                if best_iou >= 0.50:
                    if not matched_gt[best_j]:
                        matched_gt[best_j] = True
                        counts["true_positive"] += 1
                    else:
                        counts["duplicate_detection"] += 1
                else:
                    counts["localization_error"] += 1
            else:
                if (p_cls, gt_cls) in COMPLIANCE_CONFUSION_PAIRS:
                    counts["compliance_pair_confusion"] += 1
                else:
                    counts["cross_class_confusion"] += 1

        counts["missed_gt_fn"] += int((~matched_gt).sum())

    return counts


def apply_perturbation(img_bgr: np.ndarray, mode: str) -> np.ndarray:
    """Apply controlled environmental degradation for domain-shift stress testing."""
    if mode == "clean":
        return img_bgr
    if mode == "low_light":
        gamma = 2.4
        table = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        dark = cv2.LUT(img_bgr, table)
        return np.clip(dark.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
    if mode == "low_light_clahe":
        dark = apply_perturbation(img_bgr, "low_light")
        lab = cv2.cvtColor(dark, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        merged = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    if mode == "motion_blur":
        k = 11
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(img_bgr, -1, kernel)
    if mode == "harsh_glare":
        h, w = img_bgr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = int(w * 0.65), int(h * 0.25)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        flare = np.exp(-(dist ** 2) / (2.0 * (0.28 * min(h, w)) ** 2)) * 140.0
        out = img_bgr.astype(np.float32) + flare[:, :, None] + 25.0
        return np.clip(out, 0, 255).astype(np.uint8)
    if mode == "gaussian_noise":
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 20.0, img_bgr.shape).astype(np.float32)
        return np.clip(img_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown perturbation mode: {mode}")


def run_stress_tests(
    model: YOLO,
    img_paths: list[Path],
    gt_by_image: dict[str, np.ndarray],
    img_shapes: dict[str, tuple[int, int]],
    imgsz: int = 640,
) -> list[dict]:
    modes = ["clean", "low_light", "low_light_clahe", "motion_blur", "harsh_glare", "gaussian_noise"]
    results = []
    for mode in modes:
        preds = {}
        for p in img_paths:
            img = apply_perturbation(cv2.imread(str(p)), mode)
            res = model(img, imgsz=imgsz, conf=0.05, iou=0.55, device="cpu", verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                preds[p.name] = np.zeros((0, 6), dtype=np.float32)
                continue
            rows = [
                [int(c), float(s), float(b[0]), float(b[1]), float(b[2]), float(b[3])]
                for c, s, b in zip(
                    res.boxes.cls.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                    res.boxes.xyxy.cpu().numpy(),
                )
            ]
            preds[p.name] = np.array(rows, dtype=np.float32)
        m = evaluate_predictions(gt_by_image, preds, img_shapes, iou_thresholds=(0.50,), conf_for_f1=0.25)
        m["perturbation"] = mode
        m["error_taxonomy"] = decompose_errors(gt_by_image, preds, conf_thresh=0.25)
        results.append(m)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/yolo11n_ppe_best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    dataset_dir = Path("datasets/construction-ppe/construction-ppe")
    img_paths, gt_by_image, img_shapes = load_val_ground_truth(dataset_dir)
    model = YOLO(args.weights)

    stress_results = run_stress_tests(model, img_paths, gt_by_image, img_shapes, imgsz=args.imgsz)
    out_path = Path("results/stress_and_failure_analysis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stress_results, indent=2), encoding="utf-8")
    print(f"Saved stress & failure analysis -> {out_path}")


if __name__ == "__main__":
    main()
