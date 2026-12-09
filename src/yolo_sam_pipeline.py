"""Hybrid YOLO + Box-Prompted MobileSAM pipeline for pixel-level hazard & PPE auditing."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import SAM, YOLO

from eval_utils import CLASS_NAMES, box_iou_matrix


def grabcut_inside_box(img_bgr: np.ndarray, box_xyxy: np.ndarray) -> np.ndarray:
    """Classical non-deep-learning segmentation baseline inside a YOLO bounding box."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.zeros((h, w), dtype=bool)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (x1, y1, x2 - x1, y2 - y1)
    try:
        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
        return (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        out = np.zeros((h, w), dtype=bool)
        out[y1:y2, x1:x2] = True
        return out


def mask_min_pixel_distance(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Minimum Euclidean pixel distance between two binary instance masks."""
    if not mask_a.any() or not mask_b.any():
        return float("inf")
    if (mask_a & mask_b).any():
        return 0.0
    dist_map = cv2.distanceTransform((~mask_a).astype(np.uint8), cv2.DIST_L2, 3)
    return float(dist_map[mask_b].min())


def audit_scene_hazards(
    img_path: Path,
    detector: YOLO,
    sam_model: SAM,
    imgsz: int = 640,
    conf: float = 0.25,
    danger_dist_px: float = 40.0,
) -> dict:
    """Run Stage-1 YOLO detection + Stage-2 box-prompted MobileSAM hazard auditing."""
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    t0 = time.perf_counter()
    det_res = detector(img, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
    yolo_ms = (time.perf_counter() - t0) * 1000.0

    if det_res.boxes is None or len(det_res.boxes) == 0:
        return {"image": img_path.name, "yolo_ms": round(yolo_ms, 2), "sam_ms": 0.0, "hazards": []}

    cls_arr = det_res.boxes.cls.cpu().numpy().astype(int)
    conf_arr = det_res.boxes.conf.cpu().numpy()
    xyxy = det_res.boxes.xyxy.cpu().numpy()

    # Prompt MobileSAM only on Person (5) and forklift (10) boxes to avoid background fragmentation
    target_idx = [i for i, c in enumerate(cls_arr) if c in (5, 10)]
    if not target_idx:
        return {"image": img_path.name, "yolo_ms": round(yolo_ms, 2), "sam_ms": 0.0, "hazards": []}

    prompt_boxes = xyxy[target_idx].tolist()
    t1 = time.perf_counter()
    sam_res = sam_model(img, bboxes=prompt_boxes, device="cpu", verbose=False)[0]
    sam_ms = (time.perf_counter() - t1) * 1000.0

    masks = (
        sam_res.masks.data.cpu().numpy() > 0.5
        if sam_res.masks is not None
        else np.zeros((len(target_idx), h, w), dtype=bool)
    )

    persons = [(i, xyxy[i], masks[k]) for k, i in enumerate(target_idx) if cls_arr[i] == 5]
    forklifts = [(i, xyxy[i], masks[k]) for k, i in enumerate(target_idx) if cls_arr[i] == 10]

    hazards = []
    for p_idx, p_box, p_mask in persons:
        for f_idx, f_box, f_mask in forklifts:
            bbox_iou = float(box_iou_matrix(p_box[None, :], f_box[None, :])[0, 0])
            mask_inter = int((p_mask & f_mask).sum())
            mask_union = int((p_mask | f_mask).sum())
            mask_iou = mask_inter / max(mask_union, 1)
            px_dist = mask_min_pixel_distance(p_mask, f_mask)

            bbox_flagged = bbox_iou > 0.0
            sam_flagged = px_dist <= danger_dist_px
            hazards.append(
                {
                    "person_conf": round(float(conf_arr[p_idx]), 3),
                    "forklift_conf": round(float(conf_arr[f_idx]), 3),
                    "bbox_iou": round(bbox_iou, 4),
                    "sam_mask_iou": round(mask_iou, 4),
                    "sam_min_clearance_px": round(px_dist, 1),
                    "bbox_overlap_alarm": bbox_flagged,
                    "sam_clearance_alarm": sam_flagged,
                    "false_bbox_alarm_suppressed": bool(bbox_flagged and not sam_flagged),
                }
            )

    return {
        "image": img_path.name,
        "yolo_ms": round(yolo_ms, 2),
        "sam_ms": round(sam_ms, 2),
        "num_detections": len(cls_arr),
        "class_counts": {CLASS_NAMES[c]: int((cls_arr == c).sum()) for c in np.unique(cls_arr)},
        "hazards": hazards,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/yolo11n_ppe_best.pt")
    parser.add_argument("--sam-weights", default="mobile_sam.pt")
    parser.add_argument("--max-images", type=int, default=25)
    args = parser.parse_args()

    val_dir = Path("datasets/construction-ppe/construction-ppe/images/val")
    img_paths = sorted(val_dir.glob("*.jpg"))[: args.max_images]

    detector = YOLO(args.weights)
    sam_model = SAM(args.sam_weights)

    reports = [audit_scene_hazards(p, detector, sam_model) for p in img_paths]
    out_path = Path("results/yolo_sam_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"Saved {len(reports)} scene audits -> {out_path}")


if __name__ == "__main__":
    main()
