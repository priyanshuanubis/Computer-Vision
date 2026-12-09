"""Run controlled inference ablations: architecture, resolution/tiling, and operating point."""

import json
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO

from eval_utils import (
    CLASS_NAMES,
    class_aware_nms,
    evaluate_predictions,
    load_yolo_gt_boxes,
)


def load_val_ground_truth(dataset_dir: Path) -> tuple[list[Path], dict, dict]:
    img_dir = dataset_dir / "images" / "val"
    lbl_dir = dataset_dir / "labels" / "val"
    img_paths = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    gt_by_image = {}
    img_shapes = {}
    for p in img_paths:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        img_shapes[p.name] = (w, h)
        gt_by_image[p.name] = load_yolo_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)
    return img_paths, gt_by_image, img_shapes


def predict_single_scale(
    model: YOLO,
    img_paths: list[Path],
    imgsz: int = 640,
    conf: float = 0.05,
    iou: float = 0.55,
    coco_person_only: bool = False,
) -> tuple[dict[str, np.ndarray], float]:
    """Run single-scale inference and return predictions + mean CPU latency (ms/img)."""
    # Warmup
    _ = model(str(img_paths[0]), imgsz=imgsz, conf=conf, iou=iou, device="cpu", verbose=False)

    preds = {}
    t_infer = 0.0
    for p in img_paths:
        img = cv2.imread(str(p))
        t0 = time.perf_counter()
        res = model(img, imgsz=imgsz, conf=conf, iou=iou, device="cpu", verbose=False)[0]
        t_infer += time.perf_counter() - t0
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            preds[p.name] = np.zeros((0, 6), dtype=np.float32)
            continue
        cls_arr = boxes.cls.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        rows = []
        for c, s, b in zip(cls_arr, conf_arr, xyxy):
            c_int = int(c)
            if coco_person_only:
                if c_int != 0:  # COCO class 0 is 'person' -> map to class 5 'Person'
                    continue
                c_int = 5
            rows.append([c_int, float(s), float(b[0]), float(b[1]), float(b[2]), float(b[3])])
        preds[p.name] = np.array(rows, dtype=np.float32) if rows else np.zeros((0, 6), dtype=np.float32)

    avg_ms = (t_infer / len(img_paths)) * 1000.0
    return preds, round(avg_ms, 2)


def generate_2x2_tiles(w: int, h: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Compute 2x2 overlapping crop coordinates [x1, y1, x2, y2]."""
    tw = int(w * (0.5 + overlap / 2.0))
    th = int(h * (0.5 + overlap / 2.0))
    xs = [0, max(0, w - tw)]
    ys = [0, max(0, h - th)]
    return [(x, y, min(w, x + tw), min(h, y + th)) for y in ys for x in xs]


def predict_global_plus_tiled(
    model: YOLO,
    img_paths: list[Path],
    imgsz: int = 640,
    conf: float = 0.05,
    nms_iou: float = 0.55,
    overlap: float = 0.20,
) -> tuple[dict[str, np.ndarray], float]:
    """Global full-frame inference fused with 2x2 overlapping tile crops (SAHI-style)."""
    _ = model(str(img_paths[0]), imgsz=imgsz, conf=conf, iou=nms_iou, device="cpu", verbose=False)
    preds = {}
    t_infer = 0.0

    for p in img_paths:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        tiles = generate_2x2_tiles(w, h, overlap=overlap)
        crops = [img] + [img[y1:y2, x1:x2] for (x1, y1, x2, y2) in tiles]
        offsets = [(0, 0)] + [(x1, y1) for (x1, y1, _, _) in tiles]

        t0 = time.perf_counter()
        results = model(crops, imgsz=imgsz, conf=conf, iou=nms_iou, device="cpu", verbose=False)
        t_infer += time.perf_counter() - t0

        all_rows = []
        for res, (ox, oy) in zip(results, offsets):
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            cls_arr = boxes.cls.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()
            for c, s, b in zip(cls_arr, conf_arr, xyxy):
                all_rows.append(
                    [
                        int(c),
                        float(s),
                        float(b[0] + ox),
                        float(b[1] + oy),
                        float(b[2] + ox),
                        float(b[3] + oy),
                    ]
                )

        if all_rows:
            fused = class_aware_nms(np.array(all_rows, dtype=np.float32), iou_thresh=nms_iou)
            preds[p.name] = fused
        else:
            preds[p.name] = np.zeros((0, 6), dtype=np.float32)

    avg_ms = (t_infer / len(img_paths)) * 1000.0
    return preds, round(avg_ms, 2)


def main() -> None:
    dataset_dir = Path("datasets/construction-ppe/construction-ppe")
    img_paths, gt_by_image, img_shapes = load_val_ground_truth(dataset_dir)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    iou_grid = tuple(np.round(np.arange(0.50, 0.96, 0.05), 2))

    # 1. Architecture Comparison (Zero-Shot COCO vs YOLOv8n vs YOLO11n at imgsz=416 & imgsz=640)
    arch_configs = [
        ("Zero-Shot COCO YOLO11n (Person only)", "yolo11n.pt", 640, True),
        ("YOLOv8n Fine-Tuned (@416)", "models/yolov8n_ppe_best.pt", 416, False),
        ("YOLO11n Fine-Tuned (@416)", "models/yolo11n_ppe_best.pt", 416, False),
        ("YOLOv8n Fine-Tuned (@640)", "models/yolov8n_ppe_best.pt", 640, False),
        ("YOLO11n Fine-Tuned (@640)", "models/yolo11n_ppe_best.pt", 640, False),
    ]
    arch_results = []
    cached_preds = {}

    for label, weight_path, sz, coco_only in arch_configs:
        print(f"Evaluating: {label} ...")
        m = YOLO(weight_path)
        preds, avg_ms = predict_single_scale(
            m, img_paths, imgsz=sz, conf=0.05, iou=0.55, coco_person_only=coco_only
        )
        metrics = evaluate_predictions(
            gt_by_image, preds, img_shapes, iou_thresholds=iou_grid, conf_for_f1=0.25
        )
        metrics["label"] = label
        metrics["imgsz"] = sz
        metrics["latency_ms"] = avg_ms
        metrics["fps_cpu"] = round(1000.0 / max(avg_ms, 1e-3), 2)
        arch_results.append(metrics)
        cached_preds[label] = preds

    # 2. Resolution & SAHI-Style Tiling Ablation on YOLO11n
    print("Running resolution + 2x2 tiled inference ablation on YOLO11n ...")
    y11 = YOLO("models/yolo11n_ppe_best.pt")
    res_results = []
    for sz in [320, 416, 640, 960]:
        label = f"Single-Frame @{sz}"
        if f"YOLO11n Fine-Tuned (@{sz})" in cached_preds:
            preds = cached_preds[f"YOLO11n Fine-Tuned (@{sz})"]
            avg_ms = next(r["latency_ms"] for r in arch_results if r["label"] == f"YOLO11n Fine-Tuned (@{sz})")
        else:
            preds, avg_ms = predict_single_scale(y11, img_paths, imgsz=sz, conf=0.05, iou=0.55)
        metrics = evaluate_predictions(
            gt_by_image, preds, img_shapes, iou_thresholds=iou_grid, conf_for_f1=0.25
        )
        metrics["label"] = label
        metrics["latency_ms"] = avg_ms
        res_results.append(metrics)
        cached_preds[label] = preds

    tiled_preds, tiled_ms = predict_global_plus_tiled(
        y11, img_paths, imgsz=640, conf=0.05, nms_iou=0.55, overlap=0.20
    )
    tiled_metrics = evaluate_predictions(
        gt_by_image, tiled_preds, img_shapes, iou_thresholds=iou_grid, conf_for_f1=0.25
    )
    tiled_metrics["label"] = "Global + 2x2 Tiled @640"
    tiled_metrics["latency_ms"] = tiled_ms
    res_results.append(tiled_metrics)
    cached_preds["Global + 2x2 Tiled @640"] = tiled_preds

    # 3. Operating-Point Threshold Sweep (on YOLO11n @640 and Tiled @640)
    sweep_results = []
    for mode_name, pred_map in [
        ("YOLO11n @640", cached_preds["YOLO11n Fine-Tuned (@640)"]),
        ("Global + 2x2 Tiled @640", cached_preds["Global + 2x2 Tiled @640"]),
    ]:
        for conf_thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65]:
            m_op = evaluate_predictions(
                gt_by_image, pred_map, img_shapes, iou_thresholds=(0.50,), conf_for_f1=conf_thr
            )
            sweep_results.append(
                {
                    "mode": mode_name,
                    "conf": conf_thr,
                    "precision": m_op["precision_at_conf"],
                    "recall": m_op["recall_at_conf"],
                    "f1": m_op["f1_at_conf"],
                    "small_recall": m_op["scale_recall"]["small"],
                }
            )

    payload = {
        "architecture_comparison": arch_results,
        "resolution_and_tiling_ablation": res_results,
        "operating_point_sweep": sweep_results,
    }
    (out_dir / "ablation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save best predictions for downstream failure analysis & SAM auditing
    np.savez_compressed(
        out_dir / "val_predictions_cache.npz",
        **{f"single640__{k}": v for k, v in cached_preds["YOLO11n Fine-Tuned (@640)"].items()},
        **{f"tiled640__{k}": v for k, v in cached_preds["Global + 2x2 Tiled @640"].items()},
    )
    print("Saved results/ablation_results.json and val_predictions_cache.npz")


if __name__ == "__main__":
    main()
