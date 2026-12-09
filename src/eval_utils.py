"""Shared detection evaluation utilities: IoU, AP@0.5, scale-stratified AP, and NMS."""

from pathlib import Path
import numpy as np
import torch
from torchvision.ops import nms

CLASS_NAMES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest",
}

COMPLIANCE_CONFUSION_PAIRS = {
    (0, 6), (6, 0),   # helmet <-> no_helmet
    (1, 8), (8, 1),   # gloves <-> no_gloves
    (2, 11), (11, 2), # vest <-> no_vest
    (3, 9), (9, 3),   # boots <-> no_boots
    (4, 7), (7, 4),   # goggles <-> no_goggle
}


def load_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Return Nx5 array [cls_id, x1, y1, x2, y2] in pixel coordinates."""
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for ln in label_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        rows.append([cls_id, x1, y1, x2, y2])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between N x 4 and M x 4 boxes [x1, y1, x2, y2]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def class_aware_nms(
    preds: np.ndarray, iou_thresh: float = 0.55
) -> np.ndarray:
    """Apply class-aware NMS on Nx6 [cls_id, conf, x1, y1, x2, y2]."""
    if len(preds) == 0:
        return preds
    keep_all = []
    for cls_id in np.unique(preds[:, 0]):
        mask = preds[:, 0] == cls_id
        sub = preds[mask]
        boxes_t = torch.tensor(sub[:, 2:6], dtype=torch.float32)
        scores_t = torch.tensor(sub[:, 1], dtype=torch.float32)
        keep_idx = nms(boxes_t, scores_t, iou_thresh).numpy()
        keep_all.append(sub[keep_idx])
    out = np.concatenate(keep_all, axis=0)
    return out[np.argsort(-out[:, 1])]


def compute_ap_from_pr(rec: np.ndarray, prec: np.ndarray) -> float:
    """101-point COCO-style interpolated Average Precision."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    recall_grid = np.linspace(0.0, 1.0, 101)
    interp_prec = np.interp(recall_grid, mrec, mpre)
    return float(np.mean(interp_prec))


def evaluate_predictions(
    gt_by_image: dict[str, np.ndarray],
    pred_by_image: dict[str, np.ndarray],
    img_shapes: dict[str, tuple[int, int]],
    iou_thresholds: tuple[float, ...] = (0.5,),
    conf_for_f1: float = 0.25,
) -> dict:
    """Compute mAP, per-class AP, Precision/Recall/F1, and scale-stratified recall."""
    ap_per_class = {c: [] for c in CLASS_NAMES}

    for iou_thr in iou_thresholds:
        for cls_id in CLASS_NAMES:
            tp_list = []
            fp_list = []
            conf_list = []
            n_gt = 0

            for img_id, gt in gt_by_image.items():
                gt_c = gt[gt[:, 0] == cls_id][:, 1:5]
                n_gt += len(gt_c)
                preds = pred_by_image.get(img_id, np.zeros((0, 6), dtype=np.float32))
                pred_c = preds[preds[:, 0] == cls_id]
                if len(pred_c) == 0:
                    continue
                pred_c = pred_c[np.argsort(-pred_c[:, 1])]
                matched = np.zeros(len(gt_c), dtype=bool)
                ious = box_iou_matrix(pred_c[:, 2:6], gt_c)

                for i in range(len(pred_c)):
                    conf_list.append(float(pred_c[i, 1]))
                    if len(gt_c) == 0:
                        tp_list.append(0.0)
                        fp_list.append(1.0)
                        continue
                    best_j = int(np.argmax(ious[i]))
                    if ious[i, best_j] >= iou_thr and not matched[best_j]:
                        matched[best_j] = True
                        tp_list.append(1.0)
                        fp_list.append(0.0)
                    else:
                        tp_list.append(0.0)
                        fp_list.append(1.0)

            if n_gt == 0:
                ap_per_class[cls_id].append(0.0)
                continue
            if not conf_list:
                ap_per_class[cls_id].append(0.0)
                continue

            order = np.argsort(-np.array(conf_list))
            tp_cum = np.cumsum(np.array(tp_list)[order])
            fp_cum = np.cumsum(np.array(fp_list)[order])
            rec = tp_cum / max(n_gt, 1)
            prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)
            ap_per_class[cls_id].append(compute_ap_from_pr(rec, prec))

    # Operating-point P/R/F1 at conf_for_f1 and IoU=0.5, plus scale-stratified Recall
    tp_op = 0
    fp_op = 0
    fn_op = 0
    scale_stats = {
        "small": {"tp": 0, "total": 0},
        "medium": {"tp": 0, "total": 0},
        "large": {"tp": 0, "total": 0},
    }

    for img_id, gt in gt_by_image.items():
        w, h = img_shapes[img_id]
        preds = pred_by_image.get(img_id, np.zeros((0, 6), dtype=np.float32))
        preds = preds[preds[:, 1] >= conf_for_f1]
        for cls_id in CLASS_NAMES:
            gt_c = gt[gt[:, 0] == cls_id][:, 1:5]
            pred_c = preds[preds[:, 0] == cls_id]
            pred_c = pred_c[np.argsort(-pred_c[:, 1])] if len(pred_c) else pred_c
            matched = np.zeros(len(gt_c), dtype=bool)
            ious = box_iou_matrix(pred_c[:, 2:6], gt_c) if len(pred_c) else np.zeros((0, len(gt_c)))

            for i in range(len(pred_c)):
                if len(gt_c) > 0:
                    best_j = int(np.argmax(ious[i]))
                    if ious[i, best_j] >= 0.5 and not matched[best_j]:
                        matched[best_j] = True
                        tp_op += 1
                    else:
                        fp_op += 1
                else:
                    fp_op += 1
            fn_op += int((~matched).sum())

            for j, box in enumerate(gt_c):
                rel_area = ((box[2] - box[0]) * (box[3] - box[1])) / max(float(w * h), 1.0)
                eq_640 = rel_area * (640.0 * 640.0)
                bucket = "small" if eq_640 < 1024 else ("medium" if eq_640 < 9216 else "large")
                scale_stats[bucket]["total"] += 1
                if matched[j]:
                    scale_stats[bucket]["tp"] += 1

    prec_op = tp_op / max(tp_op + fp_op, 1)
    rec_op = tp_op / max(tp_op + fn_op, 1)
    f1_op = 2 * prec_op * rec_op / max(prec_op + rec_op, 1e-6)

    per_class_ap50 = {
        CLASS_NAMES[c]: round(float(ap_per_class[c][0]), 4) for c in CLASS_NAMES
    }
    mean_ap = round(float(np.mean([np.mean(ap_per_class[c]) for c in CLASS_NAMES])), 4)
    scale_recall = {
        k: round(v["tp"] / max(v["total"], 1), 4) for k, v in scale_stats.items()
    }

    return {
        "mAP50": round(float(np.mean([ap_per_class[c][0] for c in CLASS_NAMES])), 4),
        "mAP_avg": mean_ap,
        "precision_at_conf": round(prec_op, 4),
        "recall_at_conf": round(rec_op, 4),
        "f1_at_conf": round(f1_op, 4),
        "tp": tp_op,
        "fp": fp_op,
        "fn": fn_op,
        "scale_recall": scale_recall,
        "per_class_ap50": per_class_ap50,
    }
