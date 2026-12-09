"""Comprehensive EDA, Data Literacy, Leakage & Bias Audit for Construction-PPE."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

COMPLIANCE_PAIRS = [
    ("helmet", "no_helmet"),
    ("vest", "no_vest"),
    ("gloves", "no_gloves"),
    ("goggles", "no_goggle"),
    ("boots", "no_boots"),
]


def compute_dhash(img_gray: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate detection."""
    resized = cv2.resize(img_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(val)
    return bits


def hamming_dist(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def audit_split(dataset_dir: Path, split: str) -> tuple[list[dict], list[dict]]:
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    image_rows = []
    box_rows = []

    img_paths = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    for img_path in img_paths:
        raw_bytes = img_path.read_bytes()
        md5 = hashlib.md5(raw_bytes).hexdigest()
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mean_luma = float(hsv[:, :, 2].mean())
        contrast = float(gray.std())
        dhash = compute_dhash(gray)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        lines = (
            [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lbl_path.exists()
            else []
        )

        image_rows.append(
            {
                "split": split,
                "filename": img_path.name,
                "width": w,
                "height": h,
                "aspect_ratio": round(w / h, 3),
                "mean_luma": round(mean_luma, 2),
                "contrast": round(contrast, 2),
                "num_boxes": len(lines),
                "md5": md5,
                "dhash": dhash,
            }
        )

        for ln in lines:
            parts = ln.split()
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
            rel_area = bw * bh
            # Equivalent pixel area if resized to standard 640x640 detector input
            eq_px_area_640 = rel_area * (640.0 * 640.0)
            if eq_px_area_640 < 32 * 32:
                coco_scale = "small"
            elif eq_px_area_640 < 96 * 96:
                coco_scale = "medium"
            else:
                coco_scale = "large"

            orig_px_w = bw * w
            orig_px_h = bh * h
            box_rows.append(
                {
                    "split": split,
                    "filename": img_path.name,
                    "class_id": cls_id,
                    "class_name": CLASS_NAMES.get(cls_id, str(cls_id)),
                    "xc": xc,
                    "yc": yc,
                    "bw": bw,
                    "bh": bh,
                    "rel_area": rel_area,
                    "eq_px_area_640": eq_px_area_640,
                    "coco_scale": coco_scale,
                    "orig_px_w": orig_px_w,
                    "orig_px_h": orig_px_h,
                    "box_ar": bw / max(bh, 1e-6),
                }
            )

    return image_rows, box_rows


def find_near_duplicates(img_df: pd.DataFrame, max_hamming: int = 4) -> dict:
    exact_md5_dups = int(img_df["md5"].duplicated().sum())
    train_hashes = img_df[img_df["split"] == "train"][["filename", "dhash"]].to_records(index=False)
    val_hashes = img_df[img_df["split"] == "val"][["filename", "dhash"]].to_records(index=False)

    cross_split_near_dups = []
    for v_name, vh in val_hashes:
        for t_name, th in train_hashes:
            dist = hamming_dist(int(vh), int(th))
            if dist <= max_hamming:
                cross_split_near_dups.append(
                    {"val_file": v_name, "train_file": t_name, "hamming": dist}
                )

    within_val_near_dups = 0
    for i in range(len(val_hashes)):
        for j in range(i + 1, len(val_hashes)):
            if hamming_dist(int(val_hashes[i][1]), int(val_hashes[j][1])) <= max_hamming:
                within_val_near_dups += 1

    return {
        "exact_md5_duplicates": exact_md5_dups,
        "cross_split_dhash_le_4": len(cross_split_near_dups),
        "cross_split_examples": cross_split_near_dups[:10],
        "within_val_dhash_le_4": within_val_near_dups,
    }


def make_eda_figures(img_df: pd.DataFrame, box_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 180})

    # 1. Class distribution & Train vs Val balance + Scale composition
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    order = (
        box_df[box_df["split"] == "train"]["class_name"]
        .value_counts()
        .index.tolist()
    )
    train_counts = box_df[box_df["split"] == "train"]["class_name"].value_counts().reindex(order, fill_value=0)
    val_counts = box_df[box_df["split"] == "val"]["class_name"].value_counts().reindex(order, fill_value=0)

    y = np.arange(len(order))
    axes[0].barh(y - 0.18, train_counts.values, height=0.36, label="Train (n=800 imgs)", color="#1f4e79")
    axes[0].barh(y + 0.18, val_counts.values, height=0.36, label="Val (n=200 imgs)", color="#e07a5f")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Annotated Bounding Box Count")
    axes[0].set_title("Class Imbalance Across Train & Val Splits")
    axes[0].legend()
    axes[0].grid(axis="x", alpha=0.3)
    for idx, (tc, vc) in enumerate(zip(train_counts.values, val_counts.values)):
        axes[0].text(tc + 15, idx - 0.18, str(tc), va="center", fontsize=8)
        axes[0].text(vc + 15, idx + 0.18, str(vc), va="center", fontsize=8)

    # Stacked COCO scale distribution at 640x640 per class
    scale_ct = pd.crosstab(box_df["class_name"], box_df["coco_scale"]).reindex(order)
    for col in ["small", "medium", "large"]:
        if col not in scale_ct.columns:
            scale_ct[col] = 0
    scale_pct = scale_ct[["small", "medium", "large"]].div(scale_ct.sum(axis=1), axis=0) * 100
    left = np.zeros(len(order))
    colors = {"small": "#d95f02", "medium": "#7570b3", "large": "#1b9e77"}
    labels = {
        "small": "Small (<32x32 @640)",
        "medium": "Medium (32-96px @640)",
        "large": "Large (>96x96 @640)",
    }
    for col in ["small", "medium", "large"]:
        vals = scale_pct[col].values
        axes[1].barh(y, vals, left=left, label=labels[col], color=colors[col])
        left += vals
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(order)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Percentage of Instances (%)")
    axes[1].set_title("Object Scale Distribution at 640x640 Input")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_eda_class_and_scale.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Spatial Center Heatmap, Luminance Bias & Compliance Ratio
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Luminance distribution train vs val
    for split, c in [("train", "#1f4e79"), ("val", "#e07a5f")]:
        sub = img_df[img_df["split"] == split]["mean_luma"]
        axes[0].hist(sub, bins=25, alpha=0.55, density=True, label=f"{split} (mu={sub.mean():.1f})", color=c)
    axes[0].axvspan(0, 70, color="#2b2d42", alpha=0.12, label="Low-light (<70)")
    axes[0].set_xlabel("Mean HSV Value (Luminance 0-255)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Illumination Skew (Daytime Bias)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    # Spatial center density for Person & helmet
    sub_b = box_df[box_df["class_name"].isin(["helmet", "no_helmet", "goggles", "no_goggle"])]
    hb = axes[1].hist2d(sub_b["xc"], sub_b["yc"], bins=20, range=[[0, 1], [0, 1]], cmap="magma")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Normalized X Center")
    axes[1].set_ylabel("Normalized Y Center")
    axes[1].set_title("Head/PPE Spatial Prior (Center Bias)")
    fig.colorbar(hb[3], ax=axes[1], fraction=0.046)

    # Positive vs Negative compliance ratio
    pos_counts = []
    neg_counts = []
    pair_labels = []
    for pos, neg in COMPLIANCE_PAIRS:
        pc = int((box_df["class_name"] == pos).sum())
        nc = int((box_df["class_name"] == neg).sum())
        pos_counts.append(pc)
        neg_counts.append(nc)
        pair_labels.append(f"{pos}\nvs {neg}")
    x = np.arange(len(COMPLIANCE_PAIRS))
    axes[2].bar(x - 0.18, pos_counts, width=0.35, label="Compliant (PPE present)", color="#2a9d8f")
    axes[2].bar(x + 0.18, neg_counts, width=0.35, label="Violation (PPE missing)", color="#e63946")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(pair_labels, fontsize=8)
    axes[2].set_ylabel("Total Annotations")
    axes[2].set_title("Compliance vs. Violation Skew")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_eda_bias_and_priors.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dataset_dir = Path("datasets/construction-ppe/construction-ppe")
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_imgs, train_boxes = audit_split(dataset_dir, "train")
    val_imgs, val_boxes = audit_split(dataset_dir, "val")

    img_df = pd.DataFrame(train_imgs + val_imgs)
    box_df = pd.DataFrame(train_boxes + val_boxes)
    dup_info = find_near_duplicates(img_df, max_hamming=4)

    class_summary = {}
    for cls_id, cls_name in CLASS_NAMES.items():
        sub = box_df[box_df["class_name"] == cls_name]
        tr_n = int((sub["split"] == "train").sum())
        va_n = int((sub["split"] == "val").sum())
        small_pct = float((sub["coco_scale"] == "small").mean() * 100) if len(sub) else 0.0
        med_pct = float((sub["coco_scale"] == "medium").mean() * 100) if len(sub) else 0.0
        large_pct = float((sub["coco_scale"] == "large").mean() * 100) if len(sub) else 0.0
        median_px_640 = float(np.sqrt(sub["eq_px_area_640"].median())) if len(sub) else 0.0
        class_summary[cls_name] = {
            "class_id": cls_id,
            "train_count": tr_n,
            "val_count": va_n,
            "total": tr_n + va_n,
            "small_pct_at_640": round(small_pct, 1),
            "medium_pct_at_640": round(med_pct, 1),
            "large_pct_at_640": round(large_pct, 1),
            "median_equiv_side_px_640": round(median_px_640, 1),
        }

    low_light_pct = float((img_df["mean_luma"] < 70).mean() * 100)
    bright_pct = float((img_df["mean_luma"] > 180).mean() * 100)
    tiny_boxes = int((box_df["eq_px_area_640"] < 100).sum())

    summary = {
        "total_images": len(img_df),
        "train_images": int((img_df["split"] == "train").sum()),
        "val_images": int((img_df["split"] == "val").sum()),
        "total_boxes": len(box_df),
        "train_boxes": int((box_df["split"] == "train").sum()),
        "val_boxes": int((box_df["split"] == "val").sum()),
        "unlabeled_images": int((img_df["num_boxes"] == 0).sum()),
        "median_width": int(img_df["width"].median()),
        "median_height": int(img_df["height"].median()),
        "min_width": int(img_df["width"].min()),
        "max_width": int(img_df["width"].max()),
        "mean_luminance": round(float(img_df["mean_luma"].mean()), 2),
        "low_light_images_pct": round(low_light_pct, 2),
        "overexposed_images_pct": round(bright_pct, 2),
        "overall_small_boxes_pct_at_640": round(float((box_df["coco_scale"] == "small").mean() * 100), 2),
        "ultra_tiny_lt_10x10_at_640": tiny_boxes,
        "duplicates_and_leakage": dup_info,
        "class_summary": class_summary,
    }

    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    img_df.to_csv(out_dir / "eda_images.csv", index=False)
    box_df.to_csv(out_dir / "eda_boxes.csv", index=False)
    make_eda_figures(img_df, box_df, out_dir / "figures")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
