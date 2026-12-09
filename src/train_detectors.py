"""Train controlled detection baselines and ablations on Construction-PPE."""

import argparse
import json
from pathlib import Path
import shutil
import time

from ultralytics import YOLO

from download_data import ensure_dataset, write_dataset_yaml


def train_model(
    model_weights: str,
    run_name: str,
    data_yaml: Path,
    epochs: int = 10,
    imgsz: int = 416,
    batch: int = 16,
    mosaic: float = 1.0,
    seed: int = 42,
) -> dict:
    """Train a single YOLO detector and persist weights and metrics."""
    model = YOLO(model_weights)
    t0 = time.time()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=2,
        cache="ram",
        cos_lr=True,
        mosaic=mosaic,
        seed=seed,
        deterministic=True,
        project="runs/ppe_experiments",
        name=run_name,
        exist_ok=True,
        verbose=False,
        plots=True,
    )
    elapsed_s = round(time.time() - t0, 1)

    save_dir = Path(results.save_dir)
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    logs_dir = Path("results/training_logs")
    logs_dir.mkdir(parents=True, exist_ok=True)

    best_pt = save_dir / "weights" / "best.pt"
    dest_pt = models_dir / f"{run_name}_best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, dest_pt)

    csv_src = save_dir / "results.csv"
    if csv_src.exists():
        shutil.copy2(csv_src, logs_dir / f"{run_name}_results.csv")

    metrics = {
        "run_name": run_name,
        "base_weights": model_weights,
        "epochs": epochs,
        "imgsz": imgsz,
        "mosaic": mosaic,
        "train_time_s": elapsed_s,
        "best_weights": str(dest_pt),
        "mAP50": round(float(results.results_dict.get("metrics/mAP50(B)", 0.0)), 4),
        "mAP50_95": round(float(results.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
        "precision": round(float(results.results_dict.get("metrics/precision(B)", 0.0)), 4),
        "recall": round(float(results.results_dict.get("metrics/recall(B)", 0.0)), 4),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--include-nomosaic", action="store_true")
    args = parser.parse_args()

    ds_dir = ensure_dataset()
    data_yaml = write_dataset_yaml(ds_dir, Path("configs/construction_ppe.yaml"))

    experiments = [
        ("yolov8n.pt", "yolov8n_ppe", args.epochs, args.imgsz, 1.0),
        ("yolo11n.pt", "yolo11n_ppe", args.epochs, args.imgsz, 1.0),
    ]
    if args.include_nomosaic:
        experiments.append(("yolo11n.pt", "yolo11n_ppe_nomosaic", args.epochs, args.imgsz, 0.0))

    summary = []
    for weights, name, ep, sz, mos in experiments:
        print(f"\n=== Training {name} (weights={weights}, epochs={ep}, imgsz={sz}, mosaic={mos}) ===")
        info = train_model(
            model_weights=weights,
            run_name=name,
            data_yaml=data_yaml,
            epochs=ep,
            imgsz=sz,
            mosaic=mos,
        )
        print("Finished:", json.dumps(info, indent=2))
        summary.append(info)

    out_path = Path("results/training_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
