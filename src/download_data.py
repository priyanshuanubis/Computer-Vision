"""Download and prepare the public Construction-PPE dataset (CC BY 4.0)."""

from pathlib import Path
import urllib.request
import zipfile

DATASET_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
)


def ensure_dataset(root: Path = Path("datasets")) -> Path:
    """Download and extract construction-ppe if not already present."""
    dataset_dir = root / "construction-ppe" / "construction-ppe"
    if (dataset_dir / "images" / "train").exists() and (
        dataset_dir / "images" / "val"
    ).exists():
        return dataset_dir

    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / "construction-ppe.zip"
    if not zip_path.exists():
        print(f"Downloading {DATASET_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(DATASET_URL, zip_path)

    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root / "construction-ppe")
    return dataset_dir


def write_dataset_yaml(dataset_dir: Path, out_yaml: Path) -> Path:
    """Write a resolved Ultralytics data.yaml pointing to the local dataset directory."""
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"path: {dataset_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        "  0: helmet\n"
        "  1: gloves\n"
        "  2: vest\n"
        "  3: boots\n"
        "  4: goggles\n"
        "  5: Person\n"
        "  6: no_helmet\n"
        "  7: no_goggle\n"
        "  8: no_gloves\n"
        "  9: no_boots\n"
        "  10: forklift\n"
        "  11: no_vest\n"
    )
    out_yaml.write_text(content, encoding="utf-8")
    return out_yaml


if __name__ == "__main__":
    ds_dir = ensure_dataset()
    yaml_path = write_dataset_yaml(ds_dir, Path("configs/construction_ppe.yaml"))
    print(f"Dataset ready at {ds_dir} (YAML: {yaml_path})")
