"""Validate on valid or evaluate the held-out test split."""
from pathlib import Path
import argparse
from train import make_dataset_yaml
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--dataset", type=Path, required=True)
p.add_argument("--weights", type=Path, required=True)
p.add_argument("--split", choices=["val", "test"], default="val")
a = p.parse_args()
root = Path(__file__).resolve().parent
config = make_dataset_yaml(a.dataset, root / "data" / "dataset.yaml")
model = YOLO(str(a.weights))
metrics = model.val(data=str(config), split=a.split, imgsz=640, plots=True,
                    project=str(root / "runs"), name=f"{a.split}_evaluation")
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
