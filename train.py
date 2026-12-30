"""Fine-tune a small pretrained Ultralytics detector on the traffic dataset."""
from pathlib import Path
import argparse
import yaml
from ultralytics import YOLO

CLASSES_TRAFFIC = ["Car", "Number Plate", "Blur Number Plate", "Two Wheeler", "Auto", "Bus", "Truck"]
CLASSES_ORIGINAL = ["bicycle", "bus", "car", "motorbike", "person"]


def make_dataset_yaml(dataset: Path, destination: Path) -> Path:
    """Write a corrected config in this project; never alter the source dataset."""
    dataset = dataset.expanduser().resolve()
    # Kaggle archives may contain an extra same-named wrapper folder.
    if not (dataset / "images" / "train").is_dir():
        nested = dataset / "Traffic Dataset"
        if (nested / "images" / "train").is_dir():
            dataset = nested
    if (dataset / "images" / "train").is_dir():
        # Kaggle Traffic Dataset: images/{train,val,test}, labels/{train,val}.
        train_rel, val_rel, test_rel = "images/train", "images/val", "images/test"
        classes = CLASSES_TRAFFIC
    else:
        # Original Roboflow dataset: train/valid/test each contain images and labels.
        train_rel, val_rel, test_rel = "train/images", "valid/images", "test/images"
        classes = CLASSES_ORIGINAL
    for split, rel in (("train", train_rel), ("val", val_rel)):
        if not (dataset / rel).is_dir():
            raise FileNotFoundError(f"Missing {split} images folder: {dataset / rel}")
    config = {"path": str(dataset), "train": train_rel, "val": val_rel,
              "test": test_rel, "nc": len(classes), "names": classes}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return destination

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Folder containing train, valid, test")
    parser.add_argument("--model", default="yolo26n.pt", help="Pretrained model size, for example yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8, help="Lower this if GPU memory runs out")
    parser.add_argument("--fraction", type=float, default=1.0, help="Training data fraction from 0.01 to 1.0; lower is faster but less representative")
    parser.add_argument("--device", default="0", help="0 for first NVIDIA GPU; cpu to train on CPU")
    args = parser.parse_args()

    project = Path(__file__).resolve().parent
    data_yaml = make_dataset_yaml(args.dataset, project / "data" / "dataset.yaml")
    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=0, fraction=args.fraction,
        project=str(project / "runs"), name="traffic_detector",
    )
    print("Training finished. Best checkpoint:", results.save_dir / "weights" / "best.pt")


if __name__ == "__main__":
    main()




