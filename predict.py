"""Save annotated image or video predictions to outputs/."""
from pathlib import Path
import argparse
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--weights", type=Path, required=True)
p.add_argument("--source", type=Path, required=True, help="Image or video path")
p.add_argument("--conf", type=float, default=0.25, help="Minimum confidence, 0 to 1")
a = p.parse_args()
root = Path(__file__).resolve().parent
model = YOLO(str(a.weights))
model.predict(source=str(a.source), conf=a.conf, save=True, save_conf=True,
             show_labels=True, show_conf=True, project=str(root / "predictions"),
             name=a.source.stem, exist_ok=True)
print("Annotated result saved under", root / "predictions" / a.source.stem)
