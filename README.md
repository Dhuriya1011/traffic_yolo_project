# Traffic detector: beginner project

This project fine-tunes an Ultralytics YOLO detector on the Roboflow Street View dataset. It writes its generated dataset YAML, checkpoints, evaluation artifacts, and annotated predictions inside this project. The original dataset is read-only from the project's point of view and is never edited or moved.

## Dataset check

Inspected `C:\Users\Dhuriya . D\Downloads\Traffic_Detection_Data`: train 5,805 images/labels, valid 549, test 279. All image basenames have exactly one matching `.txt` label; no orphan labels. Every non-empty row has the YOLO format `class_id x_center y_center width height`, class IDs 0–4, numeric coordinates in [0,1], and positive width/height. Classes in order: bicycle, bus, car, motorbike, person. Empty label files: 93 train, 8 valid, 9 test; these represent images with no annotated objects and are valid. The source `data.yaml` uses `../train/images` etc., which resolve one directory above this dataset, so this project generates a corrected YAML under `data/` at runtime.

If later checks find missing labels, create or export a matching label file for each image; use a blank file only when the image truly has no objects. For class mismatches, reconcile the dataset `names` order and numeric IDs (0-based) in the YAML or re-export labels consistently. Do not silently renumber only the YAML.

## Setup (Windows PowerShell)

Open PowerShell in this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Ultralytics package installs PyTorch and its dependencies. If you need CUDA acceleration, install the PyTorch build matching your NVIDIA driver using the official PyTorch selector first, then install this requirements file. Check `python -c "import torch; print(torch.cuda.is_available())"`.

## Train

Example command (run only when you are ready):

```powershell
python .\train.py --dataset "C:\Users\Dhuriya . D\Downloads\Traffic_Detection_Data" --model yolo26n.pt --epochs 50 --imgsz 640 --batch 8 --device 0
```

This starts a training job; it has not been run as part of preparing this project. `device 0` selects the first CUDA GPU. Use `--device cpu` on a computer without a supported NVIDIA GPU, but expect substantially slower training. NVIDIA GPU acceleration is recommended; 8 GB VRAM is a practical starting point for this small model at 640 and batch 8, though actual memory needs vary. Reduce batch to 4 or 2 if CUDA reports out-of-memory. Training also needs several GB of free disk space for dependencies, downloaded pretrained weights, and checkpoints. On CPU, use `--batch 2` if RAM is limited.

`yolo26n.pt` is the nano model: fastest and lightest, a good first baseline. Larger `s`, `m`, `l`, or `x` models can improve accuracy but require more GPU memory and time. `imgsz=640` is input image size in pixels: larger can help small distant objects but costs compute and memory. `batch=8` is images processed together; lower it if memory is exhausted. `epochs=50` means passes through the training data; more is not automatically better, so watch validation metrics for a plateau or overfitting. Outputs go to `runs/traffic_detector/`, including `weights/best.pt`.

## Evaluate

Validation helps choose settings and is evaluated on `valid`; test is a final held-out check. Run test after settling on the model/settings to avoid tuning on test results:

```powershell
python .\evaluate.py --dataset "C:\Users\Dhuriya . D\Downloads\Traffic_Detection_Data" --weights ".\runs\traffic_detector\weights\best.pt" --split val
python .\evaluate.py --dataset "C:\Users\Dhuriya . D\Downloads\Traffic_Detection_Data" --weights ".\runs\traffic_detector\weights\best.pt" --split test
```

Precision is the share of predicted boxes that are correct; recall is the share of real objects found. mAP50 averages precision/recall quality at an IoU overlap threshold of 0.50. mAP50-95 averages across stricter overlap thresholds and is harder to score highly. Inspect per-class results and confusion matrices too; a good overall score can hide a weak class.

## Image and video inference

The same script accepts an image or a video. It saves an annotated output showing class names and confidence values:

```powershell
python .\predict.py --weights ".\runs\traffic_detector\weights\best.pt" --source "C:\path\to\road_image.jpg"
python .\predict.py --weights ".\runs\traffic_detector\weights\best.pt" --source "C:\path\to\road_video.mp4" --conf 0.25
```

Results are saved under `predictions/<source-name>/`. Raise `--conf` to hide lower-confidence boxes; lower it to see more possible detections (and likely more false alarms).

## Troubleshooting

- **Missing labels:** ensure image and label basenames match exactly, for example `frame_01.jpg` and `frame_01.txt`, under the corresponding split. Empty files are correct only when there are no objects. Rerun an audit before training.
- **Wrong classes:** YAML class names must be in the same order as label IDs. For five classes IDs must be 0 through 4. Fix the annotations or export configuration at their source; do not guess a mapping.
- **Weak results:** confirm boxes are tight and correctly labeled; check examples and per-class metrics; add diverse, representative examples for weak classes; train longer only while validation improves. Try a larger model or 768/960 image size if small objects matter and GPU memory allows. Avoid using the test set to repeatedly tune settings.
- **CUDA out of memory:** lower `--batch` to 4, 2, or 1; then consider smaller `--imgsz` or `yolo26n.pt`.
- **No CUDA device:** use `--device cpu`; training can take a long time. The same pretrained model weights are downloaded automatically on first use.

## References

Implementation follows the maintained Ultralytics Python API. See [official installation guide](https://docs.ultralytics.com/quickstart), [training mode](https://docs.ultralytics.com/modes/train), [validation mode](https://docs.ultralytics.com/modes/val), and [Python usage](https://docs.ultralytics.com/usage/python). Their package is distributed under AGPL-3.0; review its terms for your intended use.

## Upload-image app

Start the local app from this folder while `.venv` is active:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

A browser tab opens. Upload a JPG, JPEG, PNG, BMP, or WEBP image, check the checkpoint path (the default points to the quick-trial checkpoint if it exists), choose a confidence threshold, and click **Detect objects**. The app shows the annotated image and a list of detected classes with confidence values. Keep the terminal window running while using the app; press Ctrl+C there to stop it.

## Train on a hosted GPU

For a hosted GPU route, use 	raffic_yolo_gpu_training.ipynb in Google Colab. Copy the unchanged dataset folder into the top level of Google Drive as MyDrive/Traffic_Detection_Data, open the notebook in Colab, choose Runtime > Change runtime type > GPU, then run notebook cells from top to bottom. GPU access depends on Colab availability and limits. The notebook saves its best checkpoint in MyDrive/traffic_yolo_runs/traffic_detector/weights/best.pt. Download that file to this project's uns/traffic_detector/weights/best.pt folder (create folders if needed), or paste its local path into the app's checkpoint field.

### Kaggle Traffic Dataset setup

The project also supports C:\Users\Dhuriya . D\Downloads\Traffic Dataset\Traffic Dataset. Its standard YOLO class order is 0 Car, 1 Number Plate, 2 Blur Number Plate, 3 Two Wheeler, 4 Auto, 5 Bus, 6 Truck. Its test images have no labels, so use --split val for evaluation; test metrics cannot be calculated from this download. The training code detects this folder layout and writes a project-local YAML. The dataset page states research/education use; check the license terms for your use.
