# YOLO26-M Fine-Tuning on DIOR via Ultralytics CLI (Task 03B)

Fine-tuning pretrained **Ultralytics YOLO26-M** (`yolo26m.pt`, 20.36M parameters, native NMS-free end-to-end architecture) on the **DIOR** optical remote sensing object detection dataset using **Ultralytics YOLO CLI**, accompanied by a systematic CLI study (`checks`, `settings`, `copy-cfg`, `train`, `val`, `predict`, `export`, `benchmark`, `track`) and a standalone Python inference script (`detect.py`).

---

## 1. Dataset — DIOR

- **Source:** [`HichTala/dior`](https://huggingface.co/datasets/HichTala/dior) (Hugging Face Datasets, original benchmark: Li et al., *ISPRS JPRS 2020*)
- **Scale:** **23,463** optical satellite images (800×800 px), **192,439** horizontal bounding boxes
- **Splits:**
  - `train`: 18,000 images (146,421 boxes)
  - `val`: 2,000 images (17,174 boxes)
  - `test`: 3,463 images (28,844 boxes — held out completely during training)
- **Classes (20):** `Airplane`, `Airport`, `Baseball field`, `Basketball court`, `Bridge`, `Chimney`, `Dam`, `Expressway service area`, `Expressway toll station`, `Golf course`, `Ground track field`, `Harbor`, `Overpass`, `Ship`, `Stadium`, `Storage tank`, `Tennis court`, `Train station`, `Vehicle`, `Wind mill`
- **Config:** [`dior.yaml`](dior.yaml)

---

## 2. Fine-Tuning Experiments (`yolo detect train` CLI)

All training was executed on Google Colab (`NVIDIA A100-SXM4-40GB`, `ultralytics 8.4.266`, `PyTorch 2.14.1+cu130`) starting from `yolo26m.pt` (Objects365 + COCO pretrained) with nadir aerial augmentations (`flipud=0.5`, `fliplr=0.5`, `degrees=0.0` to avoid HBB corner inflation).

| Experiment | CLI Strategy | Epochs | `imgsz` | Optimizer | Val `mAP@0.50` | Val `mAP@0.50:0.95` | Time (A100) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EXP 1** `exp1_freeze10` | Frozen backbone (`freeze=10`) | 5 | 640 | `AdamW (lr0=0.002)` | 0.8288 | 0.5970 | 7.1 min |
| **EXP 2** `exp2_full_ft` | Full fine-tuning (`cos_lr=True`, `close_mosaic=10`) | 35 | 640 | `MuSGD` | 0.8934 | **0.6849** | 61.3 min |
| **EXP 3** `exp3_hires800` | Custom YAML override (`cfg=dior_hires800.yaml`, `mosaic=0.0`) from EXP 2 | 8 | 800 | `AdamW (lr0=0.0005)` | **0.8947** | 0.6832 | 22.0 min |

![Training curves](results/training_curves.png)

### Evaluation on Held-Out DIOR `test` Split (3,463 images, 28,844 boxes)

| Model & CLI Val Mode | `imgsz` | Precision | Recall | `mAP@0.50` | `mAP@0.50:0.95` | COCO `AP_S / AP_M / AP_L` (`0.50:0.95`) | Inference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp2_full_ft` (`weights/best.pt`) | 640 | **0.912** | 0.850 | **0.905** | **0.687** | 0.267 / **0.603** / **0.833** | **2.7 ms** |
| `exp2_full_ft` (inference scale-up) | 800 | 0.901 | 0.846 | 0.900 | 0.670 | 0.279 / 0.597 / 0.812 | 4.0 ms |
| `exp3_hires800` (fine-tuned at 800px) | 800 | 0.899 | **0.856** | 0.904 | 0.682 | **0.285** / 0.588 / 0.824 | 4.0 ms |
| `val_hard_classes` (`classes="[4,17,18]"`, `conf=0.25`) | 800 | 0.775 | 0.687 | 0.698 | 0.424 | `Bridge` 0.633, `Train station` 0.733, `Vehicle` 0.729 | 4.0 ms |

*Comparison with from-scratch Keras YOLO26-M (Task 03A): fine-tuning pretrained `yolo26m.pt` raised test accuracy from **0.759 mAP@0.50 / 0.545 mAP@0.50:0.95** (50 epochs from scratch) to **0.905 mAP@0.50 / 0.687 mAP@0.50:0.95** (+14.6 pp mAP50, +14.2 pp mAP50-95), including dramatic gains on rare/hard classes (`Train station`: ~0.38 → 0.841, `Bridge`: ~0.54 → 0.711, `Vehicle`: ~0.55 → 0.780).*

<p align="center">
  <img src="results/confusion_matrix_normalized.svg" alt="Normalized Confusion Matrix" width="49%" />
  <img src="results/per_class_ap.png" alt="Per-Class Test AP" width="49%" />
</p>

---

## 3. Ultralytics CLI Exploration

All CLI experiments are recorded with full outputs in [`notebooks/task_03b_yolo26_cli_dior.ipynb`](notebooks/task_03b_yolo26_cli_dior.ipynb):

- **Diagnostics & Configuration:** `yolo version`, `yolo checks`, `yolo settings`, `yolo copy-cfg`, `yolo help`.
- **Training & Overrides:**
  - Inline overrides (`freeze=10`, `optimizer=MuSGD`, `cos_lr=True`, `flipud=0.5`, `close_mosaic=10`, `save_period=10`).
  - Custom YAML override (`yolo cfg=dior_hires800.yaml model=... data=dior.yaml ...`, config saved in [`dior_hires800.yaml`](dior_hires800.yaml)).
  - Checkpoint resume (`yolo detect train model=.../last.pt resume=True`).
- **Validation (`yolo detect val`):** unseen `split=test`, COCO JSON & size metrics (`save_json=True` via `faster-coco-eval`), resolution scaling (`imgsz=640` vs `800`), class-subset filtering (`classes="[4,17,18]"`).
- **Prediction (`yolo detect predict`):** saving annotated visuals, YOLO labels + confidences (`save_txt=True save_conf=True`), object crops (`save_crop=True`), and class filtering (`classes="[0,13,15]"` for `Airplane`, `Ship`, `Storage tank`).
- **Export (`yolo export`) & Benchmark (`yolo benchmark` on 200-image val subset, `imgsz=640`, A100 GPU):**

| Format | Export Command | Size | `mAP@0.50:0.95` (200 val) | Inference (ms/img) | Throughput (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PyTorch** (`.pt`) | `format=-` | 42.0 MB | 0.6714 | 12.28 ms | 81.4 FPS |
| **TorchScript** | `yolo export format=torchscript imgsz=640` | 78.3 MB | 0.6714 | 7.30 ms | 137.0 FPS |
| **ONNX** (NMS-free `nms=False`, opset 18) | `yolo export format=onnx simplify=True nms=False` | 77.9 MB | 0.6714 | **4.98 ms** | **200.7 FPS** |

- **Tracking (`yolo track`):** ByteTrack multi-object tracking (`tracker=bytetrack.yaml`) on a 45-frame satellite panning clip over Sheremetyevo Airport:

![ByteTrack satellite tracking keyframes](results/track_keyframes.png)

---

## 4. Python Usage (`detect.py`)

### Install

```bash
pip install -r requirements.txt
```

### Run Detection Demo

```bash
python detect.py --weights weights/best.pt --source examples --output results/demo --conf 0.25 --imgsz 640
```

Optional flags:
- `--classes 0 13 15` — filter detections to specific class IDs (e.g., `Airplane`, `Ship`, `Storage tank`)
- `--show` — open the interactive Matplotlib figure in addition to saving outputs

### Example Output (`results/demo/demo_grid.jpg`)

Running `detect.py` on 4 unseen DIOR test images + 4 external real-world satellite patches (Sheremetyevo Airport, Port of Rotterdam, Wembley Stadium, Golden Gate Bridge):

```text
dior_test_00000.jpg            | dets: 300 | max_conf: 0.85 |  60.6 ms | Storage tank: 296, Ship: 4
dior_test_00015.jpg            | dets:   2 | max_conf: 0.87 |  60.6 ms | Expressway service area: 2
dior_test_00030.jpg            | dets:   2 | max_conf: 0.87 |  60.6 ms | Wind mill: 2
dior_test_00100.jpg            | dets:   1 | max_conf: 0.89 |  60.6 ms | Wind mill: 1
ext_golden_gate_bridge.jpg     | dets:   2 | max_conf: 0.56 |  60.6 ms | Harbor: 1, Dam: 1
ext_port_of_rotterdam.jpg      | dets:  49 | max_conf: 0.90 |  60.6 ms | Storage tank: 31, Ship: 12, Harbor: 3, Vehicle: 3
ext_sheremetyevo_airport.jpg   | dets:  14 | max_conf: 0.87 |  60.6 ms | Airplane: 14
ext_wembley_stadium.jpg        | dets:   1 | max_conf: 0.85 |  60.6 ms | Train station: 1
```

![Python inference demo grid](results/demo/demo_grid.jpg)

---

## Repository Structure

```text
yolo26-dior-finetuning/
├── README.md
├── detect.py                                  # Standalone Python inference & visualization script
├── dior.yaml                                  # DIOR dataset YAML (20 classes)
├── dior_hires800.yaml                         # Custom CLI config used for EXP 3 (cfg= override)
├── requirements.txt
├── weights/
│   └── best.pt                                # Fine-tuned YOLO26-M weights (42.0 MB)
├── notebooks/
│   └── task_03b_yolo26_cli_dior.ipynb         # Full Colab notebook with CLI training/val/export/benchmark/track logs
├── examples/                                  # 4 DIOR test images + 4 external satellite images
└── results/
    ├── training_curves.png
    ├── confusion_matrix_normalized.svg
    ├── per_class_ap.png
    ├── track_keyframes.png
    └── demo/                                  # Outputs generated by detect.py
```
