# YOLO26-M Fine-Tuning on DIOR (Ultralytics CLI)

Fine-tuning pretrained `yolo26m.pt` (20.36M params, NMS-free E2E) on **DIOR** via **Ultralytics YOLO CLI** + standalone Python inference script (`detect.py`).

## Dataset

- **DIOR** ([`HichTala/dior`](https://huggingface.co/datasets/HichTala/dior)): 23,463 satellite images (800×800), 20 classes, 192,439 boxes (`train`: 18,000 / `val`: 2,000 / `test`: 3,463)
- Config: [`dior.yaml`](dior.yaml)

## Training & Validation (`yolo detect train` / `val`)

Hardware: Google Colab `NVIDIA A100-SXM4-40GB`, `ultralytics 8.4.266`. Aerial augmentations: `flipud=0.5`, `fliplr=0.5`, `degrees=0.0`.

| Run | CLI Setup | Epochs | `imgsz` | Val `mAP@0.50` | Val `mAP@0.50:0.95` | Time |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `exp1_freeze10` | `freeze=10`, `AdamW (lr0=2e-3)` | 5 | 640 | 0.8288 | 0.5970 | 7.1 min |
| `exp2_full_ft` (`weights/best.pt`) | `optimizer=MuSGD`, `cos_lr=True` | 35 | 640 | 0.8934 | **0.6849** | 61.3 min |
| `exp3_hires800` | `cfg=dior_hires800.yaml`, `mosaic=0.0` | 8 | 800 | **0.8947** | 0.6832 | 22.0 min |

![Training curves](results/training_curves.png)

### Held-Out Test Split (3,463 images, 28,844 boxes)

| Model / CLI Mode | `imgsz` | `mAP@0.50` | `mAP@0.50:0.95` | COCO `AP_S / AP_M / AP_L` | Speed |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `exp2_full_ft` (`weights/best.pt`) | 640 | **0.905** | **0.687** | 0.267 / **0.603** / **0.833** | **2.7 ms** |
| `exp2_full_ft` (scale-up val) | 800 | 0.900 | 0.670 | 0.279 / 0.597 / 0.812 | 4.0 ms |
| `exp3_hires800` | 800 | 0.904 | 0.682 | **0.285** / 0.588 / 0.824 | 4.0 ms |
| `val_hard_classes` (`classes="[4,17,18]"`) | 800 | 0.698 | 0.424 | `Bridge` 0.633, `Train station` 0.733, `Vehicle` 0.729 | 4.0 ms |

<p align="center">
  <img src="results/confusion_matrix_normalized.svg" alt="Confusion Matrix" width="49%" />
  <img src="results/per_class_ap.png" alt="Per-Class Test AP" width="49%" />
</p>

## CLI Modes & Benchmark

Full CLI logs in [`notebooks/task_03b_yolo26_cli_dior.ipynb`](notebooks/task_03b_yolo26_cli_dior.ipynb):
- **Diagnostics & Config:** `yolo version`, `checks`, `settings`, `copy-cfg`, `cfg=dior_hires800.yaml` ([config](dior_hires800.yaml)), `resume=True`
- **Val & Predict:** `split=test`, `save_json=True`, `save_txt=True`, `save_conf=True`, `save_crop=True`, `classes="[0,13,15]"`
- **Export & Benchmark** (200 val images, `imgsz=640`, A100):

| Format | CLI Command | Size | `mAP@0.50:0.95` | Latency | FPS |
| :--- | :--- | :-: | :-: | :-: | :-: |
| **PyTorch** | `yolo benchmark format=-` | 42.0 MB | 0.6714 | 12.28 ms | 81.4 |
| **TorchScript** | `yolo export format=torchscript` | 78.3 MB | 0.6714 | 7.30 ms | 137.0 |
| **ONNX (NMS-free)** | `yolo export format=onnx simplify=True nms=False` | 77.9 MB | 0.6714 | **4.98 ms** | **200.7** |

- **Tracking:** `yolo track tracker=bytetrack.yaml` on a 45-frame satellite pan over Sheremetyevo Airport:

![ByteTrack keyframes](results/track_keyframes.png)

## Key Takeaways

- **Transfer learning jump:** frozen backbone (`freeze=10`, 5 epochs / 7 min) already hit `0.829 mAP@0.50`; full `MuSGD` fine-tuning reached **`0.905 mAP@0.50 / 0.687 mAP@0.50:0.95`** on test (+14.6 pp over 50-epoch from-scratch Keras YOLO26-M on DIOR), boosting rare/hard classes (`Train station`: 0.841, `Bridge`: 0.711, `Vehicle`: 0.780).
- **Resolution tradeoff (`640` vs `800`):** fine-tuning at native 800px (`exp3_hires800`) improved small objects (`AP_S: 0.267 → 0.285`, `Vehicle: 0.780 → 0.798`), while 640px (`exp2_full_ft`) kept higher `AP_M`/`AP_L` and overall `mAP@0.50:0.95` (`0.687` vs `0.682`) at 1.5× faster inference.
- **Zero-loss export speedup:** NMS-free ONNX (`nms=False`, output `(1, 1000, 6)`) delivered **2.47× higher throughput** (200.7 vs 81.4 FPS) with identical `mAP@0.50:0.95` (`0.6714`).
- **External satellite generalization:** strong zero-shot localization on unseen imagery (14 airplanes at Sheremetyevo, 49 objects at Port of Rotterdam), with notable domain shift on non-DIOR architecture styles (Wembley's closed white arch roof classified as `Train station`, Golden Gate span as `Dam`).

## Python Demo (`detect.py`)

```bash
pip install -r requirements.txt
python detect.py --weights weights/best.pt --source examples --output results/demo --conf 0.25 --imgsz 640
```

![Python inference demo](results/demo/demo_grid.jpg)
