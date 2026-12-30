import argparse
import os
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

DEFAULT_WEIGHTS = "weights/best.pt"
DEFAULT_SOURCE = "examples"
DEFAULT_OUTPUT = "results/demo"
DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 640
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(source: str) -> list[Path]:
    path = Path(source)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    raise FileNotFoundError(f"Source path not found: {source}")


def run_detection(
    model: YOLO,
    image_paths: list[Path],
    conf: float = DEFAULT_CONF,
    imgsz: int = DEFAULT_IMGSZ,
    classes: list[int] | None = None,
) -> list:
    return model.predict(
        source=[str(p) for p in image_paths],
        conf=conf,
        imgsz=imgsz,
        classes=classes,
        verbose=False,
    )


def print_summary(
    image_paths: list[Path],
    results: list,
) -> None:
    for path, result in zip(image_paths, results):
        boxes = result.boxes
        names = result.names
        total_ms = sum(result.speed.values())
        if boxes is None or len(boxes) == 0:
            print(f"{path.name:30s} | dets:   0 | {total_ms:5.1f} ms | none")
            continue
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        counts = Counter(names[i] for i in cls_ids)
        summary = ", ".join(f"{k}: {v}" for k, v in counts.most_common(5))
        print(f"{path.name:30s} | dets: {len(cls_ids):3d} | max_conf: {confs.max():.2f} | {total_ms:5.1f} ms | {summary}")


def save_individual_outputs(
    image_paths: list[Path],
    results: list,
    output_dir: Path,
) -> list[np.ndarray]:
    os.makedirs(output_dir, exist_ok=True)
    rendered = []
    for path, result in zip(image_paths, results):
        bgr = result.plot(line_width=2)
        rgb = bgr[..., ::-1]
        rendered.append(rgb)
        plt.imsave(output_dir / f"pred_{path.stem}.jpg", rgb)
    return rendered


def plot_results(
    image_paths: list[Path],
    results: list,
    rendered: list[np.ndarray],
    grid_path: Path,
    show: bool = False,
) -> None:
    n_images = len(rendered)
    cols = min(2, n_images)
    rows = (n_images + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 6 * rows))
    axes_list = np.atleast_1d(axes).ravel()

    for ax, path, result, rgb in zip(axes_list, image_paths, results, rendered):
        n_det = 0 if result.boxes is None else len(result.boxes)
        ax.imshow(rgb)
        ax.set_title(f"{path.stem} ({n_det} detections)")
        ax.axis("off")

    for ax in axes_list[n_images:]:
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO26 DIOR object detection demo")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS)
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--classes", type=int, nargs="*", default=None)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_paths = collect_images(args.source)
    if not image_paths:
        raise RuntimeError(f"No images found in: {args.source}")

    model = YOLO(args.weights)
    results = run_detection(model, image_paths, conf=args.conf, imgsz=args.imgsz, classes=args.classes)
    print_summary(image_paths, results)

    output_dir = Path(args.output)
    rendered = save_individual_outputs(image_paths, results, output_dir)
    grid_path = output_dir / "demo_grid.jpg"
    plot_results(image_paths, results, rendered, grid_path, show=args.show)
    print(f"Saved annotated images and grid to: {output_dir}")


if __name__ == "__main__":
    main()
