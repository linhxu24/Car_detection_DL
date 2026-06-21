"""Train and export four traffic-sign detectors on a local Windows machine.

Run from the project directory:

    pip install ultralytics kagglehub torchmetrics torchvision pandas tqdm pycocotools pyyaml pillow
    python train_all_models_local.py

The script never uses Google Colab or Google Drive paths. Configure the flags
and hyperparameters below before starting a long training run.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from tqdm.auto import tqdm
from ultralytics import RTDETR, YOLO

# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
RUN_YOLO11S = True
RUN_YOLO11M = True
RUN_RTDETR = True
RUN_FASTER_RCNN = True

DATASET_ID = "pkdarabi/cardetection"
DATA_YAML_OVERRIDE: str | None = None

IMG_SIZE = 640
EPOCHS_ULTRALYTICS = 60
EPOCHS_FASTER_RCNN = 20
BATCH_YOLO = 16
BATCH_RTDETR = 4
BATCH_FASTER_RCNN = 4
FASTER_RCNN_NUM_WORKERS = 0  # 0 is the safest default on Windows.
FASTER_RCNN_EVAL_MAX_IMAGES: int | None = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ULTRALYTICS_DEVICE = 0 if torch.cuda.is_available() else "cpu"

PROJECT_ROOT = Path.cwd().resolve()
RUNS_DIR = PROJECT_ROOT / "runs_local"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
TRACE_PATH = SAVED_MODELS_DIR / "local_train_trace.jsonl"
SUMMARY_PATH = SAVED_MODELS_DIR / "local_train_summary.csv"
DEPLOY_MANIFEST_PATH = SAVED_MODELS_DIR / "deploy_weights_manifest.json"
EXPORTED_DATA_YAML = SAVED_MODELS_DIR / "cardetection_yolo_data.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MODEL_CONFIGS = {
    "yolo11s": {
        "enabled": RUN_YOLO11S,
        "framework": "ultralytics_yolo",
        "initial_weight": "yolo11s.pt",
        "batch": BATCH_YOLO,
        "epochs": EPOCHS_ULTRALYTICS,
        "run_name": "traffic_yolo11s",
        "deploy_filename": "traffic_yolo11s_best.pt",
    },
    "yolo11m": {
        "enabled": RUN_YOLO11M,
        "framework": "ultralytics_yolo",
        "initial_weight": "yolo11m.pt",
        "batch": BATCH_YOLO,
        "epochs": EPOCHS_ULTRALYTICS,
        "run_name": "traffic_yolo11m",
        "deploy_filename": "traffic_yolo11m_best.pt",
    },
    "rtdetr_l": {
        "enabled": RUN_RTDETR,
        "framework": "ultralytics_rtdetr",
        "initial_weight": "rtdetr-l.pt",
        "batch": BATCH_RTDETR,
        "epochs": EPOCHS_ULTRALYTICS,
        "run_name": "traffic_rtdetr_l",
        "deploy_filename": "traffic_rtdetr_l_best.pt",
    },
    "fasterrcnn_resnet50_fpn": {
        "enabled": RUN_FASTER_RCNN,
        "framework": "torchvision_fasterrcnn",
        "batch": BATCH_FASTER_RCNN,
        "epochs": EPOCHS_FASTER_RCNN,
        "run_name": "traffic_fasterrcnn_resnet50_fpn",
        "deploy_filename": "fasterrcnn_resnet50_fpn_best.pt",
    },
}


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return json_safe(value.detach().cpu().item())
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def log_event(stage, model_name="script", status="ok", duration_sec=None, details=None):
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "model_name": model_name,
        "status": status,
        "duration_sec": None if duration_sec is None else float(duration_sec),
        "details": json_safe(details or {}),
    }
    with TRACE_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def safe_float(value):
    try:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        value = float(value)
        return value if math.isfinite(value) else None
    except Exception:
        return None


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def normalize_class_names(names):
    if isinstance(names, dict):
        keys = sorted(names, key=lambda key: int(key) if str(key).isdigit() else str(key))
        return [str(names[key]) for key in keys]
    return [str(name) for name in (names or [])]


def read_yaml(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if "valid" in config and "val" not in config:
        config["val"] = config["valid"]
    return config


def images_from_location(location):
    location = Path(location)
    if location.is_file() and location.suffix.lower() == ".txt":
        images = []
        for line in location.read_text(encoding="utf-8").splitlines():
            candidate = Path(line.strip())
            if not candidate.is_absolute():
                candidate = (location.parent / candidate).resolve()
            if candidate.exists() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(candidate)
        return images
    if location.is_file() and location.suffix.lower() in IMAGE_EXTENSIONS:
        return [location.resolve()]
    if location.is_dir():
        return sorted(
            path.resolve()
            for path in location.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return []


def value_list(value):
    return value if isinstance(value, list) else [value]


def candidate_paths(raw_value, config, yaml_path, dataset_root):
    config_root = config.get("path")
    config_root = Path(str(config_root)) if config_root else yaml_path.parent
    if not config_root.is_absolute():
        config_root = (yaml_path.parent / config_root).resolve()

    candidates = []
    for value in value_list(raw_value):
        raw = Path(str(value))
        if raw.is_absolute():
            candidates.append(raw)
        else:
            candidates.extend(
                [
                    (config_root / raw).resolve(),
                    (yaml_path.parent / raw).resolve(),
                    (dataset_root / raw).resolve(),
                ]
            )

    split_name = Path(str(value_list(raw_value)[0])).name.lower()
    aliases = {
        "train": {"train", "training"},
        "val": {"val", "valid", "validation"},
        "valid": {"val", "valid", "validation"},
        "test": {"test", "testing"},
    }.get(split_name, {split_name})
    if dataset_root.exists():
        for path in dataset_root.rglob("*"):
            if path.is_dir() and path.name.lower() in aliases:
                candidates.extend([path, path / "images"])
            if path.is_dir() and path.name.lower() == "images" and path.parent.name.lower() in aliases:
                candidates.append(path)

    unique = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def resolve_dataset_yaml():
    explicit = Path(DATA_YAML_OVERRIDE).resolve() if DATA_YAML_OVERRIDE else None
    local_candidates = [explicit] if explicit else []
    local_candidates.extend(sorted(PROJECT_ROOT.rglob("*.yaml")))
    local_candidates.extend(sorted(PROJECT_ROOT.rglob("*.yml")))

    downloaded_root = None
    checked_download = False
    while True:
        candidates = [path for path in local_candidates if path and path.exists()]
        if downloaded_root:
            candidates.extend(sorted(downloaded_root.rglob("*.yaml")))
            candidates.extend(sorted(downloaded_root.rglob("*.yml")))

        for yaml_path in candidates:
            try:
                config = read_yaml(yaml_path)
            except Exception:
                continue
            if "train" not in config or "val" not in config or "names" not in config:
                continue
            dataset_root = downloaded_root or yaml_path.parent
            resolved = {}
            for split in ("train", "val", "test"):
                if split not in config:
                    continue
                locations = []
                for split_value in value_list(config[split]):
                    match = next(
                        (
                            candidate
                            for candidate in candidate_paths(
                                split_value, config, yaml_path, dataset_root
                            )
                            if images_from_location(candidate)
                        ),
                        None,
                    )
                    if match:
                        locations.append(match.resolve())
                if locations:
                    resolved[split] = locations
            if "train" in resolved and "val" in resolved:
                return yaml_path.resolve(), config, resolved

        if checked_download:
            break
        checked_download = True
        log_event("dataset_download_start", details={"dataset_id": DATASET_ID})
        started = time.perf_counter()
        downloaded_root = Path(kagglehub.dataset_download(DATASET_ID)).resolve()
        log_event(
            "dataset_download_end",
            duration_sec=time.perf_counter() - started,
            details={"dataset_root": downloaded_root},
        )

    raise FileNotFoundError(
        "Could not resolve a dataset YAML with train, val/valid, names, and existing images. "
        "Set DATA_YAML_OVERRIDE to your local YAML if needed."
    )


def label_path_for_image(image_path):
    image_path = Path(image_path)
    parts = list(image_path.parts)
    candidates = []
    for index in reversed(
        [index for index, part in enumerate(parts) if part.lower() == "images"]
    ):
        replaced = parts.copy()
        replaced[index] = "labels"
        candidates.append(Path(*replaced).with_suffix(".txt"))
    candidates.extend(
        [
            image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
            image_path.parent / "labels" / f"{image_path.stem}.txt",
        ]
    )
    return next((path for path in candidates if path.exists()), candidates[0])


class YoloDetectionDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = [Path(path) for path in image_paths]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        boxes, labels = [], []
        label_path = label_path_for_image(image_path)
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if len(values) < 5:
                    continue
                class_id, x_center, y_center, box_width, box_height = map(
                    float, values[:5]
                )
                x1 = max(0.0, (x_center - box_width / 2) * width)
                y1 = max(0.0, (y_center - box_height / 2) * height)
                x2 = min(float(width), (x_center + box_width / 2) * width)
                y2 = min(float(height), (y_center + box_height / 2) * height)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(int(class_id) + 1)

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        target = {
            "boxes": boxes_tensor,
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([index]),
            "area": (
                (boxes_tensor[:, 2] - boxes_tensor[:, 0])
                * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
            ),
            "iscrowd": torch.zeros((len(boxes_tensor),), dtype=torch.int64),
        }
        return F.to_tensor(image), target


def collate_detection(batch):
    return tuple(zip(*batch))


def build_fasterrcnn_model(num_classes, pretrained=True):
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None if pretrained else None,
        min_size=IMG_SIZE,
        max_size=IMG_SIZE,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def evaluate_fasterrcnn(model, loader, max_images=None):
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    processed = 0
    model.eval()
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc="Faster R-CNN validation", leave=False):
            images = [image.to(DEVICE) for image in images]
            outputs = model(images)
            predictions = [
                {
                    "boxes": output["boxes"].detach().cpu(),
                    "scores": output["scores"].detach().cpu(),
                    "labels": output["labels"].detach().cpu(),
                }
                for output in outputs
            ]
            cpu_targets = [
                {
                    "boxes": target["boxes"].detach().cpu(),
                    "labels": target["labels"].detach().cpu(),
                }
                for target in targets
            ]
            metric.update(predictions, cpu_targets)
            processed += len(images)
            if max_images is not None and processed >= max_images:
                break
    return metric.compute()


def extract_ultralytics_metrics(metrics):
    box = getattr(metrics, "box", None)
    precision = safe_float(getattr(box, "mp", None))
    recall = safe_float(getattr(box, "mr", None))
    f1_score = (
        2 * precision * recall / (precision + recall + 1e-12)
        if precision is not None and recall is not None
        else None
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "mAP50": safe_float(getattr(box, "map50", None)),
        "mAP50_95": safe_float(getattr(box, "map", None)),
        "mAP75": safe_float(getattr(box, "map75", None)),
    }


def train_ultralytics(model_name, config, data_yaml):
    started = time.perf_counter()
    log_event(
        "train_start",
        model_name,
        details={
            "initial_weight": config["initial_weight"],
            "epochs": config["epochs"],
            "batch": config["batch"],
        },
    )
    model = (
        YOLO(config["initial_weight"])
        if config["framework"] == "ultralytics_yolo"
        else RTDETR(config["initial_weight"])
    )
    result = model.train(
        data=str(data_yaml),
        epochs=config["epochs"],
        imgsz=IMG_SIZE,
        batch=config["batch"],
        device=ULTRALYTICS_DEVICE,
        project=str(RUNS_DIR),
        name=config["run_name"],
        exist_ok=True,
    )
    train_time = time.perf_counter() - started
    save_dir = Path(getattr(result, "save_dir", RUNS_DIR / config["run_name"]))
    best_path = save_dir / "weights" / "best.pt"
    if not best_path.exists():
        last_path = save_dir / "weights" / "last.pt"
        if not last_path.exists():
            raise FileNotFoundError(f"No best.pt or last.pt found under {save_dir}")
        best_path = last_path

    deploy_path = SAVED_MODELS_DIR / config["deploy_filename"]
    shutil.copy2(best_path, deploy_path)
    deployed_model = (
        YOLO(str(deploy_path))
        if config["framework"] == "ultralytics_yolo"
        else RTDETR(str(deploy_path))
    )
    val_started = time.perf_counter()
    metrics = deployed_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=IMG_SIZE,
        device=ULTRALYTICS_DEVICE,
        verbose=False,
    )
    values = extract_ultralytics_metrics(metrics)
    values["eval_time_sec"] = time.perf_counter() - val_started
    log_event(
        "train_end",
        model_name,
        duration_sec=train_time,
        details={"deploy_path": deploy_path, **values},
    )
    return {
        "model_name": model_name,
        "framework": config["framework"],
        "status": "success",
        "train_time_sec": train_time,
        "weight_path": str(deploy_path),
        "model_size_mb": deploy_path.stat().st_size / (1024 * 1024),
        "error_message": None,
        **values,
    }


def train_fasterrcnn(config, class_names, train_images, val_images):
    model_name = "fasterrcnn_resnet50_fpn"
    num_classes = len(class_names) + 1
    train_dataset = YoloDetectionDataset(train_images)
    val_dataset = YoloDetectionDataset(val_images)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch"],
        shuffle=True,
        num_workers=FASTER_RCNN_NUM_WORKERS,
        collate_fn=collate_detection,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=FASTER_RCNN_NUM_WORKERS,
        collate_fn=collate_detection,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_fasterrcnn_model(num_classes, pretrained=True).to(DEVICE)
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.1)
    run_weights = RUNS_DIR / config["run_name"] / "weights"
    run_weights.mkdir(parents=True, exist_ok=True)
    last_path = run_weights / "last.pt"
    best_path = run_weights / "best.pt"
    best_map = -1.0
    best_metrics = None

    started = time.perf_counter()
    log_event(
        "train_start",
        model_name,
        details={"epochs": config["epochs"], "batch": config["batch"]},
    )
    for epoch in range(config["epochs"]):
        model.train()
        running_loss = 0.0
        progress = tqdm(
            train_loader,
            desc=f"Faster R-CNN epoch {epoch + 1}/{config['epochs']}",
        )
        for images, targets in progress:
            images = [image.to(DEVICE) for image in images]
            targets = [
                {key: value.to(DEVICE) for key, value in target.items()}
                for target in targets
            ]
            losses = sum(model(images, targets).values())
            optimizer.zero_grad(set_to_none=True)
            losses.backward()
            optimizer.step()
            running_loss += float(losses.detach().cpu())
            progress.set_postfix(loss=f"{float(losses.detach().cpu()):.4f}")
        scheduler.step()

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "num_classes": num_classes,
            "epoch": epoch + 1,
            "img_size": IMG_SIZE,
        }
        torch.save(checkpoint, last_path)
        metrics = evaluate_fasterrcnn(
            model,
            val_loader,
            max_images=FASTER_RCNN_EVAL_MAX_IMAGES,
        )
        current_map = safe_float(metrics.get("map"))
        score = current_map if current_map is not None else -1.0
        log_event(
            "epoch_end",
            model_name,
            details={
                "epoch": epoch + 1,
                "loss": running_loss / max(len(train_loader), 1),
                "mAP50_95": current_map,
            },
        )
        if score > best_map:
            best_map = score
            best_metrics = metrics
            shutil.copy2(last_path, best_path)

    if not best_path.exists():
        shutil.copy2(last_path, best_path)
    deploy_path = SAVED_MODELS_DIR / config["deploy_filename"]
    shutil.copy2(best_path, deploy_path)
    train_time = time.perf_counter() - started
    best_metrics = best_metrics or {}
    values = {
        "precision": None,
        "recall": None,
        "f1_score": None,
        "mAP50": safe_float(best_metrics.get("map_50")),
        "mAP50_95": safe_float(best_metrics.get("map")),
        "mAP75": safe_float(best_metrics.get("map_75")),
        "eval_time_sec": None,
    }
    log_event(
        "train_end",
        model_name,
        duration_sec=train_time,
        details={"deploy_path": deploy_path, **values},
    )
    return {
        "model_name": model_name,
        "framework": config["framework"],
        "status": "success",
        "train_time_sec": train_time,
        "weight_path": str(deploy_path),
        "model_size_mb": deploy_path.stat().st_size / (1024 * 1024),
        "error_message": None,
        **values,
    }


def main():
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if TRACE_PATH.exists():
        TRACE_PATH.unlink()

    log_event(
        "setup_start",
        details={
            "project_root": PROJECT_ROOT,
            "device": DEVICE,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    )
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Device: {DEVICE}")

    source_yaml, source_config, resolved_splits = resolve_dataset_yaml()
    class_names = normalize_class_names(source_config["names"])
    if not class_names:
        raise ValueError("Dataset YAML has no class names.")

    fixed_config = dict(source_config)
    fixed_config.pop("valid", None)
    fixed_config["path"] = str(source_yaml.parent)
    for split, locations in resolved_splits.items():
        fixed_config[split] = (
            [str(location) for location in locations]
            if len(locations) > 1
            else str(locations[0])
        )
    fixed_config["names"] = {index: name for index, name in enumerate(class_names)}
    fixed_config["nc"] = len(class_names)
    with EXPORTED_DATA_YAML.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            fixed_config,
            handle,
            sort_keys=False,
            allow_unicode=True,
        )

    split_images = {
        split: sorted(
            {
                image
                for location in locations
                for image in images_from_location(location)
            }
        )
        for split, locations in resolved_splits.items()
    }
    log_event(
        "yaml_resolved",
        details={
            "source_yaml": source_yaml,
            "exported_yaml": EXPORTED_DATA_YAML,
            "class_names": class_names,
            "split_counts": {
                split: len(images) for split, images in split_images.items()
            },
        },
    )

    rows = []
    for model_name, config in MODEL_CONFIGS.items():
        if not config["enabled"]:
            rows.append(
                {
                    "model_name": model_name,
                    "framework": config["framework"],
                    "status": "disabled",
                    "error_message": None,
                }
            )
            continue
        try:
            if config["framework"] in {
                "ultralytics_yolo",
                "ultralytics_rtdetr",
            }:
                row = train_ultralytics(model_name, config, EXPORTED_DATA_YAML)
            else:
                row = train_fasterrcnn(
                    config,
                    class_names,
                    split_images["train"],
                    split_images["val"],
                )
            rows.append(row)
        except Exception as exc:
            rows.append(
                {
                    "model_name": model_name,
                    "framework": config["framework"],
                    "status": "failed",
                    "error_message": str(exc),
                }
            )
            log_event(
                "error",
                model_name,
                status="failed",
                details={"error": str(exc), "traceback": traceback.format_exc()},
            )
            print(f"{model_name} failed: {exc}")
        cleanup_memory()

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "data_yaml": str(EXPORTED_DATA_YAML),
        "class_names": class_names,
        "img_size": IMG_SIZE,
        "models": [
            {
                "model_name": model_name,
                "framework": config["framework"],
                "enabled": config["enabled"],
                "deploy_filename": config["deploy_filename"],
                "weight_path": str(SAVED_MODELS_DIR / config["deploy_filename"])
                if (SAVED_MODELS_DIR / config["deploy_filename"]).exists()
                else None,
                "status": (
                    summary_df.loc[
                        summary_df["model_name"].eq(model_name), "status"
                    ].iloc[0]
                    if summary_df["model_name"].eq(model_name).any()
                    else "unknown"
                ),
            }
            for model_name, config in MODEL_CONFIGS.items()
        ],
    }
    with DEPLOY_MANIFEST_PATH.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    log_event(
        "setup_end",
        details={
            "summary_path": SUMMARY_PATH,
            "manifest_path": DEPLOY_MANIFEST_PATH,
        },
    )

    print("\nLocal training summary")
    print(summary_df.to_string(index=False))
    print(f"\nDeploy artifacts: {SAVED_MODELS_DIR}")


if __name__ == "__main__":
    main()
