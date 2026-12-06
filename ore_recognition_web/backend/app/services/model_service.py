"""矿石分类模型注册表与推理服务。

支持 5 个可选模型：
    resnet50_v2 / resnet18 / student_cnn / mobilenet_v2 / ensemble

模型元数据在 models/model_registry.json；前端只拿精简字段，
推理时按 model_id 懒加载对应权重。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from ..config import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_CLASS_NAMES,
    PROJECT_ROOT,
    USE_TTA,
)

NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]
REGISTRY_PATH = PROJECT_ROOT / "models" / "model_registry.json"
DEFAULT_MODEL_ID = "resnet50_v2"


class CaffeNormalize:
    """Keras preprocess_input(mode='caffe')：RGB->BGR，减 ImageNet 均值。"""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.mul(255.0).flip(0)
        mean = torch.tensor([103.939, 116.779, 123.68]).view(3, 1, 1)
        return tensor - mean


class SquashResize:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.convert("RGB").resize(
            (self.size, self.size), Image.BILINEAR)


class StudentCNN(nn.Module):
    """4 层 CNN 蒸馏学生模型（与 6/7 脚本一致）。"""

    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(),
            nn.Dropout(0.5), nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class OreCNN(nn.Module):
    """ResNet18 / ResNet50 v1 / MobileNetV2 的统一外包。"""

    def __init__(self, num_classes: int = 5, arch: str = "resnet18"):
        super().__init__()
        if arch in {"resnet50", "resnet50_v1"}:
            self.backbone = models.resnet50(weights=None)
            if arch == "resnet50_v1":
                # Keras ResNet50 v1：stride 在 stage 首个 1x1 conv
                for layer in (self.backbone.layer2, self.backbone.layer3,
                              self.backbone.layer4):
                    block = layer[0]
                    block.conv1.stride = (2, 2)
                    block.conv2.stride = (1, 1)
            for module in self.backbone.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eps = 1.001e-5
            self.backbone.fc = nn.Linear(
                self.backbone.fc.in_features, num_classes)
        elif arch == "mobilenet_v2":
            self.backbone = models.mobilenet_v2(weights=None)
            self.backbone.classifier[1] = nn.Linear(
                self.backbone.classifier[1].in_features, num_classes)
        else:
            self.backbone = models.resnet18(weights=None)
            self.backbone.fc = nn.Linear(
                self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class LoadedModel:
    def __init__(self, entry: dict, model: nn.Module | None,
                 transform, class_names: list[str], members=None,
                 error: str | None = None):
        self.entry = entry
        self.model = model
        self.transform = transform
        self.class_names = class_names
        self.members = members or []
        self.error = error


class ModelService:
    """模型只加载一次；按 model_id 懒加载；推理加锁。"""

    def __init__(self) -> None:
        # RLock：ensemble 加载成员时会递归调用 _load_entry
        self._lock = threading.RLock()
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.entries: dict[str, dict] = {}
        self.order: list[str] = []
        self._loaded: dict[str, LoadedModel] = {}
        self.error: str | None = None
        self.ready = False
        self.class_names: list[str] = list(DEFAULT_CLASS_NAMES)
        self.img_size = 224
        self.use_tta = False
        self.default_id = DEFAULT_MODEL_ID
        self._load_registry()
        self._load_default()

    def _load_registry(self) -> None:
        try:
            data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            self.entries = {item["id"]: item for item in data}
            self.order = [item["id"] for item in data]
        except Exception as exc:  # noqa: BLE001
            self.error = f"模型注册表加载失败：{exc}"
            print(f"[模型] {self.error}")

    def _checkpoint_path(self, entry: dict) -> Path:
        return (PROJECT_ROOT / entry["checkpoint"]).resolve()

    def _available(self, model_id: str) -> bool:
        entry = self.entries.get(model_id)
        if entry is None:
            return False
        if entry.get("members"):
            return all(self._available(m) for m in entry["members"])
        return self._checkpoint_path(entry).exists()

    def list_models(self) -> list[dict]:
        result = []
        for model_id in self.order:
            entry = self.entries[model_id]
            result.append({
                "id": model_id,
                "name": entry.get("name", model_id),
                "accuracy": entry.get("accuracy"),
                "tag": entry.get("tag", ""),
                "desc": entry.get("desc", ""),
                "available": self._available(model_id),
            })
        return result

    def _build_transform(self, entry: dict, img_size: int,
                         preprocess: str) -> transforms.Compose:
        if preprocess == "caffe":
            return transforms.Compose([
                SquashResize(img_size),
                transforms.ToTensor(),
                CaffeNormalize(),
            ])
        if entry.get("center_crop"):
            return transforms.Compose([
                transforms.Resize(int(round(img_size * 8 / 7))),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
            ])
        return transforms.Compose([
            SquashResize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ])

    def _load_single(self, model_id: str) -> LoadedModel:
        entry = self.entries[model_id]
        path = self._checkpoint_path(entry)
        if not path.exists():
            raise RuntimeError(f"模型文件不存在：{path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        class_names = list(checkpoint.get("class_names")
                           or DEFAULT_CLASS_NAMES)
        arch = entry.get("arch") or checkpoint.get("model_name", "resnet18")
        img_size = int(entry.get("img_size")
                       or checkpoint.get("img_size", 224))
        preprocess = entry.get("preprocess",
                               checkpoint.get("preprocess", "imagenet"))

        if arch in {"student_cnn", "studentcnn"}:
            model = StudentCNN(num_classes=len(class_names))
        else:
            model = OreCNN(num_classes=len(class_names), arch=arch)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device).eval()

        transform = self._build_transform(entry, img_size, preprocess)
        loaded = LoadedModel(entry, model, transform, class_names)
        print(f"[模型] 已加载 {model_id}  arch={arch} size={img_size} "
              f"preprocess={preprocess}")
        return loaded

    def _load_entry(self, model_id: str) -> LoadedModel:
        with self._lock:
            if model_id in self._loaded:
                return self._loaded[model_id]
            entry = self.entries.get(model_id)
            if entry is None:
                raise RuntimeError(f"未知模型：{model_id}")

            if entry.get("members"):
                members = []
                class_names = None
                for member_id in entry["members"]:
                    member = self._load_entry(member_id)
                    members.append(member)
                    if class_names is None:
                        class_names = member.class_names
                loaded = LoadedModel(entry, None, None,
                                     class_names or list(DEFAULT_CLASS_NAMES),
                                     members=members)
            else:
                loaded = self._load_single(model_id)
            self._loaded[model_id] = loaded
            return loaded

    def _load_default(self) -> None:
        try:
            loaded = self._load_entry(self.default_id)
            self.ready = True
            self.error = None
            self.class_names = loaded.class_names
            self.img_size = int(loaded.entry.get("img_size", 224))
            self.use_tta = False
        except Exception as exc:  # noqa: BLE001
            self.ready = False
            self.error = f"默认模型加载失败：{exc}"
            print(f"[模型] {self.error}")

    @torch.no_grad()
    def _probabilities(self, loaded: LoadedModel,
                       image: Image.Image) -> torch.Tensor:
        tensor = loaded.transform(image.convert("RGB")).unsqueeze(0)
        tensor = tensor.to(self.device)
        logits = loaded.model(tensor)
        return torch.softmax(logits, dim=1)[0].detach().cpu()

    @torch.no_grad()
    def predict(self, image: Image.Image, model_id: str | None = None,
                topk: int = 3) -> dict:
        target = model_id or self.default_id
        if target not in self.entries:
            raise RuntimeError(f"未知模型：{target}")
        try:
            loaded = self._load_entry(target)
            with self._lock:
                if loaded.members:
                    probs = None
                    for member in loaded.members:
                        p = self._probabilities(member, image)
                        probs = p if probs is None else probs + p
                    probs = probs / len(loaded.members)
                else:
                    probs = self._probabilities(loaded, image)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"模型 {target} 推理失败：{exc}") from exc

        class_names = loaded.class_names
        values, indices = torch.topk(probs, k=min(topk, len(class_names)))
        top = [
            {"label": class_names[int(i)], "confidence": round(float(v), 4)}
            for v, i in zip(values.tolist(), indices.tolist())
        ]
        label = top[0]["label"]
        confidence = top[0]["confidence"]
        return {
            "label": label,
            "confidence": confidence,
            "uncertain": confidence < CONFIDENCE_THRESHOLD,
            "top3": top,
            "model_id": target,
            "model_name": loaded.entry.get("name", target),
        }


model_service = ModelService()
