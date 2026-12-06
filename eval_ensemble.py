# -*- coding: utf-8 -*-
"""评估教师/学生/集成模型在同一过滤测试集上的准确率。"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

BASE = Path(__file__).resolve().parent
DATA = BASE / "resnet50_cifar100" / "ore_data_clean" / "test"
TEACHER = BASE / "models" / "ore_classification_model.pth"
STUDENT = BASE / "models" / "distilled_ore_model.pth"
OUT = BASE / "models" / "ensemble_meta.json"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class Teacher(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class StudentCNN(nn.Module):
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


def load_model(path, cls):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = cls(num_classes=len(ckpt["class_names"]))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval(), ckpt["class_names"]


def main():
    tf = transforms.Compose([
        transforms.Resize(256, interpolation=Image.BILINEAR),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    ds = datasets.ImageFolder(DATA, tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    print("classes:", ds.classes, "test:", len(ds))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher, t_classes = load_model(TEACHER, Teacher)
    student, s_classes = load_model(STUDENT, StudentCNN)
    teacher.to(device)
    student.to(device)
    print("teacher classes:", t_classes)
    print("student classes:", s_classes)
    assert t_classes == s_classes == ds.classes

    t_correct = s_correct = e_correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            tp = torch.softmax(teacher(images), 1)
            sp = torch.softmax(student(images), 1)
            ep = (tp + sp) / 2
            t_correct += (tp.argmax(1) == labels).sum().item()
            s_correct += (sp.argmax(1) == labels).sum().item()
            e_correct += (ep.argmax(1) == labels).sum().item()
            total += labels.size(0)

    result = {
        "teacher_accuracy": round(t_correct / total, 4),
        "student_accuracy": round(s_correct / total, 4),
        "ensemble_accuracy": round(e_correct / total, 4),
        "samples": total,
        "class_names": ds.classes,
        "transform": "resize256+centercrop224+imagenet",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
