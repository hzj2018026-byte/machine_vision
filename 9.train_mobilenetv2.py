# -*- coding: utf-8 -*-
"""训练 MobileNetV2（矿石 5 类），作为第 4 个可选模型。

训练思路：
    1. ImageNet 预训练，先冻结主干，只训练分类头 3 轮；
    2. 解冻主干，AdamW 分组学习率（主干 1e-4 / 头 1e-3）微调；
    3. 标签平滑 0.1 + 类别权重 + 随机裁剪/翻转/颜色增强；
    4. 按验证集准确率早停，保存最佳权重。

数据：resnet50_cifar100/ore_data_clean/train|validation|test
输出：models/ore_mobilenetv2.pth（兼容 Web ModelService，backbone. 前缀）
"""
from __future__ import annotations

import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

BASE = Path(__file__).resolve().parent
DATA = BASE / "resnet50_cifar100" / "ore_data_clean"
OUT = BASE / "models" / "ore_mobilenetv2.pth"
LOG = BASE / "models" / "mobilenetv2_training_log.csv"
SIZE = 224
BATCH = 32
STAGE1_EPOCHS = 3
STAGE2_EPOCHS = 20
PATIENCE = 5
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(SIZE, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.15, 0.15, 0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE), interpolation=Image.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_ds = datasets.ImageFolder(DATA / "train", train_tf)
    val_ds = datasets.ImageFolder(DATA / "validation", eval_tf)
    test_ds = datasets.ImageFolder(DATA / "test", eval_tf)
    # Windows 内存/页面文件紧张时，多 worker + pin_memory 会触发
    # "Couldn't open shared file mapping"（错误码 1455），这里用单进程。
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False,
                            num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False,
                             num_workers=0, pin_memory=False)
    return train_loader, val_loader, test_loader, train_ds.classes


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    correct = total = 0
    loss_sum = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


def main():
    set_seed(42)
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  data={DATA}")
    train_loader, val_loader, test_loader, class_names = build_loaders()
    print("classes:", class_names)
    print(f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
          f"test={len(test_loader.dataset)}")

    model = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features,
                                    len(class_names))
    model.to(device)

    # 类别权重
    labels = np.array(train_loader.dataset.targets)
    counts = np.bincount(labels, minlength=len(class_names)).astype(np.float64)
    weights = counts.sum() / (len(class_names) * np.maximum(counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    print("class_weights:", dict(zip(class_names, np.round(weights, 3))))

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    best_acc = -1.0
    best_state = None
    history = []
    epoch_offset = 0

    # 阶段 1：冻结主干，只训练分类头
    for param in model.features.parameters():
        param.requires_grad = False
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
    for epoch in range(STAGE1_EPOCHS):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion,
                                      optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        epoch_offset += 1
        history.append((epoch_offset, "freeze", tr_loss, tr_acc,
                        val_loss, val_acc))
        print(f"[stage1 {epoch + 1}/{STAGE1_EPOCHS}] "
              f"train {tr_acc:.4f} val {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    # 阶段 2：解冻主干，分组学习率微调
    for param in model.parameters():
        param.requires_grad = True
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2)
    bad_epochs = 0
    for epoch in range(STAGE2_EPOCHS):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion,
                                      optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step(val_loss)
        epoch_offset += 1
        history.append((epoch_offset, "finetune", tr_loss, tr_acc,
                        val_loss, val_acc))
        print(f"[stage2 {epoch + 1}/{STAGE2_EPOCHS}] "
              f"train {tr_acc:.4f} val {val_acc:.4f} "
              f"lr={optimizer.param_groups[0]['lr']:.1e}")
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"early stop at epoch {epoch_offset}, best val={best_acc:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"test loss={test_loss:.4f}  test acc={test_acc:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prefixed = {f"backbone.{k}": v.cpu() for k, v in model.state_dict().items()}
    checkpoint = {
        "model_name": "mobilenet_v2",
        "model_state_dict": prefixed,
        "class_names": class_names,
        "img_size": SIZE,
        "eval_tta": False,
        "preprocess": "imagenet",
        "final_accuracy": float(test_acc),
        "best_val_accuracy": float(best_acc),
        "source": "9.train_mobilenetv2.py",
    }
    torch.save(checkpoint, OUT)
    print("saved:", OUT, f"{OUT.stat().st_size / 1024 / 1024:.1f} MB")

    with open(LOG, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "stage", "train_loss", "train_acc",
                         "val_loss", "val_acc"])
        writer.writerows(history)
    print("log:", LOG)
    print(f"elapsed: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
