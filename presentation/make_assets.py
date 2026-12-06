# -*- coding: utf-8 -*-
"""生成验收 PPT 所需的图片素材（矿石拼图、噪声样例、训练曲线、模型对比图）。"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent.parent
SUB = BASE / "resnet50_cifar100"
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

FONT_PATH = r"C:/Windows/Fonts/msyh.ttc"
FONT = ImageFont.truetype(FONT_PATH, 18)
FONT_SMALL = ImageFont.truetype(FONT_PATH, 15)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

CLASSES = ["方解石", "石英", "赤铁矿", "长石", "黄铁矿"]
COUNTS = {"方解石": 665, "石英": 831, "赤铁矿": 686, "长石": 368, "黄铁矿": 679}
SAMPLE = {c: SUB / "ore_samples" / f"{c}_1.jpg" for c in CLASSES}


def cover_image() -> None:
    # 黑底方解石，叠加深海军蓝，和封面左侧背景融合
    img = Image.open(SUB / "ore_samples" / "方解石_1.jpg").convert("RGB")
    w, h = 900, 1200
    scale = max(w / img.width, h / img.height)
    img = img.resize((int(img.width * scale), int(img.height * scale)))
    left = (img.width - w) // 2
    top = (img.height - h) // 2
    img = img.crop((left, top, left + w, top + h))
    overlay = Image.new("RGBA", (w, h), (10, 32, 52, 125))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    img.save(ASSETS / "cover_ore.png")


def class_strip() -> None:
    cell_w, img_h, bar_h = 270, 270, 74
    strip = Image.new("RGB", (cell_w * 5, img_h + bar_h), "white")
    draw = ImageDraw.Draw(strip)
    for i, cls in enumerate(CLASSES):
        img = Image.open(SAMPLE[cls]).convert("RGB")
        img.thumbnail((cell_w - 16, img_h - 16))
        x = i * cell_w + (cell_w - img.width) // 2
        y = (img_h - img.height) // 2
        strip.paste(img, (x, y))
        draw.rectangle([i * cell_w, img_h, (i + 1) * cell_w, img_h + bar_h],
                       fill=(16, 42, 67))
        draw.text((i * cell_w + 14, img_h + 10), cls, fill="white", font=FONT)
        draw.text((i * cell_w + 14, img_h + 40),
                  f"{COUNTS[cls]} 张", fill=(201, 162, 39), font=FONT_SMALL)
    strip.save(ASSETS / "class_strip.png")


def noise_examples() -> None:
    items = [
        ("方解石_125.jpg", "行业标准文档"),
        ("方解石_434.jpg", "首饰/无关图"),
        ("方解石_273.jpg", "仓储场景"),
        ("方解石_108.jpg", "设备广告"),
    ]
    cell_w, cell_h = 280, 300
    canvas = Image.new("RGB", (cell_w * 4, cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (name, label) in enumerate(items):
        path = SUB / "ore_data" / "train" / "方解石" / name
        img = Image.open(path).convert("RGB")
        img.thumbnail((cell_w - 16, 230))
        x = i * cell_w + (cell_w - img.width) // 2
        canvas.paste(img, (x, 8))
        draw.text((i * cell_w + 12, 250), label, fill=(181, 101, 29), font=FONT_SMALL)
    canvas.save(ASSETS / "noise_examples.png")


def read_log(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return ([int(r["epoch"]) + 1 for r in rows],
            [float(r["val_accuracy"]) * 100 for r in rows])


def val_compare() -> None:
    e1, v1 = read_log(SUB / "weights_ore" / "training_log.csv")
    e2, v2 = read_log(SUB / "weights_ore_v2" / "training_log.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    ax.plot(e1, v1, "-o", color="#B5651D", lw=2.4, ms=5, label="v1：原始数据 / lr 1e-3")
    ax.plot(e2, v2, "-o", color="#2F7D6D", lw=2.8, ms=5,
            label="v2：清洗数据 / lr 3e-4")
    ax.scatter([e1[int(np.argmax(v1))]], [max(v1)], s=60, color="#B5651D", zorder=5)
    ax.scatter([e2[int(np.argmax(v2))]], [max(v2)], s=70, color="#2F7D6D", zorder=5)
    ax.annotate(f"最佳 {max(v2):.1f}%", (e2[int(np.argmax(v2))], max(v2)),
                textcoords="offset points", xytext=(-70, 8), color="#2F7D6D",
                fontsize=10, fontweight="bold")
    ax.annotate(f"最佳 {max(v1):.1f}%", (e1[int(np.argmax(v1))], max(v1)),
                textcoords="offset points", xytext=(-62, -18), color="#B5651D",
                fontsize=9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("验证集 Top-1 准确率（%）")
    ax.set_ylim(30, 75)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.set_title("验证集准确率：v1 vs v2", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS / "val_compare.png", transparent=False, facecolor="white")
    plt.close(fig)


def model_compare() -> None:
    names = ["蒸馏学生 CNN", "集成模型", "MobileNetV2", "ResNet18\n教师",
             "ResNet50 v2\n清洗+优化"]
    values = [61.46, 69.52, 69.52, 70.28, 71.54]
    colors = ["#C9A227", "#7A9E9F", "#2F7D6D", "#B5651D", "#102A43"]
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=200)
    bars = ax.barh(names, values, color=colors, height=0.58)
    for bar, value in zip(bars, values):
        ax.text(value + 0.7, bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}%", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(55, 76)
    ax.set_xlabel("过滤测试集 Top-1 准确率（%）")
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("模型对比：5 个网站可选模型（397 张测试集）", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS / "model_compare.png", facecolor="white")
    plt.close(fig)


def fit_image(src: Path, dst: Path, size: tuple[int, int],
              bg=(255, 255, 255)) -> None:
    img = Image.open(src).convert("RGB")
    img.thumbnail(size)
    canvas = Image.new("RGB", size, bg)
    canvas.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    canvas.save(dst)


if __name__ == "__main__":
    cover_image()
    class_strip()
    noise_examples()
    val_compare()
    model_compare()
    fit_image(BASE / "confusion_matrix.png", ASSETS / "confusion_fit.png", (760, 650))
    fit_image(BASE / "prediction_方解石.png", ASSETS / "prediction_fit.png", (560, 620))
    print("assets ready:", ASSETS)
