# -*- coding: utf-8 -*-
"""ResNet50 图片识别（默认矿石 5 类，可切换 CIFAR-100）

对应实验指导书「3.3 步骤3：图片识别」：
    1. 参数设置（分类数、输入尺寸，从训练生成的 model_config.json 读取）；
    2. 待测试图片预处理（RGB、缩放到训练尺寸、同样的归一化方式）；
    3. 加载 ResNet50 网络与训练好的权重；
    4. 使用 predict 进行图片识别，输出概率最大的 Top-K（默认 5）结果。

默认读取 v2 矿石模型 weights_ore_v2/（优先 best 权重），识别 ore_samples/ 示例图：
    python ResNet50_test.py                          # 默认 方解石_1.jpg
    python ResNet50_test.py ore_samples/石英_1.jpg
    python ResNet50_test.py ore_samples/ --top-k 5

测试 v1 模型：
    python ResNet50_test.py --weights-dir weights_ore ore_samples/方解石_1.jpg

CIFAR-100：
    python ResNet50_test.py --weights-dir weights test/apple_s_000022.png
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# 必须在导入 tensorflow 之前补充 GPU 运行库的 DLL 搜索路径
from gpu_env import setup_gpu_dll_paths
setup_gpu_dll_paths()

from tensorflow.keras.applications.resnet50 import preprocess_input

from models.ResNet50 import ResNet50

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}
# 直接点运行按钮（不传命令行参数）时默认识别的示例图片
DEFAULT_IMAGE = "ore_samples/方解石_1.jpg"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="使用训练好的 ResNet50 识别 CIFAR-100 图片")
    parser.add_argument("images", nargs="*",
                        help="待识别图片路径，或包含图片的文件夹；"
                             f"不传时默认识别 {DEFAULT_IMAGE}")
    parser.add_argument("--weights-dir", default="weights_ore_v2",
                        help="训练产物目录，默认 weights_ore_v2/（v2）；"
                             "v1 用 weights_ore/，CIFAR-100 用 weights/")
    parser.add_argument("--weights", default=None,
                        help="指定权重文件（默认读取 model_config.json 中的最终权重）")
    parser.add_argument("--class-indices", default=None,
                        help="类别映射 JSON（默认读取 weights/class_indices.json）")
    parser.add_argument("--top-k", type=int, default=5,
                        help="显示概率最大的前 K 个结果，默认 5")
    parser.add_argument("--no-plot", action="store_true",
                        help="不保存可视化结果图")
    parser.add_argument("--plot-all", action="store_true",
                        help="批量识别时也为每张图片保存可视化结果图")
    parser.add_argument("--output-dir", default="predictions_ore_v2",
                        help="可视化图和 CSV 的输出目录，默认 predictions_ore_v2/")
    return parser.parse_args(argv)


def load_model_config(weights_dir: Path):
    config_path = weights_dir / "model_config.json"
    if not config_path.exists():
        raise SystemExit(
            f"[错误] 未找到 {config_path}\n"
            f"请先运行 ResNet50_train.py 完成训练。")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    input_size = tuple(config.get("input_size", [32, 32]))
    num_classes = int(config.get("classes", 100))
    preprocess_mode = config.get("preprocessing", "rescale")

    class_indices_path = weights_dir / "class_indices.json"
    if class_indices_path.exists():
        class_indices = json.loads(
            class_indices_path.read_text(encoding="utf-8"))
    else:
        class_indices = config.get("class_indices")
    if not class_indices:
        raise SystemExit("[错误] 缺少类别映射 class_indices.json。")

    index_to_class = {int(v): k for k, v in class_indices.items()}
    return config, input_size, num_classes, preprocess_mode, index_to_class


def resolve_weights_path(weights_dir: Path, config: dict, cli_weights: str | None) -> Path:
    if cli_weights:
        path = Path(cli_weights)
        return path if path.is_absolute() else (BASE_DIR / path).resolve()

    # 优先使用验证集最佳权重；它通常比最后一轮更稳（训练后期可能过拟合）
    for key in ("best_weights", "weights"):
        rel = config.get(key)
        if rel:
            path = (BASE_DIR / rel).resolve()
            if path.exists():
                return path
    # 兜底查找
    for name in ("resnet50_cifar100_final.h5", "resnet50_cifar100_best.h5"):
        path = weights_dir / name
        if path.exists():
            return path
    raise SystemExit(f"[错误] 在 {weights_dir} 下找不到训练权重，"
                     f"请先运行 ResNet50_train.py。")


def collect_images(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        if path.is_dir():
            files.extend(sorted(
                p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS))
        elif path.is_file():
            files.append(path)
        else:
            print(f"[警告] 路径不存在，跳过：{path}")
    # 去重并保持顺序
    seen, unique = set(), []
    for p in files:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def preprocess_image(image_path: Path, input_size: tuple[int, int],
                     preprocess_mode: str) -> np.ndarray:
    """读取图片 -> RGB -> 缩放到训练尺寸 -> 与训练一致的归一化。"""
    image = Image.open(image_path).convert("RGB")
    image = image.resize((input_size[1], input_size[0]), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32)
    if preprocess_mode == "imagenet":
        batch = preprocess_input(array[None, ...])
    else:
        batch = array[None, ...] / 255.0
    return batch


def load_zh_labels() -> dict[str, str]:
    path = BASE_DIR / "models" / "cifar100_labels_zh.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def display_name(class_name: str, zh_labels: dict[str, str]) -> str:
    zh = zh_labels.get(class_name)
    return f"{zh}（{class_name}）" if zh else class_name


def predict_one(model, image_path: Path, input_size, preprocess_mode,
                index_to_class, zh_labels, top_k: int):
    batch = preprocess_image(image_path, input_size, preprocess_mode)
    probabilities = model.predict(batch, verbose=0)[0]
    top_k = max(1, min(int(top_k), len(probabilities)))
    top_indices = np.argsort(probabilities)[::-1][:top_k]

    rows = []
    for rank, idx in enumerate(top_indices, start=1):
        class_name = index_to_class.get(int(idx), f"class_{idx}")
        rows.append({
            "rank": rank,
            "index": int(idx),
            "class_name": class_name,
            "display_name": display_name(class_name, zh_labels),
            "probability": float(probabilities[idx]),
            "percent": float(probabilities[idx]) * 100.0,
        })
    return rows


def print_result(image_path: Path, rows: list[dict]) -> None:
    print(f"\n图片：{image_path}")
    print("  排名  类别                        概率")
    print("  " + "-" * 46)
    for row in rows:
        print(f"  #{row['rank']:<3} {row['display_name']:<26} "
              f"{row['percent']:6.2f}%")


def save_plot(image_path: Path, rows: list[dict], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")

    fig, (ax_img, ax_bar) = plt.subplots(
        1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 2.1]})
    ax_img.imshow(image)
    ax_img.set_title("输入图片")
    ax_img.axis("off")

    labels = [row["display_name"] for row in rows][::-1]
    values = [row["probability"] for row in rows][::-1]
    bars = ax_bar.barh(labels, values, color="#4c8bf5")
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel("概率")
    ax_bar.set_title(f"Top-{len(rows)} 预测结果")
    ax_bar.grid(axis="x", alpha=0.3)
    for bar, value in zip(bars, values):
        ax_bar.text(min(value + 0.01, 0.98), bar.get_y() + bar.get_height() / 2,
                    f"{value * 100:.2f}%", va="center", fontsize=9)

    fig.tight_layout()
    out_path = output_dir / f"{image_path.stem}_prediction.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_csv(all_rows: list[dict], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "predictions.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["图片", "Top-1 类别", "Top-1 概率", "Top-5 类别", "Top-5 概率"])
        for item in all_rows:
            rows = item["rows"]
            top_names = " | ".join(r["display_name"] for r in rows)
            top_probs = " | ".join(f"{r['probability']:.6f}" for r in rows)
            writer.writerow([item["image"].name, rows[0]["display_name"],
                             f"{rows[0]['probability']:.6f}",
                             top_names, top_probs])
    return path


def main(argv=None):
    args = parse_args(argv)
    if not args.images:
        default_path = (BASE_DIR / DEFAULT_IMAGE).resolve()
        if default_path.exists():
            print(f"[提示] 未提供图片参数，使用默认示例：{DEFAULT_IMAGE}")
            args.images = [DEFAULT_IMAGE]
        else:
            print(f"[提示] 默认示例不存在：{DEFAULT_IMAGE}，改为识别 ore_samples/ 目录。")
            args.images = ["ore_samples"]

    weights_dir = (BASE_DIR / args.weights_dir).resolve() \
        if not Path(args.weights_dir).is_absolute() else Path(args.weights_dir)

    config, input_size, num_classes, preprocess_mode, index_to_class = \
        load_model_config(weights_dir)
    weights_path = resolve_weights_path(weights_dir, config, args.weights)
    zh_labels = load_zh_labels()

    print("=" * 60)
    print("ResNet50 CIFAR-100 图片识别")
    print("=" * 60)
    print(f"权重文件 : {weights_path}")
    print(f"输入尺寸 : {input_size}    类别数: {num_classes}    "
          f"预处理: {preprocess_mode}")

    images = collect_images(args.images)
    if not images:
        raise SystemExit("[错误] 没有找到可识别的图片。")

    print(f"待识别图片：{len(images)} 张")
    print("加载模型……")
    model = ResNet50(input_shape=(input_size[0], input_size[1], 3),
                     classes=num_classes)
    model.load_weights(str(weights_path))
    print("模型加载完成。")

    output_dir = (BASE_DIR / args.output_dir).resolve()
    all_rows = []
    for image_path in images:
        rows = predict_one(model, image_path, input_size, preprocess_mode,
                           index_to_class, zh_labels, args.top_k)
        print_result(image_path, rows)
        all_rows.append({"image": image_path, "rows": rows})

        if not args.no_plot and (len(images) == 1 or args.plot_all):
            plot_path = save_plot(image_path, rows, output_dir)
            print(f"  结果图：{plot_path}")

    if len(images) > 1:
        csv_path = save_csv(all_rows, output_dir)
        print(f"\n批量识别结果 CSV：{csv_path}")

    print("\n识别完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
