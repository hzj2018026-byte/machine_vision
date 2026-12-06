# -*- coding: utf-8 -*-
"""用已有的 PyTorch 教师模型筛出矿石训练集里的可疑图片，并生成干净训练集。

这个脚本要用 **base 环境**（PyTorch）运行，不是 tf210：
    D:\\Win11Driver\\anaconda\\python.exe teacher_review.py

它做四件事：
    1. 用 models/ore_classification_model.pth（PyTorch ResNet18）给
       ore_data/train 里的每张图打分；
    2. 输出 teacher_review.csv（全部训练图）和 teacher_review_suspicious.csv；
    3. 生成 teacher_review/index.html，按类别展示“教师预测与文件夹标签不一致”
       或“置信度很低”的图片，方便人工复核；
    4. 按保守策略生成 ore_data_clean/：
         - 教师高置信度反对（预测 != 标签且置信度 >= 阈值）→ 从训练集移除；
         - 其余保留（包括教师不确定的图，避免误删长石等难类样本）。
       validation/test 原样链接，保证和 v1 可比。

阈值：
    - 默认 strong_threshold=0.85；
    - 长石教师准确率低，单独用 0.95，避免把真正的长石当错标删掉。
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable

BASE_DIR = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CLASSES = ["方解石", "石英", "赤铁矿", "长石", "黄铁矿"]
# 教师模型在这些类别上明显更弱，使用更严格的“强反对”阈值
PER_CLASS_STRONG = {"长石": 0.95}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="用 PyTorch 教师模型筛查矿石训练集，并生成清洗后的数据集")
    parser.add_argument("--checkpoint",
                        default=str(BASE_DIR.parent / "models" /
                                    "ore_classification_model.pth"),
                        help="教师模型 checkpoint 路径")
    parser.add_argument("--data-dir", default="ore_data",
                        help="包含 train/validation/test 的数据目录，默认 ore_data")
    parser.add_argument("--output-dir", default="teacher_review",
                        help="复核清单/HTML 输出目录，默认 teacher_review")
    parser.add_argument("--clean-output", default="ore_data_clean",
                        help="清洗后的数据集目录，默认 ore_data_clean")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--strong-threshold", type=float, default=0.85,
                        help="教师“高置信度反对”阈值，默认 0.85")
    parser.add_argument("--low-threshold", type=float, default=0.25,
                        help="低于该置信度标为“低置信度待复核”，默认 0.25")
    parser.add_argument("--tta", action="store_true",
                        help="同时使用水平翻转 TTA（默认按 checkpoint 的 eval_tta）")
    parser.add_argument("--feature-flags",
                        default="../_review_train/flagged.csv",
                        help="可选：特征离群清单 CSV（默认 ../_review_train/flagged.csv）")
    parser.add_argument("--feature-threshold", type=float, default=0.65,
                        help="特征余弦相似度低于该值的离群图从训练集移除，"
                             "默认 0.65；其余离群图标为待复核")
    parser.add_argument("--no-clean", action="store_true",
                        help="只生成复核清单，不生成 ore_data_clean")
    parser.add_argument("--no-html", action="store_true",
                        help="不生成 HTML 复核页")
    parser.add_argument("--force", action="store_true",
                        help="允许覆盖已存在的清洗输出目录")
    return parser.parse_args(argv)


class OreCNN(nn.Module):
    """与 ore_recognition_web/backend/app/services/model_service.py 一致。"""

    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class PathDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label, index


def resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def build_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu",
                            weights_only=False)
    class_names = list(checkpoint.get("class_names") or DEFAULT_CLASSES)
    img_size = int(checkpoint.get("img_size", 160))
    center_crop = bool(checkpoint.get("eval_tta")) or img_size >= 224
    use_tta = bool(checkpoint.get("eval_tta"))

    model = OreCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)

    if center_crop:
        transform = transforms.Compose([
            transforms.Resize(int(round(img_size * 8 / 7))),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    print(f"[教师] checkpoint: {checkpoint_path}")
    print(f"[教师] 类别: {class_names}  img_size={img_size}  "
          f"center_crop={center_crop}  tta={use_tta}")
    return model, class_names, transform, use_tta


def collect_items(train_dir: Path, class_names: list[str]):
    items, meta = [], []
    for class_index, class_name in enumerate(class_names):
        class_dir = train_dir / class_name
        if not class_dir.is_dir():
            raise SystemExit(f"[错误] 训练目录缺少类别文件夹：{class_dir}")
        files = sorted(p for p in class_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for path in files:
            items.append((path, class_index))
            meta.append((class_name, path.name))
    return items, meta


@torch.no_grad()
def score(model, items, transform, batch_size: int, use_tta: bool,
          device: torch.device):
    dataset = PathDataset(items, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    probs_list = []
    for images, _labels, _indices in tqdm(loader, desc="教师打分", ncols=90):
        images = images.to(device)
        probs = torch.softmax(model(images), dim=1)
        if use_tta:
            probs = probs + torch.softmax(
                model(torch.flip(images, dims=[3])), dim=1)
            probs = probs / 2.0
        probs_list.append(probs.cpu())
    return torch.cat(probs_list, dim=0)


def load_feature_flags(path: Path) -> dict[tuple[str, str], dict]:
    """读取 _review_train/flagged.csv：key=(类别, 文件名)。"""
    mapping: dict[tuple[str, str], dict] = {}
    if not path.exists():
        print(f"[特征] 未找到离群清单，跳过：{path}")
        return mapping
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            filename = Path(row["path"]).name
            mapping[(row["class"], filename)] = row
    print(f"[特征] 载入离群清单 {len(mapping)} 条：{path}")
    return mapping


def classify_action(confidence: float, agree: bool, threshold: float,
                    low_threshold: float) -> str:
    if agree:
        return "review" if confidence < low_threshold else "keep"
    if confidence >= threshold:
        return "remove"
    return "review"


def place_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_clean_dataset(data_dir: Path, clean_dir: Path, rows: list[dict],
                       class_names: list[str], force: bool) -> dict:
    if clean_dir.exists():
        if not force:
            raise SystemExit(
                f"[错误] {clean_dir} 已存在。加 --force 覆盖，或换 --clean-output。")
        shutil.rmtree(clean_dir)

    for split in ("train", "validation", "test"):
        (clean_dir / split).mkdir(parents=True, exist_ok=True)

    counts = {c: {"total": 0, "keep": 0, "remove": 0, "review": 0}
              for c in class_names}
    kept = 0
    for row in rows:
        cls = row["folder_label"]
        counts[cls]["total"] += 1
        counts[cls][row["action"]] += 1
        if row["action"] == "remove":
            continue
        src = data_dir / "train" / cls / row["filename"]
        dst = clean_dir / "train" / cls / row["filename"]
        place_file(src, dst)
        kept += 1

    for split in ("validation", "test"):
        for class_name in class_names:
            src_dir = data_dir / split / class_name
            if not src_dir.is_dir():
                continue
            dst_dir = clean_dir / split / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in src_dir.iterdir():
                if src.is_file() and src.suffix.lower() in IMAGE_EXTS:
                    place_file(src, dst_dir / src.name)

    summary = {
        "source": str(data_dir),
        "clean_output": str(clean_dir),
        "class_names": class_names,
        "counts": counts,
        "clean_train_total": kept,
        "validation_total": sum(
            1 for c in class_names
            for p in (data_dir / "validation" / c).glob("*")
            if p.suffix.lower() in IMAGE_EXTS),
        "test_total": sum(
            1 for c in class_names
            for p in (data_dir / "test" / c).glob("*")
            if p.suffix.lower() in IMAGE_EXTS),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (clean_dir / "dataset_info.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def write_csv(rows: list[dict], path: Path, only_suspicious: bool = False):
    columns = ["folder_label", "filename", "teacher_pred", "confidence",
               "second_pred", "second_confidence", "margin", "agree",
               "feature_cos", "feature_nearest", "feature_rank", "action"]
    selected = rows if not only_suspicious else [
        r for r in rows if r["action"] != "keep"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in selected:
            writer.writerow({k: row[k] for k in columns})
    print(f"[清单] {path}（{len(selected)} 行）")


def write_html(rows: list[dict], output_path: Path, class_names: list[str],
               data_dir: Path, strong_threshold: float,
               low_threshold: float, feature_threshold: float):
    groups = defaultdict(list)
    for row in rows:
        if row["action"] != "keep":
            groups[row["folder_label"]].append(row)

    style = """
    body{font-family:"Microsoft YaHei",Arial,sans-serif;margin:24px;background:#fafafa;color:#222}
    h1{margin-top:0} h2{margin-top:32px;border-left:5px solid #4c8bf5;padding-left:10px}
    .summary{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin-bottom:16px}
    .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px}
    figure{margin:0;background:#fff;border:1px solid #e0e0e0;border-radius:8px;padding:8px;overflow:hidden}
    img{width:100%;height:150px;object-fit:cover;border-radius:4px;background:#eee}
    figcaption{font-size:12px;line-height:1.5;margin-top:6px;word-break:break-all}
    .remove{color:#c62828;font-weight:bold} .review{color:#ef6c00;font-weight:bold}
    .tag{display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;color:#fff}
    .tag.remove{background:#c62828}.tag.review{background:#ef6c00}
    """
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>教师模型复核清单</title>",
        f"<style>{style}</style></head><body>",
        "<h1>教师模型复核清单</h1>",
        "<div class='summary'>",
        "<p>红色 = 教师高置信度反对（默认从清洗训练集移除）；"
        "橙色 = 教师不确定或一般反对（保留，建议人工复核）。</p>",
        f"<p>阈值：长石 {PER_CLASS_STRONG.get('长石', strong_threshold):.2f}，"
        f"其余类别 {strong_threshold:.2f}；低置信度阈值 {low_threshold:.2f}；"
        f"特征离群 cos&lt;{feature_threshold:.2f} 自动移除。</p>",
        "</div>",
    ]
    total = 0
    for class_name in class_names:
        items = groups.get(class_name, [])
        total += len(items)
        parts.append(f"<h2>{html.escape(class_name)}（{len(items)} 张待复核）</h2>")
        if not items:
            parts.append("<p>没有可疑图片。</p>")
            continue
        parts.append("<div class='grid'>")
        for row in items:
            relative = os.path.relpath(
                data_dir / "train" / class_name / row["filename"],
                output_path.parent)
            src = quote(Path(relative).as_posix(), safe="/")
            parts.append(
                "<figure>"
                f"<img loading='lazy' src='{src}' alt=''>"
                "<figcaption>"
                f"<span class='tag {row['action']}'>{row['action']}</span><br>"
                f"标签：{html.escape(class_name)}<br>"
                f"教师：{html.escape(row['teacher_pred'])} "
                f"{row['confidence']:.3f}<br>"
                + (f"特征：cos={row['feature_cos']:.3f}，"
                   f"最近={html.escape(str(row['feature_nearest']))}<br>"
                   if row.get("feature_cos") is not None else "")
                + f"文件：{html.escape(row['filename'])}"
                "</figcaption></figure>")
        parts.append("</div>")
    parts.append(f"<p>共 {total} 张待复核。</p></body></html>")
    output_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"[复核] {output_path}")


def main(argv=None):
    args = parse_args(argv)
    start = time.time()
    data_dir = resolve(args.data_dir)
    output_dir = resolve(args.output_dir)
    clean_dir = resolve(args.clean_output)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = (BASE_DIR / checkpoint).resolve()

    train_dir = data_dir / "train"
    if not train_dir.is_dir():
        raise SystemExit(f"[错误] 训练目录不存在：{train_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, transform, ckpt_tta = build_model(checkpoint, device)
    use_tta = bool(args.tta or ckpt_tta)
    print(f"[教师] 设备: {device}")

    items, meta = collect_items(train_dir, class_names)
    print(f"[数据] 训练图片 {len(items)} 张，开始打分……")
    probs = score(model, items, transform, args.batch_size, use_tta, device)
    top2 = torch.topk(probs, k=2, dim=1)

    feature_flags = load_feature_flags(resolve(args.feature_flags))

    rows = []
    action_counts = defaultdict(int)
    for i, (conf, pred) in enumerate(
            zip(top2.values[:, 0].tolist(), top2.indices[:, 0].tolist())):
        folder_label, filename = meta[i]
        teacher_pred = class_names[pred]
        second_index = int(top2.indices[i, 1])
        second_conf = float(top2.values[i, 1])
        threshold = PER_CLASS_STRONG.get(folder_label, args.strong_threshold)
        agree = teacher_pred == folder_label
        action = classify_action(float(conf), agree, threshold,
                                 args.low_threshold)

        flag = feature_flags.get((folder_label, filename))
        feature_cos = float(flag["cos_to_own"]) if flag else None
        feature_nearest = flag["nearest_class"] if flag else ""
        feature_rank = int(flag["rank_in_class"]) if flag else None
        if feature_cos is not None and action != "remove":
            if feature_cos < args.feature_threshold:
                action = "remove"
            elif action == "keep":
                action = "review"

        action_counts[action] += 1
        rows.append({
            "folder_label": folder_label,
            "filename": filename,
            "teacher_pred": teacher_pred,
            "confidence": round(float(conf), 6),
            "second_pred": class_names[second_index],
            "second_confidence": round(second_conf, 6),
            "margin": round(float(conf) - second_conf, 6),
            "agree": bool(agree),
            "feature_cos": (round(feature_cos, 6)
                            if feature_cos is not None else None),
            "feature_nearest": feature_nearest,
            "feature_rank": feature_rank,
            "action": action,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output_dir / "teacher_review.csv")
    write_csv(rows, output_dir / "teacher_review_suspicious.csv",
              only_suspicious=True)
    if not args.no_html:
        write_html(rows, output_dir / "index.html", class_names, data_dir,
                   args.strong_threshold, args.low_threshold,
                   args.feature_threshold)

    print("[统计] " + ", ".join(f"{k}={v}" for k, v in action_counts.items()))

    if not args.no_clean:
        summary = make_clean_dataset(data_dir, clean_dir, rows, class_names,
                                     args.force)
        summary["teacher_strong_threshold"] = args.strong_threshold
        summary["per_class_strong"] = PER_CLASS_STRONG
        summary["feature_threshold"] = args.feature_threshold
        summary["low_threshold"] = args.low_threshold
        (output_dir / "clean_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"[完成] 清洗数据：{clean_dir}")
        for class_name in class_names:
            c = summary["counts"][class_name]
            print(f"  {class_name}: 总 {c['total']}，保留 {c['keep']}，"
                  f"移除 {c['remove']}，待复核(保留) {c['review']}")
        print(f"  训练集：{summary['clean_train_total']} 张")

    print(f"[完成] 用时：{time.time() - start:.1f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
