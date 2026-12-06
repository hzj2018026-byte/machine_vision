# -*- coding: utf-8 -*-
"""把自定义图片数据集整理成 ResNet50_train.py 需要的目录结构。

支持两种源目录：
    1. 已划分：source/train/<类别>/... + source/test/<类别>/...
       （可选 source/validation/<类别>/；没有 validation 时从 train 分层切一部分）
    2. 未划分：source/<类别>/...
       （按 val_ratio / test_ratio 分层切分）

输出（默认 ore_data/）：
    train/<类别>/...       训练集
    validation/<类别>/...  验证集
    test/<类别>/...        测试集

另外会从测试集复制每类若干张到 ore_samples/，方便单张识别演示。
原数据集不会被修改：默认用硬链接（同一磁盘）或复制。

默认针对项目里的矿石数据：
    python prepare_custom_data.py

用法：
    python prepare_custom_data.py --source ../ore_images_filtered
    python prepare_custom_data.py --source D:/my_dataset --output my_data --val-ratio 0.15
    python prepare_custom_data.py --force
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="整理自定义图片数据集为 train/validation/test 目录结构")
    parser.add_argument("--source", default="../ore_images_filtered",
                        help="源数据目录，默认 ../ore_images_filtered")
    parser.add_argument("--output", default="ore_data",
                        help="输出目录，默认 ore_data")
    parser.add_argument("--samples-dir", default="ore_samples",
                        help="单张识别示例图目录，默认 ore_samples")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="从训练集切出的验证集比例，默认 0.15")
    parser.add_argument("--test-ratio", type=float, default=0.15,
                        help="源数据未划分时，每类切出的测试集比例，默认 0.15")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-class", type=int, default=3,
                        help="复制到示例目录的每类图片数，默认 3")
    parser.add_argument("--force", action="store_true",
                        help="忽略已有结果，重新生成")
    return parser.parse_args(argv)


def resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def find_split_dir(source: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        path = source / name
        if path.is_dir():
            return path
    return None


def list_images(class_dir: Path) -> list[Path]:
    if not class_dir.is_dir():
        return []
    return sorted(p for p in class_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:  # noqa: BLE001
        return False


def place_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)          # 同一磁盘：硬链接，不占额外空间
    except OSError:
        shutil.copy2(src, dst)     # 跨磁盘/权限不足：复制


def split_list(files: list[Path], ratios: tuple[float, ...],
               rng: random.Random) -> list[list[Path]]:
    """把列表随机分成 len(ratios) 份，每份至少 1 张（数量足够时）。"""
    files = files[:]
    rng.shuffle(files)
    n = len(files)
    if n < len(ratios):
        raise ValueError(f"图片数 {n} 少于要划分的份数 {len(ratios)}")

    counts = [max(1, round(n * ratio)) for ratio in ratios]
    # 让各份数量之和正好等于 n
    while sum(counts) > n:
        index = max(range(len(counts)), key=lambda i: counts[i])
        if counts[index] <= 1:
            break
        counts[index] -= 1
    while sum(counts) < n:
        counts[0] += 1

    parts: list[list[Path]] = []
    start = 0
    for count in counts:
        parts.append(files[start:start + count])
        start += count
    return parts


def main(argv=None):
    args = parse_args(argv)
    start = time.time()

    source = resolve(args.source)
    output = resolve(args.output)
    samples_dir = resolve(args.samples_dir)

    if not source.is_dir():
        raise SystemExit(f"[错误] 源数据目录不存在：{source}")

    train_dir = find_split_dir(source, ("train",))
    test_dir = find_split_dir(source, ("test",))
    val_dir = find_split_dir(source, ("validation", "val"))

    mode = "split"
    if train_dir is None:
        mode = "class_folders"
    elif test_dir is None:
        raise SystemExit(
            f"[错误] {source} 下有 train 但没有 test 目录。\n"
            f"请提供 test，或改用“每个类别一个文件夹”的源目录结构。")

    marker = output / ".prepared.json"
    expected_meta = {
        "source": str(source),
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "seed": args.seed,
    }
    if marker.exists() and not args.force:
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
        if all(meta.get(k) == v for k, v in expected_meta.items()):
            print(f"[数据] 已经整理过：{output}，跳过。加 --force 可重新生成。")
            _copy_samples(output / "test", samples_dir,
                          args.samples_per_class)
            return 0

    print(f"[数据] 源目录：{source}（{'train/test 已划分' if mode == 'split' else '按类别文件夹'}）")

    # 收集类别
    if mode == "split":
        class_names = sorted(d.name for d in train_dir.iterdir()
                             if d.is_dir() and list_images(d))
    else:
        class_names = sorted(d.name for d in source.iterdir()
                             if d.is_dir() and list_images(d))
    if not class_names:
        raise SystemExit(f"[错误] 在 {source} 下没有找到任何类别文件夹。")

    # 清理旧输出（只删除生成的三份 split，不动源数据）
    for split_name in ("train", "validation", "test"):
        split_dir = output / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)

    jobs: list[tuple[Path, Path]] = []
    counts: dict[str, dict[str, int]] = {
        "train": {}, "validation": {}, "test": {}}
    invalid = 0
    test_by_class: dict[str, list[Path]] = defaultdict(list)

    for class_index, class_name in enumerate(class_names):
        rng = random.Random(args.seed + class_index)

        if mode == "split":
            raw_train = list_images(train_dir / class_name)
            raw_test = list_images(test_dir / class_name)
            raw_val = (list_images(val_dir / class_name)
                       if val_dir is not None else [])
            train_files = _valid(raw_train)
            test_files = _valid(raw_test)
            val_files = _valid(raw_val) if val_dir is not None else None
            invalid += (len(raw_train) - len(train_files)
                        + len(raw_test) - len(test_files)
                        + len(raw_val) - (len(val_files) if val_files else 0))

            if not train_files or not test_files:
                raise SystemExit(
                    f"[错误] 类别“{class_name}”在 train 或 test 中没有可用图片。")

            if val_files is None or not val_files:
                train_files, val_files = _split_train_val(
                    train_files, args.val_ratio, rng)
        else:
            raw_files = list_images(source / class_name)
            valid_files = _valid(raw_files)
            invalid += len(raw_files) - len(valid_files)
            if len(valid_files) < 3:
                raise SystemExit(
                    f"[错误] 类别“{class_name}”可用图片不足 3 张。")
            train_files, val_files, test_files = split_list(
                valid_files, (1 - args.val_ratio - args.test_ratio,
                              args.val_ratio, args.test_ratio), rng)

        for split_name, files in (("train", train_files),
                                  ("validation", val_files),
                                  ("test", test_files)):
            counts[split_name][class_name] = len(files)
            for src in files:
                jobs.append((src, output / split_name / class_name / src.name))

        test_by_class[class_name] = test_files

    total_jobs = len(jobs)
    print(f"[数据] 类别数：{len(class_names)}；准备写入 {total_jobs} 张图片……")
    with tqdm(total=total_jobs, unit="img", desc="整理数据", ncols=90) as bar:
        for src, dst in jobs:
            place_file(src, dst)
            bar.update(1)

    _copy_samples_from_map(test_by_class, samples_dir, args.samples_per_class)

    totals = {split: sum(c.values()) for split, c in counts.items()}
    info = {
        "source": str(source),
        "output": str(output),
        "mode": mode,
        "class_names": class_names,
        "num_classes": len(class_names),
        "counts": counts,
        "totals": totals,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "invalid_images": invalid,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8")
    marker.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2),
                      encoding="utf-8")

    print(f"\n[完成] 输出目录：{output}")
    for split_name in ("train", "validation", "test"):
        detail = ", ".join(f"{k} {v}" for k, v in counts[split_name].items())
        print(f"  {split_name}: {totals[split_name]} 张（{detail}）")
    print(f"[完成] 示例图片：{samples_dir}")
    print(f"[完成] 用时：{time.time() - start:.1f} 秒")
    return 0


def _valid(files: list[Path]) -> list[Path]:
    good = []
    for path in files:
        if is_valid_image(path):
            good.append(path)
        else:
            print(f"[警告] 跳过损坏/无法读取的图片：{path}")
    return good


def _split_train_val(files: list[Path], val_ratio: float,
                     rng: random.Random) -> tuple[list[Path], list[Path]]:
    files = files[:]
    rng.shuffle(files)
    n = len(files)
    n_val = max(1, round(n * val_ratio)) if n > 1 else 0
    if n_val >= n:
        n_val = n - 1
    return files[n_val:], files[:n_val]


def _copy_samples(test_root: Path, samples_dir: Path,
                  samples_per_class: int) -> None:
    mapping: dict[str, list[Path]] = {}
    if not test_root.is_dir():
        return
    for class_dir in sorted(test_root.iterdir()):
        if class_dir.is_dir():
            mapping[class_dir.name] = list_images(class_dir)
    _copy_samples_from_map(mapping, samples_dir, samples_per_class)


def _copy_samples_from_map(mapping: dict[str, list[Path]], samples_dir: Path,
                           samples_per_class: int) -> None:
    if samples_per_class <= 0:
        return
    samples_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for class_name, files in mapping.items():
        for i, src in enumerate(files[:samples_per_class], start=1):
            dst = samples_dir / f"{class_name}_{i}{src.suffix.lower()}"
            shutil.copy2(src, dst)
            copied += 1
    print(f"[示例] 已复制 {copied} 张测试图片到 {samples_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
