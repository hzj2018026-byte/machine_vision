# -*- coding: utf-8 -*-
"""CIFAR-100 数据准备：下载原始数据 → 按指导书划分 → 导出为图片文件夹。

指导书 2.4 节的划分方式：
    训练集：每类 450 张（共 45000 张）
    验证集：每类  50 张（共  5000 张）
    测试集：每类 100 张（共 10000 张）

导出后的目录（flow_from_directory 需要“一个类别一个文件夹”）：
    keras/
      train/<类别名>/       450 张/类
      validation/<类别名>/   50 张/类
      test/<类别名>/        100 张/类
    test/                   每类若干张示例图片，供 ResNet50_test.py 直接识别

用法：
    python prepare_data.py
    python prepare_data.py --force          # 重新下载/重新导出
    python prepare_data.py --max-per-class 10   # 每类只取少量，快速调试
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent

CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
# 官方 tar.gz 的大小；用于判断下载是否完整
CIFAR100_SIZE = 169001437
ARCHIVE_NAME = "cifar-100-python.tar.gz"
EXTRACTED_DIR = "cifar-100-python"

SPLIT_TRAIN = 450
SPLIT_VAL = 50
SPLIT_TEST = 100
IMAGE_SIZE = 32


def _human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f}{unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f}TB"


def download_archive(download_dir: Path, force: bool = False) -> Path:
    """下载 CIFAR-100 的 Python 版本压缩包，返回本地路径。"""
    download_dir.mkdir(parents=True, exist_ok=True)
    archive = download_dir / ARCHIVE_NAME

    if archive.exists() and not force:
        if archive.stat().st_size == CIFAR100_SIZE:
            print(f"[下载] 已存在完整压缩包：{archive} "
                  f"（{_human_size(archive.stat().st_size)}），跳过下载。")
            return archive
        print(f"[下载] 现有压缩包大小异常（{archive.stat().st_size} 字节），重新下载。")
        archive.unlink()

    print(f"[下载] {CIFAR100_URL}")
    print("[下载] 压缩包约 161 MB，首次运行请耐心等待……")

    tmp = archive.with_suffix(archive.suffix + ".part")
    try:
        req = urllib.request.Request(
            CIFAR100_URL, headers={"User-Agent": "Mozilla/5.0 (cifar100-prep)"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0)) or CIFAR100_SIZE
            with tqdm(total=total, unit="B", unit_scale=True, desc="下载",
                      ncols=90) as bar:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    bar.update(len(chunk))
    except Exception as exc:  # noqa: BLE001
        if tmp.exists():
            tmp.unlink()
        raise SystemExit(
            f"\n[错误] 下载失败：{exc}\n"
            f"请手动下载 {CIFAR100_URL}\n"
            f"并放到：{archive}\n再重新运行本脚本。"
        ) from exc

    if tmp.stat().st_size != CIFAR100_SIZE:
        print(f"[警告] 下载得到 {tmp.stat().st_size} 字节，与官方大小 "
              f"{CIFAR100_SIZE} 不一致，仍尝试继续。")
    tmp.replace(archive)
    print(f"[下载] 完成：{archive}（{_human_size(archive.stat().st_size)}）")
    return archive


def extract_archive(archive: Path, download_dir: Path, force: bool = False) -> Path:
    """解压 cifar-100-python.tar.gz，返回解压后的目录。"""
    extracted = download_dir / EXTRACTED_DIR
    marker = extracted / "train"
    if marker.exists() and not force:
        print(f"[解压] 已存在：{extracted}，跳过。")
        return extracted

    print(f"[解压] {archive} -> {download_dir}")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            # 安全校验：只允许解压到 cifar-100-python/ 下
            if not (member.name == EXTRACTED_DIR or
                    member.name.startswith(EXTRACTED_DIR + "/")):
                raise SystemExit(f"[错误] 压缩包中存在异常路径：{member.name}")
            if member.issym() or member.islnk():
                raise SystemExit(f"[错误] 压缩包中存在链接文件：{member.name}")
        tar.extractall(download_dir)

    if not marker.exists():
        raise SystemExit(f"[错误] 解压后未找到 {marker}")
    print(f"[解压] 完成：{extracted}")
    return extracted


def load_split(cifar_dir: Path, split: str):
    """读取 train/test 的 pickle 文件。"""
    path = cifar_dir / split
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="bytes")
    return data[b"data"], data[b"fine_labels"], [n.decode("utf-8")
                                                  for n in data[b"filenames"]]


def load_class_names(cifar_dir: Path) -> list[str]:
    with open(cifar_dir / "meta", "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    return [n.decode("utf-8") for n in meta[b"fine_label_names"]]


def save_png(flat_image, path: Path) -> None:
    """CIFAR 的 3072 维向量 -> 32×32 RGB PNG。"""
    import numpy as np

    # CIFAR 存储顺序是 [R(1024), G(1024), B(1024)]，先 reshape 成 (3,32,32)
    # 再转成 PIL 需要的 (32,32,3)
    image = np.asarray(flat_image, dtype=np.uint8).reshape(
        3, IMAGE_SIZE, IMAGE_SIZE).transpose(1, 2, 0)
    Image.fromarray(image, mode="RGB").save(path, format="PNG", compress_level=1)


def prepare(args) -> None:
    start = time.time()
    base = Path(args.base_dir).resolve() if args.base_dir else BASE_DIR
    data_root = Path(args.data_dir).resolve() if args.data_dir else base / "keras"
    download_dir = (Path(args.download_dir).resolve()
                    if args.download_dir else base / "downloads")
    test_dir = Path(args.test_dir).resolve() if args.test_dir else base / "test"

    archive = download_archive(download_dir, force=args.force)
    cifar_dir = extract_archive(archive, download_dir, force=args.force)

    class_names = load_class_names(cifar_dir)
    print(f"[数据] 共 {len(class_names)} 个类别。")

    train_data, train_labels, train_names = load_split(cifar_dir, "train")
    test_data, test_labels, test_names = load_split(cifar_dir, "test")

    # 每类索引（保持原始顺序）
    train_by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(train_labels):
        train_by_class[int(label)].append(idx)
    test_by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(test_labels):
        test_by_class[int(label)].append(idx)

    lim = int(args.max_per_class or 0)
    n_train = min(SPLIT_TRAIN, lim) if lim else SPLIT_TRAIN
    n_val = min(SPLIT_VAL, max(1, lim // 9)) if lim else SPLIT_VAL
    n_test = min(SPLIT_TEST, lim) if lim else SPLIT_TEST

    marker = data_root / ".prepared.json"
    expected = {
        "num_classes": len(class_names),
        "train_per_class": n_train,
        "val_per_class": n_val,
        "test_per_class": n_test,
    }
    if marker.exists() and not args.force:
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
        if all(meta.get(k) == v for k, v in expected.items()):
            print(f"[数据] 已按当前配置导出过：{data_root}，跳过图片导出。")
            print("[数据] 如需重新导出，请加 --force。")
            _copy_test_samples(test_dir, data_root, class_names, n_test,
                               args.samples_per_class, args.force)
            _write_dataset_info(data_root, class_names, n_train, n_val, n_test,
                                train_names, test_names, args)
            return

    # 重新导出前先清空旧目录，避免上一次配置/半途失败留下的图片干扰计数
    for split in ("train", "validation", "test"):
        split_dir = data_root / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    print(f"[导出] 训练集：每类 {n_train} 张；验证集：每类 {n_val} 张；"
          f"测试集：每类 {n_test} 张。")

    total = len(class_names) * (n_train + n_val + n_test)
    with tqdm(total=total, unit="img", desc="导出图片", ncols=90) as bar:
        for class_id, class_name in enumerate(class_names):
            indices = train_by_class[class_id]
            # 前 450 张训练，后 50 张验证
            for pos, idx in enumerate(indices[:n_train]):
                out_dir = data_root / "train" / class_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_png(train_data[idx], out_dir / train_names[idx])
                bar.update(1)

            for idx in indices[n_train:n_train + n_val]:
                out_dir = data_root / "validation" / class_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_png(train_data[idx], out_dir / train_names[idx])
                bar.update(1)

            test_indices = test_by_class[class_id]
            for idx in test_indices[:n_test]:
                out_dir = data_root / "test" / class_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_png(test_data[idx], out_dir / test_names[idx])
                bar.update(1)

    _copy_test_samples(test_dir, data_root, class_names, n_test,
                       args.samples_per_class, args.force)
    _write_dataset_info(data_root, class_names, n_train, n_val, n_test,
                        train_names, test_names, args)

    marker.write_text(json.dumps({
        **expected,
        "source": CIFAR100_URL,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[完成] 数据目录：{data_root}")
    print(f"[完成] 训练集：{data_root / 'train'}")
    print(f"[完成] 验证集：{data_root / 'validation'}")
    print(f"[完成] 测试集：{data_root / 'test'}")
    print(f"[完成] 示例图片：{test_dir}（可直接用于 ResNet50_test.py）")
    print(f"[完成] 用时：{time.time() - start:.1f} 秒")


def _copy_test_samples(test_dir: Path, data_root: Path, class_names: list[str],
                       n_test: int, samples_per_class: int, force: bool) -> None:
    """从测试集复制每类若干张图片到 test/，方便命令行识别演示。"""
    if samples_per_class <= 0:
        return
    test_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for class_name in class_names:
        class_dir = data_root / "test" / class_name
        if not class_dir.is_dir():
            continue
        images = sorted(class_dir.glob("*.png"))[:samples_per_class]
        for src in images:
            dst = test_dir / src.name
            if force or not dst.exists():
                shutil.copy2(src, dst)
                copied += 1
    print(f"[示例] 已复制 {copied} 张测试图片到 {test_dir}")


def _write_dataset_info(data_root: Path, class_names: list[str],
                        n_train: int, n_val: int, n_test: int,
                        train_names: list[str], test_names: list[str],
                        args) -> None:
    info = {
        "source": CIFAR100_URL,
        "num_classes": len(class_names),
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "train_per_class": n_train,
        "validation_per_class": n_val,
        "test_per_class": n_test,
        "train_total": len(class_names) * n_train,
        "validation_total": len(class_names) * n_val,
        "test_total": len(class_names) * n_test,
        "class_names": class_names,
        "original_train_files": len(train_names),
        "original_test_files": len(test_names),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (data_root / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (data_root / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="下载并准备 CIFAR-100 数据集（导出为 ImageDataGenerator 目录结构）")
    parser.add_argument("--base-dir", default=None,
                        help="项目根目录，默认取本脚本所在目录")
    parser.add_argument("--data-dir", default=None,
                        help="导出的数据集目录，默认 <项目>/keras")
    parser.add_argument("--download-dir", default=None,
                        help="压缩包/解压目录，默认 <项目>/downloads")
    parser.add_argument("--test-dir", default=None,
                        help="示例测试图片目录，默认 <项目>/test")
    parser.add_argument("--samples-per-class", type=int, default=3,
                        help="复制到 test/ 的每类示例图片数，默认 3")
    parser.add_argument("--max-per-class", type=int, default=0,
                        help="每类最多导出多少张（0=按指导书全量：450/50/100）")
    parser.add_argument("--force", action="store_true",
                        help="强制重新下载、解压和导出")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(prepare(parse_args()))
