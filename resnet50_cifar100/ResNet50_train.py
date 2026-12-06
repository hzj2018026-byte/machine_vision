# -*- coding: utf-8 -*-
"""ResNet50 模型训练（默认矿石 5 类，可切换 CIFAR-100）

对应实验指导书「3.2 步骤2：模型训练」，流程：
    1. 导入依赖、设置参数（数据路径、图片尺寸、batch、epoch、学习率等）；
    2. ImageDataGenerator 实时数据增强 + flow_from_directory 生成 batch；
    3. 构建 ResNet50，可选加载 ImageNet 预训练权重；
    4. compile：交叉熵损失 + Adam + 准确率；
    5. ModelCheckpoint 每个 epoch 保存最佳权重，TensorBoard 记录训练过程；
    6. fit 训练、evaluate 评估测试集；
    7. 保存最终权重、类别映射、模型配置和训练曲线。

默认使用矿石 5 类数据（prepare_custom_data.py 生成的 ore_data/，224×224）：
    python prepare_custom_data.py
    python ResNet50_train.py                    # 直接训练矿石数据
    python ResNet50_train.py --epochs 30        # 调参

切回 CIFAR-100（32×32，100 类）：
    python prepare_data.py
    python ResNet50_train.py --data-dir keras --weights-dir weights \
        --log-dir logs --run-name resnet50_cifar100 --input-size 32 \
        --history-plot training_history.png

冒烟测试（只跑 3 个 step）：
    python ResNet50_train.py --epochs 1 --max-steps 3 --eval-steps 5

说明：Keras 2.10 仍保留 fit_generator（已弃用），这里按新版推荐使用 fit。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")  # 无窗口环境也能保存训练曲线
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# 必须在导入 tensorflow 之前补充 GPU 运行库的 DLL 搜索路径
from gpu_env import setup_gpu_dll_paths
setup_gpu_dll_paths()

from tensorflow import keras
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.callbacks import (CSVLogger, EarlyStopping,
                                        ModelCheckpoint, ReduceLROnPlateau,
                                        TensorBoard)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from models.ResNet50 import ResNet50, load_imagenet_weights

# 训练曲线里的中文显示（Windows 优先使用微软雅黑）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="使用 ResNet50 训练图片分类模型")

    # 数据与输出（默认矿石 5 类；CIFAR-100 见文件顶部说明）
    parser.add_argument("--data-dir", default="ore_data",
                        help="数据集目录，默认 ore_data/（矿石 5 类）；"
                             "CIFAR-100 用 keras/")
    parser.add_argument("--run-name", default="resnet50_ore",
                        help="权重/模型文件名前缀，默认 resnet50_ore")
    parser.add_argument("--weights-dir", default="weights_ore",
                        help="权重/类别映射保存目录，默认 weights_ore/")
    parser.add_argument("--log-dir", default="logs_ore",
                        help="TensorBoard 日志目录，默认 logs_ore/")
    parser.add_argument("--history-plot", default="training_history_ore.png",
                        help="训练曲线图片路径，默认 training_history_ore.png")

    # 训练超参数
    parser.add_argument("--epochs", type=int, default=30,
                        help="训练轮数，默认 30（早停会自动提前结束）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--input-size", type=int, default=224,
                        help="输入图片边长，矿石数据默认 224；CIFAR-100 用 32")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Adam 初始学习率，默认 0.0003")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true",
                        help="关闭训练数据增强（只做归一化/预处理）")

    # 权重初始化
    parser.add_argument("--weights", default="imagenet",
                        help="imagenet（默认，自动加载 ImageNet 预训练权重）、"
                             "none（随机初始化）或本地 .h5 权重路径")
    parser.add_argument("--preprocess", default="auto",
                        choices=["auto", "imagenet", "rescale"],
                        help="预处理方式：auto 时使用预训练权重则 mean-std 预处理，"
                             "否则 1/255 归一化")
    parser.add_argument("--strict-weights", action="store_true",
                        help="预训练权重加载失败时直接报错（默认回退随机初始化）")

    # 调试用：限制每轮/评估的 step 数
    parser.add_argument("--max-steps", type=int, default=0,
                        help="每轮训练 step 数（0=完整训练集），用于快速冒烟测试")
    parser.add_argument("--val-steps", type=int, default=0,
                        help="每轮验证 step 数（0=完整验证集）")
    parser.add_argument("--eval-steps", type=int, default=0,
                        help="测试集评估 step 数（0=完整测试集）")
    parser.add_argument("--no-top5", action="store_true",
                        help="跳过测试集 Top-5 准确率计算")
    parser.add_argument("--reduce-lr", dest="reduce_lr",
                        action="store_true", default=True,
                        help="验证集 loss 停滞时自动降低学习率（默认开启）")
    parser.add_argument("--no-reduce-lr", dest="reduce_lr",
                        action="store_false", help="关闭学习率衰减")
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="交叉熵标签平滑，默认 0.1；设为 0 关闭")
    parser.add_argument("--early-stopping-patience", type=int, default=4,
                        help="验证集准确率连续多少轮不提升就停止并恢复最佳权重；"
                             "0 表示关闭，默认 4")
    parser.add_argument("--class-weight", dest="class_weight",
                        action="store_true", default=True,
                        help="按类别频率给损失加权，缓解长石等小类别（默认开启）")
    parser.add_argument("--no-class-weight", dest="class_weight",
                        action="store_false", help="关闭类别权重")
    return parser.parse_args(argv)


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)


def log_environment() -> None:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    gpu_desc = ", ".join(g.name for g in gpus) if gpus else "无（使用 CPU）"
    print(f"[环境] TensorFlow {tf.__version__} / Keras {keras.__version__}")
    print(f"[环境] GPU: {gpu_desc}")


def build_generators(data_dir: Path, input_size: int, batch_size: int,
                     preprocess_mode: str, augment: bool, seed: int):
    """用 ImageDataGenerator + flow_from_directory 构造三个数据生成器。"""
    if preprocess_mode == "imagenet":
        preprocessing_fn = preprocess_input
        rescale = None
    else:
        preprocessing_fn = None
        rescale = 1.0 / 255.0

    train_kwargs = {
        "rescale": rescale,
        "preprocessing_function": preprocessing_fn,
    }
    if augment:
        train_kwargs.update({
            "rotation_range": 15,
            "width_shift_range": 0.1,
            "height_shift_range": 0.1,
            "zoom_range": 0.1,
            "horizontal_flip": True,
            "fill_mode": "nearest",
        })

    train_datagen = ImageDataGenerator(**train_kwargs)
    eval_datagen = ImageDataGenerator(
        rescale=rescale, preprocessing_function=preprocessing_fn)

    common = dict(
        target_size=(input_size, input_size),
        batch_size=batch_size,
        class_mode="categorical",
        color_mode="rgb",
        interpolation="bilinear",
    )

    train_gen = train_datagen.flow_from_directory(
        str(data_dir / "train"), shuffle=True, seed=seed, **common)
    val_gen = eval_datagen.flow_from_directory(
        str(data_dir / "validation"), shuffle=False, **common)
    test_gen = eval_datagen.flow_from_directory(
        str(data_dir / "test"), shuffle=False, **common)

    if train_gen.class_indices != val_gen.class_indices or \
            train_gen.class_indices != test_gen.class_indices:
        raise SystemExit("[错误] train/validation/test 的类别文件夹不一致，"
                         "请重新运行 prepare_data.py --force")
    return train_gen, val_gen, test_gen


def plot_history(history, output_path: Path) -> None:
    hist = history.history
    epochs = range(1, len(hist.get("loss", [])) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, hist.get("loss", []), "o-", label="训练损失")
    axes[0].plot(epochs, hist.get("val_loss", []), "s-", label="验证损失")
    axes[0].set_title("损失曲线")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Crossentropy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, hist.get("accuracy", []), "o-", label="训练准确率")
    axes[1].plot(epochs, hist.get("val_accuracy", []), "s-", label="验证准确率")
    axes[1].set_title("准确率曲线")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] 训练曲线：{output_path}")


def main(argv=None):
    args = parse_args(argv)
    start_time = time.time()

    data_dir = (BASE_DIR / args.data_dir).resolve()
    weights_dir = (BASE_DIR / args.weights_dir).resolve()
    log_dir = (BASE_DIR / args.log_dir).resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation", "test"):
        split_dir = data_dir / split
        if not split_dir.is_dir() or not any(split_dir.iterdir()):
            raise SystemExit(
                f"[错误] 缺少数据集目录：{split_dir}\n"
                f"矿石数据请先运行：python prepare_custom_data.py\n"
                f"CIFAR-100 请先运行：python prepare_data.py")

    log_environment()
    setup_seed(args.seed)

    # ---------- 1. 预训练权重（可选） ----------
    base_model = None
    weights_arg = args.weights.strip()
    if weights_arg.lower() == "imagenet":
        print("[权重] 准备 ImageNet ResNet50 预训练权重（首次运行会下载约 91 MB）……")
        try:
            base_model = keras.applications.ResNet50(
                weights="imagenet", include_top=False, input_shape=(224, 224, 3))
            print("[权重] ImageNet 预训练权重就绪。")
        except Exception as exc:  # noqa: BLE001
            if args.strict_weights:
                raise
            print(f"[警告] ImageNet 预训练权重加载失败：{exc}")
            print("[警告] 将回退为随机初始化训练。可加 --strict-weights 强制报错。")

    # ---------- 2. 预处理方式 ----------
    if args.preprocess != "auto":
        preprocess_mode = args.preprocess
    else:
        preprocess_mode = "imagenet" if base_model is not None else "rescale"
    print(f"[数据] 预处理方式：{preprocess_mode}"
          f"（{'ImageNet mean-std / BGR' if preprocess_mode == 'imagenet' else '1/255 归一化'}）")

    # ---------- 3. 数据生成器 ----------
    print(f"[数据] 读取：{data_dir}")
    train_gen, val_gen, test_gen = build_generators(
        data_dir=data_dir,
        input_size=args.input_size,
        batch_size=args.batch_size,
        preprocess_mode=preprocess_mode,
        augment=not args.no_augment,
        seed=args.seed,
    )
    num_classes = len(train_gen.class_indices)
    print(f"[数据] 类别数：{num_classes}；训练样本：{train_gen.samples}；"
          f"验证样本：{val_gen.samples}；测试样本：{test_gen.samples}")
    if num_classes != 100:
        print(f"[提示] 当前类别数为 {num_classes}"
              f"（CIFAR-100 为 100 类，自定义数据集可忽略）。")

    class_indices_path = weights_dir / "class_indices.json"
    class_indices_path.write_text(
        json.dumps(train_gen.class_indices, ensure_ascii=False, indent=2,
                   sort_keys=True), encoding="utf-8")
    print(f"[保存] 类别映射：{class_indices_path}")

    class_weight = None
    if args.class_weight:
        counts = np.bincount(train_gen.classes,
                             minlength=num_classes).astype(np.float64)
        weights = counts.sum() / (num_classes * np.maximum(counts, 1))
        class_weight = {i: float(w) for i, w in enumerate(weights)}
        index_to_name = {v: k for k, v in train_gen.class_indices.items()}
        print("[数据] 类别权重：" + ", ".join(
            f"{index_to_name.get(i, i)}={w:.2f}"
            for i, w in enumerate(weights)))

    # ---------- 4. 构建模型 ----------
    print(f"[模型] 构建 ResNet50，输入 {args.input_size}×{args.input_size}×3，"
          f"输出 {num_classes} 类……")
    model = ResNet50(input_shape=(args.input_size, args.input_size, 3),
                     classes=num_classes, weights=None)

    if base_model is not None:
        load_imagenet_weights(model, base_model=base_model)
    elif weights_arg.lower() != "imagenet" and weights_arg.lower() != "none":
        local_weights = Path(weights_arg)
        if not local_weights.is_absolute():
            local_weights = (BASE_DIR / local_weights).resolve()
        if not local_weights.exists():
            raise SystemExit(f"[错误] 权重文件不存在：{local_weights}")
        print(f"[权重] 通过 load_weights 加载：{local_weights}")
        model.load_weights(str(local_weights), by_name=True, skip_mismatch=True)

    # ---------- 5. compile ----------
    loss = keras.losses.CategoricalCrossentropy(
        label_smoothing=args.label_smoothing)
    model.compile(
        optimizer=Adam(learning_rate=args.lr),
        loss=loss,
        metrics=["accuracy"],
    )
    print(f"[模型] 参数量：{model.count_params():,}；"
          f"label_smoothing={args.label_smoothing}")

    # ---------- 6. 回调 ----------
    best_path = weights_dir / f"{args.run_name}_best.h5"
    final_path = weights_dir / f"{args.run_name}_final.h5"
    callbacks = [
        ModelCheckpoint(
            filepath=str(best_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        TensorBoard(log_dir=str(log_dir), write_graph=True,
                    histogram_freq=0, update_freq="epoch"),
        CSVLogger(filename=str(weights_dir / "training_log.csv"), append=False),
    ]
    if args.reduce_lr:
        callbacks.append(ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3,
            min_lr=1e-6, verbose=1))
    if args.early_stopping_patience > 0:
        callbacks.append(EarlyStopping(
            monitor="val_accuracy", mode="max",
            patience=args.early_stopping_patience,
            restore_best_weights=True, verbose=1))

    steps_per_epoch = args.max_steps if args.max_steps > 0 else None
    validation_steps = args.val_steps if args.val_steps > 0 else None

    # ---------- 7. 训练 ----------
    print(f"\n[训练] epochs={args.epochs}  batch={args.batch_size}  "
          f"lr={args.lr}  训练 step/轮={steps_per_epoch or len(train_gen)}")
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    # ---------- 8. 测试集评估 ----------
    # 最后几轮可能过拟合，统一用验证集最佳权重评估/保存，避免“越训越低”
    if best_path.exists():
        print("\n[评估] 加载验证集最佳权重用于测试……")
        try:
            model.load_weights(str(best_path))
        except Exception as exc:  # noqa: BLE001
            print(f"[警告] 最佳权重加载失败，继续使用当前权重：{exc}")

    print("\n[评估] 在测试集上评估……")
    eval_steps = args.eval_steps if args.eval_steps > 0 else None
    test_loss, test_acc = model.evaluate(test_gen, steps=eval_steps, verbose=1)

    top5_acc = None
    if not args.no_top5:
        print("[评估] 计算 Top-5 准确率……")
        test_gen.reset()
        pred_steps = args.eval_steps if args.eval_steps > 0 else len(test_gen)
        preds = model.predict(test_gen, steps=pred_steps, verbose=1)
        true_labels = test_gen.classes[:len(preds)]
        top1 = float(np.mean(np.argmax(preds, axis=1) == true_labels))
        top5_hits = 0
        for i, row in enumerate(preds):
            if true_labels[i] in np.argsort(row)[-5:]:
                top5_hits += 1
        top5_acc = top5_hits / len(preds)
        print(f"[评估] 重新计算的 Top-1 准确率：{top1:.4f}；"
              f"Top-5 准确率：{top5_acc:.4f}")

    elapsed = time.time() - start_time
    hours, rem = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"\n[完成] 测试集 loss={test_loss:.4f}  accuracy={test_acc:.4f}")
    if top5_acc is not None:
        print(f"[完成] 测试集 Top-5 accuracy={top5_acc:.4f}")
    print(f"[完成] 训练总耗时：{hours} 小时 {minutes} 分 {seconds} 秒")

    # ---------- 9. 保存模型 ----------
    model.save_weights(str(final_path))
    print(f"[保存] 最终权重：{final_path}")
    if best_path.exists():
        print(f"[保存] 最佳权重：{best_path}")

    model_json_path = weights_dir / f"{args.run_name}_model.json"
    model_json_path.write_text(model.to_json(), encoding="utf-8")
    print(f"[保存] 模型结构：{model_json_path}")

    # 指导书要求“使用 save 保存模型”，这里额外保存完整 h5 模型（含结构+权重）
    full_model_path = weights_dir / f"{args.run_name}_model.h5"
    try:
        model.save(str(full_model_path), include_optimizer=False)
        print(f"[保存] 完整模型：{full_model_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 完整 h5 模型保存失败（权重已保存）：{exc}")

    config = {
        "architecture": "ResNet50",
        "run_name": args.run_name,
        "input_size": [args.input_size, args.input_size],
        "classes": num_classes,
        "preprocessing": preprocess_mode,
        "class_indices": train_gen.class_indices,
        "weights": str(final_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "best_weights": str(best_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "augmentation": not args.no_augment,
            "pretrained": base_model is not None,
            "max_steps": args.max_steps,
            "label_smoothing": args.label_smoothing,
            "class_weight": bool(args.class_weight),
            "early_stopping_patience": args.early_stopping_patience,
            "reduce_lr": bool(args.reduce_lr),
        },
        "metrics": {
            "test_loss": float(test_loss),
            "test_accuracy": float(test_acc),
            "test_top5_accuracy": (float(top5_acc)
                                   if top5_acc is not None else None),
        },
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    config_path = weights_dir / "model_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"[保存] 模型配置：{config_path}")

    plot_history(history, (BASE_DIR / args.history_plot).resolve())

    print("\n下一步，识别示例图片：")
    print("    python ResNet50_test.py test/ --top-k 5")
    print("查看 TensorBoard：")
    print("    tensorboard --logdir logs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
