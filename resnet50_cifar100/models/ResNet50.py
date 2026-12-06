# -*- coding: utf-8 -*-
"""ResNet50 网络模型（Keras / TensorFlow 实现）

对应实验指导书「3.2 步骤1 构建 ResNet50 模型」。

实现要点：
    1. identity_block：1×1 → 3×3 → 1×1 卷积，shortcut 直接相加；
    2. Conv_Block：1×1 → 3×3 → 1×1 卷积，shortcut 上加 1×1 卷积（stride=s）；
    3. ResNet50：conv1 主干 + conv2.x(3) / conv3.x(4) / conv4.x(6) / conv5.x(3)
       四个残差阶段 + 全局平均池化 + 全连接分类层。

层命名刻意与 keras.applications.ResNet50 保持一致（conv2_block1_1_conv 等），
这样 load_imagenet_weights() 可以按层名把 ImageNet 预训练权重复制进来。

单独运行本文件可检查网络结构：
    python models/ResNet50.py
预期输入 (224, 224, 3)，输出 (None, 1000)。
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras
from tensorflow.keras import layers

# 与 keras.applications.ResNet50 保持一致的 BatchNormalization 参数
BN_EPSILON = 1.001e-5
BN_AXIS = 3  # channels_last


def identity_block(X, f, filters, stage, block):
    """Identity Block（残差块，输入输出维度相同，shortcut 不卷积）。

    参数
    ----
    X        : 输入张量
    f        : 中间 3×3 卷积的卷积核尺寸
    filters  : [F1, F2, F3]，三个卷积的输出通道数
    stage    : 阶段编号（2/3/4/5），用于命名
    block    : 阶段内块编号，用于命名
    """
    F1, F2, F3 = filters
    prefix = f"conv{stage}_block{block}"

    X_shortcut = X

    # 1×1 卷积
    X = layers.Conv2D(F1, (1, 1), strides=(1, 1), padding="valid",
                      name=f"{prefix}_1_conv")(X)
    X = layers.BatchNormalization(axis=BN_AXIS, epsilon=BN_EPSILON,
                                  name=f"{prefix}_1_bn")(X)
    X = layers.Activation("relu", name=f"{prefix}_1_relu")(X)

    # 3×3 卷积
    X = layers.Conv2D(F2, (f, f), strides=(1, 1), padding="same",
                      name=f"{prefix}_2_conv")(X)
    X = layers.BatchNormalization(axis=BN_AXIS, epsilon=BN_EPSILON,
                                  name=f"{prefix}_2_bn")(X)
    X = layers.Activation("relu", name=f"{prefix}_2_relu")(X)

    # 1×1 卷积
    X = layers.Conv2D(F3, (1, 1), strides=(1, 1), padding="valid",
                      name=f"{prefix}_3_conv")(X)
    X = layers.BatchNormalization(axis=BN_AXIS, epsilon=BN_EPSILON,
                                  name=f"{prefix}_3_bn")(X)

    # 加法操作（shortcut）
    X = layers.Add(name=f"{prefix}_add")([X, X_shortcut])
    X = layers.Activation("relu", name=f"{prefix}_out")(X)
    return X


def Conv_Block(X, f, filters, stage, block, s=2):
    """Conv Block（投影残差块，shortcut 上带 1×1 卷积，用于改变尺寸/通道）。

    参数
    ----
    s        : 步长，shortcut 与主分支第一个 1×1 卷积使用同样的步长
    """
    F1, F2, F3 = filters
    prefix = f"conv{stage}_block{block}"

    X_shortcut = X

    # 主分支：1×1（stride=s）→ 3×3 → 1×1
    X = layers.Conv2D(F1, (1, 1), strides=(s, s), padding="valid",
                      name=f"{prefix}_1_conv")(X)
    X = layers.BatchNormalization(axis=BN_AXIS, epsilon=BN_EPSILON,
                                  name=f"{prefix}_1_bn")(X)
    X = layers.Activation("relu", name=f"{prefix}_1_relu")(X)

    X = layers.Conv2D(F2, (f, f), strides=(1, 1), padding="same",
                      name=f"{prefix}_2_conv")(X)
    X = layers.BatchNormalization(axis=BN_AXIS, epsilon=BN_EPSILON,
                                  name=f"{prefix}_2_bn")(X)
    X = layers.Activation("relu", name=f"{prefix}_2_relu")(X)

    X = layers.Conv2D(F3, (1, 1), strides=(1, 1), padding="valid",
                      name=f"{prefix}_3_conv")(X)
    X = layers.BatchNormalization(axis=BN_AXIS, epsilon=BN_EPSILON,
                                  name=f"{prefix}_3_bn")(X)

    # shortcut：1×1 卷积 + BN
    X_shortcut = layers.Conv2D(F3, (1, 1), strides=(s, s), padding="valid",
                               name=f"{prefix}_0_conv")(X_shortcut)
    X_shortcut = layers.BatchNormalization(axis=BN_AXIS, epsilon=BN_EPSILON,
                                           name=f"{prefix}_0_bn")(X_shortcut)

    X = layers.Add(name=f"{prefix}_add")([X, X_shortcut])
    X = layers.Activation("relu", name=f"{prefix}_out")(X)
    return X


def _stack(X, filters, blocks, stage, first_stride=2):
    """构建一个残差阶段：第 1 个块是 Conv_Block，其余是 Identity Block。"""
    X = Conv_Block(X, 3, filters, stage=stage, block=1, s=first_stride)
    for block in range(2, blocks + 1):
        X = identity_block(X, 3, filters, stage=stage, block=block)
    return X


def ResNet50(input_shape=(224, 224, 3), classes=1000, include_top=True,
             weights=None):
    """构建 ResNet50 网络。

    参数
    ----
    input_shape : 输入尺寸，默认 (224, 224, 3)；CIFAR-100 训练时使用 (32, 32, 3)
    classes     : 分类数，默认 1000；CIFAR-100 为 100
    include_top : 是否包含全局平均池化 + 全连接分类层
    weights     : None / "imagenet"（从 keras.applications 复制 ImageNet 权重）
    """
    img_input = layers.Input(shape=input_shape, name="input_1")

    # conv1：7×7 卷积 stride 2 → BN → ReLU → 3×3 最大池化 stride 2
    X = layers.ZeroPadding2D(padding=((3, 3), (3, 3)), name="conv1_pad")(img_input)
    X = layers.Conv2D(64, 7, strides=2, name="conv1_conv")(X)
    X = layers.BatchNormalization(axis=BN_AXIS, epsilon=BN_EPSILON,
                                  name="conv1_bn")(X)
    X = layers.Activation("relu", name="conv1_relu")(X)
    X = layers.ZeroPadding2D(padding=((1, 1), (1, 1)), name="pool1_pad")(X)
    X = layers.MaxPooling2D(3, strides=2, name="pool1_pool")(X)

    # conv2.x：3 个残差块。conv1 已经下采样两次，因此 conv2 第一个块 stride=1
    X = _stack(X, [64, 64, 256], blocks=3, stage=2, first_stride=1)
    # conv3.x：4 个残差块
    X = _stack(X, [128, 128, 512], blocks=4, stage=3, first_stride=2)
    # conv4.x：6 个残差块
    X = _stack(X, [256, 256, 1024], blocks=6, stage=4, first_stride=2)
    # conv5.x：3 个残差块
    X = _stack(X, [512, 512, 2048], blocks=3, stage=5, first_stride=2)

    if include_top:
        X = layers.GlobalAveragePooling2D(name="avg_pool")(X)
        X = layers.Dense(classes, activation="softmax", name="predictions")(X)

    model = keras.Model(img_input, X, name="resnet50")

    if weights == "imagenet":
        load_imagenet_weights(model)

    return model


def load_imagenet_weights(model, base_model=None, verbose=1):
    """把 keras.applications.ResNet50 的 ImageNet 权重按层名复制到本模型。

    由于两边层命名完全一致，卷积层 / BN 层可以一一对应；分类层
    (predictions) 的类别数不同，会被自动跳过。

    参数
    ----
    model      : 本文件 ResNet50() 构建的模型
    base_model : 已构建的 keras.applications.ResNet50(include_top=False)；
                 为 None 时内部自行下载
    verbose    : 是否打印复制统计

    返回
    ----
    copied : 成功复制权重的层名列表
    """
    if base_model is None:
        base_model = keras.applications.ResNet50(
            weights="imagenet", include_top=False, input_shape=(224, 224, 3)
        )

    copied, skipped = [], []
    for layer in model.layers:
        try:
            src_layer = base_model.get_layer(layer.name)
        except ValueError:
            skipped.append(layer.name)
            continue

        own_weights = layer.get_weights()
        src_weights = src_layer.get_weights()
        if not own_weights:
            continue
        if len(own_weights) != len(src_weights) or any(
            a.shape != b.shape for a, b in zip(own_weights, src_weights)
        ):
            skipped.append(layer.name)
            continue

        layer.set_weights(src_weights)
        copied.append(layer.name)

    if verbose:
        print(f"[ResNet50] ImageNet 预训练权重：成功复制 {len(copied)} 层，"
              f"跳过 {len(skipped)} 层（分类层等）。")
        if skipped:
            print(f"[ResNet50] 跳过层：{', '.join(skipped)}")

    if not copied:
        raise RuntimeError("没有任何层成功复制 ImageNet 权重，请检查 Keras 版本/层命名。")
    return copied


if __name__ == "__main__":
    model = ResNet50(input_shape=(224, 224, 3), classes=1000)
    model.summary()
    out_shape = model.output_shape
    print(f"\n输入: (224, 224, 3)  输出: {out_shape}")
    assert out_shape[1] == 1000, out_shape
    print("ResNet50 构建成功：输入 (224, 224, 3) -> 输出 1000 类。")
