# -*- coding: utf-8 -*-
"""Windows 下为 TensorFlow 2.10 自动补充 GPU 运行库的 DLL 搜索路径。

TF 2.10 是最后一个支持原生 Windows GPU 的版本，运行前需要能找到：
    - CUDA 11.x 运行库（cudart64_110.dll、cublas64_11.dll 等）
    - cuDNN 8.x（cudnn64_8.dll）

本机没有单独安装 CUDA Toolkit，而是复用 PyTorch 自带的 CUDA 11.8 运行库，
再配合 NVIDIA 官方的 cuDNN 8.9 压缩包。脚本会自动探测下面这些位置：

    1. 环境变量 CIFAR_CUDNN_BIN / CIFAR_TORCH_LIB（优先级最高）
    2. D:\\Win11Driver\\cudnn-8.9\\*\\bin
    3. 当前 Python 环境及其 base conda 环境里的 site-packages/torch/lib

找不到时不做任何事，TensorFlow 会正常回退到 CPU。
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

_handles = []   # 保持句柄存活，否则 add_dll_directory 的路径会失效
_added: list[str] = []
_path_updated = False


def _candidates() -> list[Path]:
    paths: list[Path] = []

    for var in ("CIFAR_CUDNN_BIN", "CUDNN_BIN"):
        value = os.environ.get(var)
        if value:
            paths.append(Path(value))

    # 本机 cuDNN 8.9 解压目录（NVIDIA 官方 zip）
    for pattern in (
        r"D:\Win11Driver\cudnn-8.9\*\bin",
        r"D:\Win11Driver\cudnn*\*\bin",
        r"C:\cudnn*\bin",
    ):
        paths.extend(Path(p) for p in glob.glob(pattern))

    for var in ("CIFAR_TORCH_LIB", "TORCH_LIB"):
        value = os.environ.get(var)
        if value:
            paths.append(Path(value))

    prefix = Path(sys.prefix)
    # 当前环境 / base conda 环境里 PyTorch 自带的 CUDA 11.8 运行库
    paths.extend([
        prefix / "Lib" / "site-packages" / "torch" / "lib",
        prefix.parent.parent / "Lib" / "site-packages" / "torch" / "lib",
        Path.home() / "AppData" / "Local" / "Programs" / "Python" /
        "Python311" / "Lib" / "site-packages" / "torch" / "lib",
    ])
    return paths


def setup_gpu_dll_paths(verbose: bool = True) -> list[str]:
    """把探测到的目录加入当前进程的 DLL 搜索路径。"""
    global _path_updated
    if os.name != "nt":
        return []
    if _path_updated:
        return _added

    seen = set()
    for path in _candidates():
        key = str(path)
        if key in seen or not path.is_dir():
            continue
        seen.add(key)
        try:
            if hasattr(os, "add_dll_directory"):
                _handles.append(os.add_dll_directory(key))
            _added.append(key)
        except OSError:
            continue

    # TensorFlow 的 dso_loader 用 LoadLibrary 按进程 PATH 查找；
    # add_dll_directory 对它不生效，因此同时把目录写进 PATH。
    if _added and not _path_updated:
        os.environ["PATH"] = os.pathsep.join(
            _added + [os.environ.get("PATH", "")])
        _path_updated = True

    if verbose and _added:
        print("[环境] 已为 TensorFlow 添加 GPU DLL 搜索路径：")
        for path in _added:
            print(f"        {path}")
    return _added


if __name__ == "__main__":
    setup_gpu_dll_paths()
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__}，检测到 GPU：{gpus or '无（使用 CPU）'}")
