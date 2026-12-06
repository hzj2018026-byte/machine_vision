# -*- coding: utf-8 -*-
"""把 Keras ResNet50 v2 权重导出为 npz，供 export_to_torch.py 转换。

用 tf210 环境运行：
    D:\\Win11Driver\\anaconda\\envs\\tf210\\python.exe dump_keras_weights.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from models.ResNet50 import ResNet50  # noqa: E402

WEIGHTS = BASE / "weights_ore_v2" / "resnet50_ore_v2_best.h5"
OUT = BASE / "weights_ore_v2" / "keras_weights.npz"
CONFIG = BASE / "weights_ore_v2" / "model_config.json"


def main() -> int:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    classes = int(config["classes"])
    size = int(config["input_size"][0])
    model = ResNet50(input_shape=(size, size, 3), classes=classes)
    model.load_weights(str(WEIGHTS))
    print(f"loaded {WEIGHTS}  classes={classes} size={size}")

    arrays = {}
    for layer in model.layers:
        weights = layer.get_weights()
        for i, value in enumerate(weights):
            arrays[f"{layer.name}__{i}"] = np.asarray(value)
    np.savez(OUT, **arrays)
    print(f"saved {OUT}  arrays={len(arrays)}  size={OUT.stat().st_size / 1024 / 1024:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
