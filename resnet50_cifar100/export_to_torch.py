# -*- coding: utf-8 -*-
"""把 Keras ResNet50 v2 的 npz 权重转换成 PyTorch checkpoint。

先运行 dump_keras_weights.py（tf210）生成 keras_weights.npz，再用 base 环境运行：
    D:\\Win11Driver\\anaconda\\python.exe export_to_torch.py

输出：
    ../models/ore_resnet50_v2.pth

checkpoint 结构兼容 ore_recognition_web 的 ModelService：
    model_name = "resnet50"
    model_state_dict 的 key 带 "backbone." 前缀
    img_size=224, preprocess="caffe", eval_tta=False
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
NPZ = BASE / "weights_ore_v2" / "keras_weights.npz"
CONFIG = BASE / "weights_ore_v2" / "model_config.json"
OUT = ROOT / "models" / "ore_resnet50_v2.pth"
TEST_ROOT = BASE / "ore_data_clean" / "test"
SAMPLE = BASE / "ore_samples" / "方解石_1.jpg"


class CaffeNormalize:
    """与 Keras preprocess_input(mode='caffe') 一致：RGB->BGR，减 ImageNet 均值。"""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.mul(255.0).flip(0)
        mean = torch.tensor([103.939, 116.779, 123.68]).view(3, 1, 1)
        return tensor - mean


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def build_state_dict(arr: dict[str, np.ndarray], class_names: list[str]):
    def get(name: str, i: int = 0) -> np.ndarray:
        key = f"{name}__{i}"
        if key not in arr:
            raise KeyError(f"missing weight {key}")
        return arr[key]

    def conv(kname: str, tname: str, state: dict[str, torch.Tensor]):
        kernel = get(kname, 0)
        if kernel.ndim != 4:
            raise ValueError(f"{kname} kernel shape {kernel.shape}")
        # Keras (kh, kw, in, out) -> torch (out, in, kh, kw)
        state[f"{tname}.weight"] = torch.from_numpy(
            kernel.transpose(3, 2, 0, 1)).contiguous().float()

    def bn(kname: str, tname: str, conv_kname: str,
           state: dict[str, torch.Tensor]):
        gamma, beta, mean, var = (get(kname, i) for i in range(4))
        # Keras conv 带 bias，torchvision conv 不带 bias；
        # 把 conv bias 从 BN 的 moving_mean 里减掉，输出才等价。
        conv_bias = get(conv_kname, 1)
        mean = mean - conv_bias
        state[f"{tname}.weight"] = torch.from_numpy(gamma).float()
        state[f"{tname}.bias"] = torch.from_numpy(beta).float()
        state[f"{tname}.running_mean"] = torch.from_numpy(mean).float()
        state[f"{tname}.running_var"] = torch.from_numpy(var).float()
        state[f"{tname}.num_batches_tracked"] = torch.tensor(0, dtype=torch.long)

    state: dict[str, torch.Tensor] = {}
    conv("conv1_conv", "conv1", state)
    bn("conv1_bn", "bn1", "conv1_conv", state)

    blocks_per_stage = {2: 3, 3: 4, 4: 6, 5: 3}
    for stage, blocks in blocks_per_stage.items():
        for b in range(1, blocks + 1):
            kp = f"conv{stage}_block{b}"
            tp = f"layer{stage - 1}.{b - 1}"
            for c in (1, 2, 3):
                conv(f"{kp}_{c}_conv", f"{tp}.conv{c}", state)
                bn(f"{kp}_{c}_bn", f"{tp}.bn{c}", f"{kp}_{c}_conv", state)
            if b == 1:
                conv(f"{kp}_0_conv", f"{tp}.downsample.0", state)
                bn(f"{kp}_0_bn", f"{tp}.downsample.1", f"{kp}_0_conv", state)

    kernel = get("predictions", 0)
    bias = get("predictions", 1)
    if kernel.shape != (2048, len(class_names)):
        raise ValueError(f"Dense kernel shape {kernel.shape}")
    state["fc.weight"] = torch.from_numpy(kernel.T).contiguous().float()
    state["fc.bias"] = torch.from_numpy(bias).float()
    return state


def make_model(class_names: list[str]) -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    # Keras Applications ResNet50 是 v1：stride 放在每个 stage 第一个 1x1 conv；
    # torchvision 默认是 v1.5：stride 在 3x3 conv。这里改成 Keras v1 结构。
    for layer in (model.layer2, model.layer3, model.layer4):
        block = layer[0]
        block.conv1.stride = (2, 2)
        block.conv2.stride = (1, 1)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps = 1.001e-5
    return model


def predict(model: nn.Module, image: Image.Image, size: int,
            device: torch.device) -> np.ndarray:
    image = image.convert("RGB").resize((size, size), Image.BILINEAR)
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32))
    tensor = tensor.permute(2, 0, 1) / 255.0
    tensor = CaffeNormalize()(tensor).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return probs


def evaluate(model: nn.Module, class_names: list[str], size: int,
             device: torch.device) -> tuple[float, dict[str, float]]:
    correct = total = 0
    per_class = {name: [0, 0] for name in class_names}
    for index, name in enumerate(class_names):
        class_dir = TEST_ROOT / name
        if not class_dir.is_dir():
            raise SystemExit(f"missing test dir: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            probs = predict(model, Image.open(path), size, device)
            pred = int(probs.argmax())
            total += 1
            per_class[name][1] += 1
            if pred == index:
                correct += 1
                per_class[name][0] += 1
    accuracy = correct / total if total else 0.0
    return accuracy, {k: v[0] / v[1] for k, v in per_class.items() if v[1]}


def main() -> int:
    start = time.time()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    class_indices = config["class_indices"]
    class_names = [name for name, _ in sorted(class_indices.items(), key=lambda x: x[1])]
    size = int(config["input_size"][0])
    print("class_names:", class_names, "size:", size)

    arrays = load_npz(NPZ)
    print("npz arrays:", len(arrays))

    model = make_model(class_names)
    state = build_state_dict(arrays, class_names)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("missing:", missing[:10], "count", len(missing))
        print("unexpected:", unexpected[:10], "count", len(unexpected))
        raise SystemExit("state_dict mismatch")
    model.eval()
    print("torch model loaded, params:", sum(p.numel() for p in model.parameters()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    acc, per_class = evaluate(model, class_names, size, device)
    print(f"converted model test accuracy: {acc:.4f}")
    print("per class:", {k: round(v, 4) for k, v in per_class.items()})

    probs = predict(model, Image.open(SAMPLE), size, device)
    top = np.argsort(probs)[::-1][:5]
    print("sample:", SAMPLE.name)
    for i in top:
        print(f"  {class_names[int(i)]}: {probs[int(i)] * 100:.2f}%")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prefixed = {f"backbone.{k}": v for k, v in model.state_dict().items()}
    checkpoint = {
        "model_name": "resnet50_v1",
        "model_state_dict": prefixed,
        "class_names": class_names,
        "img_size": size,
        "eval_tta": False,
        "preprocess": "caffe",
        "final_accuracy": float(acc),
        "source": str((BASE / "weights_ore_v2" / "resnet50_ore_v2_best.h5")),
        "note": "Keras ResNet50 v2 -> torchvision ResNet50",
    }
    torch.save(checkpoint, OUT)
    print(f"saved checkpoint: {OUT}  ({OUT.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"elapsed: {time.time() - start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
