# 基于 ResNet50 的图片分类（CIFAR-100 / 矿石 5 类）

本目录是《基于Resnet50的cifar100图片分类》实验指导书的完整实现，按指导书的
目录结构组织，是一个可以独立运行、独立交付的子项目，与仓库里的矿石分类项目互不影响。

- 数据集：CIFAR-100（100 类，32×32）
- 网络：Keras 手写 ResNet50（identity block / conv block / 四个残差阶段）
- 流程：数据准备 → 构建模型 → 训练（数据增强、预训练权重、Checkpoint、TensorBoard）→ 图片识别（Top-5）

> 除了 CIFAR-100，本目录也支持用自己的图片数据训练。项目里的矿石 5 类数据已经适配好，
> 见下方「在自定义数据集上训练（矿石 5 类）」。原 CIFAR-100 流程不受影响。

## 目录结构（对应指导书 2.5）

```text
resnet50_cifar100/
├── keras/                    # 图片数据集（prepare_data.py 生成）
│   ├── train/<类别>/         #   450 张/类
│   ├── validation/<类别>/    #    50 张/类
│   └── test/<类别>/          #   100 张/类
├── downloads/                # CIFAR-100 压缩包与解压文件（生成）
├── logs/                     # TensorBoard 图文件（训练生成）
├── models/
│   ├── ResNet50.py           # ResNet50 网络模型（步骤 1）
│   └── cifar100_labels_zh.json  # 100 类中英文对照
├── weights/                  # 训练生成的权重、类别映射、模型配置
├── test/                     # 待测试图片（prepare_data.py 每类复制 3 张）
├── prepare_data.py           # 额外：下载 CIFAR-100 并按 450/50/100 导出
├── prepare_custom_data.py    # 额外：整理自定义图片数据（默认矿石 5 类）
├── teacher_review.py         # 用 PyTorch 教师模型筛可疑训练图、生成清洗集
├── ResNet50_train.py         # 模型训练（默认矿石 5 类，CIFAR-100 传参切换）
├── ResNet50_test.py          # 图片识别（默认矿石 5 类，CIFAR-100 传参切换）
├── ore_data/                 # 矿石数据划分产物（生成）
├── ore_data_clean/           # 清理可疑图后的训练数据（生成）
├── ore_samples/              # 矿石示例测试图（生成）
├── teacher_review/           # 复核 CSV / HTML（生成）
├── gpu_env.py                # 自动补充 TF 2.10 的 CUDA/cuDNN DLL 搜索路径
├── requirements.txt
└── README.md
```

## 环境

指导书环境为 Python 3.7.2 + TensorFlow 2.3.0 + Keras 2.4.3。
本机已有名为 `tf210` 的 conda 环境（Python 3.10 + TensorFlow 2.10 + Keras 2.10），
API 与指导书兼容，直接使用即可：

```powershell
conda activate tf210
pip install -r requirements.txt
```

如果 `conda` 不在当前 PATH，也可以直接用解释器运行（把下面的 `python` 换成）：

```text
D:\Win11Driver\anaconda\envs\tf210\python.exe
```

> 说明：TF 2.10 是最后一个官方支持原生 Windows GPU 的 TensorFlow 版本。
> 没有配置 CUDA/cuDNN 时会在 CPU 上训练，脚本会打印当前设备。

本机的 GPU 支持不需要额外配置：`gpu_env.py` 会在导入 TensorFlow 之前自动探测
`D:\Win11Driver\cudnn-8.9\*\bin`（NVIDIA 官方 cuDNN 8.9）和 conda base 环境里
PyTorch 自带的 CUDA 11.8 运行库，并把它们加入当前进程的 DLL 搜索路径。
换到其他机器时，可以用环境变量 `CIFAR_CUDNN_BIN`、`CIFAR_TORCH_LIB` 指定目录；
找不到时自动使用 CPU，不影响运行。也可以运行下面的命令自检：

```powershell
python gpu_env.py
```

## 在自定义数据集上训练（矿石 5 类）

本目录已适配项目里的矿石数据 `../ore_images_filtered/`：

- 5 类：方解石、石英、赤铁矿、长石、黄铁矿
- 原始划分：train 2582 张 / test 397 张（没有 validation）
- 不会修改原数据。`prepare_custom_data.py` 会新建 `ore_data/`，从 train 中按类别
  分层切 15% 作为 validation，test 原样保留；图片用硬链接，不额外占空间。

生成结构：

```text
ore_data/
├── train/<类别>/          # 2195 张
├── validation/<类别>/     # 387 张
└── test/<类别>/           # 397 张
ore_samples/               # 每类 3 张测试示例图，用于单张识别演示
```

### 1. 整理数据

```powershell
python prepare_custom_data.py
```

### 2. 训练

**在 VS Code 里直接运行**：打开 `ResNet50_train.py`，点右上角运行按钮。
脚本默认就是矿石配置，不传参数即可：

- 输入 224×224（图片来自网图，尺寸约 500px；不要用 CIFAR 的 32）
- 15 epochs，batch 32，Adam 1e-3，ImageNet 预训练
- 产物：`weights_ore/`、`logs_ore/`、`training_history_ore.png`

命令行等价写法：

```powershell
python ResNet50_train.py
```

### 3. 识别

**在 VS Code 里直接运行**：打开 `ResNet50_test.py`，点运行按钮。
默认读取 v2 模型 `weights_ore_v2/`，**优先使用验证集 best 权重**
（训练后期可能过拟合），识别 `ore_samples/方解石_1.jpg`，Top-5 结果图保存到
`predictions_ore_v2/`。如果只想测 v1，加 `--weights-dir weights_ore`。

命令行等价写法：

```powershell
python ResNet50_test.py
```

想换图片，修改 `ResNet50_test.py` 顶部的 `DEFAULT_IMAGE`，或者运行时追加图片路径。

### 4. 准确率不理想：复核 / 清洗训练集

矿石数据来自网图，训练集里有错标、广告、水印、首饰图等噪声，15 轮的 v1 测试
准确率只有约 50.9%。`teacher_review.py` 会用已有的 PyTorch 教师模型和
ImageNet 特征离群清单筛出可疑训练图：

```powershell
# 必须用 base 环境（PyTorch），不是 tf210
D:\Win11Driver\anaconda\python.exe teacher_review.py --force
```

输出：

- `teacher_review/teacher_review.csv`：全部训练图的教师预测/置信度/特征离群分数
- `teacher_review/teacher_review_suspicious.csv`：可疑图清单
- `teacher_review/index.html`：按类别展示可疑图片，浏览器直接打开复核
- `ore_data_clean/`：默认移除“教师高置信度反对”和“特征 `cos<0.65`”的图，
  其余保留；validation/test 与原数据一致，便于和 v1 公平比较

用清洗后的数据 + 更强训练策略重训 v2：

```powershell
python ResNet50_train.py --data-dir ore_data_clean --weights-dir weights_ore_v2 `
  --log-dir logs_ore_v2 --run-name resnet50_ore_v2 `
  --history-plot training_history_ore_v2.png `
  --epochs 30 --lr 3e-4 --reduce-lr --class-weight
```

新增训练参数：

- `--label-smoothing 0.1`：默认开启，缓解标签噪声
- `--early-stopping-patience 6`：默认开启，验证集停滞时停止并恢复最佳权重
- `--class-weight`：按类别频率加权，缓解长石等小类别

注意：只有 5 个类别时 Top-5 准确率必然接近 100%，报告时不要把它当主要指标。

### 换成你自己的其他数据集

数据按类别分文件夹即可（`<类别名>/图片`），无需提前划分：

```powershell
python prepare_custom_data.py --source D:/my_dataset --output my_data
python ResNet50_train.py --data-dir my_data --weights-dir my_weights --input-size 224
python ResNet50_test.py --weights-dir my_weights my_data/test/<类别>/某张图.jpg
```

如果数据已经分好 `train/` + `test/`，直接指向源目录；没有 validation 时会自动从
train 切分。

## CIFAR-100 快速开始（可选）

以下命令都在 `resnet50_cifar100` 目录下执行。
由于脚本默认参数已经切换为矿石数据，CIFAR-100 需要显式指定数据目录、输入尺寸和输出目录。

### 1. 准备数据

```powershell
python prepare_data.py
```

首次会从多伦多大学官网下载约 161 MB 的 CIFAR-100 压缩包，然后解压、按类别导出
60000 张 32×32 PNG（约 1~3 分钟），并在 `test/` 下为每类复制 3 张示例图片。
数据已存在时会自动跳过，加 `--force` 可强制重来。

### 2. 检查网络结构（步骤 1）

```powershell
python models/ResNet50.py
```

会打印 ResNet50 结构摘要，并校验输入 `(224, 224, 3)` 输出 1000 类。

### 3. 训练模型（步骤 2）

```powershell
python ResNet50_train.py --data-dir keras --weights-dir weights --log-dir logs `
  --run-name resnet50_cifar100 --input-size 32 --history-plot training_history.png --epochs 15
```

CIFAR-100 配置下：

- 输入 32×32，100 类，batch 32，Adam（lr=1e-3），交叉熵损失；
- 训练集做旋转/平移/缩放/水平翻转增强，验证集只做预处理；
- 默认尝试加载 ImageNet ResNet50 预训练权重（按层名复制，首次下载约 91 MB），
  下载失败会自动回退为随机初始化；加 `--weights none` 可强制从零训练；
- `ModelCheckpoint` 保存验证集准确率最高的权重，`TensorBoard` 记录训练过程，
  `CSVLogger` 记录每轮指标；
- 训练结束评估测试集 Top-1 / Top-5，保存最终权重、模型结构、类别映射和训练曲线。

训练产物：

```text
weights/
├── resnet50_cifar100_best.h5    # 验证集最佳权重（识别默认优先使用）
├── resnet50_cifar100_final.h5   # 最后一轮权重
├── resnet50_cifar100_model.h5   # 完整 h5 模型（结构 + 权重）
├── resnet50_cifar100_model.json # 模型结构
├── class_indices.json           # 类别名 -> 输出下标（按文件夹名排序）
├── model_config.json            # 输入尺寸/预处理方式/指标等，识别脚本依赖它
└── training_log.csv             # 每轮 loss/accuracy
training_history.png             # 训练曲线
logs/                            # TensorBoard 日志
```

冒烟测试（只跑 3 个 step，约 1 分钟，用于确认流程通）：

```powershell
python ResNet50_train.py --data-dir keras --weights-dir weights --log-dir logs `
  --run-name resnet50_cifar100 --input-size 32 --history-plot training_history.png `
  --epochs 1 --max-steps 3 --val-steps 1 --eval-steps 2
```

### 4. 图片识别（步骤 3）

```powershell
# 识别一张图
python ResNet50_test.py --weights-dir weights --output-dir predictions test/apple_s_000022.png

# 识别 test/ 下全部示例图片，并输出 CSV
python ResNet50_test.py --weights-dir weights --output-dir predictions test/ --top-k 5
```

输出概率最大的 5 个类别（中文 + 英文 + 概率），同时在 `predictions/` 下保存
Top-5 柱状图（单张图片时）和 `predictions.csv`（批量时）。

### 5. TensorBoard

```powershell
python -m tensorboard.main --logdir logs
```

浏览器访问 <http://localhost:6006/>。

## 实现说明

| 指导书要求 | 本实现 |
| --- | --- |
| `models/ResNet50.py` 构建 ResNet50 | ✅ identity_block / Conv_Block / conv2.x~conv5.x / 全连接层 |
| 输入 (224,224,3) 输出 1000 验证 | ✅ `python models/ResNet50.py` |
| `flow_from_directory` + 实时数据增强 | ✅ `ImageDataGenerator` |
| `load_weights` 加载预训练模型 | ✅ 默认复制 ImageNet 权重；也支持 `--weights 路径.h5` 走 `load_weights` |
| `compile` + `fit_generator` | ✅ `compile`；`fit`（`fit_generator` 在 Keras 2.10 已弃用，`fit` 等价） |
| `ModelCheckpoint` + `TensorBoard` | ✅ 另有 CSVLogger |
| `evaluate_generator` | ✅ `model.evaluate` |
| `save` 保存模型 | ✅ `save_weights` + 完整 h5 `model.save` |
| 识别 Top-5 | ✅ `predict` + 可视化 |

其他说明：

- 指导书的训练代码会在 `weights/` 使用平台提供的预训练权重文件；这里改用
  `keras.applications.ResNet50` 的 ImageNet 权重按层名复制（层命名与官方实现一致），
  等价于“加载预训练模型”。
- 指导书的 15 轮训练在旧 CPU 上约 4 小时 25 分；实际耗时取决于 CPU/GPU。
  GPU 版 TF 需要 CUDA 11.x + cuDNN 8.x，未配置时自动使用 CPU。
- CIFAR-100 的 100 个类别文件夹按字母序被 `flow_from_directory` 编号，
  训练结束会把真实映射写入 `class_indices.json`，识别脚本严格按该映射解码，
  不要手工修改。
- 若从零训练（`--weights none`），15 轮后准确率通常会明显低于使用 ImageNet
  预训练权重的结果，这是正常的迁移学习差异。

## 课后思考题

1. 调整 `--epochs`、`--lr`、`--batch-size`，观察 `training_history.png` 和测试准确率的变化；
2. 参考 `models/ResNet50.py`，把残差阶段配置改成 ResNet18（`[64,64,256]×2`、
   `[128,128,512]×2`、`[256,256,1024]×2`、`[512,512,2048]×2`），比较识别准确率。
