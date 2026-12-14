# FlowerNet —— 基于 PyTorch 的花卉图像识别与 Web 推理系统

五类花卉（雏菊 / 蒲公英 / 玫瑰 / 向日葵 / 郁金香）图像分类，使用 ResNet18
迁移学习训练，FastAPI 提供推理服务，原生 HTML/CSS/JS 前端支持**图片识别**与
**摄像头实时识别**两种模式。

---

## 1. 项目简介

| 项目 | 说明 |
|------|------|
| 任务类型 | 单标签图像分类（5 类） |
| 数据集 | Kaggle [Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)，扫描 3670 张、去重后 3652 张 |
| 模型 | ResNet18（ImageNet 预训练，全量微调），11.18 M 参数 |
| 输入尺寸 | 3 × 224 × 224 |
| 训练设备 | CPU 可跑通（2556 张训练集约 2–4 分钟/epoch，12 epoch 约 30–50 分钟） |
| 服务 | FastAPI + Uvicorn，默认 `127.0.0.1:8000` |
| 前端 | 原生 HTML/CSS/JS，无构建步骤，离线可用 |

系统提供两个入口：`http://127.0.0.1:8000/` 打开网页，`http://127.0.0.1:8000/docs`
打开交互式接口文档。

---

## 2. 一键启动（推荐）

Windows 下双击根目录的 `一键启动.bat`，脚本会按顺序完成全部准备工作并直接启动服务，
不需要手动敲任何命令：

1. 检查 Python 版本（要求 3.12+，按 `py -3.13` → `py -3.12` → `python` 顺序挑解释器；已有可用的 `.venv` 时直接复用）
2. 检查 / 创建虚拟环境 `.venv`（已存在则复用，损坏则自动重建）
3. 检查依赖，缺失时用**阿里云 PyPI 镜像**安装（失败自动回退清华源）
4. 检查数据集，缺失时从 **ModelScope 国内镜像**自动下载解压（约 218 MB）
   并生成划分清单
5. 检查权重 `models/best_model.pth`，缺失时询问是否立即训练
6. 启动 FastAPI 服务，4 秒后自动打开浏览器 `http://127.0.0.1:8000/`

可用参数（`一键启动.bat /?` 查看帮助）：

| 参数 | 作用 |
|------|------|
| 无参数 | 完整流程：环境 → 依赖 → 数据 → 权重 → 启动 |
| `/setup` | 只准备 Python 环境与依赖，不启动服务 |
| `/data` | 只下载数据集并生成划分清单 |
| `/train` | 训练模型（CPU 约 50 分钟） |
| `/serve` | 跳过环境检查，直接启动服务 |
| `/board` | 启动 TensorBoard 查看训练曲线（默认 6006 端口，环境变量 `BOARD_PORT` 可改） |
| `/check` | 只读诊断：逐项打印代码页、Python、虚拟环境、数据集、权重、端口状态 |
| `/nobrowser` | 启动后不自动打开浏览器（可与其它参数组合） |
| `/?` | 显示帮助 |

端口优先读取环境变量 `FLOWER_PORT`，其次是 `PORT`；两者都未设置时使用 8000。
脚本把最终端口写回 `FLOWER_PORT` 传给 `src/app.py`，因此两处不会对不上。

> 首次运行需要联网，耗时主要花在下载 torch（约 200–300 MB）上；之后再次双击基本是秒开。
> 未装 Python、无网络、端口被占用三种情况脚本都有明确提示，不会静默失败。

### 换电脑时中文会不会乱码

不会。脚本做了三层处理，刻意避开了批处理最常见的那个坑：

1. **文件是 UTF-8 无 BOM**。`chcp 65001` 在第 2 行执行，脚本里第一个非 ASCII 字节
   出现在第 18 行；cmd 是逐行解码批处理的，所以中文第一次被读取时代码页已经是 UTF-8，
   与系统是中文版还是英文版无关。
2. **代码页会自检**。切换后读一次当前代码页，若不是 65001 就用纯 ASCII 打一段
   WARNING 说明原因和两种解法，而不是让用户对着一屏乱码猜。
3. **状态标签是 ASCII**。`[OK]` / `[WARN]` / `[ERROR]` 在任何代码页下都能读，
   即使中文真出问题，也能立刻定位是哪一步失败。

`.gitattributes` 已把 `*.bat` 钉成 `text eol=crlf`，克隆下来换行符不会被改坏。
如果仍然看到乱码，按顺序排查：

- 用 Windows Terminal 运行，不要用老的 conhost；
- 确认文件没有被记事本等工具另存成 ANSI/GBK（会丢 UTF-8 编码）；
- 运行 `一键启动.bat /check`，第一行就会打印当前代码页是否为 65001。

> 控制台字体缺汉字时会显示成方框（不是乱码），换 Consolas、等距更纱黑体或
> 「新宋体」即可。这个只影响观感，不影响脚本执行。

---

## 3. 环境安装

要求 Python 3.12+（本项目在 3.13 上验证）。`requirements.lock.txt` 里 torch 2.15、fastapi 0.165、numpy 2.5 等钉版没有 3.10 / 3.11 的轮子，装在低版本上会直接报 `No matching distribution found`。全程使用虚拟环境，避免污染全局环境。

> 只想跑起来的话，第 3～5 节的手动步骤都可以跳过，直接用上一节的 `一键启动.bat`。
> 下面保留手动方式，便于在 macOS / Linux 或需要逐步排查时使用。

```bash
# 1) 创建并激活虚拟环境
python -m venv .venv

# Windows (cmd / PowerShell)
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2) 安装依赖
pip install -r requirements.txt
```

PyPI 官方源下载 torch 约 250 MB，国内网络可换镜像。同一条宽带实测取 3 MB 的速度：
腾讯云 4.5 MB/s、华为云 4.0 MB/s、清华 1.9 MB/s、阿里云 0.18 MB/s（对锁文件里的新版本明显限速，
pip 单线程下载会一直停在 100 KB/s 量级）：

```bash
pip install -r requirements.txt -i https://mirrors.cloud.tencent.com/pypi/simple
```

> 若镜像缺少 Python 3.13 的 torch 轮子（报 `No matching distribution found`），
> 直接改用默认官方源即可。

验证安装：

```bash
python -c "import torch, torchvision, fastapi; print(torch.__version__, torchvision.__version__)"
```

---

## 4. 数据获取

本项目实际使用 TensorFlow `flower_photos` 打包版（扫描 3670 张），Kaggle 页面上的
4317 张是多次合并后的社区总量，两者不能混用同一份划分清单。ModelScope 镜像用于国内下载；
`一键启动.bat` 会在解压前检查 tar 成员路径，解压后用 Git 中的 `sha256` 清单逐图验证内容：

```powershell
curl -L -o flower_photos.tgz `
  https://modelscope.cn/datasets/xlw362541268/flower_photos/resolve/master/flower_photos.tgz
.venv\Scripts\python.exe src\verify_archive.py flower_photos.tgz
tar -xzf flower_photos.tgz -C dataset/_extract
xcopy dataset\_extract\flower_photos\* dataset\flowers\ /E /I /Y
.venv\Scripts\python.exe src\prepare_data.py --raw dataset\flowers --out dataset
.venv\Scripts\python.exe src\verify_data.py --data dataset --deep
```

发布自动化时还可以先设置 `DATA_SHA256`，让 `一键启动.bat` 在解压前校验整个 tgz。
即使省略该环境变量，后续逐图 SHA-256 校验也会拒绝与 Git 清单不一致的图片。

也可以在 Kaggle 页面登录后点 **Download** 拿到 `flowers-recognition.zip`，解压后
确保目录结构如下（`flowers/` 这一层可有可无）：

```
dataset/flowers/
├─ daisy/        # 633 张
├─ dandelion/    # 898 张
├─ rose/         # 641 张
├─ sunflower/    # 699 张
└─ tulip/        # 799 张
```

拿到图片后生成划分清单（会自动做感知哈希去重）：

```bash
python src/prepare_data.py --raw dataset/flowers
```

输出：

```
dataset/dataset_manifest.csv     # relpath, label, split, phash, sha256, width, height
dataset/class_distribution.csv   # 类别 × 集合 的分布表
dataset/samples/                 # 10 张样例图
dataset/prepare_summary.json     # 去重与划分统计

生成后执行完整性校验；`--deep` 会重新计算全部图片 pHash：

```bash
python src/verify_data.py --data dataset --deep
```
```

脚本会把「同一张图或它的近似副本」全部收进同一个集合，防止训练集与测试集
出现重复样本导致指标虚高。默认汉明距离阈值 5，可用 `--phash-threshold` 调整。

---

## 5. 训练

```bash
# E1：自定义四层 CNN，从零训练（输入 128）
python src/train.py --arch custom_cnn --image-size 128 --epochs 25 --lr 1e-3 --run-name baseline_cnn_lr1e-3 --out models/exp_custom_cnn.pth

# E2：冻结主干，只训练分类头
python src/train.py --arch resnet18 --freeze --epochs 12 --lr 1e-3 --run-name resnet18_frozen_lr1e-3 --out models/exp_resnet18_frozen.pth

# E3：ResNet18 全量微调，作为部署模型
python src/train.py --arch resnet18 --epochs 12 --lr 3e-4 --run-name resnet18_finetune_lr3e-4 --out models/best_model.pth
```

关键超参数（`src/train.py` 中存在默认值，无需每次输入）：

| 参数 | 取值 | 说明 |
|------|------|------|
| 优化器 | AdamW | weight_decay 1e-4 |
| 学习率 | 3e-4（微调）/ 1e-3（冻结、CNN） | 配合 CosineAnnealingLR |
| batch size | 32 | |
| epoch | 12（按验证集 Macro-F1 选模，实际取第 10 轮） | CNN 对照组 25 |
| label smoothing | 0.05 | 缓解过拟合与过度自信 |
| 随机种子 | 42 | torch / numpy / random 统一 |

**选模判据是验证集 Macro-F1，不是准确率。** 五类样本量不等，准确率会被
dandelion 这类大类别带偏；Macro-F1 对每类等权，小类别掉分时能立刻暴露。

训练产物：

```
runs/<run-name>/                   # 每组实验的 TensorBoard 事件文件
    history.csv / history.json     # 逐 epoch 指标
models/exp_custom_cnn.pth          # E1 权重与同名 JSON 配置
models/exp_resnet18_frozen.pth     # E2 权重与同名 JSON 配置
models/best_model.pth              # E3 部署权重
models/model_config.json           # 与 best_model.pth 严格对应的类别、尺寸与指标配置
```

---

## 6. TensorBoard

训练时日志已经写进 `runs/`，在项目目录运行：

```bash
一键启动.bat /board
```

或手动启动（`.venv` 未激活时 `tensorboard` 不在 PATH 上，要用完整路径）：

```bash
.venv\Scripts\python -m tensorboard.main --logdir runs
```

浏览器打开 `http://localhost:6006`。可以查看：

- `Loss/train`、`Loss/val` — 判断是否过拟合（训练降、验证升即过拟合）
- `Accuracy/train`、`Accuracy/val`
- `F1/val_macro` — 选模依据
- `LR` — 余弦退火曲线
- `batch/train_samples` — 训练增强后的真实输入长什么样

三组实验会在同一个界面里按颜色区分，直接横向对比收敛速度与最终高度。

> 换端口用 `set BOARD_PORT=6007` 后再运行 `/board`。
> 用同一个 `--run-name` 重训会在同目录追加事件文件，曲线会叠在一起；
> 要干净重跑先删掉对应的 `runs/<run-name>/`。

---

## 7. 评估

```bash
python src/evaluate.py --model models/exp_custom_cnn.pth --split test --out report/metrics/e1_cnn
python src/evaluate.py --model models/exp_resnet18_frozen.pth --split test --out report/metrics/e2_frozen
python src/evaluate.py --model models/best_model.pth --split test --out report/metrics/e3_finetune
```

每个目录输出：

```
predictions_test.csv        # 全部逐样本真实标签、预测标签与置信度
per_class_test.csv          # 逐类 precision / recall / f1 / support
confusion_matrix_test.csv   # 混淆矩阵数据
confusion_matrix_test.png   # 混淆矩阵热力图（中文标签，可直接放报告）
errors_test.csv             # 全部错分样本，含真实类、预测类与置信度
metrics_test.json           # 汇总指标
```

本机实测结果（测试集 548 张，seed=42）：

| 实验 | 模型 / 策略 | 准确率 | Macro-F1 | 错误数 |
|------|------------|--------|----------|--------|
| E1 | 自定义四层 CNN，128px，25 轮 | 80.29% | 0.7970 | 108 |
| E2 | ResNet18 冻结主干，12 轮 | 88.50% | 0.8818 | 63 |
| E3 | ResNet18 全量微调，12 轮 | 93.98% | 0.9385 | 33 |

E3 的主要混淆是玫瑰与郁金香（互为 7 张与 8 张），原因与案例分析见项目设计报告第 8、9 章。

---

## 8. 启动服务与前端

最简单的方式是双击 `一键启动.bat`，它会检查完环境后自动打开浏览器。
手动启动：

```bash
python src/app.py
```

浏览器访问 `http://127.0.0.1:8000/`。页面顶部可在两种模式间切换：

- **图片识别**：拖拽或点选上传，返回类别、置信度、Top-3 与推理耗时
- **实时识别**：调用摄像头连续取帧，走同一个 `/predict` 接口

也可以用 uvicorn 直接启动：

```bash
uvicorn app:app --app-dir src --host 127.0.0.1 --port 8000
```

> **摄像头为什么必须用 127.0.0.1 访问？** 浏览器的 `getUserMedia` 只在安全上下文
> 下可用（https 或 localhost）。用 `file://` 直接打开页面、或通过局域网 IP 访问，
> 实时按钮会被前端主动禁用并给出提示，不会静默失败。

---

## 9. 接口说明

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 前端页面 |
| GET | `/health` | 健康检查，返回模型是否就绪 |
| GET | `/model-info` | 模型名称、版本、类别、输入尺寸、设备、指标 |
| POST | `/predict` | multipart 字段 `file`，返回预测结果 |

`POST /predict` 响应示例：

```json
{
  "prediction": "tulip",
  "label_zh": "郁金香",
  "confidence": 0.936,
  "top3": [
    {"class": "tulip", "label_zh": "郁金香", "score": 0.936},
    {"class": "rose", "label_zh": "玫瑰", "score": 0.041},
    {"class": "dandelion", "label_zh": "蒲公英", "score": 0.013}
  ],
  "low_confidence": false,
  "latency_ms": 87.4,
  "model_version": "resnet18-v1",
  "model_name": "ResNet18（ImageNet 预训练，微调）",
  "image_size": 224
}
```

错误码：`400` 文件无效或类型不支持、`413` 超过 10 MB、`503` 模型未就绪。

命令行推理：

```bash
python src/predict.py dataset/samples/sample_05_daisy.jpg
```

---

## 10. 目录结构

```
.
├─ README.md
├─ 一键启动.bat            # 一键环境 + 数据 + 启动（Windows）
├─ requirements.txt
├─ requirements.lock.txt   # 锁定版本，复现用
├─ source_repository.txt
├─ src/
│  ├─ prepare_data.py    # 去重、分层划分、生成 manifest
│  ├─ verify_data.py     # 清单与图片文件的全量校验
│  ├─ dataset.py         # Dataset 与 transforms（训练/评估/推理共用）
│  ├─ model.py           # 网络结构、权重保存与加载
│  ├─ train.py           # 训练主程序，写 TensorBoard
│  ├─ evaluate.py        # 独立评估，指标与混淆矩阵
│  ├─ predict.py         # 单张图片推理
│  └─ app.py             # FastAPI 服务入口
├─ frontend/             # index.html / style.css / script.js
├─ dataset/              # 清单、分布表、10 张样例、LICENSE（原始图片不入库）
├─ runs/                 # 三组实验的 TensorBoard 历史（history.csv/json）
├─ models/               # 模型配置 JSON（权重文件不入库，随压缩包提交）
├─ tests/                # 自动化回归：数据完整性、模型契约、安全读取
├─ docs/                 # 项目方案与项目设计报告（.docx）
└─ video/                # 演示视频
```

`docs/` 下是两份 Word 文档：`FlowerNet-项目方案.docx` 是开工前的设计文档，
`FlowerNet-项目设计报告.docx` 是完成后的实测报告（15 章，含真实指标、混淆矩阵、误差案例
与界面截图）。报告里的每个数字都能用第 12 节的命令跑出来。

权重文件与原始图片不随仓库分发：`models/*.pth` 由第 12 节的训练命令生成（或从压缩包
获取），`dataset/flowers/` 按第 4 节的方式下载。仓库只装代码、清单与运行所需的最小资源。

`dataset.py` 与 `model.py` 被训练、评估、推理三处共同引用。这两个文件如果把
预处理或网络定义各自复制一份到别的脚本里，迟早会出现「训练用 224、部署用 128」
的尺寸错配，表现为模型训练准确率 90%、上线只有 60%。共用是唯一可靠的做法。

---

## 11. 已知问题与说明

1. **数据集授权**：Kaggle 版本为社区整理的公开数据集，原始出处与再分发许可
   未在页面上明确声明。课程作业范围内使用无争议，若需对外发布建议改用
   [Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)（学术用途明确）。
2. **CPU 推理速度**：单图约 80 ms，实时模式有效帧率约 3–4 帧/秒。这是
   每帧都要完整跑一次 ResNet18 的必然结果，不是实现缺陷。
3. **实时模式的类别跳变**：单帧结果会在相近类别间抖动，前端用最近 5 帧加权
   投票平滑（权重 5:4:3:2:1）。对准目标后停住两三秒再读数最稳。
4. **类别外样本**：模型只有五个输出，遇到类别外的花会给一个「最像的」结果。
   置信度低于 60% 时页面会提示人工确认，但这只是提示，不是拒识机制。
5. **多花同框**：一张图里有多朵不同花时，模型只输出一个整体判断，
   因为它做的是图像级分类而非目标检测。

---

## 12. 复现实验的完整命令序列

> 只想复现“能跑出 93.98%”这一结果，双击 `一键启动.bat` 即可。下面的命令会分别生成
> 三组实验的权重、指标与报告产物，不会让 E1/E2 覆盖部署模型。

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.lock.txt

# 数据：生成清单并做全量 pHash 完整性校验
.venv\Scripts\python.exe src\prepare_data.py --raw dataset\flowers
.venv\Scripts\python.exe src\verify_data.py --data dataset --deep

# 三组实验：每组使用独立的 checkpoint 与配置
.venv\Scripts\python.exe src\train.py --arch custom_cnn --image-size 128 --epochs 25 --lr 1e-3 --run-name baseline_cnn_lr1e-3 --out models\exp_custom_cnn.pth
.venv\Scripts\python.exe src\train.py --arch resnet18 --freeze --epochs 12 --lr 1e-3 --run-name resnet18_frozen_lr1e-3 --out models\exp_resnet18_frozen.pth
.venv\Scripts\python.exe src\train.py --arch resnet18 --epochs 12 --lr 3e-4 --run-name resnet18_finetune_lr3e-4 --out models\best_model.pth

# 三组评估：逐样本预测会写入 predictions_test.csv
.venv\Scripts\python.exe src\evaluate.py --model models\exp_custom_cnn.pth --split test --out report\metrics\e1_cnn
.venv\Scripts\python.exe src\evaluate.py --model models\exp_resnet18_frozen.pth --split test --out report\metrics\e2_frozen
.venv\Scripts\python.exe src\evaluate.py --model models\best_model.pth --split test --out report\metrics\e3_finetune

# 自动化回归
.venv\Scripts\python.exe -m unittest discover -s tests -v

# 启动服务
.venv\Scripts\python.exe src\app.py
```

部署外部模型时可强制校验 SHA-256：

```powershell
$env:FLOWER_MODEL = "D:\models\best_model.pth"
$env:FLOWER_CONFIG = "D:\models\model_config.json"
$env:FLOWER_MODEL_SHA256 = "<发布清单中的 64 位 SHA-256>"
.venv\Scripts\python.exe src\app.py
```
