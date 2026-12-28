# 手写汉字、大小写字母与数字联合识别

[English](README.md) · [项目首页](../README.zh-CN.md) · [离线报告](EMNIST-Hanzi.html) · [逐类统计](results/classes.csv) · [位置统计](results/positions.csv) · [汇总与哈希](results/summary.json)

每张图片都从 **3,817 个类别**中选一个。类别 0–61 是 EMNIST ByClass 的数字和大小写字母，类别 62–3,816 是按区位顺序排列的 3,755 个 GB2312 一级汉字。INT8 相位模型在 224,559 张汉字原图中答对 106,575 张，三份短程序均答对 0 张。

| 模型 | 字节 | 全量原图 | 汉字原图 | 抽样原位 | 81 处平均 | 最差位置 |
|:--|--:|--:|--:|--:|--:|--:|
| [mag154.py](models/mag154.py) | 154 | 3.68% | 0.00% | 3.58% | 3.54% | 3.43% |
| [phase301.py](models/phase301.py) | 301 | 12.75% | 0.00% | 12.61% | 12.52% | 11.85% |
| [phase360.py](models/phase360.py) | 360 | 14.48% | 0.00% | 14.76% | 14.69% | 14.19% |
| [相位 INT8](models/g.bin) | 717,596 | 59.57% | 47.46% | 59.74% | 59.22% | 56.90% |
| [双谱 INT8](models/b.bin) | 2,442,880 | 48.19% | 31.00% | 48.43% | 47.82% | 45.61% |

前三行按推理源码和权重的总大小计数，INT8 只计参数文件。全量原图共 340,882 张，最后三列都使用同一批 17,078 张分层样本。[逐位置表](results/positions.csv)另列出汉字与 EMNIST 两组结果。

## 短程序为什么失效

360 字节版在完整测试集上答对的 49,374 张全部是数字或字母。它从未输出过汉字。这个程序对应汉字的最小指数为 73，偶数底数取这些次幂时，在 64 位整数回绕运算下全部归零。结果是 **180 个特征中有 165 个对所有汉字的权重都为零**。[诊断表](results/compact_diagnostics.json)记录了三份程序的统计。类别顺序、类别频率和搜索预算也可能影响结果，本实验没有单独分离这些因素。

## 评测口径

- **输入**。训练图共 1,596,505 张，其中 EMNIST 有 697,932 张，汉字有 898,573 张。汉字训练集与测试集分别来自 240 位和 60 位不同的书写者。[render.py](render.py) 将笔迹做位置和尺度标准化，在 84 × 84 画布渲染后降采样为 28 × 28 灰度图，之后才施加平移。模型只看单个静态字符，这些结果不能直接推及整页中文 OCR。
- **训练**。相位和双谱模型分别使用 180 维和 632 维特征，保存 INT8 权重、逐类缩放因子和偏置。每轮将汉字分为 60 组，每组包含全部 62 个 EMNIST 候选类别。推理时同时对所有类别打分。
- **平移**。固定随机种子 3817，每个汉字抽 3 张，每个 EMNIST 类别约抽 5%，合计 11,265 张汉字和 5,813 张数字与字母。横纵各移动 −4 至 +4 像素，空白补零，越界裁切。在未丢失非零像素的 712,867 组非原位对照中，五个模型都保持原预测，其中也包含预测错误的样本。

## 复现

1. 按[字母实验的数据说明](../EMNIST-ByClass/README.zh-CN.md)完成 `data_io.py` 步骤。四个 gzip 文件可留在 `../EMNIST-ByClass/data/`。
2. 阅读 [CASIA 学术用途条件](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)，从 [CASIA-OLHWDB1.1](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) 获取在线手写单字的 POT 轨迹档案。在 `EMNIST-Hanzi/` 下创建 `data/` 目录，将 `Pot1.1Train.zip` 和 `Pot1.1Test.zip` 原样放入，无需解压。
3. 从仓库根目录运行以下命令。参考环境为 64 位 Python 3.12.10、NumPy 2.5.0、Pillow 12.2.0 和 CPU。

```bash
cd EMNIST-Hanzi
python -m pip install -r requirements.txt
python render.py
python evaluate.py
python verify.py
python report.py --run
```

`verify.py` 校验压缩包哈希、书写者划分、抽样、裁切标记、预测和汇总结果。每份短程序在 400 张原图上直接运行，五个模型另在每个位置抽 24 张图片，用独立特征实现复算。

新结果写入 `run/`。安装依赖后，直接执行 `python report.py` 可从公开表格生成离线报告，无需下载数据。

**可选训练**。请在单独副本中准备数据并渲染，再依次运行 `python dataset.py train`、`python train.py`、`python compact.py`。这会写入约 5.65 GB 特征缓存，替换模型文件，再按上述命令重跑评测与校验。

## 数据来源

C.-L. Liu, F. Yin, D.-H. Wang and Q.-F. Wang, *CASIA Online and Offline Chinese Handwriting Databases*, ICDAR 2011, pp. 37–41.

G. Cohen, S. Afshar, J. Tapson and A. van Schaik, *EMNIST: Extending MNIST to handwritten letters*, IJCNN 2017.

项目代码采用 [MIT 协议](../LICENSE)。数据集沿用各自的使用条款。仓库不含原始样本、渲染后的手写图像或书写者记录。
