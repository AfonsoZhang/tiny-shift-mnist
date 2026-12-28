# 数字与大小写英文字母 · EMNIST ByClass

[English](README.md) · [项目首页](../README.zh-CN.md) · [离线报告](EMNIST-ByClass.html) · [逐类统计](results/classes.csv) · [位置统计](results/positions.csv) · [汇总与哈希](results/summary.json)

在 58,405 张字母原图中，INT8 双谱模型答对 **43,266 张**，358 字节版答对 18,202 张。所有模型始终从 62 类中选一个，涵盖数字、大写字母和小写字母。表中“字母原图”只按真实标签筛选样本。

| 模型 | 字节 | 全量原图 | 字母原图 | 81 处平均 | 最差位置 |
|:--|--:|--:|--:|--:|--:|
| [mag153.py](models/mag153.py) | 153 | 17.15% | 0.47% | 17.15% | 16.71% |
| [phase299.py](models/phase299.py) | 299 | 49.84% | 22.75% | 49.63% | 48.17% |
| [phase358.py](models/phase358.py) | 358 | 56.11% | 31.17% | 55.85% | 54.23% |
| [相位 INT8](models/phase.bin) | 11,656 | 82.59% | 72.27% | 82.26% | 81.11% |
| [双谱 INT8](models/bispectrum.bin) | 39,680 | 83.29% | 74.08% | 82.81% | 81.22% |

前三行统计推理代码和内嵌权重的总字节，INT8 只统计权重矩阵、缩放因子及偏置。相位和双谱模型分别使用 180 和 632 个特征。短程序与 INT8 模型还采用了不同的归一化与训练方法。

## 评测口径

训练集有 697,932 张图，没有平移增强。输入统一转置一次以恢复书写方向。类别顺序是 0–9、A–Z、a–z，严格区分大小写。另将原预测按忽略大小写的规则[重新计分](results/summary.json)，双谱模型的总体准确率为 87.64%。

每个位置都测试全部 116,323 张图。横纵各移动 −4 至 +4 像素，向右和向下为正，空白补零，越界裁切。9,305,840 组非原位对照中，3,373,167 组完整保留所有非零像素，五个模型在这些对照中各自改判 0 次。另见[裁切影响](results/ink_effects.csv)。

## 复现

从 [NIST EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) 获取二进制压缩包 [gzip.zip](https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip)。从仓库根目录开始运行，替换第三行的压缩包路径。参考环境为 64 位 Python 3.12.10、NumPy 2.5.0 和 CPU。

```bash
cd EMNIST-ByClass
python -m pip install -r requirements.txt
python data_io.py /path/to/gzip.zip
python evaluate.py 7
python verify.py
python crop_analysis.py
python report.py --run
```

`evaluate.py` 最后的数字是线程数，可按需调低。每个位置对每份短程序抽取 12 张图做源码核对。`verify.py` 检查已保存的预测，并在每个位置抽 96 张图用独立实现复算。评测后可选跑 `python literal_check.py`，对全部原图直接执行三份短程序。[已保存的核对记录](results/literal.json)显示零差异。

新结果写入 `run/`，原始表格保留在 `results/`。无需数据集即可执行 `python report.py`，从原始表格生成离线报告。修改特征代码后请在无旧 `checkpoints/` 的目录重算。

**可选训练**。另用一份已准备数据的副本，依次运行 `python train.py`、`python train_small.py`，再重复评测。这会替换 `models/` 下的模型。特征缓存约 704 MB，数值库差异可能影响离散搜索。

## 数据来源

G. Cohen, S. Afshar, J. Tapson and A. van Schaik, *EMNIST: Extending MNIST to handwritten letters*, IJCNN 2017. 数据集单独获取，代码见[项目许可](../LICENSE)。
