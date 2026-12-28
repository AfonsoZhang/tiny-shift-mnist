# Tiny Shift MNIST

[English](README.md) · [MNIST](results/metrics.json) · [数字与字母](EMNIST-ByClass/README.zh-CN.md) · [汉字联合实验](EMNIST-Hanzi/README.zh-CN.md) · [MIT](LICENSE)

**手写字符在 28 × 28 画布上移动后，几百字节的程序还能认出来吗？** 我们从手写数字开始，加入大小写英文字母，再加入 3,755 个手写汉字。每项实验都测试了五个模型。三个实验都表明，完整保留笔画时，模型可以始终给出相同的预测，也可能始终答错。

## 三组实验的代表结果

| 任务 | 类别数 | 大小 | 全量原图 | 81 个位置平均 | 最差位置 |
|:--|--:|--:|--:|--:|--:|
| MNIST | 10 | [358 B](phase358.py) | 95.95% | 95.84% | 95.25% |
| EMNIST | 62 | [358 B](EMNIST-ByClass/models/phase358.py) | 56.11% | 55.85% | 54.23% |
| EMNIST | 62 | [INT8 · 39,680 B](EMNIST-ByClass/models/bispectrum.bin) | 83.29% | 82.81% | 81.22% |
| EMNIST + Hanzi | 3,817 | [360 B](EMNIST-Hanzi/models/phase360.py) | 14.48% | 14.69% | 14.19% |
| EMNIST + Hanzi | 3,817 | [INT8 · 717,596 B](EMNIST-Hanzi/models/g.bin) | 59.57% | 59.22% | 56.90% |

短程序的大小包括**源码和内嵌权重**，INT8 版本仅统计**参数文件**。表中 62 类的 INT8 模型使用双谱特征，3,817 类的 INT8 模型使用相位补偿特征。不同任务分别拟合权重。

- **[英文字母](EMNIST-ByClass/README.zh-CN.md)**。只统计 58,405 张字母原图时，358 字节版答对 31.17%，INT8 双谱版答对 74.08%。两者都从全部 62 类中选择，并严格区分大小写。
- **[汉字](EMNIST-Hanzi/README.zh-CN.md)**。三个短程序在 224,559 张汉字原图上都答对 **0 张**。其中 360 字节版从未输出过汉字。INT8 相位版从全部 3,817 类中选择，答对 **106,575 张汉字（47.46%）**。

三项实验的原图测试分别覆盖 10,000、116,323 和 340,882 张图片。前两项在每个位置使用完整测试集，联合实验的平移网格使用固定的 **17,078 张分层样本**。INT8 相位版在这批样本原位的准确率为 59.74%。汉字笔迹在渲染时已做位置和尺度标准化，之后才测试平移。数据来源、抽样与训练方法也会影响跨任务比较。

在仓库根目录执行 `python check_extensions.py`，即可用 Python 标准库核对这十个新增模型的哈希、逐类统计和逐位置统计。两个实验目录都提供数据准备说明、训练代码、权重、评测脚本与离线报告。

## MNIST 手写数字

[358 字节版](phase358.py) 利用傅里叶相位抵消位移，无需计算质心或移动图片。在下面五个数字分类器中，**299 字节**是原图准确率和网格平均准确率都超过 95% 的最小版本。154 字节的目标仍然开放。

| 程序 | 总字节 | 其中权重字节 | 原图 | 81 个位置平均 | 最差位置 | 全部位置均答对 |
|:--|--:|--:|--:|--:|--:|--:|
| [mag153.py](mag153.py) | 153 | 72 | 66.12% | 65.94% | 64.94% | 61.91% |
| [phase260.py](phase260.py) | 260 | 90 | 93.27% | 93.12% | 92.28% | 91.32% |
| [phase299.py](phase299.py) | **299** | 120 | 95.17% | 95.06% | 94.51% | 93.83% |
| [phase339.py](phase339.py) | 339 | 160 | 95.48% | 95.38% | 94.87% | 94.20% |
| [phase358.py](phase358.py) | **358** | 180 | **95.95%** | **95.84%** | **95.25%** | **94.80%** |

最后两列的统计方式不同。358 字节版在最难的位置（向右、向下各移动 4 像素）答对 9,525 张。逐张检查同一幅图在所有位置的预测，有 9,480 张始终答对。

- **位置网格**。每个方向分别取 −4 至 +4 的整数位移，包含原点，共 81 种组合。空白处补零，超出画布的像素裁掉。即使笔画被裁切，每个位置仍按完整的 10,000 张图片计算准确率。
- **预测一致性**。排除原点后的 800,000 组对照中，有 680,774 组未损失任何非零像素。在这些对照中，五个程序各自改变预测的次数均为 0。始终答错的样本也可能保持一致。
- **字节口径**。直接计算 ASCII 源文件长度，包含 NumPy 导入、预处理、权重串、打分及结果赋值。调用方仅提供黑色背景、28 × 28 的单张 `uint8` 图片 `X`，输出为 `p`。Python、NumPy、训练和评测代码不计入。五个短程序使用 LF 换行，文件末尾不加换行。

### 先试五张数字图片

建议使用独立的 64 位 Python 环境。参考实验使用 Python 3.12.10、NumPy 2.5.0 和 CPU。

```bash
git clone https://github.com/AfonsoZhang/tiny-shift-mnist.git
cd tiny-shift-mnist
python -m pip install -r requirements.txt
python download.py
```

在仓库根目录启动 Python 并运行下面的示例。短程序需要调用方提供 `X`，这里由辅助函数传入并检查源码哈希。

```python
from audit import dataset, literal, shift

x, y = dataset()
for dy, dx in [(0, 0), (2, -3), (4, 4)]:
    images = shift(x[:5], dy, dx)
    print((dy, dx), literal(4, images))  # phase358.py
print("Labels", y[:5])
```

### 复现 MNIST 结果

```bash
python literal_check.py
python grid.py
python verify.py
```

1. `literal_check.py` 在每张原图上直接执行五个程序，将 50,000 条预测与批量实现逐一比较。
2. `grid.py` 批量计算 4,050,000 条预测。每个程序在每个位置另抽 16 张图片直接运行源码比对。
3. `verify.py` 将新结果与仓库中的[汇总指标和哈希](results/metrics.json)、[405 条逐位置统计](results/positions.csv)核对，并额外进行 3,240 次源码抽检。请保持 Python 断言开启，勿使用 `-O`。

新生成的预测和统计保存在 `run/`，原始参照保留在 `results/`。如果下载失败，可从 [fgnt/mnist 镜像](https://github.com/fgnt/mnist) 直接获取两个 `t10k-*.gz` 文件，保持压缩格式放入 `data/`，再执行 `python download.py` 完成校验。

### 数字分类方法和权重搜索

`mag153.py` 取 72 个傅里叶幅度，舍弃平移带来的相位变化，也损失部分方向信息。其余四个程序将原图与二次梯度相乘，做频域变换，再用原图横纵方向的两个一阶谐波补偿相位。外侧补两圈零，保证非零像素处的差分有足够的边界空间。260 字节版仅使用实部，较大的三个版本同时使用实部与虚部。

整数幂编码和梯度特征的灵感来自 [Miles Cranmer 的 154 字节分类器](https://x.com/MilesCranmer/status/2137236204248764563)。每个可打印字符的 ASCII 值分别取 11 到 20 次幂，利用有符号 64 位整数溢出生成十个类别权重。本项目五个程序的权重串均重新搜索得到。

如需重新拟合权重，可运行以下命令。

```bash
python download.py --train
python refit.py mag153 phase299
```

可以传入任意程序名，省略 `.py` 后缀。不传程序名会拟合全部五个版本。[solve.py](solve.py) 用二次近似搜索可打印字符，[refine.py](refine.py) 在小批量样本上评估成对替换。结果写入 `refit/`。浮点差异可能改变搜索轨迹。

按原始顺序使用训练集前 50,000 张拟合，后 10,000 张验证。表中结果来自五个固定程序。早期实验也使用过同一个公开测试集，因此这些结果属于探索性评测。

## MNIST 154 字节挑战

能否将**源码和权重合计控制在 154 字节内**，原图准确率达到 **95%**，并在上述无裁切对照中保持所有预测不变？欢迎提交程序、字节统计、评测方法、最差位置准确率及筛选过程。请使用相同原始输入，不使用外部权重、显式居中或多位置搜索，拟合时不使用测试集。

现有实验无法证明字节数的理论下界。相位补偿要求两个参考谐波非零，全黑图或某些对称输入可能出现退化。网格未测试亚像素平移、旋转、缩放或复杂背景。

## 许可与数据

项目代码采用 [MIT 协议](LICENSE)。各数据集请单独获取，沿用各自的许可条件。仓库不分发手写样本、原始笔迹或逐图标签。

- [MNIST](https://keras.io/api/datasets/mnist/) 由 Yann LeCun、Corinna Cortes 和 Christopher J. C. Burges 基于 NIST 数据整理。
- [EMNIST ByClass](https://www.nist.gov/itl/products-and-services/emnist-dataset) 见 G. Cohen 等，*EMNIST: Extending MNIST to handwritten letters*，IJCNN 2017。
- [CASIA-OLHWDB1.1](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) 请遵守[学术用途条件](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)。C.-L. Liu, F. Yin, D.-H. Wang and Q.-F. Wang, *CASIA Online and Offline Chinese Handwriting Databases*, ICDAR 2011, pp. 37–41.
