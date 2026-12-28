# Handwritten Chinese characters, letters and digits

[中文说明](README.zh-CN.md) · [Project home](../README.md) · [Offline report in Chinese](EMNIST-Hanzi.html) · [Classes](results/classes.csv) · [Positions](results/positions.csv) · [Summary and hashes](results/summary.json)

Each prediction chooses among **3,817 labels**. Labels 0–61 are the EMNIST ByClass digits and letters. Labels 62–3,816 cover the 3,755 GB2312 level-1 Chinese characters in code order. The INT8 phase model classified 106,575 of 224,559 Hanzi correctly. All three short programs scored zero on this subset.

| Model | Bytes | Full test | Hanzi only | Grid sample at origin | Grid mean | Worst position |
|:--|--:|--:|--:|--:|--:|--:|
| [mag154.py](models/mag154.py) | 154 | 3.68% | 0.00% | 3.58% | 3.54% | 3.43% |
| [phase301.py](models/phase301.py) | 301 | 12.75% | 0.00% | 12.61% | 12.52% | 11.85% |
| [phase360.py](models/phase360.py) | 360 | 14.48% | 0.00% | 14.76% | 14.69% | 14.19% |
| [Phase INT8](models/g.bin) | 717,596 | 59.57% | 47.46% | 59.74% | 59.22% | 56.90% |
| [Bispectrum INT8](models/b.bin) | 2,442,880 | 48.19% | 31.00% | 48.43% | 47.82% | 45.61% |

The first three rows count inference code and weights together. INT8 rows count parameters only. The full test covers 340,882 images. The last three columns use the same 17,078-image sample. The [per-position table](results/positions.csv) provides separate rows for Hanzi and EMNIST.

## Where compact encoding breaks down

The 360-byte program got 49,374 test images right, all digits or letters. It never output a Chinese character. Hanzi weights use powers starting at 73 in this program. With signed 64-bit overflow, every even base raised to these powers becomes zero. **165 of 180 features** therefore contributed zero to every Hanzi score. The [diagnostics](results/compact_diagnostics.json) show the counts for all three programs. The experiment does not isolate this effect from label order, class frequencies or search budget.

## What the test measures

- **Inputs.** The 1,596,505 training examples combine 697,932 EMNIST images and 898,573 Hanzi. The Hanzi training and test sets use 240 and 60 disjoint writers. Before testing shifts, [render.py](render.py) scales and positions the pen trajectories on an 84 × 84 canvas and downsamples to grayscale at 28 × 28. The classifier sees one static character. These results do not measure document OCR.
- **Training.** The 180-feature phase and 632-feature bispectrum classifiers use INT8 weight matrices with per-class scales and biases. Each epoch groups the Hanzi into 60 blocks. Each block includes all 62 EMNIST labels. Inference scores all classes at once.
- **Shifts.** Seed 3817 selects three images per Hanzi and about 5% per EMNIST class (11,265 + 5,813). The 81 offsets cover −4 through +4 on each axis with zero fill and cropping. All five models kept their original prediction on all 712,867 nonzero shifts that preserved every nonzero pixel. This includes incorrect predictions.

## Reproduce

1. Follow the [EMNIST data setup](../EMNIST-ByClass/README.md) through `data_io.py`. The four gzip files can remain in `../EMNIST-ByClass/data/`.
2. Read the [CASIA academic research conditions](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html). Obtain the online character samples from [CASIA-OLHWDB1.1](https://nlpr.ia.ac.cn/databases/handwriting/Download.html). Put the unopened `Pot1.1Train.zip` and `Pot1.1Test.zip` in a new `EMNIST-Hanzi/data/` directory. Use the POT archives containing pen trajectories.
3. From the repository root, run the following commands. The reference run used 64-bit Python 3.12.10, NumPy 2.5.0 and Pillow 12.2.0 on CPU.

```bash
cd EMNIST-Hanzi
python -m pip install -r requirements.txt
python render.py
python evaluate.py
python verify.py
python report.py --run
```

`verify.py` checks archive hashes, the writer split, the sample, clipping flags, predictions and summary counts. It directly runs each short program on 400 original images and checks all five models on 24 images per position with an independent feature implementation.

Outputs go to `run/`. To generate the offline HTML from the published tables alone, run `python report.py` without the flag after installing the dependencies. The raw datasets are unnecessary for this step.

**Optional training.** Use a separate copy with prepared data. After rendering, run `python dataset.py train`, `python train.py` and `python compact.py` in order. This writes about 5.65 GB of feature caches and replaces the models. Then rerun evaluation and verification.

## Sources

C.-L. Liu, F. Yin, D.-H. Wang and Q.-F. Wang, *CASIA Online and Offline Chinese Handwriting Databases*, ICDAR 2011, pp. 37–41.

G. Cohen, S. Afshar, J. Tapson and A. van Schaik, *EMNIST: Extending MNIST to handwritten letters*, IJCNN 2017.

The [MIT License](../LICENSE) covers this project's code. The datasets have separate terms. This directory includes no raw samples, rendered handwriting or writer records.
