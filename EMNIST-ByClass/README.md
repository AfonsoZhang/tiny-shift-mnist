# Digits and letters · EMNIST ByClass

[中文说明](README.zh-CN.md) · [Project home](../README.md) · [Offline report in Chinese](EMNIST-ByClass.html) · [Classes](results/classes.csv) · [Positions](results/positions.csv) · [Summary and hashes](results/summary.json)

The INT8 bispectrum classifier got **43,266 of 58,405 letters right**. The 358-byte program got 18,202 right. Both always choose from the same 62 labels, including digits, uppercase letters and lowercase letters. Letter accuracy counts only test images whose true label is a letter.

| Model | Bytes | Full test | Letters only | Grid mean | Worst position |
|:--|--:|--:|--:|--:|--:|
| [mag153.py](models/mag153.py) | 153 | 17.15% | 0.47% | 17.15% | 16.71% |
| [phase299.py](models/phase299.py) | 299 | 49.84% | 22.75% | 49.63% | 48.17% |
| [phase358.py](models/phase358.py) | 358 | 56.11% | 31.17% | 55.85% | 54.23% |
| [Phase INT8](models/phase.bin) | 11,656 | 82.59% | 72.27% | 82.26% | 81.11% |
| [Bispectrum INT8](models/bispectrum.bin) | 39,680 | 83.29% | 74.08% | 82.81% | 81.22% |

The first three sizes include code and weights. INT8 sizes cover the weight matrix, scales and biases. The phase and bispectrum models use 180 and 632 features, respectively. The compact and INT8 versions differ in fitting and normalization as well as weight representation.

## Evaluation

All five models were fitted on 697,932 training images without shift augmentation. A transpose restores the writing orientation. The first ten labels are digits, followed by A–Z and a–z. Case matters. In a separate [rescore](results/summary.json) that accepts either case, the bispectrum model gets 87.64% overall.

Every offset in the 9 × 9 grid uses all 116,323 test images. Each axis ranges from −4 to +4 pixels. Right and down are positive. Empty areas are filled with zero and strokes may be clipped. Of the 9,305,840 nonzero shifts, 3,373,167 preserved all ink. Each model changed its prediction zero times on those pairs. See [the effect of clipping](results/ink_effects.csv).

## Run the experiment

Download the binary [gzip.zip](https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip) from [NIST EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset). From the repository root, replace the archive path below. The reference environment used 64-bit Python 3.12.10 and NumPy 2.5.0 on CPU.

```bash
cd EMNIST-ByClass
python -m pip install -r requirements.txt
python data_io.py /path/to/gzip.zip
python evaluate.py 7
python verify.py
python crop_analysis.py
python report.py --run
```

The last argument to `evaluate.py` controls the worker count. A smaller value uses fewer threads. The evaluation verifies source predictions on 12 images per position for each compact classifier. `verify.py` checks 96 images per position with a second implementation and audits the saved predictions. Optionally run `python literal_check.py` after evaluation for direct execution on all original images. The [recorded direct check](results/literal.json) found no mismatches.

The committed tables in `results/` stay separate from new output in `run/`. Run `python report.py` to build the offline HTML from committed tables without data. Use a fresh directory for changes to the feature code because `checkpoints/` caches predictions.

**Optional training.** In a separate copy with prepared data, run `python train.py` followed by `python train_small.py` and repeat the evaluation. This replaces files under `models/` and needs about 704 MB for the compact feature cache. Discrete search can vary across numerical libraries.

## Source

G. Cohen, S. Afshar, J. Tapson and A. van Schaik, *EMNIST: Extending MNIST to handwritten letters*, IJCNN 2017. Data files are obtained separately. See the [project license](../LICENSE).
