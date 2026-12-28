# Tiny Shift MNIST

[中文说明](README.zh-CN.md) · [358-byte source](phase358.py) · [Per-position results](results/positions.csv) · [MIT](LICENSE)

How small can a digit classifier be if the digit can move? A **358-byte NumPy program**, including its weights, gets at least **95.25%** accuracy at each of 81 positions on the MNIST test set. It uses Fourier phase to compensate for position without computing a centroid or moving the input.

Of the five programs here, **299 bytes** is the smallest that clears 95% on both the original images and the grid average. The 154-byte challenge remains open.

## Results on 10,000 digits

| Program | Total bytes | Weight bytes included | Original | Grid mean | Worst position | Correct at all 81 |
|:--|--:|--:|--:|--:|--:|--:|
| [mag153.py](mag153.py) | 153 | 72 | 66.12% | 65.94% | 64.94% | 61.91% |
| [phase260.py](phase260.py) | 260 | 90 | 93.27% | 93.12% | 92.28% | 91.32% |
| [phase299.py](phase299.py) | **299** | 120 | 95.17% | 95.06% | 94.51% | 93.83% |
| [phase339.py](phase339.py) | 339 | 160 | 95.48% | 95.38% | 94.87% | 94.20% |
| [phase358.py](phase358.py) | **358** | 180 | **95.95%** | **95.84%** | **95.25%** | **94.80%** |

The last two columns answer different questions. At the hardest position for `phase358.py` (four pixels down and right), 9,525 images were classified correctly. Across all positions, 9,480 images stayed correct every time.

- **Grid.** Move each image by every combination of integer offsets from −4 through +4 on both axes, including the original. Fill empty pixels with zeros and crop at the boundary. All positions include all 10,000 images, even when a stroke is clipped.
- **Consistency.** Of 800,000 nonzero shifts, 680,774 preserved every nonzero pixel. Each program changed its prediction **zero times** on those pairs. A consistently wrong prediction still counts as consistent.
- **Size.** Count the exact ASCII file including its NumPy import, preprocessing, weight string, scoring and assignment to `p`. The caller supplies a single 28 × 28 `uint8` array `X` with black background. Python, NumPy, training and evaluation are outside that budget. Keep LF line endings and no final newline in the five classifiers.

## Try five images

Use a clean 64-bit Python environment. The reference run used Python 3.12.10 and NumPy 2.5.0 on CPU.

```bash
git clone https://github.com/AfonsoZhang/tiny-shift-mnist.git
cd tiny-shift-mnist
python -m pip install -r requirements.txt
python download.py
```

Run this in Python from the repository root. Each short program expects `X` in its namespace. The helper supplies it and checks the source hashes.

```python
from audit import dataset, literal, shift

x, y = dataset()
for dy, dx in [(0, 0), (2, -3), (4, 4)]:
    images = shift(x[:5], dy, dx)
    print((dy, dx), literal(4, images))  # phase358.py
print("Labels", y[:5])
```

## Reproduce the table

```bash
python literal_check.py
python grid.py
python verify.py
```

1. `literal_check.py` executes all five source files on every original test image and compares the 50,000 predictions with the faster batch evaluator.
2. `grid.py` computes 4,050,000 predictions in batches. It also checks 16 images per position and program against direct execution.
3. `verify.py` checks the fresh run against the committed [metrics and hashes](results/metrics.json) and [405 position counts](results/positions.csv), including 3,240 further direct checks. Run Python without `-O` so assertions are enabled.

Generated predictions and summaries stay in `run/`. The reference files in `results/` are kept separate. If automatic download fails, place the two original `t10k-*.gz` files from [fgnt/mnist](https://github.com/fgnt/mnist) in `data/` and run `python download.py` to verify them.

## How the programs work

`mag153.py` keeps 72 Fourier magnitudes. This removes shift-related phase but also loses information about orientation. The other programs multiply the image by nested gradients, transform the result and use the first horizontal and vertical Fourier harmonics of the image to cancel the phase shift. A two-pixel zero border supports the finite differences. The 260-byte variant keeps real parts only. The larger variants use both real and imaginary components.

Each printable byte generates ten class weights by taking powers 11 through 20 with signed 64-bit overflow. The programs use fresh weight strings. The encoding idea and gradient features were inspired by [Miles Cranmer’s 154-byte classifier](https://x.com/MilesCranmer/status/2137236204248764563).

### Optional weight search

```bash
python download.py --train
python refit.py mag153 phase299
```

Pass any of the five program names without `.py`, or omit names to fit all five. [solve.py](solve.py) searches printable bytes using a quadratic approximation. [refine.py](refine.py) evaluates proposed pairs of replacements on minibatches. Outputs go to `refit/`. Floating-point differences can change the search trajectory.

The first 50,000 training images were used for fitting and the last 10,000 for validation. The published results use the five frozen programs. Earlier experiments used the same public test set, so these numbers are exploratory benchmark results.

## Open challenge

Can a program fit in **154 bytes including weights**, reach **95% original accuracy** and keep every prediction unchanged on the intact pairs above? Include byte counts, evaluation code, worst-position accuracy and how you selected the model. Use the same raw input, avoid external weights, explicit recentering and position search, and keep the test set out of fitting.

These experiments establish no size lower bound. Phase compensation requires nonzero reference harmonics and can fail on blank or specially symmetric inputs. The grid does not test subpixel motion, rotation, scale or background clutter.

## License and data

The project code and embedded weights are available under the [MIT License](LICENSE). MNIST was assembled from NIST data by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The dataset is downloaded separately and retains its own [terms](https://keras.io/api/datasets/mnist/). The repository contains aggregate results only.
