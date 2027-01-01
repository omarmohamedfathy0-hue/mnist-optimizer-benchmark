# MNIST optimizer benchmark

[![Numerical regression tests](https://github.com/omarmohamedfathy0-hue/mnist-optimizer-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/omarmohamedfathy0-hue/mnist-optimizer-benchmark/actions/workflows/tests.yml)

How much does the optimizer change digit recognition when four networks start with identical weights and see the same minibatches? This NumPy experiment implements forward propagation, backpropagation, and four update rules for a fully connected network. It builds on a classroom exercise and uses a separate validation set to choose which model gets tested.

## Results

Adam scored **96.50% on validation** after 1,000 updates. The selected network correctly classified **9,680 of 10,000** held-out test images. AdaGrad led at step 100, and the two reached the same validation accuracy halfway through training.

| Optimizer | Starting learning rate | Step 100 | Step 500 | Step 1,000 |
| --- | ---: | ---: | ---: | ---: |
| SGD | 0.010 | 56.53% | 83.15% | 85.21% |
| Momentum | 0.010 | 86.68% | 93.88% | 94.53% |
| AdaGrad | 0.010 | 91.52% | 95.36% | 95.72% |
| Adam | 0.001 | 90.77% | 95.36% | **96.50%** |

All columns labeled by step report validation accuracy. [See the full run record](reports/seed42.json) for all 10 checkpoints.

## Method

- Flatten each 28 × 28 grayscale image and divide pixel values by 255. Four 100-unit ReLU layers feed 10 logits and a numerically stable softmax cross-entropy loss.
- Shuffle the 60,000 training examples with seed 42. Set aside 10,000 for validation. Draw batches of 128 with replacement from the remaining 50,000.
- Copy the same He-initialized weights to every model. Reuse each sampled batch across all four optimizers, with independent optimizer state.
- Halve the learning rate every 200 updates for SGD, momentum and AdaGrad. Momentum uses a coefficient of 0.9. Adam uses a fixed base rate and bias-corrected moments with decay factors 0.9 and 0.999.
- Select the highest validation accuracy at the final update. Load the official test images only after selection.

Learning rates and schedules differ across methods. The comparison measures these four configurations at one seed and cannot establish that any optimizer is generally superior.

## Reproduce

Use Python 3.11 or 3.12 and put the original MNIST gzip files in a local `data/` directory. Use the MNIST dataset by Yann LeCun, Corinna Cortes and Christopher Burges. A local torchvision installation may already have the files in `MNIST/raw/`. The data stays outside version control.

~~~text
data/
    train-images-idx3-ubyte.gz
    train-labels-idx1-ubyte.gz
    t10k-images-idx3-ubyte.gz
    t10k-labels-idx1-ubyte.gz
~~~

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --data data --seed 42 --steps 1000
~~~

The tests run on generated inputs, including a finite-difference check for every weight and bias in a small network. The benchmark writes `runs/results.json` by default. Use `--steps 20` for a quick check. For an exact comparison, the reference run used Python 3.12, NumPy 2.4.4 and single-threaded BLAS. Hardware and numerical libraries can affect training.

GitHub Actions runs these numerical regression tests on Python 3.11 and 3.12 for every push to main and every pull request. The checks use generated inputs and do not download MNIST or retrain the full benchmark.

