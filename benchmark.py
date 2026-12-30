"""Compare four optimizers from a shared initialization on local MNIST IDX files."""
import argparse
import gzip
import json
from pathlib import Path
import struct

import numpy as np

RATES = {"sgd": 0.01, "momentum": 0.01, "adagrad": 0.01, "adam": 0.001}


def load_split(folder, split, size):
    """Read the original compressed images and class IDs without unpickling data."""
    with gzip.open(folder / f"{split}-images-idx3-ubyte.gz", "rb") as f:
        if f.read(16) != struct.pack(">4I", 2051, size, 28, 28):
            raise ValueError(f"Invalid {split} image header")
        x = np.frombuffer(f.read(size * 784 + 1), dtype=np.uint8)
    with gzip.open(folder / f"{split}-labels-idx1-ubyte.gz", "rb") as f:
        if f.read(8) != struct.pack(">2I", 2049, size):
            raise ValueError(f"Invalid {split} label header")
        y = np.frombuffer(f.read(size + 1), dtype=np.uint8)
    if x.size != size * 784 or y.size != size or np.any(y > 9):
        raise ValueError(f"Invalid {split} payload")
    return x.reshape(size, 784).astype(np.float32) / 255, y


def initialize(rng, widths=(784, 100, 100, 100, 100, 10)):
    params = []
    for fan_in, fan_out in zip(widths, widths[1:]):
        w = rng.normal(0, (2 / fan_in) ** 0.5, (fan_in, fan_out))
        params.extend([w.astype(np.float32), np.zeros(fan_out, dtype=np.float32)])
    return params


def forward(params, x):
    activations = [x]
    for index in range(0, len(params), 2):
        z = activations[-1] @ params[index] + params[index + 1]
        activations.append(np.maximum(z, 0) if index < len(params) - 2 else z)
    return activations


def loss_and_gradients(params, x, y):
    activations = forward(params, x)
    logits = activations.pop()
    shifted = logits - logits.max(axis=1, keepdims=True)
    scores = np.exp(shifted)
    totals = scores.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = (np.log(totals[:, 0]) - shifted[rows, y]).mean()
    delta = scores / totals
    delta[rows, y] -= 1
    delta /= len(y)
    grads = [None] * len(params)
    for i in reversed(range(0, len(params), 2)):
        inputs = activations.pop()
        grads[i] = inputs.T @ delta
        grads[i + 1] = delta.sum(axis=0)
        if i:
            delta = (delta @ params[i].T) * (inputs > 0)
    return float(loss), grads


class Optimizer:
    def __init__(self, name, params):
        self.name = name
        self.base_lr = RATES[name]
        self.first = [np.zeros_like(p) for p in params]
        self.second = [np.zeros_like(p) for p in params]
        self.steps = 0

    def step(self, params, grads):
        lr = self.base_lr
        if self.name != "adam":
            lr *= 0.5 ** (self.steps // 200)
        self.steps += 1
        for p, g, m, v in zip(params, grads, self.first, self.second, strict=True):
            if self.name == "sgd":
                p -= lr * g
            elif self.name == "momentum":
                m *= 0.9
                m -= lr * g
                p += m
            elif self.name == "adagrad":
                v += g * g
                p -= lr * g / (np.sqrt(v) + 1e-8)
            else:
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** self.steps)
                v_hat = v / (1 - 0.999 ** self.steps)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def accuracy(params, x, y):
    correct = 0
    for start in range(0, len(y), 512):
        chunk = slice(start, start + 512)
        pred = forward(params, x[chunk])[-1].argmax(axis=1)
        correct += np.count_nonzero(pred == y[chunk])
    return correct / len(y)


def train(x, y, *, steps, seed, n_val=10_000, batch_size=128,
          widths=(784, 100, 100, 100, 100, 10)):
    if not 0 < n_val < len(y) or steps < 1 or batch_size < 1:
        raise ValueError("Need nonempty splits, positive steps and a positive batch size")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    val_idx, train_idx = order[:n_val], order[n_val:]
    x_val, y_val = x[val_idx], y[val_idx]
    initial = initialize(rng, widths)
    models = {name: [p.copy() for p in initial] for name in RATES}
    optimizers = {name: Optimizer(name, params) for name, params in models.items()}
    history = []
    for step in range(1, steps + 1):
        batch = rng.choice(train_idx, batch_size, replace=True)
        x_batch, y_batch = x[batch], y[batch]
        scores = {}
        for name, params in models.items():
            loss, grads = loss_and_gradients(params, x_batch, y_batch)
            if not np.isfinite(loss):
                raise ValueError(f"Non-finite loss for {name} at step {step}")
            optimizers[name].step(params, grads)
            if step % 100 == 0 or step == steps:
                scores[name] = accuracy(params, x_val, y_val)
        if scores:
            history.append({"step": step, "validation_accuracy": scores})
    winner = max(scores, key=scores.get)
    return models[winner], {"steps": steps, "seed": seed, "batch_size": batch_size,
                            "training_size": len(train_idx), "validation_size": len(val_idx),
                            "history": history, "selected": winner}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/results.json"))
    args = parser.parse_args()
    x, y = load_split(args.data, "train", 60_000)
    model, report = train(x, y, steps=args.steps, seed=args.seed)
    # Reserve the official test set for the selected optimizer only.
    test_x, test_y = load_split(args.data, "t10k", 10_000)
    report["test_size"] = len(test_y)
    report["test_accuracy"] = accuracy(model, test_x, test_y)
    report["numpy"] = np.__version__
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['selected']} | test accuracy {report['test_accuracy']:.2%}")
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()

