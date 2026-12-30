import gzip
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark import Optimizer, RATES, initialize, load_split, loss_and_gradients, train


class BenchmarkTests(unittest.TestCase):
    def test_backprop_matches_central_differences(self):
        rng = np.random.default_rng(12)
        params = [array.astype(float) for array in initialize(rng, (3, 4, 2))]
        x, y = rng.normal(size=(8, 3)), np.arange(8) % 2
        _, gradients = loss_and_gradients(params, x, y)
        h = 1e-5
        for p, grad in zip(params, gradients, strict=True):
            for index in np.ndindex(p.shape):
                value = p[index]
                p[index] = value + h
                hi, _ = loss_and_gradients(params, x, y)
                p[index] = value - h
                lo, _ = loss_and_gradients(params, x, y)
                p[index] = value
                self.assertAlmostEqual((hi - lo) / (2 * h), grad[index], places=6)

    def test_first_updates_and_momentum(self):
        for name in RATES:
            params = [np.array([1.0])]
            optimizer = Optimizer(name, params)
            optimizer.step(params, [np.array([2.0])])
            expected = {"sgd": 0.98, "momentum": 0.98, "adagrad": 0.99, "adam": 0.999}
            self.assertAlmostEqual(params[0][0], expected[name])
            if name == "momentum":
                optimizer.step(params, [np.array([0.0])])
                self.assertAlmostEqual(params[0][0], 0.962)

    def test_seeded_selection(self):
        x = np.random.default_rng(1).normal(size=(50, 3)).astype(np.float32)
        y = (x[:, 0] > 0).astype(int)
        cfg = dict(steps=5, seed=42, n_val=10, batch_size=4, widths=(3, 4, 2))
        model, a = train(x, y, **cfg)
        repeat, b = train(x, y, **cfg)
        self.assertEqual(a, b)
        for left, right in zip(model, repeat, strict=True):
            np.testing.assert_array_equal(left, right)
        scores = a["history"][-1]["validation_accuracy"]
        self.assertEqual(set(scores), set(RATES))
        self.assertEqual(scores[a["selected"]], max(scores.values()))
        self.assertNotIn("test_accuracy", a)

    def test_idx_reading_and_invalid_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            images = folder / "train-images-idx3-ubyte.gz"
            labels = folder / "train-labels-idx1-ubyte.gz"
            images.write_bytes(gzip.compress(struct.pack(">4I", 2051, 1, 28, 28) + bytes([255]) * 784))
            header = struct.pack(">2I", 2049, 1)
            labels.write_bytes(gzip.compress(header + bytes([9])))
            x, y = load_split(folder, "train", 1)
            self.assertEqual(x.shape, (1, 784))
            self.assertAlmostEqual(x.mean(), 1.0)
            self.assertEqual(y.tolist(), [9])
            labels.write_bytes(gzip.compress(header + bytes([10])))
            with self.assertRaises(ValueError):
                load_split(folder, "train", 1)


if __name__ == "__main__":
    unittest.main()

