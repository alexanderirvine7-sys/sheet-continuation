import json
import unittest

import numpy as np
from sheet_continuation.locate import locate


class TestLocate(unittest.TestCase):
    def test_xyz_order_and_grid_order(self):
        g = np.zeros((2, 4, 3), dtype=np.uint16)
        g[1, 3] = [9, 7, 1]
        hit = locate(g, [10, 7, 1], 1)
        self.assertEqual((hit["row"], hit["column"]), (1, 3))
        self.assertEqual(hit["distance"], 1)
        self.assertEqual(hit["vertex_xyz"], [9, 7, 1])
        self.assertFalse(hit["uncertain"])
        json.dumps(hit, allow_nan=False)

    def test_invalid_and_masked(self):
        g = [[[-1, -1, -1], [1, -1, 1], [1, 1, np.nan], [np.inf, 1, 1], [1e100, 0, 0], [6, 8, 0]]]
        hit = locate(g, [0, 0, 0])
        self.assertEqual(hit["column"], 5)
        self.assertEqual(hit["distance"], 10)
        self.assertIsNone(hit["runner_up"])
        self.assertIsNone(hit["runner_up_distance"])
        json.dumps(hit, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "no valid"):
            locate([g[0][:-1]], [0, 0, 0])

    def test_tie_and_duplicate(self):
        for x in (1, 3):
            with self.assertRaisesRegex(ValueError, "Tied"):
                locate([[[1, 0, 0], [x, 0, 0]]], [2, 0, 0])

    def test_rounding_uncertainty_and_limit(self):
        g = [[[1, 0, 0], [4, 0, 0]]]
        hit = locate(g, [2, 0, 0], 1)
        self.assertTrue(hit["uncertain"])
        self.assertEqual(hit["runner_up"], [0, 1])
        self.assertEqual(hit["runner_up_distance"], 2)
        self.assertEqual(locate(g, [1, 0, 0], 0)["distance"], 0)
        with self.assertRaisesRegex(ValueError, "limit"):
            locate(g, [2, 0, 0], 0.999)
        with self.assertRaisesRegex(ValueError, "limit"):
            locate(g, [29, 0, 0])

    def test_input_checks(self):
        g = np.zeros((1, 1, 3))
        for q in (
            [0, 0],
            [[0, 0, 0]],
            [0, 0, 0, 0],
            [-1, 0, 0],
            [2**31, 0, 0],
            [0, np.nan, 0],
            [0, 0, np.inf],
        ):
            with self.assertRaises(ValueError):
                locate(g, q)
        for cap in (-1, np.nan, np.inf, 2**31):
            with self.assertRaises(ValueError):
                locate(g, [0, 0, 0], cap)
        for bad in (np.zeros((0, 1, 3)), np.ones((2, 4)), np.zeros((1, 2, 4))):
            with self.assertRaises(ValueError):
                locate(bad, [0, 0, 0])

    def test_chunk_boundary(self):
        g = np.full((513, 512, 3), -1, dtype=np.float32)
        g[511, 10] = [9, 2, 1]
        g[512, 17] = [9, 3, 1]
        hit = locate(g, [9, 3, 1])
        self.assertEqual((hit["row"], hit["column"]), (512, 17))
        self.assertEqual(hit["runner_up"], [511, 10])
        g[512, 17] = g[511, 10]
        with self.assertRaisesRegex(ValueError, "Tied"):
            locate(g, [9, 2, 1])


if __name__ == "__main__":
    unittest.main()
