import unittest

import numpy as np

from adaptive_threshold import LOCAL_METHODS, local_reference, segment_adaptive
from demo import make_demo
from edges import label_regions, segment_edges, sobel_magnitude
from global_threshold import segment_global
from histogram import count_levels, find_peaks, smooth_counts


class SegmentationTests(unittest.TestCase):
    def test_edges_separate_closed_shapes(self):
        gray = np.asarray(make_demo('Контуры').convert('L'))
        result = segment_edges(gray, threshold=100)
        self.assertEqual(len(result.areas), 3)
        self.assertEqual(result.labels[0, 0], 0)
        self.assertEqual(len({result.labels[80, 100], result.labels[115, 350],
                              result.labels[263, 242]} - {0}), 3)
        self.assertTrue((result.labels[result.boundaries] == 0).all())

    def test_open_boundary_touches_exterior(self):
        walls = np.zeros((7, 7), dtype=bool)
        walls[:6, 1] = walls[:6, 5] = True
        walls[5, 1:6] = True
        self.assertEqual(label_regions(walls, 1)[1], ())
        walls[1, 1:6] = True
        self.assertEqual(label_regions(walls, 1)[1], (9,))

    def test_sobel_vertical_step(self):
        gray = np.array([[0, 0, 255, 255]] * 3, dtype=np.uint8)
        np.testing.assert_array_equal(sobel_magnitude(gray)[1], [0, 1020, 1020, 0])

    def test_p_tile_with_ties_and_endpoints(self):
        gray = np.array([[20] * 7 + [200] * 3 + [255]], dtype=np.uint8)
        bright = segment_global(gray, 'P-tile', share=4 / 11)
        dark = segment_global(gray, 'P-tile', share=7 / 11, bright=False)
        self.assertEqual(bright.labels.sum(), 4)
        np.testing.assert_array_equal(bright.labels, ~dark.labels)
        for polarity in (False, True):
            self.assertFalse(segment_global(gray, 'P-tile', share=0, bright=polarity).labels.any())
            self.assertTrue(segment_global(gray, 'P-tile', share=1, bright=polarity).labels.all())

    def test_iterative_threshold_on_two_levels_and_uniform_image(self):
        gray = np.array([[20, 20, 180, 180]], dtype=np.uint8)
        result = segment_global(gray, 'Последовательные приближения', passes=3)
        self.assertEqual(result.thresholds, (100.0,))
        np.testing.assert_array_equal(result.labels, [[False, False, True, True]])
        uniform = segment_global(gray[:, :2], 'Последовательные приближения', passes=3)
        self.assertFalse(uniform.labels.any())

    def test_k_means_with_three_levels(self):
        gray = np.array([[20, 100, 210]], dtype=np.uint8)
        result = segment_global(gray, 'k-средних', k=3)
        self.assertEqual(result.thresholds, (60.0, 155.0))
        np.testing.assert_array_equal(result.labels, [[0, 1, 2]])
        self.assertEqual(len(segment_global(gray, 'k-средних', k=2).thresholds), 1)
        uniform = segment_global(gray[:, :1], 'k-средних', k=3, passes=3)
        self.assertEqual(uniform.thresholds, ())
        self.assertFalse(uniform.labels.any())

    def test_smoothing_preserves_mass_and_merges_close_peaks(self):
        counts = count_levels(np.array([[20, 20, 22, 22]], dtype=np.uint8))
        self.assertEqual(find_peaks(counts), (20, 22))
        smoothed = smooth_counts(counts, 3)
        self.assertEqual(smoothed.sum(), counts.sum())
        self.assertEqual(find_peaks(smoothed), (21,))

    def test_adaptive_methods_use_local_window_and_offset(self):
        gray = np.array([[1, 1, 1], [1, 91, 1], [1, 1, 1]], dtype=np.uint8)
        for method, expected in zip(LOCAL_METHODS, (11, 1, 46)):
            reference = local_reference(gray, 3, method)
            self.assertEqual(reference.shape, gray.shape)
            self.assertEqual(reference[1, 1], expected)
            labels, thresholds = segment_adaptive(gray, 3, method, 10)
            self.assertEqual(thresholds[1, 1], expected + 10)
            self.assertEqual(labels.sum(), 1)

    def test_adaptive_window_can_exceed_image_size(self):
        gray = np.array([[100]], dtype=np.uint8)
        for method in LOCAL_METHODS:
            np.testing.assert_array_equal(local_reference(gray, 5, method), [[100]])


if __name__ == '__main__':
    unittest.main()
