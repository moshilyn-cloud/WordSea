import math
import unittest

from wordsea.wavepackets import GaussianWave


class GaussianWaveTests(unittest.TestCase):
    def test_half_height_symmetry_and_no_plateau(self):
        for impression in (0, .25, .5, .75, 1):
            wave = GaussianWave(.6, impression)
            self.assertEqual(wave.value(.6), 1)
            for direction in (-1, 1):
                self.assertAlmostEqual(wave.value(.6 + direction * wave.half_width), .5)
                self.assertAlmostEqual(wave.value(.6 + direction * wave.sigma), math.exp(-.5))
            self.assertLess(wave.value(.6 + wave.half_width / 10), 1)

    def test_depth_narrows_without_changing_center_or_peak(self):
        waves = [GaussianWave(.5, i) for i in (0, .25, .5, .75, 1)]
        self.assertAlmostEqual(waves[0].half_width, .5)
        self.assertAlmostEqual(waves[-1].half_width, .05)
        for shallow, deep in zip(waves, waves[1:]):
            self.assertGreater(shallow.half_width, deep.half_width)
            self.assertGreater(shallow.value(.7), deep.value(.7))
        self.assertGreater(waves[-1].value(.55), 0)

    def test_dimension_scale_and_translation(self):
        normalized = GaussianWave(.7, .4)
        shifted = GaussianWave(-3, .4, scale=10)
        for x in (0, .25, .7, 1):
            self.assertAlmostEqual(normalized.value(x), shifted.value(10 * x - 10))

    def test_invalid_inputs(self):
        for args in ((0, -.1), (0, 1.1), (0, .5, 0), (0, .5, -1),
                     (math.nan, .5), (0, math.inf), (0, .5, math.inf)):
            with self.assertRaises(ValueError):
                GaussianWave(*args)
        for coordinate in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                GaussianWave(.5, .5).value(coordinate)


if __name__ == '__main__':
    unittest.main()
