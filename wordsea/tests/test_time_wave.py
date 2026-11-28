import math
import unittest

from wordsea.wavepackets import TimeWave


class TimeWaveTests(unittest.TestCase):
    def test_shapes_and_endpoints(self):
        for impression in (0, .25, .5, .75, .999999, 1):
            w = TimeWave(18, 20, impression)
            self.assertAlmostEqual(w.sigma, 1-impression)
            self.assertAlmostEqual(w.right-w.left, 2*impression)
            self.assertEqual(w.value(19), 1)
            self.assertEqual(w.value(w.left), 1)
            self.assertEqual(w.value(w.right), 1)
        self.assertEqual(TimeWave(18,20,1).value(17), 0)
        self.assertAlmostEqual(TimeWave(18,20,0).value(17), math.exp(-2))

    def test_invalid_parameters(self):
        for args in ((0,0,.5),(1,0,.5),(0,1,-.1),(0,1,1.1),(0,1,float('nan'))):
            with self.assertRaises(ValueError): TimeWave(*args)


if __name__=='__main__': unittest.main()
