"""Unit-height wave packets for attribute values and time intervals."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TimeWave:
    a: float
    b: float
    impression: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.a, self.b, self.impression)):
            raise ValueError('wave parameters must be finite')
        if self.a >= self.b or not 0 <= self.impression <= 1:
            raise ValueError('require a < b and 0 <= I <= 1')

    @property
    def sigma(self):
        return (1 - self.impression) * (self.b - self.a) / 2

    @property
    def left(self):
        return self.a + self.sigma

    @property
    def right(self):
        return self.b - self.sigma

    def value(self, x):
        if self.sigma == 0:
            return float(self.a <= x <= self.b)
        distance = max(self.left - x, x - self.right, 0)
        return math.exp(-0.5 * (distance / self.sigma) ** 2)


@dataclass(frozen=True)
class GaussianWave:
    center: float
    impression: float
    scale: float = 1.0  # Full dimension range R, not this packet's width.

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.center, self.impression, self.scale)):
            raise ValueError('wave parameters must be finite')
        if not 0 <= self.impression <= 1 or self.scale <= 0:
            raise ValueError('require 0 <= I <= 1 and scale > 0')

    @property
    def half_width(self):
        """Half width at half maximum (HWHM), always positive."""
        return self.scale * (0.05 + 0.45 * (1 - self.impression))

    @property
    def sigma(self):
        return self.half_width / math.sqrt(2 * math.log(2))

    def value(self, x):
        """Unit-height, unnormalized Gaussian; no plateau or tail clipping.

        Callers select the dimension's valid domain (e.g. [0, 1] for relation
        to self). This primitive does not decide hard coverage or membership.
        """
        if not math.isfinite(x):
            raise ValueError('coordinate must be finite')
        distance = (x - self.center) / self.half_width
        return math.exp(-math.log(2) * distance * distance)
