"""Calculate recall, reinforcement and font size."""

from dataclasses import dataclass
from datetime import datetime


MAX_HALF_LIFE_DAYS = 90
SECONDS_PER_DAY = 86_400
DIRECT_RECALL_GAIN = 0.6
INDIRECT_REINFORCEMENT = 1 / 3


@dataclass(frozen=True)
class RecallState:
    last_reinforced: datetime
    initial_recall: float
    half_life_days: float

    def _retained_fraction(self, at: datetime) -> float:
        elapsed_seconds = (at - self.last_reinforced).total_seconds()
        if elapsed_seconds < 0:
            raise ValueError("计算时刻早于上次强化时间")
        half_lives = elapsed_seconds / SECONDS_PER_DAY / self.half_life_days
        return 2 ** (-half_lives)

    def recall_at(self, at: datetime) -> float:
        return self.initial_recall * self._retained_fraction(at)

    def reinforced_at(self, at: datetime, *, indirect: bool = False) -> "RecallState":
        retained = self._retained_fraction(at)
        recall = self.initial_recall * retained
        strength = INDIRECT_REINFORCEMENT if indirect else 1.0
        refreshed_recall = recall + DIRECT_RECALL_GAIN * strength * (1 - recall)
        longer_half_life = self.half_life_days * (1 + strength * (1 - retained))
        return RecallState(at, refreshed_recall, min(MAX_HALF_LIFE_DAYS, longer_half_life))


def recall_font_size(record_id: str, recall: float) -> int:
    minimum = 16 if record_id.startswith("n") else 8
    return round(minimum + minimum * recall)
