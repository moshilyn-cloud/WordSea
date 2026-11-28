"""Apply reviewed memberships using the provisional half-height rule."""
from copy import deepcopy
from datetime import datetime
import math

from .dimensions import DIMENSIONS
from .wavepackets import GaussianWave, TimeWave


HALF_HEIGHT_FACTOR = math.sqrt(2 * math.log(2))


def _half_height_interval(record, dimension, goodness_bounds):
    values = record["维度"][dimension]
    if dimension == "时间":
        start = datetime.fromisoformat(values["起点"])
        end = datetime.fromisoformat(values["终点"])
        if start.utcoffset() is None or end.utcoffset() is None:
            raise ValueError("time intervals require a time zone")
        wave = TimeWave(start.timestamp(), end.timestamp(), values["I"])
        half_width = HALF_HEIGHT_FACTOR * wave.sigma
        return wave.left - half_width, wave.right + half_width

    lower, upper = goodness_bounds if dimension == "好" else (0.0, 1.0)
    wave = GaussianWave(values["值"], values["I"], scale=upper - lower)
    if not lower <= wave.center <= upper:
        raise ValueError(f"{record['id']}: {dimension} value outside its range")
    return max(lower, wave.center - wave.half_width), min(upper, wave.center + wave.half_width)


def apply_memberships(records, node_dimensions, decisions, *, goodness_bounds):
    """Rebuild links on copies of prepared m/n records.

    node_dimensions maps each node ID to its organizing dimensions.
    decisions maps ordinary memory IDs to dimensions and selected node IDs.
    """
    result = deepcopy(list(records))
    by_id = {record["id"]: record for record in result}
    if len(by_id) != len(result) or any(not rid.startswith(("m", "n")) for rid in by_id):
        raise ValueError("records require unique m/n IDs")
    nodes = {rid for rid in by_id if rid.startswith("n")}
    if nodes != set(node_dimensions):
        raise ValueError("each node requires organizing dimensions")
    for node_id, dimensions in node_dimensions.items():
        if not dimensions or not set(dimensions).issubset(DIMENSIONS):
            raise ValueError(f"{node_id}: invalid organizing dimensions")

    links = {rid: set() for rid in by_id}
    for memory_id, dimensions in decisions.items():
        if memory_id not in by_id or memory_id in nodes:
            raise ValueError(f"{memory_id}: expected an ordinary memory ID")
        for dimension, selected in dimensions.items():
            if dimension not in DIMENSIONS:
                raise ValueError(f"{memory_id}: unknown dimension {dimension}")
            if len(selected) != len(set(selected)):
                raise ValueError(f"{memory_id}: duplicate selection in {dimension}")
            if not selected:
                continue
            left, right = _half_height_interval(by_id[memory_id], dimension, goodness_bounds)
            for node_id in selected:
                if dimension not in node_dimensions.get(node_id, ()):
                    raise ValueError(f"{node_id}: node does not organize {dimension}")
                node_left, node_right = _half_height_interval(by_id[node_id], dimension, goodness_bounds)
                if max(left, node_left) > min(right, node_right):
                    raise ValueError(f"{memory_id} → {node_id}: no coverage in {dimension}")
                links[memory_id].add(node_id)
                links[node_id].add(memory_id)

    for record in result:
        record["归属"] = sorted(links[record["id"]])
    return result
