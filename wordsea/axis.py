"""Map dimension values to the reference axes used by the layout solver."""

from bisect import bisect_left
from calendar import monthrange
from dataclasses import dataclass
from datetime import timedelta
from math import ceil, copysign, floor, log1p

from .dimensions import GOODNESS_DIMENSION, TIME_DIMENSION
from .inputs import bounded_number, parse_timestamp


AXIS_TEXT = ("1 关系强", "0.5", "0 关系不强")
GOODNESS_AXIS_TEXT = ("1", "0.5", "0")
TIME_AXIS_TEXT = ("+1年", "+1月", "+1周", "+1天", "0（现在）", "-1天", "-1周", "-1月", "-1年")
SCALAR_TICK_VALUES = (1.0, 0.5, 0.0)
SCALAR_ORDER_TOLERANCE = 0.15
TIME_ORDER_TOLERANCE = 0.025
NODE_ORDER_TOLERANCE = 0.02
MAX_ORDER_STEP_PX = 2.0
AXIS_LABEL_GAP_PX = 2


@dataclass(frozen=True)
class DrawingAxis:
    labels: tuple[str, ...]
    values: dict[str, float]
    tick_values: tuple[float, ...] = ()


def _monotone_heights(heights):
    """Fit nondecreasing heights in order, pooling adjacent crossing groups."""
    groups = []
    for height in heights:
        groups.append((height, 1))
        while len(groups) > 1 and groups[-2][0] / groups[-2][1] > groups[-1][0] / groups[-1][1]:
            last_total, last_count = groups.pop()
            total, count = groups.pop()
            groups.append((total + last_total, count + last_count))
    return [total / count for total, count in groups for _ in range(count)]


def _height_at_tick(tick, values, heights):
    upper = bisect_left(values, tick)
    if values[upper] == tick:
        return heights[tick]
    low, high = values[upper - 1], values[upper]
    fraction = (tick - low) / (high - low)
    return heights[low] + fraction * (heights[high] - heights[low])


def reference_tick_levels(ticks, samples, axis_sizes, height):
    """Position annotations from final word centers, with space for every label."""
    observed = {}
    for value, center in samples:
        observed.setdefault(value, []).append(center)
    averages = {value: sum(centers) / len(centers) for value, centers in observed.items()}
    score_order = sorted(averages, reverse=True)
    fitted = dict(zip(score_order, _monotone_heights(averages[value] for value in score_order), strict=True))
    fitted.setdefault(0.0, height - 1)
    fitted.setdefault(1.0, 0)
    values = sorted(fitted)
    # Interpolate missing ticks on the fit; observed ticks keep their measured mean.
    desired = [averages[tick] if tick in averages else _height_at_tick(tick, values, fitted)
               for tick in ticks]
    return _space_tick_levels(desired, axis_sizes, height)


def _node_tick_references(ticks, samples, top, bottom):
    anchors = {}
    for value, center in samples:
        if 0.0 < value < 1.0:
            anchors.setdefault(value, center)
    anchors[0.0] = bottom
    anchors[1.0] = top
    values = sorted(anchors)
    return [_height_at_tick(tick, values, anchors) for tick in ticks]


def node_tick_levels(ticks, samples, axis_sizes, height, top, bottom):
    """Interpolate between the nearest below/above node values for each tick."""
    return _space_tick_levels(_node_tick_references(ticks, samples, top, bottom), axis_sizes, height)


def _label_centers(axis_sizes):
    minimum_centers = []
    top = 0
    for _, glyph_height in axis_sizes:
        minimum_centers.append(top + glyph_height // 2)
        top += glyph_height + AXIS_LABEL_GAP_PX
    return minimum_centers, top - AXIS_LABEL_GAP_PX


def _space_tick_levels(desired, axis_sizes, height):
    minimum_centers, required = _label_centers(axis_sizes)
    slack = height - required
    shifts = _monotone_heights(y - minimum for y, minimum in zip(desired, minimum_centers, strict=True))
    return tuple(minimum + round(max(0, min(slack, shift)))
                 for minimum, shift in zip(minimum_centers, shifts, strict=True))


def _constrained_ticks(desired, bounds, minimum_centers, required, height):
    lower, upper = [], []
    for center, (first, last) in zip(minimum_centers, bounds, strict=True):
        lower.append(max(lower[-1] if lower else float("-inf"), first - center))
        upper.append(last - center)
    for i in range(len(upper) - 2, -1, -1):
        upper[i] = min(upper[i], upper[i + 1])
    if any(first > last for first, last in zip(lower, upper, strict=True)):
        return None

    top_pad = max(0, -min(upper))
    bottom_pad = max(0, required - height, required + max(lower) - height)
    last_shift = height + bottom_pad - required
    wanted = _monotone_heights(y - center for y, center in zip(desired, minimum_centers, strict=True))
    levels = tuple(center + top_pad + round(max(-top_pad, lo, min(last_shift, hi, shift)))
                   for center, lo, hi, shift in zip(minimum_centers, lower, upper, wanted, strict=True))
    return levels, top_pad, bottom_pad


def _time_tick_bounds(tick, samples):
    first = max((floor(y) + 1 for value, y in samples if value > tick), default=float("-inf"))
    last = min((ceil(y) - 1 for value, y in samples if value < tick), default=float("inf"))
    return first, last


def _fit_crowded_marks(ticks, desired, bounds, centers, height, low, high):
    """Find the largest inner gap that fits while keeping full spacing on open ends."""
    line_gaps = [b - a for a, b in zip(centers, centers[1:])]
    open_ends = [later <= low or earlier >= high for later, earlier in zip(ticks, ticks[1:])]
    for inner_gap in range(max(line_gaps), -1, -1):
        minimum = [0]
        for line_gap, open_end in zip(line_gaps, open_ends, strict=True):
            gap = line_gap if open_end else min(line_gap, inner_gap)
            minimum.append(minimum[-1] + gap)
        placed = _constrained_ticks(desired, bounds, minimum, minimum[-1] + 1, height)
        if placed is not None:
            return placed
    return None


def time_tick_layout(ticks, samples, all_samples, axis_sizes, height, top, bottom):
    """Place chronological marks and leave only the margins their labels require."""
    desired = _node_tick_references(ticks, samples, top, bottom)
    centers, required = _label_centers(axis_sizes)
    bounds = [_time_tick_bounds(tick, samples) for tick in ticks]
    middle = ticks.index(0.5)
    node_values = [value for value, _ in samples]
    first = min(node_values, default=0.5)
    last = max(node_values, default=0.5)
    for index, tick in enumerate(ticks):
        if node_values and first <= tick <= last:
            level = round(desired[index])
            bounds[index] = (level, level)
    attempts = [(bounds, first, last)]
    if not node_values or not first <= 0.5 <= last:
        present_bounds = _time_tick_bounds(0.5, all_samples)
        if present_bounds != bounds[middle]:
            with_present = bounds.copy()
            with_present[middle] = present_bounds
            attempts.insert(0, (with_present, min(first, 0.5), max(last, 0.5)))
    unbounded = (float("-inf"), float("inf"))
    for mark_bounds, low, high in attempts:
        placed = _constrained_ticks(desired, mark_bounds, centers, required, height)
        if placed is not None:
            levels, top_pad, bottom_pad = placed
            return levels, levels, top_pad, bottom_pad, ()
        placed = _fit_crowded_marks(ticks, desired, mark_bounds, centers, height, low, high)
        if placed is not None:
            break
    else:
        # Keep the available node intervals, starting with the present boundary.
        mark_centers = range(len(ticks))
        feasible = [unbounded] * len(ticks)
        for index in sorted(range(len(ticks)), key=lambda i: abs(i - middle)):
            trial = feasible.copy()
            trial[index] = bounds[index]
            if _constrained_ticks(desired, trial, mark_centers, len(ticks), height) is not None:
                feasible = trial
        placed = _constrained_ticks(desired, feasible, mark_centers, len(ticks), height)

    levels, top_pad, bottom_pad = placed
    # Make room on the open ends in the content as well as on the ruler.
    # Put each insertion outside the real anchor interval, so its ratios survive.
    insertions = []
    extra_height = 0
    expanded = [levels[0]]
    for i in range(1, len(ticks)):
        gap = levels[i] - levels[i - 1]
        missing = centers[i] - centers[i - 1] - gap
        if missing > 0 and (not node_values or ticks[i - 1] > last or ticks[i] < first):
            if ticks[i - 1] > last:
                cut = levels[i - 1] + 0.5
            else:
                cut = levels[i]
            insertions.append((cut - top_pad, missing))
            extra_height += missing
        expanded.append(levels[i] + extra_height)

    # Use leaders only where close real anchors pin the marks.
    label_bounds = [unbounded] * len(ticks)
    label_bounds[middle] = (expanded[middle], expanded[middle])
    labels, label_top, label_bottom = _constrained_ticks(expanded, label_bounds, centers, required,
                                                         height + top_pad + bottom_pad + extra_height)
    marks = tuple(level + label_top for level in expanded)
    return marks, labels, top_pad + label_top, bottom_pad + label_bottom, tuple(insertions)


def _shift_months(origin, offset):
    year, month_index = divmod(origin.year * 12 + origin.month - 1 + offset, 12)
    month = month_index + 1
    return origin.replace(year=year, month=month, day=min(origin.day, monthrange(year, month)[1]))


def _time_knots(origin):
    return (_shift_months(origin, -12), _shift_months(origin, -1), origin - timedelta(weeks=1),
            origin - timedelta(days=1), origin, origin + timedelta(days=1), origin + timedelta(weeks=1),
            _shift_months(origin, 1), _shift_months(origin, 12))


def _log_hours(when, origin):
    hours = (when - origin).total_seconds() / 3600
    return copysign(log1p(abs(hours)), hours)


def drawing_axis(dimension, records, time_origin):
    if dimension == TIME_DIMENSION:
        knots = _time_knots(time_origin)
        values = {}
        for record_id, record in records.items():
            attribute = record["维度"].get(dimension)
            if not isinstance(attribute, dict):
                raise ValueError(f"{record_id} 缺少时间维度")
            start = parse_timestamp(attribute.get("起点"), f"{record_id} 的时间起点")
            end = parse_timestamp(attribute.get("终点"), f"{record_id} 的时间终点")
            if end < start:
                raise ValueError(f"{record_id} 的时间终点早于起点")
            values[record_id] = _log_hours(start + (end - start) / 2, time_origin)
        ticks = tuple(_log_hours(when, time_origin) for when in reversed(knots))
        span = 2 * max(abs(value) for value in (*ticks, *values.values()))
        return DrawingAxis(TIME_AXIS_TEXT, {rid: 0.5 + value / span for rid, value in values.items()},
                           tuple(0.5 + value / span for value in ticks))

    values = {}
    for record_id, record in records.items():
        attribute = record["维度"].get(dimension)
        if not isinstance(attribute, dict):
            raise ValueError(f"{record_id} 缺少{dimension}维度")
        values[record_id] = bounded_number(attribute.get("值"), 0, 1, f"{record_id} 的{dimension}值")
    return DrawingAxis(GOODNESS_AXIS_TEXT if dimension == GOODNESS_DIMENSION else AXIS_TEXT, values, SCALAR_TICK_VALUES)
