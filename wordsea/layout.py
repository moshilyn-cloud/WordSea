"""Deterministic joint layout of fixed-size word boxes."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, cos, floor, hypot, log, pi, sin, sqrt, tau
from random import Random

from .axis import AXIS_LABEL_GAP_PX, AXIS_TEXT, MAX_ORDER_STEP_PX, node_tick_levels, reference_tick_levels, time_tick_layout
from .metrics import (Box, background_arrangement, background_clearance, bounding_box, coverage,
                      describe_layout, field_cost, field_distance, intersection, measure_neighbors,
                      horizontal_clearance, maximum_vertical_gap, nearby_text_gap, nearest_box_offset,
                      obvious_inversion_count, pair_clearance, union_area, vertical_gaps)


AXIS_DOT_WIDTH = 4
COMPACTION_FACTORS = (1.16, 1.0, 0.86, 0.73, 0.61, 0.51)
QUALITY_TOLERANCE = 0.065
FIELD_COST_WEIGHT = 0.19
DEFAULT_NODE_GAP = 12
RECOVERY_FIELD = "excess-recovery"
RECOVERY_NEIGHBORHOOD_PX = 20
RECOVERY_SCALE_PX = 40
RECOVERY_FORCE_CAP_PX = 28 / 2 ** 1.5
GLYPH_FIELD = "glyph-ellipse"
GRAVITY_FIELDS = ("rectangle", "point", RECOVERY_FIELD, GLYPH_FIELD)
DEFAULT_MEMORY_SEMANTIC_STRENGTH = {"rectangle": 0.5, "point": 1.0, RECOVERY_FIELD: 0.5, GLYPH_FIELD: 0.5}
DEFAULT_COSINE_CUTOFF = 0.70


@dataclass(frozen=True)
class Axis:
    x: int
    levels: tuple[int, ...]
    labels: tuple[tuple[int, int], ...]
    connect_labels: bool = False


@dataclass(frozen=True)
class Layout:
    boxes: dict
    width: int
    height: int
    axis: Axis | None
    fields: dict
    metrics: dict
    search: dict


@dataclass(frozen=True)
class RectangleGravity:
    samples: tuple[tuple[float, float], ...]
    inverse_softening_squared: float
    gain: float
    center_potential: float


def _rectangle_response(relative_x, relative_y, samples, inverse_softening_squared):
    pull_x = pull_y = potential = 0.0
    for sample_x, sample_y in samples:
        dx, dy = sample_x - relative_x, sample_y - relative_y
        inverse_distance = 1 / sqrt(1 + (dx * dx + dy * dy) * inverse_softening_squared)
        strength = inverse_distance ** 3
        pull_x += dx * strength
        pull_y += dy * strength
        potential += inverse_distance
    count = len(samples)
    return pull_x / count, pull_y / count, potential / count


def _rectangle_gravity(scale):
    half_width, half_height = scale
    columns = min(17, max(3, 2 * ceil(half_width / half_height) + 1))
    samples = tuple((half_width * ((2 * column + 1) / columns - 1), half_height * (2 * row - 2) / 3)
                    for row in range(3) for column in range(columns))
    softening = max(8, half_height, half_width / columns)
    inverse_softening_squared = 1 / softening ** 2
    _, _, center_potential = _rectangle_response(0, 0, samples, inverse_softening_squared)
    _, edge_pull, _ = _rectangle_response(0, half_height, samples, inverse_softening_squared)
    # Match the point field's pull at the midpoint of the top or bottom edge.
    gain = half_height / (2 ** 1.5 * -edge_pull)
    return RectangleGravity(samples, inverse_softening_squared, gain, center_potential)


def _rectangle_at(source, target, profile):
    return _rectangle_response(target[0] - source[0], target[1] - source[1],
                               profile.samples, profile.inverse_softening_squared)


def _glyph_regions(sizes, memberships, neighbors):
    """Fit rows of members to ellipses with the aspect ratio of each measured title."""
    groups = defaultdict(list)
    parents = defaultdict(list)
    for node, member in memberships:
        groups[node].append(member)
        parents[member].append(node)
    fields, offsets = {}, {}
    for node, members in groups.items():
        width, height = sizes[node]
        aspect = width / height
        pending = set(members)
        ordered = []
        while pending:
            by_similarity = neighbors[ordered[-1]] if ordered else neighbors[node]
            member = next((index for index in by_similarity if index in pending), min(pending))
            ordered.append(member)
            pending.remove(member)
        line_height = max(sizes[member][1] for member in members)
        minor = max(height / 2, line_height / 2)
        while True:
            major = aspect * minor
            count = max(1, int(2 * minor / line_height))
            cursor = 0
            slots = {}
            for row in range(count):
                y = (row - (count - 1) / 2) * line_height
                outer_y = abs(y) + line_height / 2
                chord = 2 * major * sqrt(max(0, 1 - (outer_y / minor) ** 2))
                start, used = cursor, 0
                while cursor < len(ordered) and used + sizes[ordered[cursor]][0] <= chord:
                    used += sizes[ordered[cursor]][0]
                    cursor += 1
                left = -used / 2
                for member in ordered[start:cursor]:
                    slots[node, member] = (left + sizes[member][0] / 2, y)
                    left += sizes[member][0]
            if cursor == len(ordered):
                fields[node] = (major, minor)
                offsets.update(slots)
                break
            minor *= 1.08
    return fields, offsets, parents


def _glyph_membership_step(points, fields, offsets, parents, node_mass, rate):
    # Slots guide the joint solver. The existing coverage pass determines actual overlap.
    shifts = [[0.0, 0.0] for _ in points]
    for (node, member), (dx, dy) in offsets.items():
        x, y = points[node]
        if len(parents[member]) > 1:
            others = [other for other in parents[member] if other != node]
            dx = sum(points[other][0] - x for other in others) / len(others)
            dy = sum(points[other][1] - y for other in others) / len(others)
            major, minor = fields[node]
            divisor = max(2.0, hypot(dx / major, dy / minor))
            dx, dy = dx / divisor, dy / divisor
        for axis, target in enumerate((x + dx, y + dy)):
            step = rate * (target - points[member][axis]) / len(parents[member])
            shifts[member][axis] += step
            shifts[node][axis] -= step / node_mass[node]
    for point, (dx, dy) in zip(points, shifts):
        point[0] += dx
        point[1] += dy


def _normalized_excess(distance):
    return max(0.0, distance - RECOVERY_NEIGHBORHOOD_PX) / RECOVERY_SCALE_PX


def _recovery_cost(distance):
    excess = _normalized_excess(distance)
    return 0.5 * excess ** 2 if excess <= 1 else excess - 0.5


def _membership_cost(boxes, memberships, fields, rectangles, *, recovery=False):
    if recovery:
        return sum(_recovery_cost(hypot(*boxes[node].nearest_offset_from(boxes[member].center)))
                   for node, member in memberships) / len(memberships) if memberships else 0.0
    if not rectangles:
        return field_cost(boxes, memberships, fields)
    penalties = []
    for node, member in memberships:
        profile = rectangles[node]
        _, _, potential = _rectangle_at(boxes[node].center, boxes[member].center, profile)
        penalties.append(max(0, 2 * log(profile.center_potential / potential)))
    return sum(penalties) / len(penalties) if penalties else 0.0


def _boxes(points, sizes):
    boxes = []
    for (x, y), (width, height) in zip(points, sizes):
        left, top = round(x - width / 2), round(y - height / 2)
        boxes.append(Box(left, top, left + width, top + height))
    return boxes


def _direction(dx, dy, first, second):
    distance = hypot(dx, dy)
    if distance > 1e-9:
        return distance, dx / distance, dy / distance
    angle = tau * ((first * 0.41421356237 + second * 0.61803398875) % 1)
    return distance, cos(angle), sin(angle)


def _semantic_step(points, edges, weights, scale, rate):
    shifts = [[0.0, 0.0] for _ in points]
    for first, second, factor, weight in edges:
        x1, y1 = points[first]
        x2, y2 = points[second]
        distance, ux, uy = _direction(x2 - x1, y2 - y1, first, second)
        error = (distance - scale * factor) * weight / (0.75 + factor)
        for index, sign in ((first, 1), (second, -1)):
            shifts[index][0] += sign * error * ux
            shifts[index][1] += sign * error * uy
    for point, (dx, dy), weight in zip(points, shifts, weights):
        point[0] += rate * dx / max(1, weight)
        point[1] += rate * dy / max(1, weight)


def _semantic_edges(rows, cutoff):
    by_pair = defaultdict(list)
    for source, row in enumerate(rows):
        for target, score in row:
            by_pair[tuple(sorted((source, target)))].append(score)
    retained = [[] for _ in rows]
    edges = []
    for (first, second), scores in sorted(by_pair.items()):
        score = sum(scores) / len(scores)
        if score > cutoff:
            weight = (score - cutoff) / (1 - cutoff)
            edges.append((first, second, sqrt(2 * (1 - score)), weight))
            retained[first].append((second, score))
            retained[second].append((first, score))
    return edges, [sorted(row, key=lambda item: (-item[1], item[0])) for row in retained]


def _semantic_profile(edges, count, foreground, strength):
    weights = [0.0] * count
    ordinary = set(foreground)
    pulls = []
    for first, second, factor, weight in edges:
        weights[first] += weight
        weights[second] += weight
        damping = strength if first in ordinary and second in ordinary else 1.0
        pulls.append((first, second, factor, weight * damping))
    return pulls, weights


def _spread(points, gap, rate):
    shifts = [[0.0, 0.0] for _ in points]
    ordered = sorted((x, y, index) for index, (x, y) in enumerate(points))
    for start, (x1, y1, first) in enumerate(ordered):
        for position in range(start + 1, len(ordered)):
            x2, y2, second = ordered[position]
            if x2 - x1 >= gap:
                break
            if abs(y2 - y1) < gap:
                distance, ux, uy = _direction(x2 - x1, y2 - y1, first, second)
                amount = rate * max(0, gap - distance)
                shifts[first][0] -= amount * ux
                shifts[first][1] -= amount * uy
                shifts[second][0] += amount * ux
                shifts[second][1] += amount * uy
    for point, (dx, dy) in zip(points, shifts):
        point[0] += dx
        point[1] += dy


def _axis_midpoint(points, reference_nodes):
    return sum(points[index][1] for index in reference_nodes) / len(reference_nodes)


def _orient_axis(points, relationships):
    average = sum(value for _, value in relationships) / len(relationships)
    trend_x = sum((value - average) * points[index][0] for index, value in relationships)
    trend_y = sum((value - average) * points[index][1] for index, value in relationships)
    magnitude = hypot(trend_x, trend_y)
    if magnitude > 1e-9:
        east, south = trend_x / magnitude, trend_y / magnitude
        for point in points:
            x, y = point
            point[:] = (-south * x + east * y, -east * x - south * y)


def _pull_memberships(points, memberships, fields, node_mass, rate, rectangles=None, *, recovery=False):
    if rate == 0:
        return
    shifts = [[0.0, 0.0] for _ in points]
    for node, member in memberships:
        source, target = points[node], points[member]
        if recovery:
            x, y = source
            half_width, half_height = fields[node]
            dx, dy = nearest_box_offset(target, x - half_width, y - half_height, x + half_width, y + half_height)
            distance = hypot(dx, dy)
            if distance <= RECOVERY_NEIGHBORHOOD_PX:
                continue
            strength = rate * RECOVERY_FORCE_CAP_PX * min(_normalized_excess(distance), 1.0) / distance
            pull = dx * strength, dy * strength
        elif rectangles:
            profile = rectangles[node]
            dx, dy, _ = _rectangle_at(source, target, profile)
            pull = (rate * profile.gain * dx, rate * profile.gain * dy)
        else:
            distance = field_distance(source, target, fields[node])
            strength = rate / (1 + distance * distance) ** 1.5
            pull = tuple(strength * (source[axis] - target[axis]) for axis in (0, 1))
        for axis, amount in enumerate(pull):
            shifts[member][axis] += amount
            shifts[node][axis] -= amount / node_mass[node]
    for point, (dx, dy) in zip(points, shifts):
        point[0] += dx
        point[1] += dy


def _repel_backgrounds(points, sizes, nodes, gap, rate):
    for position, first in enumerate(nodes):
        for second in nodes[position + 1:]:
            deltas = [points[second][axis] - points[first][axis] for axis in (0, 1)]
            spans = [(sizes[first][axis] + sizes[second][axis]) / 2 + gap for axis in (0, 1)]
            deficits = [span - abs(delta) for span, delta in zip(spans, deltas)]
            if min(deficits) > 0:
                axis = 0 if deficits[0] / spans[0] < deficits[1] / spans[1] else 1
                step = rate * deficits[axis] / 2 * (1 if deltas[axis] >= 0 else -1)
                points[first][axis] -= step
                points[second][axis] += step


def _nearest_background_box(origin, occupied, gap):
    if all(pair_clearance(origin, other) >= gap for other in occupied):
        return origin
    horizontal = {0}
    vertical = {0}
    for other in occupied:
        horizontal.update((other.left - gap - origin.right, other.right + gap - origin.left))
        vertical.update((other.top - gap - origin.bottom, other.bottom + gap - origin.top))
    horizontal_weight = min(1.0, origin.height / origin.width)
    offsets = sorted(((dx, dy) for dx in horizontal for dy in vertical),
                     key=lambda shift: (horizontal_weight * shift[0] ** 2 + shift[1] ** 2, shift))
    for dx, dy in offsets:
        moved = origin.translated(dx, dy)
        if all(pair_clearance(moved, other) >= gap for other in occupied):
            return moved
    raise RuntimeError("未能找到背景节点的二维空位")


def _separate_backgrounds(boxes, nodes, memberships, fields, gap, gravity, rectangles=None, *, recovery=False):
    """Resolve pixel gaps by searching both sides of nearby boxes on each axis."""
    clearance = background_clearance(boxes, nodes)
    if clearance is None or clearance >= gap:
        return boxes
    occupied = []
    shifts = {}
    for node in sorted(nodes, key=lambda index: (-boxes[index].area, index)):
        original = boxes[node]
        placed = _nearest_background_box(original, occupied, gap)
        occupied.append(placed)
        shifts[node] = (placed.left - original.left, placed.top - original.top)
    mean_x = round(sum(dx for dx, _ in shifts.values()) / len(nodes))
    mean_y = round(sum(dy for _, dy in shifts.values()) / len(nodes))
    shifts = {node: (dx - mean_x, dy - mean_y) for node, (dx, dy) in shifts.items()}
    followers = defaultdict(list)
    if gravity > 0:
        moved_nodes = {node: boxes[node].translated(*shifts[node]) for node in nodes} if recovery else {}
        for node, member in memberships:
            source, target = boxes[node].center, boxes[member].center
            if recovery:
                distance = hypot(*moved_nodes[node].nearest_offset_from(target))
                strength = min(_normalized_excess(distance), 1.0)
            elif rectangles:
                profile = rectangles[node]
                _, _, potential = _rectangle_at(source, target, profile)
                strength = (potential / profile.center_potential) ** 3
            else:
                distance = field_distance(source, target, fields[node])
                strength = (1 + distance * distance) ** -1.5
            followers[member].append((shifts[node], strength))
    for member, links in followers.items():
        weight = sum(strength for _, strength in links)
        if weight == 0:
            continue
        shifts[member] = tuple(round(gravity * sum(shift[axis] * strength for shift, strength in links) / weight)
                               for axis in (0, 1))
    return [box.translated(*shifts.get(index, (0, 0))) for index, box in enumerate(boxes)]


def _fix_coverage(points, sizes, proportions, pairs, limit, axis_targets=None):
    remaining = [1.0 if ratio <= limit else limit / ratio for ratio in proportions]
    for first, second, area in sorted(pairs, key=lambda pair: (-pair[2], pair[0], pair[1])):
        fraction = min(remaining[first], remaining[second])
        if fraction == 1:
            continue
        (x1, y1), (x2, y2) = points[first], points[second]
        (w1, h1), (w2, h2) = sizes[first], sizes[second]
        dx, dy = x2 - x1, y2 - y1
        half_width, half_height = (w1 + w2) / 2, (h1 + h2) / 2
        overlap_x = min(w1, w2, half_width - abs(dx))
        overlap_y = min(h1, h2, half_height - abs(dy))
        if min(overlap_x, overlap_y) <= 0:
            continue
        target = min(area * fraction, limit * min(w1 * h1, w2 * h2))
        if overlap_x * overlap_y <= target:
            continue
        shift_x = half_width - abs(dx) - target / overlap_y
        shift_y = half_height - abs(dy) - target / overlap_x
        vertical_cost = shift_y
        if axis_targets and shift_x >= shift_y:
            y_step = (shift_y + 0.95) / 2 * (1 if dy >= 0 else -1)
            error_change = 0.0
            for index, y, delta in ((first, y1, -y_step), (second, y2, y_step)):
                if index in axis_targets:
                    target_y = axis_targets[index]
                    error_change += abs(y + delta - target_y) - abs(y - target_y)
            # The extra travel allowance cannot exceed the vertical separation itself.
            vertical_cost += min(shift_y, max(0.0, error_change))
        dimension, difference, shift = (0, dx, shift_x) if shift_x < vertical_cost else (1, dy, shift_y)
        step = (shift + 0.95) / 2 * (1 if difference >= 0 else -1)
        points[first][dimension] -= step
        points[second][dimension] += step


def _repair(boxes, sizes, foreground, limit, axis_targets=None):
    points = [list(box.center) for box in boxes]
    best = None
    for _ in range(30):
        boxes = _boxes(points, sizes)
        proportions, pairs = coverage(boxes, foreground)
        excess = [max(0, ratio - limit) for ratio in proportions]
        count = sum(value > 0 for value in excess)
        severity = sum(excess)
        candidate = (count, severity, boxes)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
        if count == 0:
            break
        _fix_coverage(points, sizes, proportions, pairs, limit * 0.86, axis_targets)
    return best


def _packing_offsets(extent):
    shifts = ((x, y) for x in range(-extent, extent + 1, 10) for y in range(-extent, extent + 1, 5))
    return [(0, 0), *sorted(shifts, key=lambda point: (point[0] ** 2 + point[1] ** 2, point))]


def _pack_candidate(boxes, foreground, limit, offsets):
    """Search nearby integer positions in one shared canvas, starting from a joint candidate."""
    placed = {}
    covered = {}
    for index in sorted(foreground, key=lambda item: (-boxes[item].area, item)):
        origin = boxes[index]
        for dx, dy in offsets:
            candidate = origin.translated(dx, dy)
            overlaps = []
            for other, other_box in placed.items():
                common = intersection(candidate, other_box)
                if common:
                    if union_area(covered[other] + [common]) / other_box.area > limit:
                        break
                    overlaps.append((other, common))
            else:
                areas = [common for _, common in overlaps]
                if union_area(areas) / candidate.area <= limit:
                    placed[index], covered[index] = candidate, areas
                    for other, common in overlaps:
                        covered[other].append(common)
                    break
        if index not in placed:
            return None
    return [placed.get(index, box) for index, box in enumerate(boxes)]


def _label_left(top, width, height, occupied):
    left = AXIS_DOT_WIDTH + 1
    for box in sorted(occupied, key=lambda box: box.left):
        if top >= box.bottom or top + height <= box.top:
            continue
        if left + width <= box.left:
            break
        left = max(left, box.right + 1)
    return left


def _frame(boxes, reference_nodes, axis_sizes, foreground, axis_tick_values=(), axis_min_height=0,
           reserve_axis_labels=False, order_values=None):
    bounds = bounding_box(boxes) if boxes else Box(0, 0, 0, 0)
    if not axis_sizes:
        return ([box.translated(-bounds.left, -bounds.top) for box in boxes], bounds.width, bounds.height, None)
    text_left = AXIS_DOT_WIDTH
    if reserve_axis_labels:
        text_left += max(width for width, _ in axis_sizes) + 2
    if order_values is not None:
        height = max(bounds.height, axis_min_height)
        top = (height - bounds.height) // 2 - bounds.top
        placed = [box.translated(text_left - bounds.left, top) for box in boxes]
        samples = ((value, placed[index].center[1]) for index, value in order_values.items())
        levels = reference_tick_levels(axis_tick_values, samples, axis_sizes, height)
    elif axis_tick_values:
        half = max(axis_min_height // 2, -bounds.top, bounds.bottom - 1)
        placed = [box.translated(text_left - bounds.left, half) for box in boxes]
        height = 2 * half + 1
        levels = tuple(round((1 - value) * (height - 1)) for value in axis_tick_values)
    else:
        placed = [box.translated(text_left - bounds.left, -bounds.top) for box in boxes]
        height = max(bounds.height, *(h for _, h in axis_sizes))
        if not boxes:
            height *= len(axis_sizes)
        midpoint = (_axis_midpoint([box.center for box in placed], reference_nodes)
                    if reference_nodes else (height - 1) / 2)
        levels = (0, min(height - 1, round(midpoint)), height - 1)
    occupied = [placed[index] for index in foreground]
    labels = []
    for level, (width, line_height) in zip(levels, axis_sizes):
        top = max(0, min(height - line_height, level - line_height // 2))
        left = _label_left(top, width, line_height, occupied)
        labels.append((left, top))
        occupied.append(Box(left, top, left + width, top + line_height))
    width = max(box.right for box in (*placed, *occupied))
    return placed, width, height, Axis(0, levels, tuple(labels))


def _owner_competitors(box, boxes, nodes, owners):
    distances = {node: hypot(*boxes[node].nearest_offset_from(box.center)) for node in nodes}
    return tuple(sum(distances[n] <= distances[owner] for n in nodes if n not in owners)
                 for owner in sorted(owners))


def _close_local_gaps(boxes, foreground, nodes, memberships, rows, limit, movable=None):
    """Slide loose labels along their relationship-axis level into a denser neighborhood."""
    boxes = list(boxes)
    bounds = bounding_box(boxes)
    parents = defaultdict(set)
    for node, member in memberships:
        parents[member].add(node)
    recall, details = measure_neighbors(boxes, rows)
    recall_floor = recall or 0.0
    visible = {i: set(expected).intersection(actual) for i, expected, actual, _ in details}
    movable = foreground if movable is None else movable
    initial_gaps = {i: nearby_text_gap(boxes[i], (boxes[j] for j in foreground if j != i)) for i in movable}
    for i in sorted(movable, key=lambda i: (-initial_gaps[i], i)):
        origin = boxes[i]
        others = [boxes[j] for j in foreground if j != i]
        old_gap = nearby_text_gap(origin, others)
        if not old_gap:
            continue
        # Try the alignments actually available beside or above/below neighboring words.
        space = max(1, origin.height // 4)
        offsets = set()
        for other in others:
            if max(origin.top - other.bottom, other.top - origin.bottom) > 2 * origin.height:
                continue
            offsets.update((other.left - space - origin.right, other.right + space - origin.left,
                            round(other.center[0] - origin.center[0])))

        old_ranks = _owner_competitors(origin, boxes, nodes, parents[i])
        unrelated = [boxes[n] for n in nodes - parents[i]
                     if any(boxes[n].nearest_offset_from(origin.center))]
        moves = []
        for dx in offsets:
            candidate = origin.translated(dx, 0)
            if (abs(dx) > 2 * origin.width or candidate.left < bounds.left or candidate.right > bounds.right):
                continue
            gap = nearby_text_gap(candidate, others)
            if gap >= old_gap:
                continue
            # Keep a word break for adjacent labels on substantially the same baseline.
            if any(min(candidate.bottom, b.bottom) - max(candidate.top, b.top) > min(candidate.height, b.height) / 2
                   and horizontal_clearance(origin, b) >= space and horizontal_clearance(candidate, b) < space
                   for b in others):
                continue
            semantic_distance = sum(hypot(candidate.center[0] - boxes[j].center[0],
                                          candidate.center[1] - boxes[j].center[1]) for j in rows[i])
            moves.append((gap, semantic_distance, abs(dx), dx))
        for _, _, _, dx in sorted(moves):
            candidate = origin.translated(dx, 0)
            ranks = _owner_competitors(candidate, boxes, nodes, parents[i])
            if any(new > old for new, old in zip(ranks, old_ranks)):
                continue
            if any(box.nearest_offset_from(candidate.center) == (0, 0) for box in unrelated):
                continue
            boxes[i] = candidate
            if max(coverage(boxes, foreground)[0]) <= limit:
                recall, details = measure_neighbors(boxes, rows)
                if (recall or 0) >= recall_floor and all(
                    visible[i].issubset(actual) for source, _, actual, _ in details if source == i
                ):
                    break
            boxes[i] = origin
    return boxes


def _competing_nodes(boxes, memberships, nodes):
    """Count competing titles at least as close as each true title, including ties."""
    parents = defaultdict(set)
    for node, member in memberships:
        parents[member].add(node)
    single_errors = 0
    shared = []
    for member, owners in parents.items():
        for competitors in _owner_competitors(boxes[member], boxes, nodes, owners):
            if len(owners) == 1:
                single_errors += bool(competitors)
            else:
                shared.append(competitors)
    return (single_errors, *shared)


def _project_horizontal_shifts(targets, bounds):
    """Project all desired shifts onto d[i] - d[j] <= bound. Index 0 stays fixed."""
    constraints = sorted((i, j, gap) for (i, j), gap in bounds.items())
    shifts = targets.copy()
    dual = [0.0] * len(constraints)
    # Dual coordinate ascent for the Euclidean projection onto difference constraints.
    for _ in range(4000):
        largest_update = 0.0
        for k, (i, j, gap) in enumerate(constraints):
            residual = shifts[i] - shifts[j] - gap
            update = max(-dual[k], residual / (2 if i and j else 1))
            dual[k] += update
            if i:
                shifts[i] -= update
            if j:
                shifts[j] += update
            largest_update = max(largest_update, abs(update))
        if largest_update < 1e-7:
            break

    # A common rounding threshold preserves integer difference constraints.
    # Include the original feasible layout in case numerical convergence is poor.
    best = None
    best_cost = float("inf")
    floors = [floor(x) for x in shifts]
    thresholds = sorted({0.0, 1.0, *(1 - (x - base) for x, base in zip(shifts, floors))})
    for low, high in zip(thresholds, thresholds[1:]):
        candidate = [floor(x + (low + high) / 2) for x in shifts]
        cost = sum((x - t) ** 2 for x, t in zip(candidate, targets))
        if cost < best_cost and all(candidate[i] - candidate[j] <= gap for i, j, gap in constraints):
            best, best_cost = candidate, cost
    if all(gap >= 0 for _, _, gap in constraints) and sum(t * t for t in targets) < best_cost:
        return [0] * len(shifts)
    return best


def _feasible_word_breaks(constraints, requested, count):
    """Allow as much of each missing word break as the other difference bounds permit."""
    bounds = constraints.copy()
    for (i, j), wanted in sorted(requested.items(), key=lambda item: item[1]):
        # A path from i to j gives an upper bound on d[j] - d[i].
        # Its negative is the tightest feasible bound in the opposite direction.
        distance = [float("inf")] * count
        distance[i] = 0
        for _ in range(count - 1):
            changed = False
            for (a, b), cap in bounds.items():
                if distance[b] + cap < distance[a]:
                    distance[a] = distance[b] + cap
                    changed = True
            if not changed:
                break
        bounds[i, j] = min(bounds[i, j], max(wanted, -distance[j]))
    return bounds


def _center_unassigned(boxes, foreground, nodes, assigned, rows, limit):
    """Minimize squared horizontal distances to the midline with all heights fixed."""
    free = sorted(set(foreground) - assigned)
    bounds = bounding_box(boxes)
    variables = dict(zip(free, range(1, len(free) + 1)))
    fixed = [boxes[i] for i in range(len(boxes)) if i not in variables]
    middle = bounding_box(fixed or boxes).center[0]
    targets = [0.0, *(middle - boxes[i].center[0] for i in free)]
    constraints = {}

    def constrain(i, j, gap):
        if i != j:
            constraints[i, j] = min(gap, constraints.get((i, j), gap))

    for i in free:
        word, v = boxes[i], variables[i]
        constrain(0, v, word.left - bounds.left)
        constrain(v, 0, bounds.right - word.right)
        for j in rows[i]:
            if pair_clearance(word, boxes[j]) <= min(word.height, boxes[j].height):
                # Close semantic neighbors can approach together but cannot drift further apart.
                other = variables.get(j, 0)
                difference = boxes[j].center[0] - word.center[0]
                constrain(v, other, floor(abs(difference) + difference))
                constrain(other, v, floor(abs(difference) - difference))
        x, y = word.center
        for j in nodes:
            title = boxes[j]
            if title.top <= y < title.bottom:
                if x < title.left:
                    constrain(v, 0, ceil(title.left - x) - 1)
                elif x >= title.right:
                    constrain(0, v, floor(x - title.right))

    ordered = sorted(foreground, key=lambda i: (boxes[i].center[0], i))
    word_breaks = {}
    for k, i in enumerate(ordered):
        left = boxes[i]
        for j in ordered[k + 1:]:
            right = boxes[j]
            if left.bottom <= right.top or left.top >= right.bottom:
                continue
            space = 1 if j in rows[i] else min(left.height, right.height)
            a, b = variables.get(i, 0), variables.get(j, 0)
            room = right.left - left.right - space
            constrain(a, b, max(0, room))
            if a and b and room < 0 and j not in rows[i]:
                word_breaks[a, b] = room

    while True:
        # Seek extra whitespace only where the original words can obtain it by
        # moving inward. A cosmetic break should not push a whole row outwards.
        inward = constraints.copy()
        for v, target in enumerate(targets[1:], 1):
            inward[v, 0] = min(inward[v, 0], max(0, ceil(target)))
            inward[0, v] = min(inward[0, v], max(0, ceil(-target)))
        available = _feasible_word_breaks(inward, word_breaks, len(targets))
        preferred = constraints.copy()
        preferred.update((key, available[key]) for key in word_breaks)
        shifts = _project_horizontal_shifts(targets, preferred)
        if shifts is None:
            shifts = _project_horizontal_shifts(targets, constraints)
        trial = [box.translated(shifts[variables.get(i, 0)], 0) for i, box in enumerate(boxes)]
        ratios, pairs = coverage(trial, foreground)
        crowded = {i for i in foreground if ratios[i] > limit}
        if not crowded:
            return trial
        # Several pre-existing overlaps may cover different pixels after translation.
        # Lock their relative shifts and re-solve the same joint objective.
        previous = constraints.copy()
        for i, j, _ in pairs:
            if i in crowded or j in crowded:
                a, b = variables.get(i, 0), variables.get(j, 0)
                constrain(a, b, 0)
                constrain(b, a, 0)
        if previous == constraints:
            return list(boxes)


def _layout_metrics(ids, placed, rows, scores, memberships, fields, foreground, overlap_limit, edges, width, height):
    metrics = describe_layout(ids, placed, rows, scores, memberships, fields, foreground, overlap_limit)
    metrics["semantic_edge_count"] = len(edges)
    metrics["node_semantic_edge_count"] = sum(first in fields and second in fields for first, second, _, _ in edges)
    metrics["records_without_semantic_edges"] = [record_id for record_id, row in zip(ids, rows) if not row]
    metrics["canvas_area_px2"] = width * height
    metrics["foreground_fill_ratio"] = union_area([placed[i] for i in foreground]) / (width * height)
    gaps = {ids[i]: nearby_text_gap(placed[i], (placed[j] for j in foreground if i != j)) for i in foreground}
    metrics["mean_nearby_text_gap_px"] = sum(gaps.values()) / len(gaps) if gaps else None
    metrics["nearby_text_gap_px_by_id"] = gaps
    return metrics


def _order_limits(axis_values, tolerance):
    pairs = sorted((value, index) for index, value in axis_values.items())
    values = [value for value, _ in pairs]
    limit = tolerance + 1e-12
    return tuple((index, bisect_left(values, value - limit), bisect_right(values, value + limit))
                 for value, index in pairs)


def _order_displacements(points, order):
    heights = [points[index][1] for index, _, _ in order]
    lower_min = [float("inf")]
    for y in heights:
        lower_min.append(min(lower_min[-1], y))
    higher_max = [float("-inf")] * (len(heights) + 1)
    for i in range(len(heights) - 1, -1, -1):
        higher_max[i] = max(heights[i], higher_max[i + 1])
    return {index: (max(0, higher_max[higher] - y), max(0, y - lower_min[lower]))
            for y, (index, lower, higher) in zip(heights, order, strict=True)}


def _apply_order_forces(points, order, strengths, factor, step_limit, *, node_order=()):
    displacements = _order_displacements(points, order)
    for index, (down, up) in _order_displacements(points, node_order).items():
        base_down, base_up = displacements[index]
        displacements[index] = (max(down, base_down), max(up, base_up))
    for index, (down, up) in displacements.items():
        shift = strengths.get(index, 0) * factor * (down - up)
        points[index][1] += max(-step_limit, min(step_limit, shift))


def _compact_vertical_gaps(boxes, nodes, memberships, rows, minimum_gap):
    """Close blank bands without changing their order or moving text into other bands."""
    recall = measure_neighbors(boxes, rows)[0] or 0.0
    ownership = _competing_nodes(boxes, memberships, nodes)
    for upper_end, lower_start in reversed(tuple(vertical_gaps(boxes))):
        shift = lower_start - upper_end - minimum_gap
        if shift <= 0:
            continue
        for amount in dict.fromkeys((shift, shift // 2, shift // 4)):
            if not amount:
                continue
            trial = [box.translated(0, -amount) if box.top >= lower_start else box for box in boxes]
            if (measure_neighbors(trial, rows)[0] or 0.0) < recall - QUALITY_TOLERANCE:
                continue
            if any(new > old for new, old in zip(_competing_nodes(trial, memberships, nodes), ownership)):
                continue
            boxes = trial
            break
    return boxes


def solve(sizes_by_id, neighbors, membership_ids, relationship_values, axis_sizes=(), *, axis_tick_values=(),
          reserve_axis_labels=False, order_tolerance=None, node_order_tolerance=None,
          max_order_step_px=MAX_ORDER_STEP_PX, time_axis=False,
          overlap_limit=0.20, iterations=96, restarts=3, seed=0, axis_strength=0.075, gravity=0.75,
          node_gap=DEFAULT_NODE_GAP, gravity_field="rectangle", memory_semantic_strength=None,
          cosine_cutoff=DEFAULT_COSINE_CUTOFF, memory_axis_strength=0.0, unassigned_axis_strength=None,
          coverage_direction="axis-aware", close_local_gaps=True, center_unassigned=True):
    if coverage_direction not in ("shortest", "axis-aware"):
        raise ValueError("未知遮盖避让模式")
    ids = sorted(sizes_by_id)
    if unassigned_axis_strength is None:
        unassigned_axis_strength = memory_axis_strength
    if not 0 <= unassigned_axis_strength <= 1:
        raise ValueError("无归属记忆的轴力需要在 0 至 1 之间")
    if (not ids and not axis_sizes) or any(min(sizes_by_id[record_id]) <= 0 for record_id in ids):
        raise ValueError("布局需要至少一个有正面积的文字框")
    ordered_axis = order_tolerance is not None
    if ordered_axis and (not axis_tick_values or not 0 <= order_tolerance <= 1 or not max_order_step_px > 0):
        raise ValueError("宽松排序需要参考刻度、0 至 1 的容差和正的单步位移上限")
    if node_order_tolerance is not None and (not ordered_axis or not 0 <= node_order_tolerance <= order_tolerance):
        raise ValueError("节点排序容差须在 0 和普通条目容差之间")
    axis_min_height = 0
    if axis_tick_values:
        if not 2 <= len(axis_tick_values) == len(axis_sizes) or not all(
                0 <= lower < upper <= 1 for upper, lower in zip(axis_tick_values, axis_tick_values[1:])):
            raise ValueError("轴刻度须从上到下递减，且每个刻度需要文字尺寸")
        if ordered_axis:
            axis_min_height = sum(h for _, h in axis_sizes) + (len(axis_sizes) - 1) * AXIS_LABEL_GAP_PX
        else:
            smallest_gap = min(upper - lower for upper, lower in zip(axis_tick_values, axis_tick_values[1:]))
            axis_min_height = 1 + ceil((max(h for _, h in axis_sizes) + 4) / smallest_gap)
    elif (relationship_values or axis_sizes) and len(axis_sizes) != len(AXIS_TEXT):
        raise ValueError("数值轴需要三个刻度的文字尺寸")
    if not (0 <= overlap_limit <= 1 and 0 <= axis_strength <= 1 and 0 <= memory_axis_strength <= 1 and 0 <= gravity <= 1
            and type(node_gap) is int and node_gap >= 1 and iterations > 0 and restarts > 0):
        raise ValueError("布局迭代次数、重启次数或比例参数无效")
    if gravity_field not in GRAVITY_FIELDS:
        raise ValueError(f"未知引力场：{gravity_field!r}")
    if not -1 <= cosine_cutoff <= 1:
        raise ValueError("余弦阈值需要在 -1 至 1 之间")
    if memory_semantic_strength is None:
        memory_semantic_strength = DEFAULT_MEMORY_SEMANTIC_STRENGTH[gravity_field]
    if not 0 <= memory_semantic_strength <= 1:
        raise ValueError("普通记忆间的语义作用强度需要在 0 至 1 之间")
    if not ids:
        _, width, height, axis = _frame((), (), axis_sizes, (), axis_tick_values, axis_min_height,
                                        reserve_axis_labels, {} if ordered_axis else None)
        metrics = _layout_metrics((), (), (), (), (), {}, (), overlap_limit, (), width, height)
        if ordered_axis:
            metrics.update(maximum_vertical_blank_px=0, obvious_inversion_pairs=0)
            if node_order_tolerance is not None:
                metrics["obvious_node_inversion_pairs"] = 0
        return Layout({}, width, height, axis, {}, metrics, {})
    indices = {record_id: index for index, record_id in enumerate(ids)}
    sizes = [sizes_by_id[record_id] for record_id in ids]
    input_rows = [tuple((indices[target], score) for target, score in neighbors[record_id]) for record_id in ids]
    edges, retained = _semantic_edges(input_rows, cosine_cutoff)
    rows = [tuple(target for target, _ in row) for row in retained]
    scores = [tuple(score for _, score in row) for row in retained]
    memberships = tuple(sorted((indices[node], indices[member]) for node, member in membership_ids))
    relationships = tuple(sorted((indices[rid], value) for rid, value in relationship_values.items()
                                 if rid.startswith("n")))
    axis_pulls = [(index, value, axis_strength) for index, value in relationships if axis_strength]
    assigned = {member for _, member in memberships}
    for rid, value in sorted(relationship_values.items()):
        if rid.startswith("m"):
            index = indices[rid]
            strength = memory_axis_strength if index in assigned else unassigned_axis_strength
            if strength:
                axis_pulls.append((index, value, strength))
    reference_nodes = tuple(index for index, _ in sorted(relationships, key=lambda pair: (abs(pair[1] - 0.5), pair[0]))[:2])
    order_values = {indices[rid]: value for rid, value in relationship_values.items()} if ordered_axis else None
    order = _order_limits(order_values, order_tolerance) if ordered_axis else ()
    node_values = dict(relationships)
    node_order = _order_limits(node_values, node_order_tolerance) if node_order_tolerance is not None else ()
    strengths = {index: strength for index, _, strength in axis_pulls}
    node_direction = (not time_axis and node_order and axis_strength
                      and max(node_values.values()) - min(node_values.values()) > node_order_tolerance)
    orient_by_order = ordered_axis and axis_pulls and (
        max(order_values.values()) - min(order_values.values()) > order_tolerance
        or node_direction)
    nodes = tuple(index for index, record_id in enumerate(ids) if record_id.startswith("n"))
    foreground = tuple(index for index, record_id in enumerate(ids) if record_id.startswith("m"))
    fields = {node: (sizes[node][0] / 2, sizes[node][1] / 2) for node in nodes}
    if gravity_field == GLYPH_FIELD:
        glyph_fields, offsets_by_link, parents = _glyph_regions(sizes, memberships, rows)
        fields.update(glyph_fields)
    rectangles = {node: _rectangle_gravity(scale) for node, scale in fields.items()} if gravity_field == "rectangle" else {}
    recovery = gravity_field == RECOVERY_FIELD
    member_counts = Counter(node for node, _ in memberships)
    node_mass = {node: max(2, 2 * sqrt(member_counts[node])) for node in nodes}
    pulls, weights = _semantic_profile(edges, len(ids), foreground, memory_semantic_strength)

    representative_sizes = [sizes[index] for index in foreground] or sizes
    canvas_scale = sqrt(sum(width * height for width, height in representative_sizes))
    typical_area = canvas_scale ** 2 / len(representative_sizes)
    typical_neighbors = max(4, sum(map(len, rows)) / len(ids))
    base_length = max(48.0, sqrt(typical_area * typical_neighbors / (pi * 0.32)) * 1.25)
    gap = sqrt(typical_area / 0.70)
    frames = {}

    def frame_for(boxes):
        key = tuple(boxes)
        if key not in frames:
            frames[key] = _frame(key, reference_nodes, axis_sizes, foreground, axis_tick_values, axis_min_height,
                                 reserve_axis_labels, order_values)
        return frames[key]

    def candidate_for(boxes, violations, severity, restart, factor):
        recall, _ = measure_neighbors(boxes, rows)
        cost = _membership_cost(boxes, memberships, fields, rectangles, recovery=recovery)
        quality = (recall or 0.0) - gravity * FIELD_COST_WEIGHT * cost
        return (violations, severity, quality, bounding_box(boxes).area, restart, factor, boxes)

    def node_inversions(boxes):
        if node_order_tolerance is None or not axis_strength:
            return 0
        return obvious_inversion_count(boxes, node_values, node_order_tolerance)

    offsets = None

    def select_candidate(width_limit):
        nonlocal offsets
        rng = Random(seed)
        candidates = []
        for restart in range(restarts):
            initial = len(candidates)
            points = [[rng.uniform(-canvas_scale, canvas_scale), rng.uniform(-canvas_scale, canvas_scale)]
                      for _ in ids]
            for _ in range(iterations):
                _semantic_step(points, pulls, weights, base_length, 0.52)
                _spread(points, gap, 0.16)
            if orient_by_order:
                _orient_axis(points, tuple((node_values if node_direction else order_values).items()))
            elif axis_tick_values and not ordered_axis:
                half = (axis_min_height - 1) / 2
                for index, value, _ in axis_pulls:
                    points[index][1] = (1 - 2 * value) * half
            elif not ordered_axis and relationships and axis_strength > 0:
                _orient_axis(points, relationships)
            previous_factor = 1.0
            for factor in COMPACTION_FACTORS:
                for point in points:
                    point[0] *= factor / previous_factor
                    point[1] *= factor / previous_factor
                previous_factor = factor
                for step in range(iterations):
                    remaining = 1 - step / max(1, iterations - 1)
                    _semantic_step(points, pulls, weights, base_length * factor, 0.025 + 0.32 * remaining)
                    _spread(points, gap * sqrt(factor), 0.04 + 0.12 * remaining)
                    axis_targets = {} if width_limit is not None else None
                    if ordered_axis:
                        _apply_order_forces(points, order, strengths, 1 + 2 * remaining, max_order_step_px,
                                            node_order=node_order)
                    elif axis_pulls:
                        top = min(y - height / 2 for (_, y), (_, height) in zip(points, sizes))
                        bottom = max(y + height / 2 - 1 for (_, y), (_, height) in zip(points, sizes))
                        if axis_tick_values:
                            bottom = max((axis_min_height - 1) / 2, -top, bottom)
                            top, midpoint = -bottom, 0
                        else:
                            midpoint = _axis_midpoint(points, reference_nodes) if reference_nodes else (top + bottom) / 2
                        for index, value, strength in axis_pulls:
                            span = midpoint - top if value >= 0.5 else bottom - midpoint
                            target_y = midpoint - 2 * span * (value - 0.5)
                            points[index][1] += strength * (0.25 + 0.75 * remaining) * (target_y - points[index][1])
                            if axis_targets is not None:
                                axis_targets[index] = target_y
                    membership_rate = gravity * (0.12 + 0.45 * remaining)
                    if gravity_field == GLYPH_FIELD:
                        _glyph_membership_step(points, fields, offsets_by_link, parents, node_mass, membership_rate)
                    else:
                        _pull_memberships(points, memberships, fields, node_mass, membership_rate, rectangles, recovery=recovery)
                    _repel_backgrounds(points, sizes, nodes, node_gap + 2, 0.90 - 0.26 * remaining)
                    proportions, pairs = coverage(_boxes(points, sizes), foreground)
                    _fix_coverage(points, sizes, proportions, pairs, overlap_limit * 0.88, axis_targets)
                    if step in {iterations // 3, 2 * iterations // 3, iterations - 1}:
                        boxes = _separate_backgrounds(_boxes(points, sizes), nodes, memberships, fields,
                                                      node_gap, gravity, rectangles, recovery=recovery)
                        violations, severity, boxes = _repair(boxes, sizes, foreground, overlap_limit, axis_targets)
                        candidates.append(candidate_for(boxes, violations, severity, restart, factor))
            joint = candidates[initial:]
            if not any(candidate[0] == 0 for candidate in joint):
                if offsets is None:
                    offsets = _packing_offsets(min(500, max(120, round(canvas_scale))))
                by_constraints = sorted(range(len(joint)), key=lambda i: (joint[i][0], -joint[i][2], joint[i][1]))
                by_neighbors = sorted(range(len(joint)), key=lambda i: (-joint[i][2], joint[i][0], joint[i][1]))
                for index in dict.fromkeys(by_constraints[:2] + by_neighbors[:2]):
                    _, _, _, _, _, factor, boxes = joint[index]
                    packed = _pack_candidate(boxes, foreground, overlap_limit, offsets)
                    if packed:
                        candidates.append(candidate_for(packed, 0, 0.0, restart, factor))

        feasible = [candidate for candidate in candidates if candidate[0] == 0]
        if width_limit is not None:
            feasible = [candidate for candidate in feasible
                        if frame_for(candidate[-1])[1] <= width_limit]
            if not feasible:
                return None
        if feasible:
            if not time_axis and node_order_tolerance is not None and axis_strength:
                ranked = [(node_inversions(candidate[-1]), candidate) for candidate in feasible]
                fewest = min(count for count, _ in ranked)
                feasible = [candidate for count, candidate in ranked if count == fewest]
            best_quality = max(candidate[2] for candidate in feasible)

            def compactness(candidate):
                if ordered_axis:
                    bounds = bounding_box(candidate[-1])
                    return (bounds.width ** 2 + bounds.height ** 2, maximum_vertical_gap(candidate[-1]),
                            candidate[3], -candidate[2])
                _, width, height, axis = frame_for(candidate[-1])
                label_offset = sum(left - AXIS_DOT_WIDTH - 1 for left, _ in axis.labels) if axis else 0
                parallel, stacked = background_arrangement(candidate[-1], nodes)
                single_direction = len(nodes) >= 3 and not (parallel and stacked)
                return single_direction, label_offset, width ** 2 + height ** 2, candidate[3], -candidate[2]

            chosen = min((candidate for candidate in feasible if candidate[2] >= best_quality - QUALITY_TOLERANCE),
                         key=compactness)
        else:
            chosen = min(candidates, key=lambda candidate: (candidate[0], candidate[1], -candidate[2], candidate[3]))
        return chosen, len(candidates), len(feasible)

    selection = select_candidate(None)
    adjusted = None
    width_info = {}
    if not ordered_axis and coverage_direction == "axis-aware" and (memory_axis_strength or unassigned_axis_strength):
        reference_width = frame_for(selection[0][-1])[1]
        adjusted = select_candidate(reference_width)
        if adjusted is not None:
            selection = adjusted
        width_info = {"reference_width_px": reference_width, "used_reference_layout": adjusted is None}

    chosen, candidate_count, feasible_count = selection
    boxes = chosen[-1]
    placed, width, height, axis = frame_for(boxes)
    moved = 0
    horizontal_scale = 1.0
    if (adjusted is not None or ordered_axis) and close_local_gaps and foreground and chosen[0] == 0:
        origin = boxes
        center_x = bounding_box(origin).center[0]
        original_node_inversions = node_inversions(origin)
        axis_targets = {i: box.center[1] for i, box in enumerate(origin)}
        ranks = _competing_nodes(origin, memberships, nodes)
        recall_floor = measure_neighbors(origin, rows)[0] or 0.0
        # Pull the whole group inward before fitting loose labels into the remaining holes.
        # A word may move up or down by at most half its height during collision repair.
        for factor in (0.95, 0.90, 0.85, 0.80):
            trial = [box.translated(round((box.center[0] - center_x) * (factor - 1)), 0) for box in origin]
            trial = _separate_backgrounds(trial, nodes, memberships, fields, node_gap, gravity, rectangles,
                                          recovery=recovery)
            count, _, trial = _repair(trial, sizes, foreground, overlap_limit, axis_targets)
            if count or any(abs(a.top - b.top) > a.height / 2 for a, b in zip(origin, trial)):
                continue
            if node_inversions(trial) > original_node_inversions:
                continue
            frame = frame_for(trial)
            if frame[1] > width or frame[1] * frame[2] >= width * height:
                continue
            if (measure_neighbors(trial, rows)[0] or 0.0) < recall_floor:
                continue
            if any(new > old for new, old in zip(_competing_nodes(trial, memberships, nodes), ranks)):
                continue
            boxes = trial
            placed, width, height, axis = frame
            horizontal_scale = factor
        compact = _close_local_gaps(boxes, foreground, set(nodes), memberships, rows, overlap_limit,
                                    movable=assigned if center_unassigned else foreground)
        frame = frame_for(compact)
        if frame[1] <= width:
            placed, width, height, axis = frame
            moved = sum(a != b for a, b in zip(compact, boxes))
    centered_count = 0
    width_before_centering = width
    if center_unassigned and chosen[0] == 0 and set(foreground) - assigned:
        centered = _center_unassigned(placed, foreground, nodes, assigned, rows, overlap_limit)
        frame_boxes = ([box.translated(0, -((height - 1) // 2)) for box in centered]
                       if axis_tick_values and not ordered_axis else centered)
        frame = frame_for(frame_boxes)
        if frame[1] <= width:
            centered_count = sum(a != b for a, b in zip(placed, centered))
            placed, width, height, axis = frame
    if ordered_axis:
        compacted = _compact_vertical_gaps(placed, nodes, memberships, rows, node_gap)
        placed, width, height, axis = frame_for(compacted)
        bounds = bounding_box(placed)
        samples = [(order_values[index], placed[index].center[1]) for index in nodes if index in order_values]
        if time_axis:
            all_samples = [(value, placed[index].center[1]) for index, value in order_values.items()]
            levels, label_levels, top_pad, bottom_pad, insertions = time_tick_layout(
                axis_tick_values, samples, all_samples, axis_sizes, height, bounds.top, bounds.bottom - 1)
            if insertions:
                placed = [box.translated(0, sum(rows for cut, rows in insertions if box.center[1] >= cut))
                          for box in placed]
            height += top_pad + bottom_pad + sum(rows for _, rows in insertions)
            width_info.update(axis_top_margin_added_px=top_pad, axis_bottom_margin_added_px=bottom_pad)
        else:
            levels = node_tick_levels(axis_tick_values, samples, axis_sizes, height, bounds.top, bounds.bottom - 1)
            label_levels, top_pad = levels, 0
        connect_labels = levels != label_levels
        gutter = 10 if connect_labels else 0
        if top_pad or gutter:
            placed = [box.translated(gutter, top_pad) for box in placed]
            width += gutter
        labels = tuple((left + gutter, level - glyph_height // 2) for (left, _), level, (_, glyph_height)
                       in zip(axis.labels, label_levels, axis_sizes, strict=True))
        axis = Axis(axis.x, levels, labels, connect_labels)
    metrics = _layout_metrics(ids, placed, rows, scores, memberships, fields, foreground, overlap_limit,
                              edges, width, height)
    if ordered_axis:
        metrics.update(maximum_vertical_blank_px=maximum_vertical_gap(placed),
                       obvious_inversion_pairs=obvious_inversion_count(placed, order_values, order_tolerance))
        if node_order_tolerance is not None:
            metrics["obvious_node_inversion_pairs"] = obvious_inversion_count(placed, node_values, node_order_tolerance)
    if metrics["minimum_background_gap_px"] is not None and metrics["minimum_background_gap_px"] < node_gap:
        raise RuntimeError("背景节点间距小于设定值")
    return Layout(dict(zip(ids, placed)), width, height, axis,
                  {ids[index]: scale for index, scale in fields.items()}, metrics,
                  {"candidates": candidate_count, "feasible_candidates": feasible_count,
                   "selected_restart": chosen[4], "selected_scale_factor": chosen[5],
                   "base_length_px": base_length, "horizontal_scale": horizontal_scale,
                   "labels_shifted_along_row": moved, "unassigned_labels_centered": centered_count,
                   "width_before_centering_px": width_before_centering, **width_info})
