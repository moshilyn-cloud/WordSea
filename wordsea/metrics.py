"""Measure the integer-pixel boxes used by the renderer."""

from dataclasses import dataclass
from heapq import nsmallest
from itertools import combinations, pairwise
from math import dist, hypot, log1p


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def area(self):
        return self.width * self.height

    @property
    def center(self):
        return ((self.left + self.right) / 2, (self.top + self.bottom) / 2)

    def translated(self, dx, dy):
        return Box(self.left + dx, self.top + dy, self.right + dx, self.bottom + dy)

    def nearest_offset_from(self, point):
        return nearest_box_offset(point, self.left, self.top, self.right, self.bottom)


def nearest_box_offset(point, left, top, right, bottom):
    """Displacement from a point to its projection onto a rectangle."""
    x, y = point
    return min(max(x, left), right) - x, min(max(y, top), bottom) - y


def bounding_box(boxes):
    return Box(min(box.left for box in boxes), min(box.top for box in boxes),
               max(box.right for box in boxes), max(box.bottom for box in boxes))


def vertical_gaps(boxes):
    """Yield the blank row intervals between occupied text bands."""
    bottom = None
    for box in sorted(boxes, key=lambda box: box.top):
        if bottom is not None and box.top > bottom:
            yield bottom, box.top
        bottom = box.bottom if bottom is None else max(bottom, box.bottom)


def maximum_vertical_gap(boxes):
    return max((bottom - top for top, bottom in vertical_gaps(boxes)), default=0)


def obvious_inversion_count(boxes, axis_values, tolerance):
    return sum((value - other) * (boxes[index].center[1] - boxes[other_index].center[1]) > 0
               for (index, value), (other_index, other) in combinations(axis_values.items(), 2)
               if abs(value - other) > tolerance + 1e-12)


def union_area(boxes):
    """Area of the union, counting each covered pixel rectangle once."""
    if len(boxes) < 2:
        return boxes[0].area if boxes else 0
    boundaries = sorted({x for box in boxes for x in (box.left, box.right)})
    area = 0
    for left, right in pairwise(boundaries):
        intervals = sorted((box.top, box.bottom) for box in boxes if box.left < right and box.right > left)
        end = intervals[0][0] if intervals else 0
        height = 0
        for start, bottom in intervals:
            height += max(0, bottom - max(start, end))
            end = max(end, bottom)
        area += (right - left) * height
    return area


def intersection(first, second):
    if (first.right <= second.left or first.left >= second.right
            or first.bottom <= second.top or first.top >= second.bottom):
        return None
    return Box(max(first.left, second.left), max(first.top, second.top),
               min(first.right, second.right), min(first.bottom, second.bottom))


def horizontal_clearance(first, second):
    return max(0, first.left - second.right, second.left - first.right)


def nearby_text_gap(box, others):
    """Mean edge distance to the three closest other foreground labels, in pixels."""
    distances = nsmallest(3, (hypot(horizontal_clearance(box, other),
                                    max(0, box.top - other.bottom, other.top - box.bottom))
                              for other in others))
    return sum(distances) / len(distances) if distances else 0.0


def pair_clearance(first, second):
    return max(horizontal_clearance(first, second), first.top - second.bottom, second.top - first.bottom)


def background_clearance(boxes, nodes):
    return min((pair_clearance(boxes[first], boxes[second])
                for first, second in combinations(nodes, 2)), default=None)


def background_arrangement(boxes, nodes):
    parallel = stacked = 0
    for first, second in combinations((boxes[index] for index in nodes), 2):
        parallel += min(first.bottom, second.bottom) > max(first.top, second.top)
        stacked += min(first.right, second.right) > max(first.left, second.left)
    return parallel, stacked


def intersections(boxes):
    """Yield each intersecting pair once, skipping boxes outside the x interval."""
    active = []
    for second, box in sorted(enumerate(boxes), key=lambda item: (item[1].left, item[0])):
        active = [(first, other) for first, other in active if other.right > box.left]
        for first, other in active:
            common = intersection(other, box)
            if common:
                yield first, second, common
        active.append((second, box))


def coverage(boxes, indices=None):
    indices = tuple(range(len(boxes))) if indices is None else indices
    covered = [[] for _ in boxes]
    pairs = []
    for first_position, second_position, common in intersections([boxes[index] for index in indices]):
        first, second = indices[first_position], indices[second_position]
        covered[first].append(common)
        covered[second].append(common)
        pairs.append((first, second, common.area))
    return [union_area(parts) / box.area for parts, box in zip(covered, boxes)], pairs


def field_distance(source, target, scale):
    return hypot((target[0] - source[0]) / scale[0], (target[1] - source[1]) / scale[1])


def field_cost(boxes, memberships, fields):
    values = [log1p(field_distance(boxes[node].center, boxes[member].center, fields[node]) ** 2)
              for node, member in memberships]
    return sum(values) / len(values) if values else 0.0


def measure_neighbors(boxes, rows):
    centers = [box.center for box in boxes]
    details = []
    matches = expected_total = 0
    for source, expected in enumerate(rows):
        if not expected:
            continue
        actual = nsmallest(len(expected), (target for target in range(len(boxes)) if target != source),
                           key=lambda target: (dist(centers[source], centers[target]), target))
        hits = len(set(expected).intersection(actual))
        matches += hits
        expected_total += len(expected)
        details.append((source, expected, actual, hits))
    return matches / expected_total if expected_total else None, details


def describe_layout(ids, boxes, rows, scores, memberships, fields, foreground, overlap_limit):
    proportions, pairs = coverage(boxes, foreground)
    overlaps = [[] for _ in ids]
    for first, second, _ in pairs:
        overlaps[first].append(ids[second])
        overlaps[second].append(ids[first])
    labels = [dict(id=ids[index], ratio=proportions[index], overlaps=sorted(overlaps[index]))
              for index in foreground]
    labels.sort(key=lambda item: (-item["ratio"], item["id"]))
    links = []
    inside_centers = {node: [] for node in fields}
    member_counts = dict.fromkeys(fields, 0)
    for node, member in memberships:
        source, target = boxes[node].center, boxes[member].center
        box = boxes[node]
        inside = box.left <= target[0] < box.right and box.top <= target[1] < box.bottom
        member_counts[node] += 1
        if inside:
            inside_centers[node].append(target)
        links.append(dict(node=ids[node], member=ids[member], distance_px=dist(source, target),
                          field_distance=field_distance(source, target, fields[node]), center_inside_node=inside))
    links.sort(key=lambda item: (-item["field_distance"], item["node"], item["member"]))
    distribution = []
    for node, centers in inside_centers.items():
        span_x = max(x for x, _ in centers) - min(x for x, _ in centers) if centers else 0
        span_y = max(y for _, y in centers) - min(y for _, y in centers) if centers else 0
        distribution.append(dict(node=ids[node], members=member_counts[node], centers_inside=len(centers),
                                 inside_x_span_px=span_x, inside_y_span_px=span_y))
    recall, details = measure_neighbors(boxes, rows)
    neighbors = [dict(id=ids[source], ratio=hits / len(expected), matches=hits,
                      cosine_neighbors=[dict(id=ids[target], cosine=score)
                                        for target, score in zip(expected, scores[source])],
                      visual_neighbors=[ids[target] for target in actual])
                 for source, expected, actual, hits in details]
    neighbors.sort(key=lambda item: (item["ratio"], item["id"]))
    return {
        "membership_fields": links,
        "member_centers_inside_node_count": sum(item["centers_inside"] for item in distribution),
        "member_distribution_by_node": distribution,
        "mean_field_distance": sum(link["field_distance"] for link in links) / len(links) if links else None,
        "minimum_background_gap_px": background_clearance(boxes, fields),
        "background_side_by_side_pairs": background_arrangement(boxes, fields)[0],
        "coverage_excess_count": sum(label["ratio"] > overlap_limit for label in labels),
        "maximum_coverage_ratio": labels[0]["ratio"] if labels else 0.0,
        "label_coverage": labels,
        "text_bounds_area_px2": bounding_box(boxes).area if boxes else 0,
        "text_box_union_area_px2": union_area(boxes),
        "cosine_neighbor_overlap": recall,
        "neighbor_matches": sum(item["matches"] for item in neighbors),
        "neighbor_comparisons": sum(len(item["cosine_neighbors"]) for item in neighbors),
        "neighbors_by_id": neighbors,
        "worst_examples": {"memberships": links[:5], "coverage": labels[:5], "neighbors": neighbors[:5]},
    }
