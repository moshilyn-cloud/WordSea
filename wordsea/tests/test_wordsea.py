import copy
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

from wordsea import layout
from wordsea.__main__ import DEFAULT_NODE_SIZE, _drawing_sizes, _measure_labels, _publish, _updated_records
from wordsea.axis import (TIME_AXIS_TEXT, TIME_ORDER_TOLERANCE, drawing_axis, node_tick_levels,
                               reference_tick_levels, time_tick_layout)
from wordsea.dimensions import DIMENSIONS, GOODNESS_DIMENSION, RELATION_DIMENSION, TIME_DIMENSION, select_dimension_graphs
from wordsea.inputs import RECALL_FIELDS, json_bytes, read_json, reinforce_memory, validate_neighbors, validate_records
from wordsea.layout import (RECOVERY_FORCE_CAP_PX, Layout, _center_unassigned, _close_local_gaps, _fix_coverage, _membership_cost, _pack_candidate, _packing_offsets,
                                 _pull_memberships, _rectangle_at, _rectangle_gravity, _semantic_edges,
                                 _semantic_profile, _separate_backgrounds, solve)
from wordsea.metrics import Box, background_arrangement, background_clearance, coverage, nearby_text_gap
from wordsea.neighbors import exact_neighbors
from wordsea.render import Glyph, render_png


FIXTURE = Path(__file__).resolve().parents[2] / "datasets" / "memory_graph_synthetic"


def _rgb_pixels(png, width, height):
    assert png[25] == 2
    next_chunk = 8
    compressed = bytearray()
    while next_chunk < len(png):
        length, kind = struct.unpack_from(">I4s", png, next_chunk)
        if kind == b"IDAT":
            compressed.extend(png[next_chunk + 8:next_chunk + 8 + length])
        next_chunk += length + 12
    raw = zlib.decompress(compressed)
    stride = width * 3 + 1
    return b"".join(raw[y * stride + 1:(y + 1) * stride] for y in range(height))


class InputTests(unittest.TestCase):
    def setUp(self):
        self.source = read_json(FIXTURE / "image_memories.json")

    def test_memberships_are_deduplicated_and_records_are_preserved(self):
        before = copy.deepcopy(self.source)
        records, memberships, relationships = validate_records(self.source)
        self.assertEqual(self.source, before)
        self.assertEqual(len(memberships), 14)
        self.assertEqual({node for node, member in memberships if member == "m009"}, {"n001", "n002"})
        self.assertEqual({node for node, member in memberships if member == "m010"}, {"n001", "n002", "n003"})
        self.assertFalse(any(member == "m012" for _, member in memberships))
        self.assertEqual(set(relationships), {"n001", "n002", "n003"})
        records["n001"]["归属"].append("m001")
        self.assertEqual(validate_records(self.source)[1], memberships)

    def test_missing_and_nonreciprocal_memberships_identify_both_ids(self):
        records = {record["id"]: record for record in self.source}
        records["m009"]["归属"] = ["n001", "n999"]
        with self.assertRaises(ValueError) as captured:
            validate_records(self.source)
        self.assertIn("m009 → n999", str(captured.exception))
        self.assertIn("n002 → m009", str(captured.exception))

    def test_node_without_members_participates_in_glyph_ellipse_layout(self):
        node = next(record for record in self.source if record["id"] == "n001")
        node["归属"] = []
        records, memberships, relationships = validate_records([node])
        sizes = dict.fromkeys(records, (64, 18))
        result = solve(sizes, {"n001": ()}, memberships, relationships,
                       ((49, 14), (16, 10), (62, 14)), gravity_field="glyph-ellipse",
                       iterations=2, restarts=1)
        self.assertIn("n001", result.boxes)
        self.assertEqual(result.fields["n001"], (32, 9))
        self.assertEqual(result.metrics["member_distribution_by_node"][0]["members"], 0)

    def test_drawing_sizes_apply_one_render_time_and_support_legacy_records(self):
        records = {
            "n001": {"id": "n001", "上次强化时间": "2026-11-21T08:00:00+08:00", "可回忆度": 1, "半衰期": 7},
            "m001": {"id": "m001", "上次强化时间": "2026-11-21T00:00:00Z", "可回忆度": 0.5, "半衰期": 7},
            "m002": {"id": "m002"},
        }
        at = datetime(2026, 11, 28, tzinfo=UTC)
        sizes, recalls = _drawing_sizes(records, at, 56, 20)
        self.assertEqual(sizes, {"n001": 24, "m001": 10, "m002": 20})
        self.assertEqual(recalls, {"n001": 0.5, "m001": 0.25})
        self.assertEqual(_drawing_sizes(records, at + timedelta(days=7), 56, 20)[0]["n001"], 20)
        with self.assertRaisesRegex(ValueError, "n001.*早于上次强化时间"):
            _drawing_sizes(records, at - timedelta(days=8), 56, 20)
        del records["m001"]["半衰期"]
        with self.assertRaisesRegex(ValueError, "m001.*缺少遗忘状态字段.*半衰期"):
            _drawing_sizes(records, at, 56, 20)

    def test_dimension_graphs_keep_members_and_choose_one_highest_depth_for_unassigned(self):
        def record(rid, depths, links):
            return {"id": rid, "归属": links,
                    "维度": {dim: {"I": depth} for dim, depth in zip(DIMENSIONS, depths, strict=True)}}

        records = {row["id"]: row for row in (
            record("n1", (0.81, 0.9, 0.8), ["m1"]),
            record("n2", (0.82, 0.1, 0.1), ["m1"]),
            record("m1", (0.01, 0.01, 1), ["n1", "n2"]),
            record("m2", (0.1, 0.6, 0.6), []),
            record("m3", (0.5, 0.5, 0.5), []),
            record("m4", (0.1, 0.1, 0.7), []),
        )}
        graphs = select_dimension_graphs(records, (("n1", "m1"), ("n2", "m1")))
        self.assertEqual(graphs[TIME_DIMENSION], ({"n1", "n2", "m1", "m3"}, (("n1", "m1"), ("n2", "m1"))))
        self.assertEqual(graphs[GOODNESS_DIMENSION], ({"n1", "m1", "m2"}, (("n1", "m1"),)))
        self.assertEqual(graphs[RELATION_DIMENSION], ({"m4"}, ()))

    def test_time_axis_uses_midpoints_and_keeps_outlying_dates_beyond_the_labeled_year(self):
        origin = datetime.fromisoformat("2022-11-07T20:57:00+08:00")
        intervals = {"m1": (-3, 1), "m2": (-2, 2), "m3": (-730, -730), "m4": (730, 730)}
        records = {rid: {"维度": {TIME_DIMENSION: {"起点": (origin + timedelta(days=start)).isoformat(),
                                                 "终点": (origin + timedelta(days=end)).isoformat()}}}
                   for rid, (start, end) in intervals.items()}
        axis = drawing_axis(TIME_DIMENSION, records, origin)
        self.assertEqual(axis.labels, TIME_AXIS_TEXT)
        self.assertEqual(len(axis.labels), 9)
        self.assertEqual(axis.values["m1"], axis.tick_values[5])
        self.assertEqual(axis.values["m2"], 0.5)
        self.assertLess(axis.values["m3"], axis.tick_values[-1])
        self.assertGreater(axis.values["m4"], axis.tick_values[0])
        empty = solve({}, {}, (), {}, ((25, 12),) * 9, axis_tick_values=axis.tick_values,
                      order_tolerance=TIME_ORDER_TOLERANCE, time_axis=True)
        self.assertEqual(empty.boxes, {})
        self.assertEqual(len(set(empty.axis.levels)), 9)
        diagram = solve({"m1": (56, 12)}, {"m1": ()}, (), {"m1": axis.values["m1"]}, ((25, 12),) * 9,
                        axis_tick_values=axis.tick_values, order_tolerance=TIME_ORDER_TOLERANCE, time_axis=True,
                        reserve_axis_labels=True, iterations=2, restarts=1)
        self.assertEqual({left for left, _ in diagram.axis.labels}, {5})
        self.assertGreater(diagram.boxes["m1"].left, 5 + 25 - 1)

    def test_dimension_writeback_clears_stale_boxes_and_size_for_unplotted_records(self):
        old = {"left": 1, "top": 2, "right": 10, "bottom": 14}
        box = {"left": 3, "top": 5, "right": 11, "bottom": 19}
        records = {rid: {"id": rid, "大小": 12, "位置": dict.fromkeys(DIMENSIONS, old)} for rid in ("m1", "n1")}
        current = {TIME_DIMENSION: {"m1": {"text_box_px": box}}, GOODNESS_DIMENSION: {}, RELATION_DIMENSION: {}}
        shown, missing = _updated_records(records, {"m1": 14}, current, multiple=True)
        self.assertEqual(shown["位置"], {TIME_DIMENSION: box, GOODNESS_DIMENSION: None, RELATION_DIMENSION: None})
        self.assertEqual(shown["大小"], 14)
        self.assertEqual(missing["位置"], dict.fromkeys(DIMENSIONS))
        self.assertIsNone(missing["大小"])
        self.assertEqual(records["m1"]["位置"], dict.fromkeys(DIMENSIONS, old))

    def test_failed_publish_restores_previous_output_and_keeps_records(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.json"
            records.write_bytes(b"previous records")
            output = root / "output"
            output.mkdir()
            for name in ("layout.json", "memory_graph.png"):
                (output / name).write_bytes(b"previous output")
            replace = Path.replace

            def fail_png(source, target):
                if target == output / "memory_graph.png":
                    raise PermissionError("PNG is locked")
                return replace(source, target)

            files = {"layout.json": b"new layout", "parameters.json": b"new parameters", "memory_graph.png": b"new png"}
            with patch.object(Path, "replace", fail_png), self.assertRaisesRegex(PermissionError, "PNG is locked"):
                _publish(records, b"previous records", b"new records", output, files)
            self.assertEqual(records.read_bytes(), b"previous records")
            self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()},
                             {"layout.json": b"previous output", "memory_graph.png": b"previous output"})

    def test_reinforce_memory_saves_one_direct_update_and_one_per_parent(self):
        changes = {"上次强化时间": "2026-11-24T12:00:00+00:00", "可回忆度": 1.0, "半衰期": 3.5}
        expected_ids = {"m009", "n001", "n002"}
        for row in self.source:
            if row["id"] in expected_ids:
                row.update(changes)
        at = datetime(2026, 11, 28, tzinfo=UTC)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "records.json"
            path.write_bytes(json_bytes(self.source))
            result = reinforce_memory(path, "m009", at=at)
            self.assertEqual(set(result), expected_ids)
            self.assertAlmostEqual(result["m009"].initial_recall, 0.8)
            self.assertAlmostEqual(result["m009"].half_life_days, 5.25)
            for node_id in ("n001", "n002"):
                self.assertAlmostEqual(result[node_id].initial_recall, 0.6)
                self.assertAlmostEqual(result[node_id].half_life_days, 3.5 * (1 + 0.5 / 3))
            for previous, saved in zip(self.source, read_json(path), strict=True):
                updated = result.get(saved["id"])
                if updated is None:
                    self.assertEqual(saved, previous)
                else:
                    self.assertEqual({field: saved[field] for field in RECALL_FIELDS},
                                     dict(zip(RECALL_FIELDS, (at.isoformat(), updated.initial_recall,
                                                             updated.half_life_days), strict=True)))
                    self.assertEqual({key: value for key, value in saved.items() if key not in RECALL_FIELDS},
                                     {key: value for key, value in previous.items() if key not in RECALL_FIELDS})

    def test_reinforce_memory_leaves_library_unchanged_if_a_parent_lacks_state(self):
        row = next(row for row in self.source if row["id"] == "m009")
        row.update({"上次强化时间": "2026-11-24T12:00:00+00:00", "可回忆度": 1.0, "半衰期": 3.5})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "records.json"
            original = json_bytes(self.source)
            path.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "n001.*缺少遗忘状态"):
                reinforce_memory(path, "m009", at=datetime(2026, 11, 28, tzinfo=UTC))
            self.assertEqual(path.read_bytes(), original)

    def test_zero_cosine_is_data_and_missing_scores_are_errors(self):
        data = {"neighbors": {"m001": [{"id": "n001", "cosine": 0}], "n001": []}}
        self.assertEqual(validate_neighbors(data, ("m001", "n001"))["m001"], (("n001", 0.0),))
        del data["neighbors"]["m001"][0]["cosine"]
        with self.assertRaisesRegex(ValueError, "m001 → n001"):
            validate_neighbors(data, ("m001", "n001"))
        with self.assertRaisesRegex(ValueError, "m002"):
            validate_neighbors(data, ("m001", "n001", "m002"))

    def test_cutoff_keeps_all_qualifying_records_and_allows_no_neighbors(self):
        vectors = {f"m{index:03}": (1.0, 0.0) for index in range(11)}
        vectors["m011"] = (0.0, 1.0)
        rows = exact_neighbors(vectors, 0.70)
        self.assertEqual(rows["m000"], tuple((f"m{index:03}", 1.0) for index in range(1, 11)))
        self.assertEqual(rows["m011"], ())
        self.assertTrue(all(not row for row in exact_neighbors(vectors, 1.0).values()))


class GeometryTests(unittest.TestCase):
    def test_ordering_only_corrects_clear_inversions_and_caps_each_step(self):
        close = [[0, 10], [0, 50]]
        layout._apply_order_forces(close, layout._order_limits({0: 0.55, 1: 0.70}, 0.15), {0: 1, 1: 1}, 1, 2)
        self.assertEqual(close, [[0, 10], [0, 50]])
        inverted = [[0, 10], [0, 50]]
        order = layout._order_limits({0: 0.20, 1: 0.85}, 0.15)
        layout._apply_order_forces(inverted, order, {0: 1, 1: 1}, 1, 2)
        self.assertEqual(inverted, [[0, 12], [0, 48]])
        sorted_close = [[0, 21], [0, 20]]
        layout._apply_order_forces(sorted_close, order, {0: 1, 1: 1}, 1, 2)
        self.assertEqual(sorted_close, [[0, 21], [0, 20]])

    def test_node_pairs_use_a_lower_tolerance_without_pulling_close_memories(self):
        points = [[0, 10], [0, 50], [0, 20]]
        values = {0: 0.80, 1: 0.85, 2: 0.86}
        order = layout._order_limits(values, 0.15)
        node_order = layout._order_limits({0: 0.80, 1: 0.85}, 0.02)
        layout._apply_order_forces(points, order, {0: 1, 1: 1, 2: 1}, 1, 2, node_order=node_order)
        self.assertEqual(points, [[0, 12], [0, 48], [0, 20]])

    def test_vertical_compaction_closes_clear_space_without_swapping_bands(self):
        boxes = [Box(0, 0, 60, 18), Box(5, 4, 25, 14), Box(0, 240, 60, 252)]
        result = layout._compact_vertical_gaps(boxes, (0,), ((0, 1),), ((), (), ()), 12)
        self.assertEqual(result[:2], boxes[:2])
        self.assertEqual(result[2], Box(0, 30, 60, 42))

    def test_neutral_tick_uses_the_observed_neutral_centers(self):
        levels = reference_tick_levels((1.0, 0.5, 0.0), ((0.9, 18), (0.85, 24), (0.5, 38), (0.5, 42), (0.1, 66)),
                                       ((20, 10),) * 3, 80)
        self.assertEqual(levels[1], 40)
        self.assertLess(levels[0], levels[1])
        self.assertLess(levels[1], levels[2])

    def test_neutral_tick_interpolates_between_nearest_opposite_nodes(self):
        ticks = (1.0, 0.5, 0.0)
        sizes = ((20, 10),) * 3
        nodes = ((0.2, 152), (0.4, 120), (0.75, 50), (0.9, 26))
        self.assertEqual(node_tick_levels(ticks, nodes, sizes, 200, 0, 199)[1], 100)
        nodes = ((0.85, 26), (0.9, 63), (0.95, 98.5))
        self.assertEqual(node_tick_levels(ticks, nodes, sizes, 200, 0, 199)[1], 97)

    def test_time_ticks_keep_annotation_spacing_after_node_calibration(self):
        ticks = tuple(i / 10 for i in range(9, 0, -1))
        nodes = ((0.15, 96), (0.18, 50))
        levels, labels, top_pad, bottom_pad, gaps = time_tick_layout(ticks, nodes, nodes, ((20, 12),) * 9, 124, 17, 104)
        self.assertFalse(gaps)
        self.assertEqual(levels, labels)
        self.assertEqual(top_pad, 55)
        self.assertEqual(bottom_pad, 0)
        self.assertTrue(all(lower - upper >= 14 for upper, lower in zip(labels, labels[1:])))
        for value, y in nodes:
            for tick, level in zip(ticks, levels, strict=True):
                self.assertGreater((value - tick) * (level - y - top_pad), 0)

    def test_time_notes_can_shift_without_crossing_the_present_boundary(self):
        ticks = tuple(i / 10 for i in range(9, 0, -1))
        nodes = ((0.15, 96), (0.18, 50))
        others = (*nodes, (0.95, 23))
        for mirror in (False, True):
            with self.subTest(mirror=mirror):
                samples = [(1 - v, 123 - y) if mirror else (v, y) for v, y in others]
                marks, labels, pad, _, gaps = time_tick_layout(
                    ticks, samples[:2], samples, ((20, 12),) * 9, 124, 17, 106)
                self.assertEqual(marks, labels)
                self.assertTrue(all(b - a >= 14 for a, b in zip(marks, marks[1:])))
                for value, y in samples:
                    drawn = y + pad + sum(rows for cut, rows in gaps if y >= cut)
                    self.assertGreater((value - 0.5) * (marks[4] - drawn), 0)

    def test_time_labels_do_not_shift_interpolated_marks_between_nodes(self):
        ticks = (0.9, 0.7, 0.6, 0.5, 0.3, 0.1)
        nodes = ((0.5, 50), (0.7, 44))
        marks, labels, pad, _, gaps = time_tick_layout(ticks, nodes, nodes, ((20, 12),) * 6, 90, 0, 89)
        self.assertFalse(gaps)
        self.assertEqual(tuple(y - pad for y in marks[1:4]), (44, 47, 50))
        self.assertGreaterEqual(marks[1] - marks[0], 14)
        self.assertGreaterEqual(marks[-1] - marks[-2], 14)
        self.assertTrue(all(b - a >= 14 for a, b in zip(labels, labels[1:])))

    def test_two_free_words_share_centering_cost_regardless_of_id_order(self):
        boxes = [Box(0, 0, 40, 10), Box(120, 0, 160, 10)]
        expected = [Box(35, 0, 75, 10), Box(85, 0, 125, 10)]
        for order in (slice(None), slice(None, None, -1)):
            result = _center_unassigned(boxes[order], (0, 1), (), set(), [(), ()], 0.2)
            self.assertEqual(result, expected[order])

    def test_blocked_break_on_one_row_does_not_prevent_a_break_on_another(self):
        boxes = [Box(0, 0, 40, 10), Box(37, 0, 77, 10), Box(0, 80, 40, 90), Box(37, 80, 77, 90),
                 Box(0, 12, 40, 22), Box(37, 11, 77, 21), Box(155, 40, 195, 50)]
        rows = [(4,), (5,), (), (), (0,), (1,), ()]
        result = _center_unassigned(boxes, (0, 1, 2, 3), (4, 5, 6), set(), rows, 0.2)
        self.assertEqual(result[:2], boxes[:2])
        self.assertEqual(result[3].left - result[2].right, 10)
        self.assertLessEqual(max(coverage(result, (0, 1, 2, 3))[0]), 0.2)

    def test_free_pair_slides_together_and_leaves_a_break_before_an_unrelated_word(self):
        boxes = [Box(0, 0, 50, 10), Box(0, 12, 50, 22), Box(220, 0, 270, 10),
                 Box(110, 0, 160, 10)]
        result = _center_unassigned(boxes, (0, 1, 2, 3), (), {3}, [(1,), (0,), (), ()], 0.2)
        self.assertEqual([b.left for b in result], [50, 50, 170, 110])
        self.assertEqual([b.top for b in result], [b.top for b in boxes])

    def test_loose_word_can_close_an_interior_gap_without_changing_its_axis_level(self):
        boxes = [Box(0, 0, 40, 12), Box(85, 1, 125, 13), Box(85, 15, 125, 27),
                 Box(90, 29, 130, 41)]
        rows = [(1,), (0,), (), ()]
        result = _close_local_gaps(boxes, tuple(range(4)), set(), (), rows, 0.20)
        self.assertLess(nearby_text_gap(result[0], result[1:]), nearby_text_gap(boxes[0], boxes[1:]))
        self.assertEqual([b.top for b in boxes], [b.top for b in result])
        self.assertLessEqual(max(coverage(result)[0]), 0.20)

    def test_three_subthreshold_overlaps_exceed_limit_as_a_union(self):
        boxes = [Box(0, 0, 10, 10), Box(-5, 0, 2, 5), Box(8, 5, 14, 10),
                 Box(2, -3, 7, 2), Box(-2, 0, 2, 2)]
        fractions, pairs = coverage(boxes)
        self.assertEqual(fractions[0], 0.30)
        self.assertTrue(all(area < 20 for first, second, area in pairs if 0 in (first, second)))

    def test_empty_neighborhood_is_supported_for_a_single_record(self):
        result = solve({"m001": (64, 18)}, {"m001": ()}, [], {}, iterations=2, restarts=1)
        self.assertEqual(result.boxes["m001"], Box(0, 0, 64, 18))
        self.assertIsNone(result.metrics["cosine_neighbor_overlap"])
        self.assertIsNone(result.axis)

    def test_edge_axis_midpoint_uses_the_two_closest_node_values(self):
        sizes = {"m001": (50, 12), "n001": (40, 12), "n002": (60, 20), "n003": (40, 16)}
        values = {"n001": 0.9, "n002": 0.49, "n003": 0.6}
        result = solve(sizes, dict.fromkeys(sizes, ()), (), values, ((49, 14), (16, 10), (62, 14)),
                       iterations=8, restarts=1)
        top, middle, bottom = result.axis.levels
        expected = round((result.boxes["n002"].center[1] + result.boxes["n003"].center[1]) / 2)
        self.assertEqual(middle, expected)
        self.assertEqual((result.axis.x, top, bottom), (0, 0, result.height - 1))
        self.assertEqual(min(box.left for box in result.boxes.values()), 4)
        self.assertEqual(min(box.top for box in result.boxes.values()), 0)

    def test_foreground_packing_preserves_background_positions(self):
        boxes = [Box(0, 0, 35, 15)] * 6
        foreground = (3, 4, 5)
        packed = _pack_candidate(boxes, foreground, 0.20, _packing_offsets(120))
        self.assertIsNotNone(packed)
        self.assertEqual(packed[:3], boxes[:3])
        self.assertLessEqual(max(coverage(packed, foreground)[0]), 0.20)

    def test_ordinary_axis_values_do_not_calibrate_the_middle_tick(self):
        sizes = {"n1": (100, 30), "n2": (120, 30), "m1": (40, 15), "m2": (50, 15)}
        args = (sizes, dict.fromkeys(sizes, ()), (("n1", "m1"), ("n2", "m1")))
        ticks = ((44, 13), (16, 12), (60, 13))
        nodes = {"n1": 0.75, "n2": 0.85}
        values = {**nodes, "m1": 0.50, "m2": 0.51}
        def run(values, strength):
            return solve(*args, values, ticks, iterations=12, restarts=1, memory_axis_strength=strength)
        self.assertEqual(run(nodes, 0).boxes, run(values, 0).boxes)
        assigned_values = {**nodes, "m1": values["m1"]}
        self.assertEqual(solve(*args, values, ticks, iterations=12, restarts=1,
                               memory_axis_strength=0.025, unassigned_axis_strength=0).boxes,
                         run(assigned_values, 0.025).boxes)
        result = run(values, 0.025)
        self.assertEqual(result.axis.levels[1], round((result.boxes["n1"].center[1]
                                                      + result.boxes["n2"].center[1]) / 2))

    def test_separation_repairs_touching_and_overlapping_nodes(self):
        boxes = [Box(0, 0, 80, 30), Box(0, 30, 80, 60), Box(10, 32, 90, 62), Box(20, 40, 35, 52)]
        nodes = (0, 1, 2)
        fields = dict.fromkeys(nodes, (40, 15))
        self.assertEqual(background_clearance(boxes, nodes), 0)
        placed = _separate_backgrounds(boxes, nodes, ((2, 3),), fields, 12, 0.75)
        self.assertEqual(background_clearance(placed, nodes), 12)
        node_delta = (placed[2].left - boxes[2].left, placed[2].top - boxes[2].top)
        member_delta = (placed[3].left - boxes[3].left, placed[3].top - boxes[3].top)
        self.assertGreater(sum(a * b for a, b in zip(node_delta, member_delta)), 0)

    def test_background_spacing_can_resolve_horizontally(self):
        boxes = [Box(0, 0, 70, 30), Box(45, 0, 115, 30)]
        nodes = (0, 1)
        placed = _separate_backgrounds(boxes, nodes, (), {}, 12, 0)
        self.assertEqual(background_clearance(placed, nodes), 12)
        self.assertEqual(background_arrangement(placed, nodes), (1, 0))
        self.assertEqual([box.top for box in placed], [0, 0])

    def test_shared_member_combines_attraction_from_both_nodes(self):
        points = [[0.0, 0.0], [100.0, 0.0], [50.0, 20.0], [50.0, 30.0]]
        _pull_memberships(points, ((0, 2), (1, 2)), {0: (50, 50), 1: (50, 50)}, {0: 2, 1: 2}, 0.5)
        self.assertAlmostEqual(points[2][0], 50.0)
        self.assertLess(points[2][1], 20.0)
        self.assertGreater(points[0][0], 0.0)
        self.assertLess(points[1][0], 100.0)
        self.assertEqual(points[3], [50.0, 30.0])

    def test_axis_aware_repair_limits_extra_horizontal_travel(self):
        def move(width, targets):
            points = [[0.0, 0.0], [4.0, 2.0]]
            _fix_coverage(points, [(width, 10)] * 2, [0.5, 0.5],
                          [(0, 1, (width - 4) * 8)], 0, targets)
            return points
        self.assertEqual(move(14, {0: 0, 1: 2})[0][1], 0)
        self.assertEqual(move(100, {0: 0, 1: 2})[0][0], 0)
        self.assertEqual(move(14, {0: -8, 1: 8}), move(14, None))

    def test_axis_aware_canvas_is_no_wider_than_same_seed_reference(self):
        sizes = {"n1": (85, 30), "m1": (72, 14), "m2": (78, 15), "m3": (66, 13)}
        args = (sizes, dict.fromkeys(sizes, ()), (("n1", "m1"),),
                {"n1": 0.7, "m2": 0.6, "m3": 0.4}, ((40, 12), (25, 12), (65, 12)))
        options = dict(iterations=8, restarts=1, memory_axis_strength=0.05)
        reference = solve(*args, **options, coverage_direction="shortest", center_unassigned=False)
        with (patch.object(layout, "_semantic_edges", wraps=layout._semantic_edges) as edges,
              patch.object(layout, "_frame", wraps=layout._frame) as frame,
              patch.object(layout, "_center_unassigned", wraps=layout._center_unassigned) as center,
              patch.object(layout, "describe_layout", wraps=layout.describe_layout) as describe):
            result = solve(*args, **options)
        edges.assert_called_once()
        center.assert_called_once()
        describe.assert_called_once()
        self.assertEqual(frame.call_count, len({call.args[0] for call in frame.call_args_list}))
        self.assertEqual(result.search["reference_width_px"], reference.width)
        self.assertLessEqual(result.width, reference.width)
        self.assertLessEqual(result.metrics["maximum_coverage_ratio"], 0.2)

    def test_glyph_ellipse_preserves_title_aspect_and_axis(self):
        sizes = {"m1": (80, 18), "m2": (70, 18), "m3": (50, 18),
                 "n1": (110, 30), "n2": (200, 30)}
        result = solve(sizes, dict.fromkeys(sizes, ()),
                       [("n1", "m1"), ("n1", "m2"), ("n2", "m2"), ("n2", "m3")],
                       {"n1": 0.8, "n2": 0.4}, ((45, 13), (16, 12), (60, 13)),
                       gravity_field="glyph-ellipse", iterations=12, restarts=1)
        self.assertEqual(set(result.boxes), set(sizes))
        for node, (major, minor) in result.fields.items():
            self.assertAlmostEqual(major / minor, sizes[node][0] / sizes[node][1])
        self.assertEqual(result.axis.levels[1], round((result.boxes["n1"].center[1]
                                                      + result.boxes["n2"].center[1]) / 2))
        self.assertLessEqual(result.metrics["maximum_coverage_ratio"], 0.20)

    def test_gravity_pulls_nearby_members_more_than_far_members(self):
        points = [[0.0, 0.0], [35.0, 0.0], [350.0, 0.0]]
        _pull_memberships(points, ((0, 1), (0, 2)), {0: (50, 50)}, {0: 2}, 0.5)
        self.assertGreater(35 - points[1][0], 350 - points[2][0])
        self.assertLess(points[2][0], 350)

    def test_rectangle_gravity_changes_direction_near_its_corner(self):
        profile = _rectangle_gravity((120, 24))
        center_x, center_y, _ = _rectangle_at((0, 0), (0, 0), profile)
        self.assertAlmostEqual(center_x, 0)
        self.assertAlmostEqual(center_y, 0)
        corner_x, corner_y, _ = _rectangle_at((0, 0), (85, 40), profile)
        self.assertLess(corner_x, 0)
        self.assertLess(corner_y, 0)
        self.assertGreater(abs(corner_x * 40 - corner_y * 85), 1)

    def test_recovery_uses_box_distance_and_saturates(self):
        points = [[0.0, 0.0], [8.0, 0.0], [30.0, 0.0], [34.0, 37.0], [70.0, 0.0], [170.0, 0.0]]
        before = copy.deepcopy(points)
        links = [(0, index) for index in range(1, len(points))]
        _pull_memberships(points, links, {0: (10, 5)}, {0: 2}, 1.0, recovery=True)
        self.assertEqual(points[1:3], before[1:3])
        corner_dx, corner_dy = (before[3][axis] - points[3][axis] for axis in (0, 1))
        self.assertAlmostEqual(corner_dx, RECOVERY_FORCE_CAP_PX * 0.5 * 0.6)
        self.assertAlmostEqual(corner_dy, RECOVERY_FORCE_CAP_PX * 0.5 * 0.8)
        for index in (4, 5):
            self.assertAlmostEqual(before[index][0] - points[index][0], RECOVERY_FORCE_CAP_PX)
        self.assertAlmostEqual(points[0][0], (corner_dx + 2 * RECOVERY_FORCE_CAP_PX) / 2)
        self.assertAlmostEqual(points[0][1], corner_dy / 2)

    def test_shared_recovery_uses_both_links_and_their_mean_cost(self):
        points = [[0.0, 0.0], [100.0, 0.0], [50.0, 40.0], [150.0, 0.0]]
        fields = {0: (10, 5), 1: (10, 5)}
        _pull_memberships(points, ((0, 2), (1, 2)), fields, {0: 2, 1: 2}, 0.5, recovery=True)
        self.assertAlmostEqual(points[2][0], 50)
        self.assertLess(points[2][1], 40)
        self.assertGreater(points[0][0], 0)
        self.assertLess(points[1][0], 100)
        self.assertEqual(points[3], [150.0, 0.0])

        boxes = [Box(-10, -5, 10, 5), Box(90, -5, 110, 5), Box(119, -1, 121, 1)]
        self.assertEqual(_membership_cost(boxes, ((0, 2), (1, 2)), fields, {}, recovery=True), 0.875)
        self.assertEqual(_membership_cost(boxes, (), fields, {}, recovery=True), 0)

    def test_recovery_followers_use_the_moved_background_box(self):
        boxes = [Box(0, 0, 70, 30), Box(45, 0, 115, 30), Box(55, 10, 65, 20), Box(35, 10, 45, 20)]
        links = ((1, 2), (1, 3))
        placed = _separate_backgrounds(boxes, (0, 1), links, {}, 12, 0.75, recovery=True)
        self.assertEqual(background_clearance(placed, (0, 1)), 12)
        self.assertEqual(placed[2], boxes[2])
        node_dx = placed[1].left - boxes[1].left
        self.assertEqual(placed[3], boxes[3].translated(round(0.75 * node_dx), 0))

    def test_semantic_damping_only_affects_edges_between_ordinary_memories(self):
        edges = [(0, 1, 0.5, 2.0), (0, 2, 0.5, 3.0), (2, 3, 0.5, 1.0)]
        pulls, weights = _semantic_profile(edges, 4, (0, 1), 0.5)
        self.assertEqual(pulls, [(0, 1, 0.5, 1.0), (0, 2, 0.5, 3.0), (2, 3, 0.5, 1.0)])
        self.assertEqual(weights, [5.0, 2.0, 4.0, 1.0])

    def test_semantic_edges_below_or_at_cutoff_do_not_affect_forces(self):
        supplied = [((1, 0.69), (2, 0.70), (3, 0.73), (4, 0.90)), (), (), (), ()]
        edges, rows = _semantic_edges(supplied, 0.70)
        self.assertEqual([(a, b) for a, b, _, _ in edges], [(0, 3), (0, 4)])
        self.assertEqual(rows[1:3], [[], []])
        self.assertEqual(rows[3], [(0, 0.73)])
        self.assertAlmostEqual(edges[0][3], 0.1)
        self.assertAlmostEqual(edges[1][3], 2 / 3)

    @unittest.skipUnless(os.name == "nt", "SimHei rasterizer uses Windows GDI")
    def test_chinese_sample_layout_is_feasible_and_reproducible(self):
        records, memberships, relationships = validate_records(read_json(FIXTURE / "image_memories.json"))
        rows = validate_neighbors(read_json(FIXTURE / "neighbors.json"), records)
        font_sizes = {record_id: DEFAULT_NODE_SIZE if record_id.startswith("n") else 20 for record_id in records}
        glyphs, axis_glyphs = _measure_labels(records, font_sizes)
        dimensions = {record_id: glyph.size for record_id, glyph in glyphs.items()}
        args = dimensions, rows, memberships, relationships, tuple(glyph.size for glyph in axis_glyphs)
        result = solve(*args)
        self.assertEqual(result, solve(*args))
        self.assertEqual(result.boxes.keys(), records.keys())
        self.assertEqual(len(result.metrics["membership_fields"]), len(memberships))
        self.assertGreaterEqual(result.metrics["minimum_background_gap_px"], 12)
        self.assertLessEqual(result.metrics["maximum_coverage_ratio"], 0.20)
        self.assertGreater(result.metrics["maximum_coverage_ratio"], 0)
        self.assertEqual(result.axis.levels[0], 0)
        self.assertEqual(result.axis.levels[-1], result.height - 1)
        for record_id, box in result.boxes.items():
            self.assertGreaterEqual(min(box.left, box.top), 0, record_id)
            self.assertLessEqual(box.right, result.width, record_id)
            self.assertLessEqual(box.bottom, result.height, record_id)
        colors = {record_id: record["颜色"] for record_id, record in records.items()}
        png = render_png(result, glyphs, colors, 0.5, axis_glyphs)
        pixels = _rgb_pixels(png, result.width, result.height)
        def color_at(x, y):
            start = (y * result.width + x) * 3
            return pixels[start:start + 3]

        for y in result.axis.levels:
            self.assertEqual(color_at(result.axis.x + 3, y), bytes((105, 105, 105)))
        middle = result.axis.levels[1]
        self.assertEqual(color_at(result.axis.x + 2, middle + 1), bytes((105, 105, 105)))
        self.assertEqual(color_at(result.axis.x + 3, middle + 1), b"\xff\xff\xff")
        for record_id, box in result.boxes.items():
            glyph = glyphs[record_id]
            visible_pixels = (color_at(box.left + x, box.top + y)
                              for y in range(glyph.height) for x in range(glyph.width)
                              if glyph.pixels[y * glyph.width + x] > 0)
            self.assertTrue(any(pixel != b"\xff\xff\xff" for pixel in visible_pixels), record_id)


class RenderingTests(unittest.TestCase):
    def test_one_pixel_halo_protects_overlapping_foreground_ink_together(self):
        boxes = {"m001": Box(2, 0, 3, 1), "m002": Box(2, 0, 3, 1), "n001": Box(0, 0, 5, 1)}
        layout = Layout(boxes, 5, 1, None, {}, {}, {})
        glyphs = {i: Glyph(box.width, 1, b"\xff" * box.width) for i, box in boxes.items()}
        colors = {"m001": "#FF0000", "m002": "#0000FF", "n001": "#000000"}
        png = render_png(layout, glyphs, colors, 0.5, node_opacity=0.25, text_halo=True)
        self.assertEqual(_rgb_pixels(png, 5, 1),
                         bytes((191, 191, 191, 211, 211, 211, 116, 52, 180, 211, 211, 211, 191, 191, 191)))

    def test_node_background_uses_15_percent_and_is_drawn_first(self):
        boxes = {"m001": Box(1, 0, 2, 1), "n001": Box(0, 0, 2, 1)}
        layout = Layout(boxes, 2, 1, None, {}, {}, {})
        glyphs = {"m001": Glyph(1, 1, b"\xff"), "n001": Glyph(2, 1, b"\xff\xff")}
        colors = {"m001": "#0000FF", "n001": "#FF0000"}
        png = render_png(layout, glyphs, colors, 0.5)
        self.assertEqual(_rgb_pixels(png, 2, 1), bytes((255, 217, 217, 127, 108, 236)))

    def test_overlapping_labels_are_composited_once_each(self):
        boxes = {"m001": Box(0, 0, 2, 1), "m002": Box(1, 0, 3, 1)}
        layout = Layout(boxes, 4, 1, None, {}, {}, {})
        glyphs = dict.fromkeys(boxes, Glyph(2, 1, b"\xff\xff"))
        colors = {"m001": "#FF0000", "m002": "#0000FF"}
        png = render_png(layout, glyphs, colors, 0.5)
        self.assertEqual(_rgb_pixels(png, 4, 1), bytes((255, 127, 127, 127, 63, 191,
                                                       127, 127, 255, 255, 255, 255)))

    def test_render_rejects_missing_ids_and_out_of_bounds_boxes(self):
        layout = Layout({"m001": Box(0, 0, 2, 1)}, 1, 1, None, {}, {}, {})
        with self.assertRaisesRegex(ValueError, "每个布局 ID"):
            render_png(layout, {}, {}, 0.5)
        with self.assertRaisesRegex(ValueError, "超出画布"):
            render_png(layout, {"m001": Glyph(2, 1, b"\xff\xff")}, {"m001": "#000000"}, 0.5)
