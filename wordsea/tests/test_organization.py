import unittest

from wordsea.organization import apply_memberships


def record(rid, start, end, goodness):
    return {
        "id": rid,
        "维度": {
            "时间": {"起点": start, "终点": end, "I": 1},
            "好": {"值": goodness, "I": 1},
        },
        "归属": [],
    }


class OrganizationTests(unittest.TestCase):
    def setUp(self):
        self.memory = record("m1", "2026-01-01T00:00:00+08:00", "2026-01-01T01:00:00+08:00", 8)
        self.node = record("n1", "2025-12-31T17:00:00+00:00", "2025-12-31T18:00:00+00:00", 8)
        self.records = [self.memory, self.node]
        self.dimensions = {"n1": ["时间", "好"]}

    def test_touching_intervals_and_multiple_dimensions_form_one_direct_link(self):
        result = apply_memberships(
            self.records, self.dimensions, {"m1": {"时间": ["n1"], "好": ["n1"]}},
            goodness_bounds=(0, 10),
        )
        self.assertEqual([r["归属"] for r in result], [["n1"], ["m1"]])
        self.assertEqual([r["归属"] for r in self.records], [[], []])

    def test_rejects_an_uncovered_selection(self):
        self.node["维度"]["好"]["值"] = 3
        with self.assertRaisesRegex(ValueError, "no coverage"):
            apply_memberships(
                self.records, self.dimensions, {"m1": {"好": ["n1"]}}, goodness_bounds=(0, 10),
            )

    def test_rejects_node_to_node_membership(self):
        with self.assertRaisesRegex(ValueError, "ordinary memory"):
            apply_memberships(
                self.records, self.dimensions, {"n1": {"时间": ["n1"]}}, goodness_bounds=(0, 10),
            )

    def test_node_can_have_no_members(self):
        result = apply_memberships(self.records, self.dimensions, {}, goodness_bounds=(0, 10))
        self.assertEqual([r["归属"] for r in result], [[], []])
