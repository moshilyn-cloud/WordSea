"""Select the records and memberships for each dimension graph."""

from .inputs import bounded_number


TIME_DIMENSION, GOODNESS_DIMENSION, RELATION_DIMENSION = "时间", "好", "与我的关系"
DIMENSIONS = (TIME_DIMENSION, GOODNESS_DIMENSION, RELATION_DIMENSION)
NODE_DEPTH_THRESHOLD = 0.8


def _depths(record):
    dimensions = record["维度"]
    return {
        dim: bounded_number(dimensions[dim].get("I") if isinstance(dimensions[dim], dict) else None,
                            0, 1, f"{record['id']} 的{dim}印象深度")
        for dim in DIMENSIONS if dim in dimensions
    }


def select_dimension_graphs(records, memberships):
    """Use the dimension order for ties and keep every membership of a shown node."""
    shown = {dim: set() for dim in DIMENSIONS}
    for record_id, record in records.items():
        if record_id.startswith("n"):
            for dimension, depth in _depths(record).items():
                if depth > NODE_DEPTH_THRESHOLD:
                    shown[dimension].add(record_id)
        elif not record["归属"]:
            depths = _depths(record)
            if not depths:
                raise ValueError(f"{record_id} 缺少用于分图的印象深度")
            shown[max(depths, key=depths.__getitem__)].add(record_id)

    graphs = {}
    for dimension, ids in shown.items():
        links = tuple((node, member) for node, member in memberships if node in ids)
        ids.update(member for _, member in links)
        graphs[dimension] = ids, links
    return graphs
