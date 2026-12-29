"""Чтение графа и расчёт признаков без использования меток."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def read_numeric(parquet, columns):
    matrix = np.empty((parquet.metadata.num_rows, len(columns)), dtype=np.float32)
    offset = 0
    for batch in parquet.iter_batches(columns=columns, batch_size=32_768):
        for index, name in enumerate(columns):
            matrix[offset:offset + batch.num_rows, index] = batch[name].to_numpy(
                zero_copy_only=False
            )
        offset += batch.num_rows
    return matrix


@dataclass
class Adjacency:
    """Порядок рёбер и смещения для выборки соседей по одному из концов."""

    offsets: np.ndarray
    neighbors: np.ndarray
    edge_ids: np.ndarray

    @classmethod
    def from_edges(cls, center, neighbor, node_count):
        order = np.argsort(center, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(center, minlength=node_count))]
        return cls(offsets, neighbor[order], order)

    def edges_at(self, nodes):
        starts = self.offsets[nodes]
        lengths = self.offsets[nodes + 1] - starts
        ends = np.cumsum(lengths)
        positions = np.arange(lengths.sum())
        positions += np.repeat(starts - (ends - lengths), lengths)
        return lengths, self.neighbors[positions], self.edge_ids[positions]


def load_nodes(data_dir):
    parquet = pq.ParquetFile(data_dir / "df_nodes.parquet")
    ids = pd.Index(parquet.read(columns=["index"])["index"].to_numpy())
    if not ids.is_unique:
        raise ValueError("df_nodes.parquet contains repeated node IDs")
    columns = [name for name in parquet.schema_arrow.names if name.startswith("node_feature_")]
    columns.remove("node_feature_1")
    columns.insert(0, "node_feature_1")
    features = read_numeric(parquet, columns)
    if not np.isin(features[:, 0], [0, 1]).all():
        raise ValueError("Expected node types 0 and 1 in node_feature_1")
    return ids, columns, features


def locate_nodes(ids, requested):
    rows = ids.get_indexer(requested)
    if (rows < 0).any():
        raise ValueError("Some node IDs are absent from df_nodes.parquet")
    return rows


def load_edges(data_dir, ids):
    parquet = pq.ParquetFile(data_dir / "df_edges.parquet")
    endpoints = parquet.read(columns=["index1", "index2"])
    source, target = (
        locate_nodes(ids, endpoints[name].to_numpy()).astype(np.int32)
        for name in ("index1", "index2")
    )
    return parquet, source, target


def moments(lengths, values):
    """Среднее, стандартное отклонение и максимум по вершинам с пропуском NaN."""
    nonempty = lengths > 0
    offsets = (np.cumsum(lengths) - lengths)[nonempty]
    valid = np.isfinite(values)
    safe = np.where(valid, values, 0)
    count = np.add.reduceat(valid, offsets, axis=0)
    count = np.where(count > 0, count, np.nan)
    mean = np.add.reduceat(safe, offsets, axis=0, dtype=np.float64) / count
    second_moment = np.add.reduceat(safe.astype(np.float64) ** 2, offsets, axis=0) / count
    maximum = np.maximum.reduceat(np.where(valid, values, -np.inf), offsets, axis=0)
    maximum[~np.isfinite(maximum)] = np.nan
    result = np.full((len(lengths), values.shape[1] * 3), np.nan, dtype=np.float32)
    result[nonempty] = np.concatenate(
        [mean, np.sqrt(np.maximum(second_moment - mean ** 2, 0)), maximum], axis=1
    )
    return result


def edge_features_at_nodes(parquet, source, target, node_count, nodes):
    """Сводки признаков входящих и исходящих рёбер каждой вершины."""
    columns = [name for name in parquet.schema_arrow.names if name.startswith("edge_feature_")]
    attributes = read_numeric(parquet, columns)
    summaries = []
    for center, neighbor in ((target, source), (source, target)):
        graph = Adjacency.from_edges(center, neighbor, node_count)
        lengths, _, edge_ids = graph.edges_at(nodes)
        summaries.append(np.log1p(lengths).astype(np.float32)[:, None])
        for start in range(0, len(columns), 8):
            summaries.append(moments(lengths, attributes[edge_ids, start:start + 8]))
    return np.concatenate(summaries, axis=1)


def add_node_topology(x, source, target):
    """Добавить степени и состав соседей каждого направления ко входу GNN."""
    relation_keys = source.astype(np.int64) * len(x) + target
    reverse_keys = target.astype(np.int64) * len(x) + source
    reciprocal = (source != target) & np.isin(reverse_keys, relation_keys, kind="sort")
    outputs = np.empty((len(x), x.shape[1] + 8), dtype=np.float32)
    outputs[:, :x.shape[1]] = x
    for direction, (center, neighbors) in enumerate(((target, source), (source, target))):
        counts = np.bincount(center, minlength=len(x))
        degree = counts.clip(min=1)
        neighbors_of_type_one = x[neighbors, 0].astype(bool)
        counts_one = np.bincount(center[neighbors_of_type_one], minlength=len(x))
        counts_reciprocal = np.bincount(center[reciprocal], minlength=len(x))
        start = x.shape[1] + 4 * direction
        outputs[:, start] = np.log1p(counts)
        outputs[:, start + 1] = counts_one / degree
        outputs[:, start + 2] = counts_reciprocal / degree
        reachable_edges = np.bincount(
            center, weights=np.log1p(counts[neighbors]), minlength=len(x)
        )
        outputs[:, start + 3] = reachable_edges / degree
    return outputs


def graph_features(x, columns, nodes, edge_parquet, source, target):
    base = pd.DataFrame(x[nodes], index=nodes, columns=columns)
    incoming = Adjacency.from_edges(target, source, len(x))
    outgoing = Adjacency.from_edges(source, target, len(x))
    edge_columns = [
        name for name in edge_parquet.schema_arrow.names if name.startswith("edge_feature_")
    ]
    edge_values = read_numeric(edge_parquet, edge_columns)
    degrees = np.column_stack([np.diff(incoming.offsets), np.diff(outgoing.offsets)])
    # Отсортированные пары позволяют искать обратные рёбра без умножения матриц.
    pair_keys = np.sort(source.astype(np.int64) * len(x) + target)
    summaries = [base]

    for direction, adjacency in (("in", incoming), ("out", outgoing)):
        lengths, neighbors, edge_ids = adjacency.edges_at(nodes)
        groups = np.repeat(np.arange(len(nodes)), lengths)
        distinct = np.unique(groups * len(x) + neighbors)
        group_ids, unique_neighbors = np.divmod(distinct, len(x))
        reverse_keys = neighbors.astype(np.int64) * len(x) + nodes[groups]
        if direction == "in":
            reverse_keys = nodes[groups] * len(x) + neighbors
        reciprocal = np.isin(reverse_keys, pair_keys, kind="sort") & (neighbors != nodes[groups])
        counts = {
            f"{direction}_degree": lengths,
            f"{direction}_unique": np.bincount(group_ids, minlength=len(nodes)),
            f"{direction}_reciprocal_edges": np.bincount(
                groups[reciprocal], minlength=len(nodes)
            ),
        }
        for node_type in (0, 1):
            counts[f"{direction}_unique_type_{node_type}"] = np.bincount(
                group_ids[x[unique_neighbors, 0] == node_type], minlength=len(nodes)
            )
        summaries.append(pd.DataFrame(counts, index=nodes))

        for matrix, rows, names, prefix in (
            (x, neighbors, columns, "neighbor"),
            (edge_values, edge_ids, edge_columns, "edge"),
            (degrees, neighbors, ["in_degree", "out_degree"], "neighbor"),
        ):
            for start in range(0, len(names), 8):
                stop = start + 8
                values = moments(lengths, matrix[rows, start:stop])
                names_and_stat = [
                    f"{direction}_{prefix}_{stat}_{name}"
                    for stat in ("mean", "std", "max")
                    for name in names[start:stop]
                ]
                summaries.append(pd.DataFrame(values, index=nodes, columns=names_and_stat))

    return pd.concat(summaries, axis=1).replace([np.inf, -np.inf], np.nan)
