"""Остаточная GraphConv и модели с учётом типов и признаков рёбер."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, GraphConv

from features import Adjacency, read_numeric


def fit_scaling(values, rows, columns):
    count = np.zeros(len(columns), dtype=np.int64)
    total = np.zeros(len(columns), dtype=np.float64)
    square = np.zeros_like(total)
    for start in range(0, len(rows), 32_768):
        selected = values[np.ix_(rows[start:start + 32_768], columns)]
        present = np.isfinite(selected)
        safe = np.where(present, selected, 0).astype(np.float64)
        count += present.sum(axis=0)
        total += safe.sum(axis=0)
        square += (safe ** 2).sum(axis=0)
    count = count.clip(min=1)
    mean = total / count
    scale = np.sqrt(np.maximum(square / count - mean ** 2, 0)).clip(min=1e-4)
    return mean.astype(np.float32), scale.astype(np.float32)


class NodeEncoder(nn.Module):
    def __init__(self, feature_groups, scaling, width):
        super().__init__()
        self.encoders = nn.ModuleList(nn.Linear(len(group), width) for group in feature_groups)
        for kind, (group, (mean, scale)) in enumerate(zip(feature_groups, scaling)):
            self.register_buffer(f"columns_{kind}", torch.from_numpy(group))
            self.register_buffer(f"mean_{kind}", torch.from_numpy(mean))
            self.register_buffer(f"scale_{kind}", torch.from_numpy(scale))

    def forward(self, x, node_types):
        hidden = x.new_zeros((len(x), self.encoders[0].out_features))
        for kind, encoder in enumerate(self.encoders):
            rows = node_types == kind
            columns = getattr(self, f"columns_{kind}")
            normalized = (x[rows][:, columns] - getattr(self, f"mean_{kind}"))
            normalized = normalized / getattr(self, f"scale_{kind}")
            hidden[rows] = encoder(torch.nan_to_num(normalized.clamp(-6, 6), nan=0.0))
        return torch.nn.functional.gelu(hidden)


class ResidualGraphConv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mean = GraphConv(width, width // 2, aggr="mean")
        self.maximum = GraphConv(width, width // 2, aggr="max")
        self.norm = nn.LayerNorm(width)

    def forward(self, inputs, destination, edges):
        pair = (inputs, inputs[destination])
        message = torch.cat([self.mean(pair, edges), self.maximum(pair, edges)], dim=1)
        return torch.nn.functional.gelu(self.norm(pair[1] + message))


class HeteroConv(nn.Module):
    """Свои параметры и веса сообщений для каждой направленной пары типов вершин."""

    def __init__(self, width, edge_width):
        super().__init__()
        self.self_update = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.neighbor = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(4))
        self.edge_value = nn.ModuleList(nn.Linear(edge_width, width) for _ in range(4))
        self.edge_gate = nn.ModuleList(nn.Linear(edge_width, 1) for _ in range(4))
        self.norm = nn.LayerNorm(width)

    def forward(self, inputs, destination, edges, source_types, edge_values):
        root = inputs[destination]
        target_types = source_types[destination]
        source, target = edges
        relation = 2 * source_types[source] + target_types[target]
        self_message = torch.zeros_like(root)
        for kind, update in enumerate(self.self_update):
            rows = target_types == kind
            self_message[rows] = update(root[rows])

        message = torch.zeros_like(root)
        for kind, (neighbor, value, gate) in enumerate(
            zip(self.neighbor, self.edge_value, self.edge_gate)
        ):
            mask = relation == kind
            src, dst = source[mask], target[mask]
            attributes = edge_values[mask]
            weight = gate(attributes).sigmoid() + 0.5
            edge_message = (neighbor(inputs[src]) + value(attributes)) * weight
            pooled = torch.zeros_like(root).index_add_(0, dst, edge_message)
            totals = root.new_zeros((len(root), 1)).index_add_(0, dst, weight)
            message = message + pooled / totals.clamp_min(1e-6)
        return torch.nn.functional.gelu(self.norm(root + self_message + message))


class EdgeAttention(nn.Module):
    """Агрегации с механизмом внимания по рёбрам и усреднением."""

    def __init__(self, width, edge_width):
        super().__init__()
        self.attention = GATv2Conv(
            (width, width), width // 8, heads=4, edge_dim=edge_width,
            add_self_loops=False, share_weights=True, dropout=0.15,
        )
        self.mean = GraphConv(width, width // 2, aggr="mean")
        self.norm = nn.LayerNorm(width)

    def forward(self, inputs, destination, edges, source_types, edge_values):
        pair = (inputs, inputs[destination])
        parts = [self.attention(pair, edges, edge_values), self.mean(pair, edges)]
        return torch.nn.functional.gelu(self.norm(pair[1] + torch.cat(parts, dim=1)))


class EdgePool(nn.Module):
    """Агрегация представлений рёбер по направлению и типу соседа."""

    def __init__(self, width, edge_width, dropout):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(3 * width + edge_width, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(dropout / 2), nn.Linear(64, 32),
        )
        self.readout = nn.Sequential(
            nn.Linear(width + 4 * (2 * 32 + 1), 96), nn.LayerNorm(96), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(96, 8),
        )

    def forward(self, nodes, roots, edges, node_types, attributes, direction):
        source, target = edges
        own = nodes[roots]
        neighbor = nodes[source]
        root = own[target]
        message = self.message(torch.cat((root, neighbor, root - neighbor, attributes), dim=1))
        groups = 4 * target + 2 * direction.long() + node_types[source]
        shape = (4 * len(roots), message.shape[1])
        count = message.new_zeros((shape[0], 1)).index_add_(
            0, groups, message.new_ones((len(groups), 1))
        )
        total = message.new_zeros(shape).index_add_(0, groups, message)
        maximum = message.new_zeros(shape).scatter_reduce_(
            0, groups[:, None].expand_as(message), message, reduce="amax", include_self=False
        )
        pooled = torch.cat((total / count.clamp_min(1), maximum, count.log1p()), dim=1)
        combined = torch.cat((own, pooled.reshape(len(roots), -1)), dim=1)
        return self.readout(combined).reshape(-1, 4, 2)


class EdgeTransformer(nn.Module):
    """Кодирование корневой вершины и её соседей в виде набора токенов."""

    def __init__(self, width, edge_width, dropout):
        super().__init__()
        self.edge_encoder = nn.Linear(edge_width, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=2 * width, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Dropout(dropout), nn.Linear(2 * width, 8)
        )

    def forward(self, nodes, roots, edges, node_types, attributes, direction):
        source, target = edges
        own = nodes[roots]
        counts = torch.bincount(target, minlength=len(roots))
        offsets = counts.cumsum(0) - counts
        positions = torch.arange(len(target), device=target.device) - offsets[target] + 1
        tokens = nodes.new_zeros((len(roots), int(counts.max()) + 1, nodes.shape[1]))
        tokens[:, 0] = own
        tokens[target, positions] = nodes[source] + self.edge_encoder(attributes)
        padding = torch.arange(tokens.shape[1], device=tokens.device)[None, :] > counts[:, None]
        output = self.transformer(tokens, src_key_padding_mask=padding)
        return self.readout(torch.cat((own, output[:, 0]), dim=1)).reshape(-1, 4, 2)


@dataclass
class TwoHops:
    all_nodes: np.ndarray
    first_nodes: np.ndarray
    roots_in_first: np.ndarray
    first_edges: np.ndarray
    second_edges: np.ndarray
    edge_ids: np.ndarray


def limit_edges(lengths, neighbors, edge_ids, fanout, rng):
    if fanout is None or not np.any(lengths > fanout):
        return lengths, neighbors, edge_ids
    sizes = lengths.clip(max=fanout)
    offsets = np.cumsum(lengths) - lengths
    positions = np.concatenate([
        start + (rng.choice(length, size, replace=False) if length > size else np.arange(size))
        for start, length, size in zip(offsets, lengths, sizes)
    ])
    return sizes, neighbors[positions], edge_ids[positions]


def two_hops(graph, roots, fanouts=(None, None), rng=None, expand=True):
    counts, neighbors, edge_ids = limit_edges(*graph.edges_at(roots), fanouts[0], rng)
    frontier = np.setdiff1d(neighbors, roots) if expand else roots[:0]
    extra_counts, extra_neighbors, extra_ids = limit_edges(
        *graph.edges_at(frontier), fanouts[1], rng
    )
    first_nodes = np.union1d(roots, neighbors)
    all_nodes = np.union1d(first_nodes, extra_neighbors)
    first_sources = np.r_[neighbors, extra_neighbors]
    first_destinations = np.r_[np.repeat(roots, counts), np.repeat(frontier, extra_counts)]
    return TwoHops(
        all_nodes=all_nodes,
        first_nodes=first_nodes,
        roots_in_first=np.searchsorted(first_nodes, roots),
        first_edges=np.stack([
            np.searchsorted(all_nodes, first_sources),
            np.searchsorted(first_nodes, first_destinations),
        ]),
        second_edges=np.stack([
            np.searchsorted(first_nodes, neighbors),
            np.repeat(np.arange(len(roots)), counts),
        ]),
        edge_ids=np.r_[edge_ids, extra_ids],
    )


class NeighborhoodModel(nn.Module):
    def __init__(self, x, scale_rows, edge_values, edge_scale_rows, kind, dropout=0.25):
        super().__init__()
        width = 64 if kind in ("heterognn", "edge_transformer", "graph_transformer") else 96
        feature_groups, scaling = [], []
        for node_type in (0, 1):
            rows = scale_rows[x[scale_rows, 0] == node_type]
            present = np.ones(x.shape[1] - 1, dtype=bool)
            for start in range(0, len(rows), 32_768):
                present &= np.isfinite(x[rows[start:start + 32_768], 1:]).all(axis=0)
            columns = np.flatnonzero(present) + 1
            feature_groups.append(columns)
            scaling.append(fit_scaling(x, rows, columns))
        self.encoder = NodeEncoder(feature_groups, scaling, width)
        self.kind = kind
        self.uses_edges = edge_values is not None
        if self.uses_edges:
            mean, scale = fit_scaling(edge_values, edge_scale_rows, np.arange(edge_values.shape[1]))
            self.register_buffer("edge_mean", torch.from_numpy(mean))
            self.register_buffer("edge_scale", torch.from_numpy(scale))
            if kind in ("edge_pool", "edge_transformer", "graph_transformer"):
                operator = EdgePool if kind == "edge_pool" else EdgeTransformer
                self.pool = operator(width, edge_values.shape[1], dropout)
                if kind == "graph_transformer":
                    self.first = HeteroConv(width, edge_values.shape[1])
            else:
                layer = HeteroConv if kind == "heterognn" else EdgeAttention
                self.first = layer(width, edge_values.shape[1])
                self.second = layer(width, edge_values.shape[1])
        else:
            self.first = ResidualGraphConv(width)
            self.second = ResidualGraphConv(width)
        if kind not in ("edge_pool", "edge_transformer", "graph_transformer"):
            self.output = nn.Sequential(nn.Linear(width * 3, width), nn.LayerNorm(width), nn.GELU())
            self.heads = nn.Linear(width, 8)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, first_nodes, roots, first_edges, second_edges, attributes):
        node_types = x[:, 0].long()
        encoded = self.dropout(self.encoder(x, node_types))
        if self.uses_edges:
            normalized = ((attributes - self.edge_mean) / self.edge_scale).clamp(-6, 6)
            normalized = torch.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
            if self.kind in ("edge_pool", "edge_transformer"):
                return self.pool(encoded[first_nodes], roots, second_edges, node_types[first_nodes],
                                 normalized, attributes[:, -1])
            first = self.first(encoded, first_nodes, first_edges, node_types, normalized)
            if self.kind == "graph_transformer":
                return self.pool(self.dropout(first), roots, second_edges, node_types[first_nodes],
                                 normalized[:second_edges.shape[1]], None)
            second = self.second(self.dropout(first), roots, second_edges,
                                 node_types[first_nodes], normalized[:second_edges.shape[1]])
        else:
            first = self.first(encoded, first_nodes, first_edges)
            second = self.second(self.dropout(first), roots, second_edges)
        combined = torch.cat([encoded[first_nodes[roots]], first[roots], second], dim=1)
        return self.heads(self.dropout(self.output(combined))).reshape(-1, 4, 2)


def evaluate_batch(model, x, edge_values, neighborhood, device):
    tensors = [
        x[neighborhood.all_nodes],
        np.searchsorted(neighborhood.all_nodes, neighborhood.first_nodes),
        neighborhood.roots_in_first,
        neighborhood.first_edges,
        neighborhood.second_edges,
    ]
    inputs = [torch.from_numpy(value).to(device) for value in tensors]
    attributes = None
    if edge_values is not None:
        attributes = torch.from_numpy(edge_values[neighborhood.edge_ids]).to(device)
    return model(*inputs, attributes)


def train_neighborhood_model(x, source, target, parquet, train_nodes, valid_nodes, test_nodes,
                             y, score_validation, epochs, batch_size, threads, device,
                             kind, fanouts, seed, dropout, learning_rate):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    labeled = np.sort(np.r_[train_nodes, valid_nodes])
    edge_values = None
    if kind in ("heterognn", "gat_edge", "edge_pool", "edge_transformer", "graph_transformer"):
        columns = [name for name in parquet.schema_arrow.names if name.startswith("edge_feature_")]
        edge_values = read_numeric(parquet, columns)
    if kind in ("gat_edge", "edge_pool", "edge_transformer"):
        reversed_rows = source != target
        original_count = len(source)
        edge_width = edge_values.shape[1]
        directed = np.empty((original_count + reversed_rows.sum(), edge_width + 1), dtype=np.float32)
        directed[:original_count, :-1] = edge_values
        directed[:original_count, -1] = 0
        directed[original_count:, :-1] = edge_values[reversed_rows]
        directed[original_count:, -1] = 1
        edge_values = directed
        source, target = np.r_[source, target[reversed_rows]], np.r_[target, source[reversed_rows]]
    graph = Adjacency.from_edges(target, source, len(x))
    expand = kind not in ("edge_pool", "edge_transformer")
    training_graph = two_hops(graph, train_nodes, expand=expand)
    model = NeighborhoodModel(
        x, training_graph.all_nodes, edge_values, np.unique(training_graph.edge_ids),
        kind, dropout,
    ).to(device)
    del training_graph
    name = {
        "heterognn": "HeteroGNN",
        "graphconv_residual": "Residual GraphConv",
        "gat_edge": "Edge-aware GATv2",
        "edge_pool": "Edge pooling",
        "edge_transformer": "Interaction transformer",
        "graph_transformer": "Two-hop interaction transformer",
    }[kind]
    print(f"{name}: node features {[layer.in_features for layer in model.encoder.encoders]}, "
          f"edge features {0 if edge_values is None else edge_values.shape[1]}", flush=True)

    def batches(nodes, training=False):
        for start in range(0, len(nodes), batch_size):
            roots = nodes[start:start + batch_size]
            neighborhood = two_hops(graph, roots, fanouts if training else (None, None), rng,
                                    expand=expand)
            yield roots, evaluate_batch(model, x, edge_values, neighborhood, device)

    @torch.no_grad()
    def predict(nodes):
        model.eval()
        return np.concatenate([
            logits.softmax(dim=-1)[:, :, 1].cpu().numpy() for _, logits in batches(nodes)
        ])

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.001)
    best_auc, best_epoch = -np.inf, 0
    history = []
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        for roots, logits in batches(rng.permutation(train_nodes), training=True):
            labels = torch.from_numpy(y[np.searchsorted(labeled, roots)]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(logits.flatten(0, 1), labels.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        if not len(valid_nodes):
            print(f"{name} {epoch:2d}  {perf_counter() - started:.1f}s", flush=True)
            continue
        metrics = score_validation(predict(valid_nodes))
        history.append(dict(epoch=epoch, **metrics))
        auc = metrics["pooled"]
        scheduler.step(auc)
        print(f"{name} {epoch:2d}  AUC={auc:.5f}  {perf_counter() - started:.1f}s", flush=True)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= 5:
            break

    if len(valid_nodes):
        model.load_state_dict(best_state)
        validation = predict(valid_nodes)
    else:
        validation = np.empty((0, 4))
        best_epoch = epochs
    return model, validation, predict(test_nodes), {
        "best_epoch": best_epoch,
        "epochs": history,
        "seed": seed,
        "train_fanouts": fanouts,
        "dropout": dropout,
        "learning_rate": learning_rate,
    }
