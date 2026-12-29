"""GraphConv со сборкой полных двухшаговых окрестностей по батчам."""

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch_geometric.nn import GraphConv
from torch_geometric.utils import softmax as grouped_softmax

from features import Adjacency


class Baseline(nn.Module):
    def __init__(self, feature_groups, dropout=0.25, edge_scaling=None, root_skip=False,
                 width=256, node_scaling=None, edge_weight_scaling=None,
                 separate_directions=False, activation="relu", shared_aggregation=False,
                 sum_power=0.0, endpoint_weights=False, batch_normalization=False,
                 shared_head=False, spread_aggregation=False, shared_risk=False,
                 cross_readout=False, feature_dropout=0.0, edge_values_in_messages=False,
                 edge_weight_amplitude=0.5, weighted_mean=False, task_attention=False,
                 third_hop=False, attention_root=False, piecewise_nodes=False):
        super().__init__()
        self.register_buffer("type_zero_features", torch.from_numpy(feature_groups[0]))
        self.register_buffer("type_one_features", torch.from_numpy(feature_groups[1]))
        input_factor = 3 if piecewise_nodes else 1
        self.encoders = nn.ModuleList(
            nn.Linear(input_factor * len(group), width) for group in feature_groups
        )
        self.node_scaling = node_scaling is not None
        self.piecewise_nodes = piecewise_nodes
        self.feature_dropout = feature_dropout
        if self.node_scaling:
            for kind, (mean, scale) in enumerate(node_scaling):
                self.register_buffer(f"node_mean_{kind}", torch.from_numpy(mean))
                self.register_buffer(f"node_scale_{kind}", torch.from_numpy(scale))
        first_widths = [width // 2, width // 4, width // 8]
        second_widths = [width // 4, width // 16, width // 32]
        self.separate_directions = separate_directions
        self.shared_aggregation = shared_aggregation or weighted_mean
        self.sum_power = sum_power
        self.spread_aggregation = spread_aggregation
        self.edge_weight_amplitude = edge_weight_amplitude
        self.weighted_mean = weighted_mean
        self.task_attention = task_attention
        self.attention_root = attention_root
        if third_hop:
            self.third_conv = GraphConv(width, width, aggr="mean")
            self.third_scale = nn.Parameter(torch.zeros(()))
        if separate_directions:
            first_widths = [3 * width // 8, 3 * width // 16, width // 16,
                            width // 8, width // 16, width // 16]
            second_widths = [5 * width // 32, 3 * width // 64, width // 64,
                             3 * width // 32, width // 64, width // 64]
        aggregations = ("mean", "max", "add") * (2 if separate_directions else 1)
        self.first = nn.ModuleList(
            GraphConv(width, channels, aggr=aggregation)
            for aggregation, channels in zip(aggregations, first_widths)
        )
        self.second = nn.ModuleList(
            GraphConv(sum(first_widths), channels, aggr=aggregation)
            for aggregation, channels in zip(aggregations, second_widths)
        )
        self.endpoint_weights = endpoint_weights
        self.edge_values_in_messages = edge_values_in_messages
        if endpoint_weights:
            widths = (width, sum(first_widths))
            self.edge_queries = nn.ModuleList(nn.Linear(size, 16, bias=False) for size in widths)
            self.edge_keys = nn.ModuleList(nn.Linear(size, 16, bias=False) for size in widths)
            for query in self.edge_queries:
                nn.init.zeros_(query.weight)
        self.dropout = nn.Dropout(dropout)
        activation_classes = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "prelu": nn.PReLU,
        }
        self.activations = nn.ModuleList(activation_classes[activation]() for _ in range(3))
        widths = (width, sum(first_widths), sum(second_widths))
        self.normalizations = nn.ModuleList(
            nn.BatchNorm1d(channels) if batch_normalization else nn.Identity()
            for channels in widths
        )
        self.root_skip = nn.Linear(width, 32) if root_skip else None
        self.embedding_width = sum(second_widths) + (32 if root_skip else 0)
        output_width = self.embedding_width
        if edge_scaling is not None:
            mean, scale = edge_scaling
            self.register_buffer("edge_mean", torch.from_numpy(mean))
            self.register_buffer("edge_scale", torch.from_numpy(scale))
            self.edge_encoder = nn.Sequential(nn.Linear(len(mean), 32), nn.ReLU())
            output_width += 32
        self.readout_gate = None
        if cross_readout:
            self.readout_gate = nn.Sequential(
                nn.LayerNorm(output_width), nn.Linear(output_width, output_width), nn.Tanh(),
            )
            nn.init.zeros_(self.readout_gate[1].weight)
            nn.init.zeros_(self.readout_gate[1].bias)
        self.heads = nn.ModuleList(
            nn.Linear(output_width, 2) for _ in range(0 if shared_risk else 4)
        )
        self.common_head = nn.Linear(output_width, 2, bias=False) if shared_head else None
        self.risk_head = nn.Linear(output_width, 1, bias=False) if shared_risk else None
        if shared_risk:
            self.risk_slopes = nn.Parameter(torch.zeros(4))
            self.risk_intercepts = nn.Parameter(torch.zeros(4))
        if edge_weight_scaling is not None:
            mean, scale = edge_weight_scaling
            self.register_buffer("weight_mean", torch.from_numpy(mean))
            self.register_buffer("weight_scale", torch.from_numpy(scale))
            self.edge_weights = nn.ModuleList(
                nn.Sequential(nn.Linear(len(mean), 24), nn.GELU(), nn.Linear(24, 1))
                for _ in range(2)
            )
            for gate in self.edge_weights:
                # Перед обучением все сообщения имеют единичный вес.
                nn.init.zeros_(gate[-1].weight)
                nn.init.zeros_(gate[-1].bias)
            if self.edge_values_in_messages:
                self.edge_encoders = nn.ModuleList(
                    nn.Sequential(nn.Linear(len(mean), 16), nn.GELU()) for _ in range(2)
                )
                self.edge_updates = nn.ModuleList(
                    nn.Linear(32, output) for output in (sum(first_widths), sum(second_widths))
                )
                for update in self.edge_updates:
                    nn.init.zeros_(update.weight)
                    nn.init.zeros_(update.bias)
        if self.task_attention:
            self.task_queries = nn.Linear(sum(first_widths), 16)
            self.task_keys = nn.Linear(sum(first_widths), 16, bias=False)
            self.task_values = nn.Linear(sum(first_widths), 16, bias=False)
            self.task_context = nn.Parameter(torch.empty(4, 16))
            nn.init.normal_(self.task_context, std=0.1)
            self.task_output = nn.Parameter(torch.zeros(4, 16, 2))
            self.task_edge_bias = (
                nn.Linear(len(edge_weight_scaling[0]), 4, bias=False)
                if edge_weight_scaling is not None else None
            )
            if self.attention_root:
                self.task_root_mix = nn.Parameter(torch.full((4, 1), -0.6))

    def encode(self, x):
        kind_one = x[:, 0].bool()
        hidden = x.new_zeros((len(x), self.encoders[0].out_features))
        types = ((~kind_one, self.type_zero_features), (kind_one, self.type_one_features))
        for kind, (rows, features) in enumerate(types):
            typed = x[rows][:, features]
            if self.node_scaling:
                mean = getattr(self, f"node_mean_{kind}")
                scale = getattr(self, f"node_scale_{kind}")
                centered = ((typed - mean) / scale).clamp(-12, 12)
                if self.piecewise_nodes:
                    typed = torch.cat((typed, (centered - 1).relu(), (-centered - 1).relu()), dim=1)
                else:
                    typed = torch.asinh(centered)
            if self.training and self.feature_dropout:
                # Одна маска на батч сохраняет сравнимость признаков у соседей.
                mask = torch.rand(len(features), device=x.device) >= self.feature_dropout
                if self.piecewise_nodes:
                    mask = mask.repeat(3)
                typed = typed * mask / (1 - self.feature_dropout)
            hidden[rows] = self.encoders[kind](typed)
        return self.activate(hidden, 0)

    def activate(self, values, stage):
        normalization = self.normalizations[stage]
        if isinstance(normalization, nn.BatchNorm1d) and len(values) < 2:
            values = nn.functional.batch_norm(
                values, normalization.running_mean, normalization.running_var,
                normalization.weight, normalization.bias,
            )
        else:
            values = normalization(values)
        return self.dropout(self.activations[stage](values))

    def classify(self, hidden, root_edges):
        if root_edges is not None:
            normalized = (torch.nan_to_num(root_edges, nan=0.0) - self.edge_mean) / self.edge_scale
            edge_hidden = self.dropout(self.edge_encoder(normalized.clamp(-6, 6)))
            hidden = torch.cat((hidden, edge_hidden), dim=1)
        if self.readout_gate is not None:
            hidden = hidden * (1 + self.readout_gate(hidden))
        if self.risk_head is not None:
            odds = self.risk_head(hidden) * self.risk_slopes.exp() + self.risk_intercepts
            return torch.stack((torch.zeros_like(odds), odds), dim=-1)
        if self.common_head is None:
            return torch.stack([head(hidden) for head in self.heads], dim=1)
        task_logits = torch.stack(
            [nn.functional.linear(hidden, 0.25 * head.weight, head.bias) for head in self.heads],
            dim=1,
        )
        return self.common_head(hidden)[:, None, :] + task_logits

    def add_root_skip(self, aggregate, root_embedding):
        if self.root_skip is None:
            return aggregate
        own = self.dropout(self.root_skip(root_embedding).relu())
        return torch.cat((aggregate, own), dim=1)

    def forward(self, x, edges, roots, root_edges=None):
        encoded = self.encode(x)
        hidden = encoded
        for stage, layers in enumerate((self.first, self.second), 1):
            hidden = torch.cat([layer(hidden, edges) for layer in layers], dim=1)
            hidden = self.activate(hidden, stage)
        return self.classify(self.add_root_skip(hidden[roots], encoded[roots]), root_edges)

    def compact_aggregation(self, layers, inputs, edges, weights):
        if not self.shared_aggregation:
            if self.sum_power:
                target = edges[1]
                count = inputs[1].new_zeros(len(inputs[1])).scatter_add_(
                    0, target, inputs[1].new_ones(len(target))
                )
                scaled = (count.clamp_min(1) / 15).pow(-self.sum_power)[target]
                if weights is not None:
                    scaled = weights * scaled
                return [layer(inputs, edges, weight)
                        for layer, weight in zip(layers, (weights, weights, scaled))]
            return [layer(inputs, edges, weights) for layer in layers]
        # Все три агрегации используют одни сообщения, среднее использует готовую сумму.
        source, target = edges
        messages = inputs[0][source]
        if weights is not None:
            messages = messages * weights[:, None]
        shape = inputs[1].shape
        indices = target[:, None].expand_as(messages)
        total = messages.new_zeros(shape).scatter_add_(0, indices, messages)
        count = messages.new_zeros(shape[0]).scatter_add_(0, target, messages.new_ones(len(target)))
        maximum = messages.new_zeros(shape).scatter_reduce_(
            0, indices, messages, reduce="amax", include_self=False
        )
        denominator = count.clamp_min(1)[:, None]
        mean = total / denominator
        summed = total
        if self.spread_aggregation:
            squares = messages.new_zeros(shape).scatter_add_(0, indices, messages.square())
            spread = (squares / denominator - mean.square()).clamp_min(0)
            summed = (spread + 1e-6).sqrt() - 0.001
        elif self.sum_power:
            summed = total * (count.clamp_min(1) / 15).pow(-self.sum_power)[:, None]
        if self.weighted_mean and weights is not None:
            normalizer = messages.new_zeros(shape[0]).scatter_add_(0, target, weights)
            mean = total / normalizer.clamp_min(1e-8)[:, None]
        return [
            layer.lin_rel(values) + layer.lin_root(inputs[1])
            for layer, values in zip(layers, (mean, maximum, summed))
        ]

    def compact_layer(self, layers, inputs, edges, weights, directions):
        if not self.separate_directions:
            return torch.cat(self.compact_aggregation(layers, inputs, edges, weights), dim=1)
        if directions is None:
            raise ValueError("Direction-specific GraphConv requires an edge direction per edge")
        outputs = []
        for index, direction in enumerate((False, True)):
            mask = directions == direction
            group = [layers[3 * index + offset] for offset in range(3)]
            outputs.extend(self.compact_aggregation(
                group, inputs, edges[:, mask], None if weights is None else weights[mask]
            ))
        return torch.cat(outputs, dim=1)

    def compact_embedding(self, x, first_nodes, roots, first_edges, second_edges, attributes=None,
                          directions=None, include_task_context=False, outer_hop=None):
        hidden = self.encode(x)
        if outer_hop is not None:
            inner_nodes, outer_edges = outer_hop
            inner_hidden = hidden[inner_nodes]
            extended = self.third_conv((hidden, inner_hidden), outer_edges).relu()
            hidden = inner_hidden + self.third_scale.tanh() * self.dropout(extended)
        first_inputs = (hidden, hidden[first_nodes])
        normalized = None
        if attributes is not None:
            normalized = ((attributes - self.weight_mean) / self.weight_scale).clamp(-5, 5)
            normalized = torch.nan_to_num(normalized, nan=0.0)
        first_weight = self.message_weights(0, first_inputs, first_edges, normalized)
        first = self.compact_layer(self.first, first_inputs, first_edges, first_weight, directions)
        if self.edge_values_in_messages and normalized is not None:
            first = first + self.edge_update(0, len(first), first_edges[1], normalized, first_weight)
        first = self.activate(first, 1)
        second_inputs = (first, first[roots])
        second_attributes = None if normalized is None else normalized[:second_edges.shape[1]]
        second_weight = self.message_weights(1, second_inputs, second_edges, second_attributes)
        second_directions = None if directions is None else directions[:second_edges.shape[1]]
        second = self.compact_layer(
            self.second, second_inputs, second_edges, second_weight, second_directions
        )
        if self.edge_values_in_messages and second_attributes is not None:
            second = second + self.edge_update(
                1, len(second), second_edges[1], second_attributes, second_weight
            )
        embedding = self.add_root_skip(
            self.activate(second, 2), hidden[first_nodes[roots]]
        )
        if include_task_context:
            return embedding, self.task_attention_logits(first, roots, second_edges, second_attributes)
        return embedding

    def task_attention_logits(self, first, roots, edges, attributes):
        source, target = edges
        keys = self.task_keys(first)[source]
        query = self.task_queries(first[roots])[target, None, :] + self.task_context[None, :, :]
        logits = torch.einsum("nd,ntd->nt", keys, query) / 4
        if self.task_edge_bias is not None and attributes is not None:
            logits = logits + self.task_edge_bias(attributes)
        weights = grouped_softmax(logits, target, num_nodes=len(roots))
        values = self.task_values(first)[source, None, :] * weights[:, :, None]
        pooled = first.new_zeros((len(roots), 4, values.shape[-1])).index_add_(0, target, values)
        if self.attention_root:
            blend = self.task_root_mix.sigmoid()
            own = self.task_values(first[roots])[:, None, :]
            pooled = (1 - blend) * pooled + blend * own
        return torch.einsum("ntv,tvo->nto", pooled, self.task_output)

    def edge_update(self, stage, node_count, target, attributes, weights):
        messages = self.edge_encoders[stage](attributes) * weights[:, None]
        shape = (node_count, messages.shape[1])
        total = messages.new_zeros(shape).index_add_(0, target, messages)
        count = messages.new_zeros(node_count).index_add_(0, target, messages.new_ones(len(target)))
        maximum = messages.new_zeros(shape).scatter_reduce_(
            0, target[:, None].expand_as(messages), messages, reduce="amax", include_self=False
        )
        return self.edge_updates[stage](torch.cat((total / count.clamp_min(1)[:, None], maximum), dim=1))

    def message_weights(self, stage, inputs, edges, attributes):
        if attributes is None and not self.endpoint_weights:
            return None
        logits = 0.0
        if attributes is not None:
            logits = self.edge_weights[stage](attributes).flatten()
        if self.endpoint_weights:
            source, target = edges
            keys = self.edge_keys[stage](inputs[0]).tanh()
            queries = self.edge_queries[stage](inputs[1]).tanh()
            logits = logits + (queries[target] * keys[source]).sum(dim=1) / 4
        return 1 + self.edge_weight_amplitude * logits.tanh()

    def forward_compact(self, x, first_nodes, roots, first_edges, second_edges, root_edges,
                        attributes=None, directions=None, outer_hop=None):
        hidden = self.compact_embedding(x, first_nodes, roots, first_edges, second_edges,
                                        attributes, directions, self.task_attention, outer_hop)
        if self.task_attention:
            embedding, correction = hidden
            return self.classify(embedding, root_edges) + correction
        return self.classify(hidden, root_edges)


def batches(x, graph, nodes, batch_size, device):
    for start in range(0, len(nodes), batch_size):
        roots = nodes[start:start + batch_size]
        counts, neighbors, _ = graph.edges_at(roots)
        frontier = np.setdiff1d(neighbors, roots)
        extra_counts, extra_neighbors, _ = graph.edges_at(frontier)
        source = np.r_[neighbors, extra_neighbors]
        target = np.r_[np.repeat(roots, counts), np.repeat(frontier, extra_counts)]
        all_nodes = np.unique(np.r_[roots, source])
        edges = np.searchsorted(all_nodes, np.stack([source, target]))
        yield (
            roots,
            torch.from_numpy(x[all_nodes]).to(device),
            torch.from_numpy(edges).to(device),
            torch.from_numpy(np.searchsorted(all_nodes, roots)).to(device),
        )


def compact_inputs(x, neighborhood, device):
    destinations = np.searchsorted(neighborhood.all_nodes, neighborhood.first_nodes)
    return [
        torch.from_numpy(array).to(device)
        for array in (x[neighborhood.all_nodes], destinations, neighborhood.roots_in_first,
                      neighborhood.first_edges, neighborhood.second_edges)
    ]


def outer_hop_inputs(x, graph, nodes, device):
    """Собрать ещё один слой входящих рёбер для внешней границы батча."""
    counts, neighbors, _ = graph.edges_at(nodes)
    outer_nodes = np.union1d(nodes, neighbors)
    inner_positions = np.searchsorted(outer_nodes, nodes)
    edges = np.stack([
        np.searchsorted(outer_nodes, neighbors),
        np.repeat(np.arange(len(nodes)), counts),
    ])
    return torch.from_numpy(x[outer_nodes]).to(device), (
        torch.from_numpy(inner_positions).to(device), torch.from_numpy(edges).to(device)
    )


def sharpness_step(model, optimizer, loss, radius):
    """Обновить модель по градиенту в окрестности текущих параметров."""
    optimizer.zero_grad(set_to_none=True)
    loss().backward()
    parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
    with torch.no_grad():
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in parameters]))
        shifts = [p.grad * (radius / norm.clamp_min(1e-12)) for p in parameters]
        for parameter, shift in zip(parameters, shifts):
            parameter.add_(shift)
    batch_norms = [
        layer for layer in model.normalizations
        if isinstance(layer, nn.BatchNorm1d) and layer.track_running_stats
    ]
    try:
        for layer in batch_norms:
            layer.track_running_stats = False
        optimizer.zero_grad(set_to_none=True)
        loss().backward()
    finally:
        for layer in batch_norms:
            layer.track_running_stats = True
        with torch.no_grad():
            for parameter, shift in zip(parameters, shifts):
                parameter.sub_(shift)


def infer_missing_tasks(labels):
    """Мягкие цели из согласованности нескольких меток обучающей вершины."""
    task_count = labels.shape[1]
    known = labels >= 0
    valid_pairs = known[:, :, None] & known[:, None, :] & ~np.eye(task_count, dtype=bool)
    estimated = np.zeros_like(labels, dtype=np.float32)
    for observed in (0, 1):
        matching = valid_pairs & (labels[:, :, None] == observed)
        successes = (matching & (labels[:, None, :] == 1)).sum(axis=0)
        counts = matching.sum(axis=0)
        pooled = (successes.sum() + 1) / (counts.sum() + 2)
        transfer = (successes + 10 * pooled) / (counts + 10)
        estimated += (labels == observed) @ transfer.astype(np.float32)
    estimate = estimated / known.sum(axis=1, keepdims=True).clip(min=1)
    return np.where(known, -100, estimate).astype(np.float32)


def pretrain_graphconv(model, x, graph, requested, feature_groups, batch_size, device,
                       epochs, samples_per_epoch, edge_directions, objective):
    """Предобучение по скрытым признакам и связям неразмеченных вершин."""
    from gnn_experiments import fit_scaling, two_hops

    rng = np.random.default_rng(907)
    if objective in ("links", "core_links"):
        pretrain_links(model, x, graph, requested, device, epochs, samples_per_epoch, rng,
                       core_only=objective == "core_links")
        return
    eligible = np.setdiff1d(np.flatnonzero(np.diff(graph.offsets) >= 5), requested,
                            assume_unique=True)
    if not len(eligible):
        raise ValueError("No unlabeled nodes with enough neighbors for masked pretraining")
    if objective == "contrastive":
        pretrain_contrastively(model, x, graph, eligible, batch_size, device, epochs,
                               samples_per_epoch, edge_directions, rng)
        return
    scaling_rows = rng.choice(eligible, min(32_768, len(eligible)), replace=False)
    means, scales = [], []
    for kind, columns in enumerate(feature_groups):
        rows = scaling_rows[x[scaling_rows, 0] == kind]
        mean, scale = fit_scaling(x, rows, columns)
        means.append(torch.from_numpy(mean).to(device))
        scales.append(torch.from_numpy(scale).to(device))
    groups = [torch.from_numpy(columns).to(device) for columns in feature_groups]
    decoder = nn.ModuleList(
        nn.Linear(model.embedding_width, len(columns)) for columns in groups
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(decoder.parameters()), lr=0.002, weight_decay=0.001
    )
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        seeds = rng.choice(eligible, min(samples_per_epoch, len(eligible)), replace=False)
        sum_loss = 0.0
        step_count = 0
        for start in range(0, len(seeds), batch_size):
            batch = seeds[start:start + batch_size]
            neighborhood = two_hops(graph, batch, (16, 10), rng)
            values, first, roots, first_edges, second_edges = compact_inputs(x, neighborhood, device)
            directions = None
            if edge_directions is not None:
                directions = torch.from_numpy(edge_directions[neighborhood.edge_ids]).to(device)
            root_rows = first[roots]
            types = values[root_rows, 0]
            supervised = []
            for kind, columns in enumerate(groups):
                group_mask = types == kind
                elements = root_rows[group_mask]
                targets = values[elements[:, None], columns]
                mask = torch.rand_like(targets) < 0.4
                values[elements[:, None], columns] = torch.where(mask, means[kind], targets)
                normalized = ((targets - means[kind]) / scales[kind]).clamp(-5, 5)
                supervised.append((group_mask, mask, normalized))
            embedding = model.compact_embedding(values, first, roots, first_edges, second_edges,
                                                directions=directions)
            loss = embedding.new_zeros(())
            for kind, (group_mask, mask, targets) in enumerate(supervised):
                predictions = decoder[kind](embedding[group_mask])
                if mask.any():
                    loss = loss + nn.functional.smooth_l1_loss(predictions[mask], targets[mask])
            if not loss.requires_grad:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            sum_loss += loss.detach().item()
            step_count += 1
        print(f"Masked pretraining {epoch:2d}  loss={sum_loss/max(step_count,1):.5f}  "
              f"{perf_counter() - started:.1f}s", flush=True)


def pretrain_contrastively(model, x, graph, eligible, batch_size, device, epochs,
                           samples_per_epoch, edge_directions, rng):
    """Сблизить представления двух независимо выбранных окрестностей вершины."""
    from gnn_experiments import two_hops

    projection = nn.Sequential(
        nn.Linear(model.embedding_width, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 48)
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(projection.parameters()), lr=0.0015, weight_decay=0.001
    )

    def view(nodes):
        neighborhood = two_hops(graph, nodes, (12, 8), rng)
        values, first, roots, first_edges, second_edges = compact_inputs(x, neighborhood, device)
        positions = first[roots]
        attributes = values[positions, 1:]
        values[positions, 1:] = torch.where(torch.rand_like(attributes) < 0.25, 0, attributes)
        directions = None
        if edge_directions is not None:
            directions = torch.from_numpy(edge_directions[neighborhood.edge_ids]).to(device)
        embedding = model.compact_embedding(values, first, roots, first_edges, second_edges,
                                            directions=directions)
        return nn.functional.normalize(projection(embedding), dim=1)

    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        seeds = rng.choice(eligible, min(samples_per_epoch, len(eligible)), replace=False)
        losses = []
        for start in range(0, len(seeds), batch_size):
            batch = seeds[start:start + batch_size]
            if len(batch) < 2:
                continue
            left, right = view(batch), view(batch)
            similarity = left @ right.T / 0.15
            same = torch.arange(len(batch), device=device)
            loss = 0.5 * (nn.functional.cross_entropy(similarity, same)
                          + nn.functional.cross_entropy(similarity.T, same))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.detach().item())
        print(f"Contrastive pretraining {epoch:2d}  loss={np.mean(losses):.5f}  "
              f"{perf_counter() - started:.1f}s", flush=True)


def pretrain_links(model, x, graph, requested, device, epochs, samples_per_epoch, rng,
                   core_only=False):
    """Предобучить энкодеры типов вершин по концам рёбер."""
    width = model.encoders[0].out_features
    query = nn.Linear(width, 64).to(device)
    key = nn.Linear(width, 64).to(device)
    optimizer = torch.optim.AdamW(
        list(model.encoders.parameters()) + list(model.activations[0].parameters())
        + list(query.parameters()) + list(key.parameters()), lr=0.0015, weight_decay=0.001
    )
    excluded = np.zeros(len(x), dtype=bool)
    excluded[requested] = True
    pool = len(graph.neighbors)
    if core_only:
        degree = np.diff(graph.offsets)
        destinations = np.repeat(np.arange(len(x), dtype=np.int32), degree)
        pool = np.flatnonzero(
            (degree[graph.neighbors] > 0) & ~excluded[graph.neighbors] & ~excluded[destinations]
        )
    pool_size = pool if isinstance(pool, int) else len(pool)
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        positions = rng.choice(pool, min(samples_per_epoch, pool_size), replace=False)
        source = graph.neighbors[positions]
        target = np.searchsorted(graph.offsets, positions, side="right") - 1
        usable = ~excluded[source] & ~excluded[target] & (source != target)
        source, target = source[usable], target[usable]
        losses = []
        for start in range(0, len(source), 512):
            batch_source = source[start:start + 512]
            batch_target = target[start:start + 512]
            left = torch.from_numpy(x[batch_source]).to(device)
            right = torch.from_numpy(x[batch_target]).to(device)
            left_embedding = nn.functional.normalize(query(model.encode(left)), dim=1)
            right_embedding = nn.functional.normalize(key(model.encode(right)), dim=1)
            scores = (left_embedding @ right_embedding.T) / 0.12
            same_type = right[:, 0, None] == right[None, :, 0]
            target_ids = torch.from_numpy(batch_target).to(device)
            positive = target_ids[:, None] == target_ids[None, :]
            all_options = scores.masked_fill(~same_type, -torch.inf).logsumexp(dim=1)
            matched = scores.masked_fill(~positive, -torch.inf).logsumexp(dim=1)
            loss = (all_options - matched).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())
        if not losses:
            raise ValueError("No edges between unlabeled nodes for link pretraining")
        print(f"Link pretraining {epoch:2d}  loss={np.mean(losses):.5f}  "
              f"{perf_counter() - started:.1f}s", flush=True)


def train_baseline(x, source, target, train_nodes, valid_nodes, test_nodes, y,
                   score_validation, epochs, batch_size, threads, device,
                   *, learning_rate=0.01, dropout=0.25, rank_weight=0.0,
                   edge_features=None, edge_dropout=0.0, compact_batches=False,
                   pretrain_epochs=0, pretrain_samples=12_000, root_skip=False,
                   positive_weight=1.0, width=256, normalize_nodes=False,
                   ema_decay=0.0, schedule="multistep", edge_attributes=None, patience=None,
                   edge_directions=None, pretrain_objective="masked", activation="relu",
                   pseudo_from=None, shared_aggregation=False, sum_power=0.0,
                   endpoint_weights=False, batch_normalization=False, shared_head=False,
                   spread_aggregation=False, sam_radius=0.0, rank_temperature=0.0,
                   encoder_learning_rate=None, shuffle_train=False, shared_risk=False,
                   residual_head=False, cross_readout=False, cross_task_weight=0.0,
                   feature_dropout=0.0, residual_rank_weight=0.0, edge_values_in_messages=False,
                   consistency_weight=0.0, edge_weight_amplitude=0.5, weighted_mean=False,
                   pseudo_test_mask=None, task_attention=False, task_attention_from=None,
                   residual_candidates=1, third_hop=False, recalibrate_from=None,
                   adamw=False, weight_decay=5e-5, label_smoothing=0.001, mixup_weight=0.0,
                   root_feature_mask=0.0, attention_root=False, piecewise_nodes=False):
    torch.manual_seed(420)
    torch.set_num_threads(threads)
    graph = Adjacency.from_edges(target, source, len(x))
    labeled = np.sort(np.r_[train_nodes, valid_nodes])
    feature_groups = []
    for kind in (0, 1):
        group = x[:, 0] == kind
        present = np.ones(x.shape[1], dtype=bool)
        for start in range(0, len(x), 32_768):
            stop = start + 32_768
            present &= np.isfinite(x[start:stop][group[start:stop]]).all(axis=0)
        present[0] = False
        feature_groups.append(np.flatnonzero(present))
    print("GraphConv features by node type:", [len(group) for group in feature_groups], flush=True)

    requested = np.union1d(labeled, test_nodes)
    node_scaling = None
    if normalize_nodes or piecewise_nodes:
        from gnn_experiments import fit_scaling

        neighbors = np.union1d(train_nodes, graph.edges_at(train_nodes)[1])
        node_scaling = [
            fit_scaling(x, neighbors[x[neighbors, 0] == kind], cols)
            for kind, cols in enumerate(feature_groups)
        ]
    edge_scaling = None
    if edge_features is not None:
        rows = np.searchsorted(requested, train_nodes)
        # Степень показывает, у каких корневых вершин нет рёбер для расчёта статистик.
        train_edge_values = np.nan_to_num(edge_features[rows], nan=0.0)
        mean = train_edge_values.mean(axis=0)
        scale = np.maximum(train_edge_values.std(axis=0), 1e-4)
        edge_scaling = (mean, scale)
    edge_weight_scaling = None
    if edge_attributes is not None:
        from gnn_experiments import fit_scaling, two_hops

        edge_ids = np.unique(two_hops(graph, train_nodes).edge_ids)
        edge_weight_scaling = fit_scaling(
            edge_attributes, edge_ids, np.arange(edge_attributes.shape[1])
        )
    model = Baseline(feature_groups, dropout=dropout, edge_scaling=edge_scaling,
                     root_skip=root_skip, width=width, node_scaling=node_scaling,
                     edge_weight_scaling=edge_weight_scaling,
                     separate_directions=edge_directions is not None,
                     activation=activation, shared_aggregation=shared_aggregation,
                     sum_power=sum_power, endpoint_weights=endpoint_weights,
                     batch_normalization=batch_normalization, shared_head=shared_head,
                     spread_aggregation=spread_aggregation, shared_risk=shared_risk,
                     cross_readout=cross_readout, feature_dropout=feature_dropout,
                     edge_values_in_messages=edge_values_in_messages,
                     edge_weight_amplitude=edge_weight_amplitude, weighted_mean=weighted_mean,
                     task_attention=task_attention, third_hop=third_hop,
                     attention_root=attention_root, piecewise_nodes=piecewise_nodes).to(device)
    if shared_risk:
        fit_labels = y[np.searchsorted(labeled, train_nodes)]
        counts = (fit_labels >= 0).sum(axis=0)
        positives = (fit_labels == 1).sum(axis=0)
        prior_odds = np.log((positives + 0.5) / (counts - positives + 0.5))
        with torch.no_grad():
            model.risk_intercepts.copy_(torch.from_numpy(prior_odds))
    if task_attention_from is not None:
        weights = torch.load(task_attention_from, map_location=device, weights_only=True)
        incompatible = model.load_state_dict(weights, strict=False)
        if incompatible.unexpected_keys or any(
            not key.startswith("task_") for key in incompatible.missing_keys
        ):
            raise ValueError("The checkpoint must match the GraphConv used by the task attention")
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("task_"))
    if recalibrate_from is not None:
        weights = torch.load(recalibrate_from, map_location=device, weights_only=True)
        model.load_state_dict(weights)
    if pretrain_epochs:
        pretrain_graphconv(model, x, graph, requested, feature_groups, batch_size, device,
                           pretrain_epochs, pretrain_samples, edge_directions, pretrain_objective)

    def root_attributes(node_rows):
        if edge_features is None:
            return None
        indices = np.searchsorted(requested, node_rows)
        return torch.from_numpy(edge_features[indices]).to(device)

    def gather_batches(nodes, network, training=False):
        if (compact_batches or shared_aggregation or weighted_mean or sum_power or endpoint_weights
                or task_attention or third_hop or root_feature_mask
                or edge_attributes is not None
                or edge_directions is not None):
            from gnn_experiments import two_hops

            for start in range(0, len(nodes), batch_size):
                node_rows = nodes[start:start + batch_size]
                neighborhood = two_hops(graph, node_rows)
                values, first, roots, first_edges, second_edges = compact_inputs(
                    x, neighborhood, device
                )
                outer_hop = None
                if third_hop:
                    values, outer_hop = outer_hop_inputs(x, graph, neighborhood.all_nodes, device)
                if training and root_feature_mask:
                    drop = torch.rand(len(roots), device=device) < root_feature_mask
                    positions = first[roots[drop]]
                    if outer_hop is not None:
                        positions = outer_hop[0][positions]
                    values[positions, 1:] = 0
                attrs = None
                if edge_attributes is not None:
                    attrs = torch.from_numpy(edge_attributes[neighborhood.edge_ids]).to(device)
                directions = None
                if edge_directions is not None:
                    directions = torch.from_numpy(edge_directions[neighborhood.edge_ids]).to(device)
                if training and edge_dropout:
                    keep = torch.rand(first_edges.shape[1], device=device) >= edge_dropout
                    second_edges = second_edges[:, keep[:second_edges.shape[1]]]
                    first_edges = first_edges[:, keep]
                    if attrs is not None:
                        attrs = attrs[keep]
                    if directions is not None:
                        directions = directions[keep]
                arguments = (values, first, roots, first_edges, second_edges,
                             root_attributes(node_rows), attrs, directions, outer_hop)
                yield node_rows, network.forward_compact, arguments
        else:
            for node_rows, values, edges, roots in batches(x, graph, nodes, batch_size, device):
                if training and edge_dropout:
                    keep = torch.rand(edges.shape[1], device=device) >= edge_dropout
                    edges = edges[:, keep]
                yield node_rows, network, (values, edges, roots, root_attributes(node_rows))

    @torch.no_grad()
    def predict(nodes, network):
        network.eval()
        probabilities = []
        prior_shift = np.log(positive_weight)
        for _, forward, arguments in gather_batches(nodes, network):
            logits = forward(*arguments)
            scores = logits.softmax(dim=-1)[..., 1]
            if positive_weight != 1.0:
                scores = (logits[..., 1] - logits[..., 0] - prior_shift).sigmoid()
            probabilities.append(scores.cpu().numpy())
        return np.concatenate(probabilities)

    batch_rng = np.random.default_rng(998)
    pseudo_nodes = np.empty(0, dtype=np.int64)
    soft_targets = None
    target_rows = labeled
    if pseudo_from is not None:
        model.load_state_dict(torch.load(pseudo_from, map_location=device, weights_only=True))
        if pseudo_test_mask is None:
            incoming = np.diff(graph.offsets)
            outgoing = np.bincount(graph.neighbors, minlength=len(x))
            min_in = np.quantile(incoming[train_nodes], 0.25)
            min_out = np.quantile(outgoing[train_nodes], 0.25)
            eligible = np.setdiff1d(
                np.flatnonzero((incoming >= min_in) & (outgoing >= min_out)), requested,
                assume_unique=True,
            )
            if not len(eligible):
                raise ValueError("No unlabeled nodes with enough neighbors for pseudo-labeling")
            candidates = batch_rng.choice(eligible, min(30_000, len(eligible)), replace=False)
        else:
            allowed = ~np.isin(test_nodes, labeled)
            candidates = test_nodes[allowed]
            pseudo_test_mask = pseudo_test_mask[allowed]
            if not len(candidates):
                raise ValueError("No test nodes separate from the labeled users")
        scores = predict(candidates, model)
        pseudo = np.full_like(scores, -100.0)
        train_labels = y[np.searchsorted(labeled, train_nodes)]
        prior = (train_labels == 1).sum(axis=0) / (train_labels >= 0).sum(axis=0).clip(min=1)
        for task, values in enumerate(scores.T):
            eligible = True if pseudo_test_mask is None else pseudo_test_mask[:, task]
            high = np.flatnonzero(eligible & (values >= max(0.10, 1.65 * prior[task])))
            high = high[np.argsort(values[high])[-600:]]
            low = np.flatnonzero(eligible & (values <= min(0.13, 0.55 * prior[task])))
            low = batch_rng.choice(low, min(len(low), 2 * len(high)), replace=False)
            selected = np.r_[high, low]
            pseudo[selected, task] = values[selected]
        selected = np.any(pseudo >= 0, axis=1)
        pseudo_nodes = candidates[selected]
        if not len(pseudo_nodes):
            raise ValueError("The teacher found no confident pseudo-labels")
        target_rows = np.union1d(labeled, pseudo_nodes)
        extended = np.full((len(target_rows), y.shape[1]), -100, dtype=y.dtype)
        extended[np.searchsorted(target_rows, labeled)] = y
        y = extended
        soft_targets = np.full((len(target_rows), y.shape[1]), -100.0, dtype=np.float32)
        soft_targets[np.searchsorted(target_rows, pseudo_nodes)] = pseudo[selected]
        print(f"Pseudo-labels: {len(pseudo_nodes):,} unlabeled roots, "
              f"{np.sum(pseudo[selected] >= 0):,} pairs", flush=True)
    auxiliary = None
    if cross_task_weight:
        rows = np.searchsorted(target_rows, train_nodes)
        auxiliary = np.full(y.shape, -100.0, dtype=np.float32)
        auxiliary[rows] = infer_missing_tasks(y[rows])

    parameters = model.parameters()
    if encoder_learning_rate is not None:
        encoder_parameters = list(model.encoders.parameters())
        encoder_ids = {id(parameter) for parameter in encoder_parameters}
        parameters = [
            {"params": encoder_parameters, "lr": encoder_learning_rate},
            {"params": [parameter for parameter in parameters if id(parameter) not in encoder_ids]},
        ]
    optimizer_class = torch.optim.AdamW if adamw else torch.optim.Adam
    optimizer = optimizer_class(parameters, lr=learning_rate, weight_decay=weight_decay)
    if schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=learning_rate * 0.1
        )
    else:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[10, 20, 40], gamma=0.1
        )
    averaged = None
    if ema_decay:
        averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay))
    weights = None if positive_weight == 1.0 else torch.tensor([1.0, positive_weight], device=device)
    loss_fn = nn.CrossEntropyLoss(
        reduction="sum", weight=weights, ignore_index=-100, label_smoothing=label_smoothing
    )

    def batch_loss(logits, targets, soft, related):
        loss = loss_fn(logits.flatten(0, 1), targets.flatten()) / batch_size
        if mixup_weight:
            # У каждой пары одна метка, чтобы сохранялась сопоставимость её логитов.
            mixed_loss = logits.new_zeros(())
            for task in range(targets.shape[1]):
                known = targets[:, task] >= 0
                classes = targets[known, task].to(logits.dtype)
                odds = logits[known, task, 1] - logits[known, task, 0]
                order = torch.randperm(len(classes), device=logits.device)
                fraction = torch.rand_like(odds) * .70 + .15
                mixed_odds = fraction * odds + (1 - fraction) * odds[order]
                mixed_class = fraction * classes + (1 - fraction) * classes[order]
                mixed_loss = mixed_loss + nn.functional.binary_cross_entropy_with_logits(
                    mixed_odds, mixed_class, reduction="sum"
                )
            loss = (1 - mixup_weight) * loss + mixup_weight * mixed_loss / batch_size
        if rank_weight:
            # Общий AUC учитывает пары как внутри одной метки, так и между метками.
            log_odds = logits[..., 1] - logits[..., 0]
            positive, negative = log_odds[targets == 1], log_odds[targets == 0]
            if positive.numel() and negative.numel():
                difference = negative[None, :] - positive[:, None]
                pairwise = (difference.div(rank_temperature).sigmoid() if rank_temperature
                            else nn.functional.softplus(difference))
                loss = (1 - rank_weight) * loss + rank_weight * pairwise.mean()
        if soft is not None:
            known = soft >= 0
            if known.any():
                odds = logits[..., 1] - logits[..., 0]
                loss = loss + 0.25 * nn.functional.binary_cross_entropy_with_logits(
                    odds[known], soft[known]
                )
        if related is not None:
            missing = related >= 0
            if missing.any():
                odds = logits[..., 1] - logits[..., 0]
                loss = loss + cross_task_weight * nn.functional.binary_cross_entropy_with_logits(
                    odds[missing], related[missing]
                )
        return loss

    def training_loss(forward, arguments, targets, soft, related):
        first = forward(*arguments)
        loss = batch_loss(first, targets, soft, related)
        if not consistency_weight:
            return loss
        # Два прохода с разными масками dropout используются только для обучения.
        second = forward(*arguments)
        loss = 0.5 * (loss + batch_loss(second, targets, soft, related))
        observed = targets >= 0
        if observed.any():
            log_first = first[observed].log_softmax(dim=1)
            log_second = second[observed].log_softmax(dim=1)
            kl = nn.functional.kl_div
            agreement = 0.5 * (
                kl(log_first, log_second, log_target=True, reduction="batchmean")
                + kl(log_second, log_first, log_target=True, reduction="batchmean")
            )
            loss = loss + consistency_weight * agreement
        return loss

    best_auc = -np.inf
    history = []
    checkpoints = []

    def remember_checkpoint(auc, epoch, network):
        if not residual_head or residual_candidates <= 1:
            return
        if len(checkpoints) < residual_candidates or auc > checkpoints[-1][0]:
            checkpoints.append((auc, epoch, deepcopy(network.state_dict())))
            checkpoints.sort(key=lambda checkpoint: (-checkpoint[0], checkpoint[1]))
            del checkpoints[residual_candidates:]

    checkpoint_run = any(path is not None for path in (pseudo_from, task_attention_from, recalibrate_from))
    if checkpoint_run and len(valid_nodes):
        baseline = score_validation(predict(valid_nodes, model))
        history.append(dict(epoch=0, **baseline))
        best_auc, best_epoch = baseline["pooled"], 0
        best_state = deepcopy(model.state_dict())
        remember_checkpoint(best_auc, 0, model)
        print(f"GraphConv checkpoint  AUC={best_auc:.5f}", flush=True)
    run_epochs = 0 if recalibrate_from is not None else epochs
    for epoch in range(1, run_epochs + 1):
        started = perf_counter()
        model.train()
        batch_nodes = train_nodes
        if soft_targets is not None:
            pseudo_sample = batch_rng.choice(pseudo_nodes, min(4_000, len(pseudo_nodes)), replace=False)
            batch_nodes = batch_rng.permutation(np.r_[train_nodes, pseudo_sample])
        elif shuffle_train:
            batch_nodes = batch_rng.permutation(train_nodes)
        for node_rows, forward, arguments in gather_batches(batch_nodes, model, training=True):
            selections = np.searchsorted(target_rows, node_rows)
            targets = torch.from_numpy(y[selections]).to(device)
            soft = (torch.from_numpy(soft_targets[selections]).to(device)
                    if soft_targets is not None else None)
            related = (torch.from_numpy(auxiliary[selections]).to(device)
                       if auxiliary is not None else None)
            if sam_radius:
                # Повторный расчёт использует тот же батч, с новой маской dropout.
                sharpness_step(model, optimizer,
                               lambda: training_loss(forward, arguments, targets, soft, related),
                               sam_radius)
            else:
                optimizer.zero_grad(set_to_none=True)
                training_loss(forward, arguments, targets, soft, related).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            if averaged is not None:
                averaged.update_parameters(model)
        scheduler.step()
        if not len(valid_nodes):
            print(f"GraphConv {epoch:2d}  {perf_counter()-started:.1f}s", flush=True)
            continue
        candidate = model if averaged is None else averaged.module
        validation = predict(valid_nodes, candidate)
        metrics = score_validation(validation)
        history.append(dict(epoch=epoch, **metrics))
        print(f"GraphConv {epoch:2d}  AUC={metrics['pooled']:.5f}  {perf_counter()-started:.1f}s",
              flush=True)
        if metrics["pooled"] > best_auc:
            best_auc = metrics["pooled"]
            best_epoch = epoch
            best_state = deepcopy(candidate.state_dict())
        remember_checkpoint(metrics["pooled"], epoch, candidate)
        if patience is not None and epoch - best_epoch >= patience:
            break

    if len(valid_nodes):
        model.load_state_dict(best_state)
        validation = predict(valid_nodes, model)
    else:
        if averaged is not None:
            model.load_state_dict(averaged.module.state_dict())
        validation = np.empty((0, 4))
        best_epoch = epochs
    test = predict(test_nodes, model)
    residual_info = None
    if residual_head:
        from label_propagation import graph_residual_head

        print("Расчёт поправки логитов по ошибкам на обучающих вершинах", flush=True)
        fit_y = y[np.searchsorted(target_rows, train_nodes)]
        prediction_nodes = np.r_[valid_nodes, test_nodes]

        def correct(predictions):
            return graph_residual_head(
                source, target, x, train_nodes, fit_y, predict(train_nodes, model),
                prediction_nodes, predictions, rank_weight=residual_rank_weight,
            )

        corrected, residual_info = correct(np.concatenate((validation, test)))
        if len(checkpoints) > 1:
            adjusted_auc = score_validation(corrected[:len(valid_nodes)])["pooled"]
            checked = [dict(epoch=best_epoch, pooled=adjusted_auc)]
            for _, epoch, checkpoint in checkpoints:
                if epoch == checked[0]["epoch"]:
                    continue
                model.load_state_dict(checkpoint)
                estimate, estimate_info = correct(predict(prediction_nodes, model))
                auc = score_validation(estimate[:len(valid_nodes)])["pooled"]
                checked.append(dict(epoch=epoch, pooled=auc))
                print(f"Поправка для эпохи {epoch}  AUC={auc:.5f}", flush=True)
                if auc > adjusted_auc:
                    best_epoch, best_state, adjusted_auc = epoch, checkpoint, auc
                    corrected, residual_info = estimate, estimate_info
            model.load_state_dict(best_state)
            residual_info["candidates"] = checked
        validation, test = corrected[:len(valid_nodes)], corrected[len(valid_nodes):]
    return model, validation, test, dict(
        best_epoch=best_epoch, epochs=history, learning_rate=learning_rate, dropout=dropout,
        rank_weight=rank_weight, edge_dropout=edge_dropout, compact_batches=compact_batches,
        pretrain_epochs=pretrain_epochs, pretrain_samples=pretrain_samples,
        pretrain_objective=pretrain_objective,
        root_skip=root_skip, positive_weight=positive_weight,
        width=width, normalize_nodes=normalize_nodes,
        ema_decay=ema_decay, schedule=schedule,
        learn_edge_weights=edge_attributes is not None, patience=patience,
        separate_directions=edge_directions is not None,
        activation=activation,
        pseudo_from=None if pseudo_from is None else str(pseudo_from),
        pseudo_nodes=len(pseudo_nodes),
        pseudo_from_test=pseudo_test_mask is not None,
        shared_aggregation=shared_aggregation or weighted_mean,
        sum_power=sum_power,
        endpoint_weights=endpoint_weights,
        batch_normalization=batch_normalization,
        shared_head=shared_head,
        spread_aggregation=spread_aggregation,
        sam_radius=sam_radius,
        rank_temperature=rank_temperature,
        encoder_learning_rate=encoder_learning_rate,
        shuffle_train=shuffle_train,
        shared_risk=shared_risk,
        residual_head=residual_info,
        cross_readout=cross_readout,
        cross_task_weight=cross_task_weight,
        feature_dropout=feature_dropout,
        edge_values_in_messages=edge_values_in_messages,
        consistency_weight=consistency_weight,
        edge_weight_amplitude=edge_weight_amplitude,
        weighted_mean=weighted_mean,
        task_attention=task_attention,
        task_attention_from=None if task_attention_from is None else str(task_attention_from),
        third_hop=third_hop,
        recalibrate_from=None if recalibrate_from is None else str(recalibrate_from),
        adamw=adamw,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        mixup_weight=mixup_weight,
        root_feature_mask=root_feature_mask,
        attention_root=attention_root,
        piecewise_nodes=piecewise_nodes,
    )
