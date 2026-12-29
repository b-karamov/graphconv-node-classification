"""Графовые признаки из меток обучающей части, рассчитанные по фолдам."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import KFold


def label_propagation_features(source, target, node_count, requested, train_nodes, y):
    """Доли классов и веса размеченных вершин на чётных шагах без меток своего фолда."""
    starts = np.r_[source, target]
    finishes = np.r_[target, source]
    degree = np.bincount(starts, minlength=node_count).astype(np.float32)
    inverse = 1 / degree.clip(min=1)
    transition = sparse.csr_matrix(
        (inverse[starts], (starts, finishes)), shape=(node_count, node_count)
    )
    train_columns = y.shape[1]
    features = np.empty((len(requested), 8 * train_columns), dtype=np.float32)
    requested_train = np.searchsorted(requested, train_nodes)

    def propagate(anchors, queries):
        labels = y[anchors]
        known = labels >= 0
        positive = labels == 1
        prior = (positive.sum(axis=0) / known.sum(axis=0).clip(min=1)).astype(np.float32)
        mass = np.zeros((node_count, 2 * train_columns), dtype=np.float32)
        anchor_nodes = train_nodes[anchors]
        mass[anchor_nodes, :train_columns] = known
        mass[anchor_nodes, train_columns:] = positive
        output = []
        for hop in range(1, 9):
            mass = transition @ mass
            if hop % 2 == 0:
                weights, weighted_positive = np.split(mass[queries], 2, axis=1)
                rate = (weighted_positive + 0.005 * prior) / (weights + 0.005)
                output.extend([rate, np.log1p(1000 * weights)])
        return np.concatenate(output, axis=1)

    splitter = KFold(n_splits=4, shuffle=True, random_state=420)
    for anchors, out_of_fold in splitter.split(train_nodes):
        features[requested_train[out_of_fold]] = propagate(anchors, train_nodes[out_of_fold])

    remaining = ~np.isin(requested, train_nodes)
    if remaining.any():
        features[remaining] = propagate(np.arange(len(train_nodes)), requested[remaining])
    return features


def graph_residual_head(source, target, node_values, train_nodes, train_y, train_score,
                        prediction_nodes, prediction_score, rank_weight=0.0):
    """Поправить логиты по ошибкам GraphConv на близких обучающих вершинах."""
    node_count = len(node_values)
    graph = sparse.csr_matrix(
        (np.ones(len(source), dtype=np.float32), (source, target)), shape=(node_count, node_count)
    )
    graph = graph + graph.T
    degree = np.asarray(graph.sum(axis=1)).ravel().clip(min=1)
    graph = graph.multiply(1 / degree[:, None]).tocsr()
    task_count = train_y.shape[1]
    hop_count = 12
    known = train_y >= 0
    residuals = np.where(known, train_y - train_score, 0)

    def propagate(anchors, queries):
        counts = np.zeros((node_count, task_count + 1), dtype=np.float32)
        errors = np.zeros_like(counts)
        anchor_nodes = train_nodes[anchors]
        counts[anchor_nodes, :task_count] = known[anchors]
        errors[anchor_nodes, :task_count] = residuals[anchors]
        counts[anchor_nodes, -1] = known[anchors].sum(axis=1)
        errors[anchor_nodes, -1] = residuals[anchors].sum(axis=1)
        results = []
        for hop in range(1, hop_count + 1):
            counts = graph @ counts
            errors = graph @ errors
            if hop % 2:
                continue
            mass = counts[queries, :task_count]
            rate = errors[queries, :task_count] / (mass + 0.002)
            common_mass = counts[queries, -1, None]
            common_rate = errors[queries, -1, None] / (common_mass + 0.002)
            results.extend([
                rate, np.broadcast_to(common_rate, rate.shape), np.log1p(1000 * mass),
                np.broadcast_to(np.log1p(1000 * common_mass), mass.shape),
            ])
        return np.stack(results, axis=-1)

    # При расчёте каждого обучающего примера его вершина полностью исключена из источников.
    inputs = np.empty((len(train_nodes), task_count, 2 * hop_count), dtype=np.float32)
    folds = KFold(n_splits=4, shuffle=True, random_state=420)
    ordered = np.argsort(train_nodes)
    for anchors, out in folds.split(ordered):
        fit = ordered[anchors]
        target_rows = ordered[out]
        inputs[target_rows] = propagate(fit, train_nodes[target_rows])
    graph_input = inputs[known]
    mean = graph_input.mean(axis=0)
    scale = graph_input.std(axis=0).clip(min=0.02)
    graph_input = (graph_input - mean) / scale
    observed_rows, observed_tasks = np.nonzero(known)
    node_input = node_values[train_nodes[observed_rows]].astype(np.float64)
    node_mean = np.nan_to_num(np.nanmean(node_input, axis=0))
    node_scale = np.nan_to_num(np.nanstd(node_input, axis=0), nan=1).clip(min=1e-7)
    node_input = np.nan_to_num((node_input - node_mean) / node_scale).clip(-5, 5)
    y = train_y[known]
    offsets = logit(train_score[known].astype(np.float64).clip(1e-8, 1 - 1e-8))
    task_input = np.eye(task_count)[observed_tasks]
    inputs = np.column_stack([graph_input, node_input, task_input, task_input * offsets[:, None]])
    graph_width = graph_input.shape[1]
    node_width = node_input.shape[1]
    penalty = np.r_[np.full(graph_width, 0.03), np.full(node_width, 0.10),
                    np.full(2 * task_count, 0.03)]
    if rank_weight:
        rng = np.random.default_rng(907)
        positives = rng.choice(np.flatnonzero(y == 1), 65_536, replace=True)
        negatives = rng.choice(np.flatnonzero(y == 0), 65_536, replace=True)
        temperature = 0.6
        rank_delta = (inputs[negatives] - inputs[positives]) / temperature
        rank_offset = (offsets[negatives] - offsets[positives]) / temperature

    def objective(weights):
        odds = offsets + inputs @ weights
        loss = np.mean(np.logaddexp(0, odds) - odds * y)
        gradient = inputs.T @ (expit(odds) - y) / len(y)
        if rank_weight:
            risks = expit(rank_offset + rank_delta @ weights)
            rate_gradient = rank_delta.T @ (risks * (1 - risks)) / len(risks)
            loss = (1 - rank_weight) * loss + rank_weight * risks.mean()
            gradient = (1 - rank_weight) * gradient + rank_weight * rate_gradient
        return loss + 0.5 * np.dot(weights**2, penalty), gradient + penalty * weights

    weights = minimize(objective, np.zeros(inputs.shape[1]), jac=True, method="L-BFGS-B").x
    if not np.isfinite(weights).all():
        raise RuntimeError("GraphConv residual head produced nonfinite weights")
    forecast = propagate(np.arange(len(train_nodes)), prediction_nodes)
    offsets = logit(prediction_score.astype(np.float64).clip(1e-8, 1 - 1e-8))
    node_forecast = node_values[prediction_nodes].astype(np.float64)
    node_forecast = np.nan_to_num((node_forecast - node_mean) / node_scale).clip(-5, 5)
    graph_weights, node_weights, bias, slopes = np.split(
        weights, [graph_width, graph_width + node_width, graph_width + node_width + task_count]
    )
    odds = (offsets * (1 + slopes) + bias + ((forecast - mean) / scale) @ graph_weights
            + (node_forecast @ node_weights)[:, None])
    return expit(odds), dict(graph_mean=mean.tolist(), graph_scale=scale.tolist(),
                           node_mean=node_mean.tolist(), node_scale=node_scale.tolist(),
                           weights=weights.tolist(), rank_weight=rank_weight)
