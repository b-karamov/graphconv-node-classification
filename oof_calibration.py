"""Поправка GraphConv по ошибкам на отложенных внутренних фолдах."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import KFold

from features import Adjacency, load_nodes, load_edges, read_numeric
from gnn_experiments import two_hops
from graphconv import Baseline, compact_inputs, train_baseline
from train import LABELS, load_tasks, metrics, write_output

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True,
                    help="Папка исходной GraphConv с model.pt, metrics.json и validation.csv")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--final", action="store_true",
                    help="Повторить отправленную конфигурацию без подбора параметров")
parser.add_argument("--fold-cache", type=Path,
                    help="Использовать сохранённые прогнозы внутренних фолдов для точного повтора")
parser.add_argument("--curves", action="store_true", help="Добавить нелинейные поправки к логитам")
parser.add_argument("--refine", action="store_true",
                    help="Проверить дополнительные признаки поправки и веса попарной потери")
parser.add_argument("--walk", choices=("uniform", "degree", "learned"), default="uniform",
                    help="Как взвешивать рёбра при распространении ошибок")
parser.add_argument("--neighborhood", action="store_true",
                    help="Проверить сжатые признаки соседей и рёбер")
parser.add_argument("--separate-neighborhood", action="store_true",
                    help="Сжимать признаки соседей и рёбер отдельно от степеней вершин")
parser.add_argument("--neighbor-variance", action="store_true",
                    help="Учитывать разброс признаков в окрестности")
parser.add_argument("--nonlinear", action="store_true",
                    help="Проверить небольшую нейросетевую поправку поверх линейной")
args = parser.parse_args()
if args.final:
    if args.walk != "uniform" or args.nonlinear or args.neighbor_variance:
        parser.error("--final несовместим с изменением графа или головы")
    args.curves = args.refine = args.neighborhood = args.separate_neighborhood = True
data, folder, curves = args.data, args.checkpoint, args.curves
if args.refine and not curves:
    parser.error("--refine требует --curves")
if args.neighborhood and not args.refine:
    parser.error("--neighborhood требует --refine")
if args.separate_neighborhood and not args.neighborhood:
    parser.error("--separate-neighborhood требует --neighborhood")
if args.neighbor_variance and not args.separate_neighborhood:
    parser.error("--neighbor-variance требует --separate-neighborhood")
if args.nonlinear and not args.refine:
    parser.error("--nonlinear требует --refine")
if args.output.resolve() == folder.resolve():
    parser.error("укажите отдельную папку вывода")
config = json.loads((folder / "metrics.json").read_text())
validation = pd.read_csv(folder / "validation.csv")
torch.set_num_threads(3)

ids, node_columns, x = load_nodes(data)
train, test, sample = load_tasks(data, ids)
targets = train.pivot(index="row", columns="label_type", values="y").reindex(columns=LABELS)
valid = train[train["index"].isin(validation["index"])]
valid_nodes = valid.row.unique()
test_nodes = test.row.unique()
fit_nodes = targets.index.to_numpy()[~targets.index.isin(valid_nodes)]
fit_y = targets.loc[fit_nodes].fillna(-100).to_numpy(dtype=np.int64)
val_row = pd.Index(valid_nodes).get_indexer(valid.row)
test_row = pd.Index(test_nodes).get_indexer(test.row)
parquet, source, target = load_edges(data, ids)
edge = read_numeric(parquet, [c for c in parquet.schema_arrow.names
                              if c.startswith("edge_feature_")])
adjacency = Adjacency.from_edges(target, source, len(x))
state = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
groups = [state[f"type_{kind}_features"].numpy() for kind in ("zero", "one")]
scaling = tuple(state[f"weight_{field}"].numpy() for field in ("mean", "scale"))
task_attention = config.get("task_attention", False)
model = Baseline(groups, width=config["width"], edge_weight_scaling=scaling,
                 task_attention=task_attention, shared_aggregation=True)
model.load_state_dict(state)
model.eval()

@torch.inference_mode()
def predict(nodes):
    results = []
    for start in range(0, len(nodes), 200):
        context = two_hops(adjacency, nodes[start:start + 200])
        values = compact_inputs(x, context, "cpu")
        logits = model.forward_compact(*values, None, torch.from_numpy(edge[context.edge_ids]))
        results.append(logits.softmax(dim=-1)[..., 1].numpy())
    return np.concatenate(results)

all_queries = np.r_[fit_nodes, valid_nodes, test_nodes]
baseline = predict(all_queries)
fitted_prob = baseline[:len(fit_nodes)]
query_nodes = all_queries[len(fit_nodes):]
query_prob = baseline[len(fit_nodes):]
original = metrics(valid, query_prob[:len(valid_nodes)][val_row, valid.task])["pooled"]
print("AUC исходной модели", original, flush=True)

edge_weights = np.ones(len(source), dtype=np.float32)
if args.walk == "learned":
    with torch.inference_mode():
        for start in range(0, len(source), 200_000):
            stop = min(start + 200_000, len(source))
            attributes = torch.from_numpy(edge[start:stop])
            normalized = ((attributes - model.weight_mean) / model.weight_scale).clamp(-5, 5)
            normalized = torch.nan_to_num(normalized, nan=0.0)
            first = model.message_weights(0, None, None, normalized)
            second = model.message_weights(1, None, None, normalized)
            edge_weights[start:stop] = (first * second).numpy()
graph = sparse.csr_matrix((edge_weights, (source, target)),
                          shape=(len(x), len(x)))
graph = graph + graph.T
degree = np.asarray(graph.sum(axis=1)).ravel().clip(min=1)
if args.walk == "degree":
    graph.data *= degree[graph.indices] ** -.7
    degree = np.asarray(graph.sum(axis=1)).ravel().clip(min=1e-6)
graph = graph.multiply(1 / degree[:, None]).tocsr()
residual_hops = (2, 4, 6, 8, 10, 12) + ((1, 3) if args.refine else ())
graph_width = 4 * len(residual_hops)

def graph_features(train_idx, probabilities, queries):
    anchor_nodes = fit_nodes[train_idx]
    observed = fit_y[train_idx] >= 0
    counts = np.zeros((len(x), 5), dtype=np.float32)
    residuals = np.zeros_like(counts)
    errors = np.where(observed, fit_y[train_idx] - probabilities[train_idx], 0)
    counts[anchor_nodes, :4] = observed
    residuals[anchor_nodes, :4] = errors
    counts[anchor_nodes, 4] = observed.sum(axis=1)
    residuals[anchor_nodes, 4] = errors.sum(axis=1)
    collected = {}
    for hop in range(1, 13):
        counts = graph @ counts
        residuals = graph @ residuals
        if hop not in residual_hops:
            continue
        mass = counts[queries, :4]
        own = residuals[queries, :4] / (mass + .002)
        total_mass = counts[queries, 4, None]
        shared = residuals[queries, 4, None] / (total_mass + .002)
        collected[hop] = [own, np.broadcast_to(shared, mass.shape), np.log1p(1000 * mass),
                          np.broadcast_to(np.log1p(1000 * total_mass), mass.shape)]
    return np.stack([feature for hop in residual_hops for feature in collected[hop]], axis=-1)

def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


args.output.mkdir(parents=True, exist_ok=True)
folds_dir = args.fold_cache if args.fold_cache is not None else args.output / "folds"
files = ("df_nodes.parquet", "df_edges.parquet", "train.csv")
identity = {
    "checkpoint_sha256": file_hash(folder / "model.pt"),
    "fit_nodes_sha256": hashlib.sha256(fit_nodes.tobytes()).hexdigest(),
    "training": {key: config.get(key) for key in
                 ("learning_rate", "dropout", "task_attention", "feature_dropout", "ema_decay")},
}
manifest_file = folds_dir / "manifest.json"
stored_manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else None
if args.fold_cache is not None and stored_manifest is None:
    parser.error("В папке --fold-cache нужен manifest.json")
if stored_manifest is not None and "data" in stored_manifest:
    manifest = dict(identity, data=str(data.resolve()), files={
        name: [stat.st_size, stat.st_mtime_ns] for name in files
        for stat in [(data / name).stat()]
    })
else:
    manifest = dict(identity, file_sha256={name: file_hash(data / name) for name in files})
if stored_manifest is not None and stored_manifest != manifest:
    raise ValueError("Укажите новую папку вывода для другого чекпойнта или разбиения")
if stored_manifest is None:
    if any(folds_dir.glob("fold_*.npy")):
        raise ValueError("Для сохранённых прогнозов внутренних фолдов нужен manifest.json")
    folds_dir.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
oof_score = np.empty_like(fitted_prob)
oof_features = np.empty((len(fit_nodes), 4, graph_width), dtype=np.float32)
for fold, (inside, outside) in enumerate(KFold(n_splits=4, shuffle=True, random_state=420).split(fit_nodes)):
    cache = folds_dir / f"fold_{fold}.npy"
    if cache.exists():
        fold_prob = np.load(cache, allow_pickle=False)
        if fold_prob.shape != fit_y.shape or not np.isfinite(fold_prob).all():
            raise ValueError(f"Повреждены прогнозы внутреннего фолда {fold + 1}")
    else:
        if args.fold_cache is not None:
            raise FileNotFoundError(f"В сохранённом кэше отсутствует {cache.name}")
        print("Обучение внутреннего фолда", fold + 1, flush=True)
        fold_nodes = fit_nodes[inside]
        _, _, fold_prob, _ = train_baseline(
            x, source, target, fold_nodes, fit_nodes[:0], fit_nodes, fit_y[inside],
            None, 3 if task_attention else 6, 200, 3, "cpu",
            learning_rate=config["learning_rate"], dropout=config["dropout"],
            shared_aggregation=True, edge_attributes=edge, shuffle_train=True,
            task_attention=task_attention, feature_dropout=config.get("feature_dropout", 0.0),
            ema_decay=config.get("ema_decay", 0.0),
        )
        np.save(cache, fold_prob, allow_pickle=False)
    oof_score[outside] = fold_prob[outside]
    oof_features[outside] = graph_features(inside, fold_prob, fit_nodes[outside])
    print("Готов внутренний фолд", fold + 1, flush=True)

known = fit_y >= 0
y = fit_y[known]
out_of_fold = oof_features[known].astype(np.float64)
mean = out_of_fold.mean(axis=0)
scale = out_of_fold.std(axis=0).clip(min=.02)
out_of_fold = (out_of_fold - mean) / scale
short_train, out_of_fold = out_of_fold[:, 24:], out_of_fold[:, :24]
obs_rows, obs_tasks = np.nonzero(known)
node_input = x[fit_nodes[obs_rows]].astype(np.float64)
node_mean = np.nan_to_num(np.nanmean(node_input, axis=0))
node_scale = np.nan_to_num(np.nanstd(node_input, axis=0), nan=1).clip(min=1e-7)
node_input = np.nan_to_num((node_input - node_mean) / node_scale).clip(-5, 5)
task_signal = np.eye(4)[obs_tasks]
base = logit(oof_score[known].astype(np.float64).clip(1e-8, 1 - 1e-8))
matrix = np.column_stack([out_of_fold, node_input, task_signal, task_signal * base[:, None]])
penalty = np.r_[np.full(24, .03), np.full(x.shape[1], .1), np.full(8, .03)]

query_graph = graph_features(np.arange(len(fit_nodes)), fitted_prob, query_nodes)
query_graph = (query_graph - mean) / scale
short_query, query_graph = query_graph[..., 24:], query_graph[..., :24]
query_attr = np.nan_to_num((x[query_nodes] - node_mean) / node_scale).clip(-5, 5)
query_offset = logit(query_prob.astype(np.float64).clip(1e-8, 1 - 1e-8))
prediction_features = np.concatenate([
    query_graph, np.broadcast_to(query_attr[:, None, :], (len(query_nodes), 4, x.shape[1])),
    np.broadcast_to(np.eye(4), (len(query_nodes), 4, 4)),
    np.eye(4)[None, :, :] * query_offset[:, :, None],
], axis=2)
if curves:
    softplus = np.logaddexp(0, base)
    forecast_softplus = np.logaddexp(0, query_offset)
    uncertainty = np.sqrt(4 * oof_score[known] * (1 - oof_score[known]))
    forecast_uncertainty = np.sqrt(4 * query_prob * (1 - query_prob))
    matrix = np.column_stack([
        matrix, task_signal * softplus[:, None], out_of_fold * uncertainty[:, None],
    ])
    prediction_features = np.concatenate([
        prediction_features, np.eye(4)[None, :, :] * forecast_softplus[:, :, None],
        query_graph * forecast_uncertainty[:, :, None],
    ], axis=2)
    penalty = np.r_[penalty, [.12] * 4, [.08] * 24]

def context_features(probabilities, nodes):
    """Логиты четырёх голов и локальные степени вершины."""
    logits = logit(probabilities.astype(np.float64).clip(1e-8, 1 - 1e-8))
    incoming = np.diff(adjacency.offsets)[nodes]
    outgoing = np.bincount(source, minlength=len(x))[nodes]
    return np.column_stack([logits, np.log1p(incoming), np.log1p(outgoing)])


def neighborhood_features():
    """Сжать сводки соседей с нормировкой, рассчитанной на обучающих вершинах."""
    from features import graph_features
    from sklearn.decomposition import PCA

    nodes = np.unique(all_queries)
    stats = graph_features(x, node_columns, nodes, parquet, source, target)
    names = stats.columns
    topology = names.str.contains("degree|unique|reciprocal")
    neighbor_means = names.str.contains("_neighbor_mean_")
    edge_means = names.str.contains("_edge_mean_")

    def normalize(selected, count=None):
        raw = stats.loc[all_queries, selected].to_numpy(dtype=np.float64)
        keep = np.isfinite(raw[:len(fit_nodes)]).sum(axis=0) >= 50
        raw = raw[:, keep]
        if count is None:
            raw = np.log1p(raw.clip(min=0))
        mean = np.nanmean(raw[:len(fit_nodes)], axis=0)
        scale = np.nanstd(raw[:len(fit_nodes)], axis=0).clip(min=1e-7)
        normalized = np.arcsinh(np.nan_to_num((raw - mean) / scale).clip(-20, 20))
        if count is None:
            return normalized
        pca = PCA(n_components=count, whiten=True, svd_solver="randomized", random_state=420)
        pca.fit(normalized[:len(fit_nodes)])
        return pca.transform(normalized).clip(-5, 5)

    if args.separate_neighborhood:
        summaries = [normalize(topology), normalize(neighbor_means, 48), normalize(edge_means, 24)]
        if args.neighbor_variance:
            summaries.append(normalize(names.str.contains("_neighbor_std_|_edge_std_"), 32))
        transformed = np.column_stack(summaries)
    else:
        transformed = normalize(topology | neighbor_means | edge_means, 64)
    train_extra = transformed[obs_rows]
    query_extra = np.repeat(transformed[len(fit_nodes):, None, :], 4, axis=1)
    return train_extra, query_extra


if args.refine:
    oof_context = context_features(oof_score, fit_nodes)[obs_rows]
    forecast_context = context_features(query_prob, query_nodes)
    context_mean = oof_context.mean(axis=0)
    context_scale = oof_context.std(axis=0).clip(min=.1)
    oof_context = ((oof_context - context_mean) / context_scale).clip(-5, 5)
    forecast_context = ((forecast_context - context_mean) / context_scale).clip(-5, 5)
    other_heads = 1 - np.eye(4)
    oof_context[:, :4] *= other_heads[obs_tasks]
    forecast_context = np.repeat(forecast_context[:, None, :], 4, axis=1)
    forecast_context[..., :4] *= other_heads[None, :, :]
    train_interactions = (task_signal[:, :, None] * oof_context[:, None, :]).reshape(len(y), -1)
    query_interactions = (np.eye(4)[None, :, :, None] * forecast_context[:, :, None, :])
    query_interactions = query_interactions.reshape(len(query_nodes), 4, -1)
    context = (np.column_stack([oof_context, train_interactions]),
               np.concatenate([forecast_context, query_interactions], axis=-1))
    own_error = out_of_fold[:, 0::4]
    query_error = query_graph[..., 0::4]
    error_by_task = (task_signal[:, :, None] * own_error[:, None, :]).reshape(len(y), -1)
    forecast_error_by_task = (np.eye(4)[None, :, :, None] * query_error[:, :, None, :])
    by_task = (error_by_task, forecast_error_by_task.reshape(len(query_nodes), 4, -1))

rng = np.random.default_rng(907)
positive = rng.choice(np.flatnonzero(y == 1), 65_536)
negative = rng.choice(np.flatnonzero(y == 0), 65_536)

def optimize(design, predict_design, regularization, rank_weights, temperature):
    """Обучить поправку для нескольких весов попарной потери."""
    rank_data = (design[negative] - design[positive]) / temperature
    rank_offset = (base[negative] - base[positive]) / temperature

    def objective(weights, rank_weight):
        odds = base + design @ weights
        loss = np.mean(np.logaddexp(0, odds) - odds * y)
        gradient = design.T @ (expit(odds) - y) / len(y)
        risks = expit(rank_offset + rank_data @ weights)
        risk_grad = rank_data.T @ (risks * (1 - risks)) / len(risks)
        return ((1 - rank_weight) * loss + rank_weight * risks.mean()
                + np.dot(weights**2, regularization) / 2,
                (1 - rank_weight) * gradient + rank_weight * risk_grad
                + regularization * weights)

    for rank_weight in rank_weights:
        fitted = minimize(objective, np.zeros(design.shape[1]), args=(rank_weight,),
                          jac=True, method="L-BFGS-B").x
        yield rank_weight, fitted, expit(query_offset + predict_design @ fitted)


def nonlinear_scores(design, predict_design, weights):
    """Дообучить небольшую остаточную голову на внутренних фолдах."""
    torch.manual_seed(420)
    train_input = torch.from_numpy(design.astype(np.float32))
    predict_input = torch.from_numpy(predict_design.astype(np.float32))
    train_logits = torch.from_numpy((base + design @ weights).astype(np.float32))
    forecast_logits = torch.from_numpy((query_offset + predict_design @ weights).astype(np.float32))
    labels = torch.from_numpy(y.astype(np.float32))
    head = torch.nn.Sequential(torch.nn.Linear(design.shape[1], 16), torch.nn.Tanh(),
                               torch.nn.Dropout(.25), torch.nn.Linear(16, 1, bias=False))
    torch.nn.init.zeros_(head[-1].weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.02)
    sampler = np.random.default_rng(907)
    for epoch in range(1, 21):
        head.train()
        for rows in np.array_split(sampler.permutation(len(y)), 12):
            correction = head(train_input).squeeze(-1)
            logits = train_logits + correction
            pair = sampler.integers(len(positive), size=2048)
            ranking = torch.sigmoid((logits[negative[pair]] - logits[positive[pair]]) / .6)
            loss = (.35 * torch.nn.functional.binary_cross_entropy_with_logits(
                        logits[rows], labels[rows]) + .65 * ranking.mean()
                    + .08 * correction.square().mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in (2, 4, 8, 12, 20):
            head.eval()
            with torch.inference_mode():
                scores = (forecast_logits + head(predict_input).squeeze(-1)).sigmoid().numpy()
            yield epoch, scores, {name: value.tolist() for name, value in head.state_dict().items()}


variants = [("base", None, (0, .35, .65), .6)]
if args.refine:
    short = (short_train, short_query)
    variants = [
        ("base", None, (.65, .82, .94, 1), .6),
        ("context", context, (.65, .85, 1), .6),
        ("short", short, (.65, .85, 1), .6),
        ("task_errors", by_task, (.45, .65, .8), .6),
        ("base_sharp", None, (.7, .9, 1), .35),
        ("context_sharp", context, (.7, .9, 1), .35),
    ]
if args.neighborhood:
    neighborhood = neighborhood_features()
    variants = [
        ("neighbors", neighborhood, (.35, .55, .75), .6),
        ("neighbors_sharp", neighborhood, (.6, .8), .35),
    ]
if args.separate_neighborhood:
    variants = [
        ("neighbors_separate", neighborhood, (.45, .65, .8), .6),
        ("neighbors_smooth", neighborhood, (.55, .75), .85),
        ("neighbors_smoother", neighborhood, (.65, .8), 1.2),
        ("neighbors_mid", neighborhood, (.65, .75), 1.0),
        ("neighbors_wide_margin", neighborhood, (.6, .75), 1.5),
        ("neighbors_mid_penalty", neighborhood, (.65, .75), 1.2),
        ("neighbors_lighter", neighborhood, (.65, .8), .85),
        ("neighbors_stronger", neighborhood, (.65, .8), .85),
    ]
if args.nonlinear:
    variants = [("nonlinear", neighborhood if args.neighborhood else None, (.65,), .6)]
if args.final:
    variants = [("neighbors_wide_margin", neighborhood, (.75,), 1.5)]

best_auc = -1


def save_result(scores, fitted, rank_weight, nonlinear=None):
    holdout = scores[:len(valid_nodes)][val_row, valid.task]
    auc = metrics(valid, holdout)["pooled"]
    epoch = nonlinear[0] if nonlinear else None
    print("Поправка с отложенными прогнозами", variant, rank_weight, epoch, auc, flush=True)
    if not ((args.refine and auc > best_auc) or (not args.refine and rank_weight == .65)):
        return best_auc
    path = args.output
    shutil.copyfile(folder / "model.pt", path / "model.pt")
    info = {key: value for key, value in config.items() if key not in ("model", "validation")}
    info["residual_head"] = dict(
        mean=mean.tolist(), scale=scale.tolist(), node_mean=node_mean.tolist(),
        node_scale=node_scale.tolist(), weights=fitted.tolist(), rank_weight=rank_weight,
        out_of_fold_base_predictions=True, nonlinear_calibration=curves,
        variant=variant, temperature=temperature, residual_hops=residual_hops, walk=args.walk,
        separate_neighborhood=args.separate_neighborhood,
        neighbor_variance=args.neighbor_variance,
    )
    if args.refine and extra is context:
        info["residual_head"].update(context_mean=context_mean.tolist(),
                                     context_scale=context_scale.tolist())
    if nonlinear:
        info["residual_head"].update(correction_epoch=epoch, correction_weights=nonlinear[1])
    write_output(path, "graphconv", valid, holdout, test,
                 scores[len(valid_nodes):][test_row, test.task], sample, info)
    return auc


for variant, extra, rank_weights, temperature in variants:
    design, predict_design, regularization = matrix, prediction_features, penalty
    if extra is not None:
        train_extra, query_extra = extra
        design = np.column_stack([design, train_extra])
        predict_design = np.concatenate([predict_design, query_extra], axis=-1)
        extra_penalty = {
            "neighbors_lighter": .05, "neighbors_mid_penalty": .15, "neighbors_stronger": .2,
        }.get(variant, .1)
        regularization = np.r_[penalty, np.full(train_extra.shape[1], extra_penalty)]
    for rank_weight, fitted, scores in optimize(
            design, predict_design, regularization, rank_weights, temperature):
        if args.nonlinear:
            for epoch, prediction, state in nonlinear_scores(design, predict_design, fitted):
                best_auc = save_result(prediction, fitted, rank_weight, (epoch, state))
        else:
            best_auc = save_result(scores, fitted, rank_weight)
