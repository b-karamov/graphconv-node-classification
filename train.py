"""Обучение моделей HW3 на разбиении из официального бейзлайна."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from features import (add_node_topology, edge_features_at_nodes, graph_features, load_edges,
                      load_nodes, locate_nodes, read_numeric)


LABELS = ["label_3", "label_4", "label_5", "label_6"]
GRAPH_MODELS = ["graphconv", "graphconv_residual", "heterognn", "gat_edge", "edge_pool",
                "edge_transformer", "graph_transformer"]
MODELS = ["graphconv", "catboost", "catboost_graph", "graphconv_residual", "heterognn",
          "gat_edge", "edge_pool", "edge_transformer", "graph_transformer"]


def graph_directions(source, target, node_count, direction, attributes=None):
    if direction == "outgoing":
        return target, source, attributes
    if direction == "both":
        pair = source.astype(np.int64) * node_count + target
        reverse = target.astype(np.int64) * node_count + source
        new_edges = ~np.isin(reverse, pair, kind="sort")
        if attributes is not None:
            attributes = np.concatenate((attributes, attributes[new_edges]))
        return np.r_[source, target[new_edges]], np.r_[target, source[new_edges]], attributes
    return source, target, attributes


def load_tasks(data_dir, node_ids):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    for frame in (train, test):
        if frame.duplicated(["index", "label_type"]).any():
            raise ValueError("Duplicate (index, label_type) in a task file")
        if not frame["label_type"].isin(LABELS).all():
            raise ValueError("Unexpected label_type in a task file")
        frame["row"] = locate_nodes(node_ids, frame["index"])
        frame["task"] = pd.Categorical(frame["label_type"], categories=LABELS).codes
    if not train["y"].isin([0, 1]).all():
        raise ValueError("Nonbinary or missing training label")
    if (sample["task_id"].isna().any() or test["task_id"].isna().any()
            or not sample["task_id"].is_unique or not test["task_id"].is_unique
            or set(sample["task_id"]) != set(test["task_id"])):
        raise ValueError("task_id must be unique and match sample_submission.csv")
    return train, test, sample


def metrics(truth, probabilities):
    result = {"pooled": roc_auc_score(truth["y"], probabilities)}
    for label in LABELS:
        mask = truth["label_type"] == label
        y = truth.loc[mask, "y"]
        result[label] = roc_auc_score(y, probabilities[mask]) if y.nunique() == 2 else None
    return result


def catboost_fit(features, train, valid, test, threads, iterations, per_label):
    from catboost import CatBoostClassifier

    def inputs(frame):
        values = features.loc[frame["row"]].reset_index(drop=True)
        if not per_label:
            values["task"] = frame["task"].to_numpy()
        return values

    def fit(subtrain, subvalid, subtest):
        model = CatBoostClassifier(
            iterations=iterations,
            learning_rate=0.05,
            depth=5,
            border_count=64,
            eval_metric="AUC",
            random_seed=420,
            thread_count=threads,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(inputs(subtrain), subtrain["y"], eval_set=(inputs(subvalid), subvalid["y"]),
                  early_stopping_rounds=60, use_best_model=True)
        test_prob = model.predict_proba(inputs(subtest))[:, 1] if len(subtest) else []
        return model, model.predict_proba(inputs(subvalid))[:, 1], test_prob

    if not per_label:
        model, predictions, test_predictions = fit(train, valid, test)
        return {"pooled": model}, predictions, test_predictions

    valid_predictions = np.empty(len(valid))
    test_predictions = np.empty(len(test))
    models = {}
    for label in LABELS:
        train_mask = train["label_type"] == label
        valid_mask = valid["label_type"] == label
        test_mask = test["label_type"] == label
        model, valid_predictions[valid_mask], test_predictions[test_mask] = fit(
            train[train_mask], valid[valid_mask], test[test_mask]
        )
        models[label] = model
    return models, valid_predictions, test_predictions


def write_output(output, name, valid, validation_scores, test, test_scores, sample, info):
    if not np.all(np.isfinite(test_scores) & (test_scores >= 0) & (test_scores <= 1)):
        raise ValueError("Invalid submission probabilities")
    validation = None
    if len(valid):
        valid[["index", "label_type", "y"]].assign(score=validation_scores).to_csv(
            output / "validation.csv", index=False
        )
        validation = metrics(valid, validation_scores)
    submission = sample[["task_id"]].merge(
        test[["task_id"]].assign(score=test_scores), on="task_id", validate="one_to_one"
    )
    submission.to_csv(output / "submission.csv", index=False)
    report = dict(model=name, validation=validation, **info)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["validation"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--model", choices=MODELS + ["all"], default="all")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=550)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--gnn-seed", type=int, default=420,
                        help="Initialization and batch order for the neighborhood GNNs")
    parser.add_argument("--fanouts", type=int, nargs=2, metavar=("FIRST", "SECOND"),
                        help="Training neighbor limits for the neighborhood GNNs")
    parser.add_argument("--dropout", type=float, default=0.25,
                        help="Dropout for GNN models")
    parser.add_argument("--learning-rate", type=float,
                        help="Initial learning rate for GNN models")
    parser.add_argument("--encoder-learning-rate", type=float,
                        help="Override the initial learning rate for the GraphConv node encoders")
    parser.add_argument("--adamw", action="store_true",
                        help="Use decoupled weight decay in the GraphConv optimizer")
    parser.add_argument("--weight-decay", type=float, default=5e-5,
                        help="GraphConv optimizer weight decay")
    parser.add_argument("--label-smoothing", type=float, default=0.001,
                        help="Label smoothing for the GraphConv classification loss")
    parser.add_argument("--mixup-weight", type=float, default=0,
                        help="Interpolate pairs of known training examples within each GraphConv label")
    parser.add_argument("--split-seed", type=int, default=402)
    parser.add_argument("--edge-flow", choices=["incoming", "outgoing", "both"],
                        default="incoming", help="Message direction for GraphConv")
    parser.add_argument("--rank-weight", type=float, default=0,
                        help="Weight of the pooled pairwise ranking loss for GraphConv")
    parser.add_argument("--rank-temperature", type=float, default=0,
                        help="Use a bounded sigmoid pairwise loss at this temperature when positive")
    parser.add_argument("--sam-radius", type=float, default=0,
                        help="Use sharpness-aware minimization with this perturbation radius")
    parser.add_argument("--shuffle-train", action="store_true",
                        help="Shuffle GraphConv training roots before each epoch")
    parser.add_argument("--root-edge-features", action="store_true",
                        help="Add summaries of incident edge attributes to GraphConv")
    parser.add_argument("--node-topology", action="store_true",
                        help="Append directed degree, reciprocity and neighbor type to node inputs")
    parser.add_argument("--edge-dropout", type=float, default=0,
                        help="Probability of dropping each training edge in GraphConv")
    parser.add_argument("--feature-dropout", type=float, default=0,
                        help="Drop the same input feature columns across each GraphConv training batch")
    parser.add_argument("--root-feature-mask", type=float, default=0,
                        help="Occasionally hide a training root's own features apart from its node type")
    parser.add_argument("--consistency-weight", type=float, default=0,
                        help="Regularize GraphConv with agreement between two training dropout masks")
    parser.add_argument("--compact-batches", action="store_true",
                        help="Evaluate GraphConv layers only at nodes needed by the next layer")
    parser.add_argument("--shared-aggregation", action="store_true",
                        help="Reuse message reductions across GraphConv aggregations")
    parser.add_argument("--sum-power", type=float, default=0.0,
                        help="Degree normalization exponent for the GraphConv sum channels")
    parser.add_argument("--spread-aggregation", action="store_true",
                        help="Use neighborhood standard deviation in place of the GraphConv sum")
    parser.add_argument("--pretrain-epochs", type=int, default=0,
                        help="Masked node feature reconstruction epochs before GraphConv training")
    parser.add_argument("--pretrain-samples", type=int, default=12_000,
                        help="Number of unlabeled roots to sample per pretraining epoch")
    parser.add_argument("--pretrain-objective", choices=["masked", "contrastive", "links", "core_links"],
                        default="masked",
                        help="Self-supervised objective when GraphConv pretraining is enabled")
    parser.add_argument("--root-skip", action="store_true",
                        help="Pass the root encoder directly to the GraphConv classifier")
    parser.add_argument("--positive-weight", type=float, default=1.0,
                        help="Weight of a positive example in the GraphConv classification loss")
    parser.add_argument("--width", type=int, choices=[128, 256, 384, 512], default=256,
                        help="GraphConv encoder width")
    parser.add_argument("--normalize-nodes", action="store_true",
                        help="Scale GraphConv input features separately for each node type")
    parser.add_argument("--piecewise-nodes", action="store_true",
                        help="Augment GraphConv inputs with piecewise-linear feature transforms")
    parser.add_argument("--batch-normalization", action="store_true",
                        help="Normalize the GraphConv hidden activations across the training batch")
    parser.add_argument("--shared-head", action="store_true",
                        help="Share the main GraphConv score across tasks with task-specific corrections")
    parser.add_argument("--shared-risk", action="store_true",
                        help="Use one GraphConv risk score with task-specific slopes and intercepts")
    parser.add_argument("--cross-readout", action="store_true",
                        help="Let pooled features modulate each other before the GraphConv heads")
    parser.add_argument("--cross-task-weight", type=float, default=0,
                        help="Use weak auxiliary supervision estimated from overlapping training labels")
    parser.add_argument("--activation", choices=["relu", "gelu", "prelu"], default="relu",
                        help="GraphConv hidden activation")
    parser.add_argument("--ema-decay", type=float, default=0,
                        help="Exponential parameter average decay for GraphConv")
    parser.add_argument("--schedule", choices=["multistep", "cosine"], default="multistep",
                        help="GraphConv learning rate schedule")
    parser.add_argument("--learn-edge-weights", action="store_true",
                        help="Learn GraphConv message weights from edge attributes")
    parser.add_argument("--edge-weight-amplitude", type=float, default=0.5,
                        help="Maximum deviation of the learned GraphConv edge weight from one")
    parser.add_argument("--weighted-mean", action="store_true",
                        help="Normalize the mean message by the sum of learned edge weights")
    parser.add_argument("--edge-values-in-messages", action="store_true",
                        help="Also encode edge attributes as additive GraphConv messages")
    parser.add_argument("--endpoint-weights", action="store_true",
                        help="Also condition GraphConv message weights on both endpoint embeddings")
    parser.add_argument("--task-attention", action="store_true",
                        help="Let each GraphConv label attend to a different mix of neighbors")
    parser.add_argument("--attention-root", action="store_true",
                        help="Include the root's own representation in task-conditioned GraphConv attention")
    parser.add_argument("--third-hop", action="store_true",
                        help="Include one more incoming hop through a residual GraphConv layer")
    parser.add_argument("--task-attention-from", type=Path,
                        help="Fit task attention while keeping the checkpoint's GraphConv weights fixed")
    parser.add_argument("--patience", type=int,
                        help="Stop GraphConv training after this many epochs without improvement")
    parser.add_argument("--propagate-labels", action="store_true",
                        help="Use out-of-fold graph label features in GraphConv")
    parser.add_argument("--graph-residual-head", action="store_true",
                        help="Fit an out-of-fold correction using propagated training errors")
    parser.add_argument("--residual-rank-weight", type=float, default=0,
                        help="Weight of the pooled pairwise ranking loss in the graph residual head")
    parser.add_argument("--residual-candidates", type=int, default=1,
                        help="Number of best training checkpoints to compare with the graph residual head")
    parser.add_argument("--recalibrate-from", type=Path,
                        help="Fit only the graph residual head on a compatible GraphConv checkpoint")
    parser.add_argument("--separate-directions", action="store_true",
                        help="Use independent incoming and outgoing GraphConv channels in each layer")
    parser.add_argument("--split-edge-feature", choices=["edge_feature_1", "edge_feature_2"],
                        help="Use separate GraphConv channels for the two values of a binary edge feature")
    parser.add_argument("--split-neighbor-types", action="store_true",
                        help="Use separate GraphConv channels for the two types of neighbors")
    parser.add_argument("--pseudo-from", type=Path,
                        help="Fine-tune a GraphConv checkpoint using confident unlabeled examples")
    parser.add_argument("--pseudo-from-test", action="store_true",
                        help="Use confident pseudo-labels for requested test pairs instead of other unlabeled nodes")
    parser.add_argument("--refit", action="store_true",
                        help="Fit the selected GNN on all labels for the specified number of epochs")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.iterations) < 1:
        parser.error("epochs, batch-size, threads and iterations must be positive")
    if args.fanouts and min(args.fanouts) < 1:
        parser.error("fanouts must be positive")
    if not 0 <= args.dropout < 1:
        parser.error("dropout must be in [0, 1)")
    if not 0 <= args.rank_weight < 1:
        parser.error("rank weight must be in [0, 1)")
    if not 0 <= args.residual_rank_weight < 1:
        parser.error("residual rank weight must be in [0, 1)")
    if args.residual_rank_weight and not args.graph_residual_head:
        parser.error("residual rank weight requires the graph residual head")
    if args.residual_candidates < 1:
        parser.error("there must be at least one residual checkpoint candidate")
    if args.residual_candidates != 1 and not args.graph_residual_head:
        parser.error("residual checkpoint comparison requires the graph residual head")
    if args.recalibrate_from and (
        not args.graph_residual_head or args.refit or args.pseudo_from
        or args.task_attention_from or args.pretrain_epochs
    ):
        parser.error("recalibration requires a fixed GraphConv and only fits the graph residual head")
    if not np.isfinite(args.rank_temperature) or args.rank_temperature < 0:
        parser.error("rank temperature must be finite and nonnegative")
    if args.rank_temperature and not args.rank_weight:
        parser.error("rank temperature requires a positive rank weight")
    if not np.isfinite(args.sam_radius) or args.sam_radius < 0:
        parser.error("SAM radius must be finite and nonnegative")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight decay must be finite and nonnegative")
    if not 0 <= args.label_smoothing < 1:
        parser.error("label smoothing must be in [0, 1)")
    if not 0 <= args.mixup_weight < 1:
        parser.error("mixup weight must be in [0, 1)")
    if not 0 <= args.cross_task_weight < 1:
        parser.error("cross-task weight must be in [0, 1)")
    if not 0 <= args.sum_power <= 1:
        parser.error("sum power must be in [0, 1]")
    if args.spread_aggregation and (not args.shared_aggregation or args.sum_power):
        parser.error("spread aggregation requires shared aggregation and replaces the sum")
    if not 0 <= args.edge_dropout < 1:
        parser.error("edge dropout must be in [0, 1)")
    if not 0 <= args.feature_dropout < 1:
        parser.error("feature dropout must be in [0, 1)")
    if not 0 <= args.root_feature_mask < 1:
        parser.error("root feature mask must be in [0, 1)")
    if not np.isfinite(args.consistency_weight) or args.consistency_weight < 0:
        parser.error("consistency weight must be finite and nonnegative")
    if args.pretrain_epochs < 0 or args.pretrain_samples < 1:
        parser.error("pretraining epochs must be nonnegative and pretraining samples positive")
    if not np.isfinite(args.positive_weight) or args.positive_weight <= 0:
        parser.error("positive weight must be finite and positive")
    if not 0 <= args.ema_decay < 1:
        parser.error("EMA decay must be in [0, 1)")
    if args.patience is not None and args.patience < 1:
        parser.error("patience must be positive")
    if (args.separate_directions or args.split_edge_feature) and args.edge_flow != "incoming":
        parser.error("separate edge channels use the original graph direction")
    if sum(bool(setting) for setting in (args.separate_directions, args.split_edge_feature,
                                         args.split_neighbor_types)) > 1:
        parser.error("choose one way to split GraphConv messages into two groups")
    if args.shared_risk and (args.shared_head or args.pseudo_from):
        parser.error("shared risk uses its own classifier and cannot load a pseudo-labeling teacher")
    if args.edge_values_in_messages and not args.learn_edge_weights:
        parser.error("edge messages require edge attributes loaded by --learn-edge-weights")
    if not 0 < args.edge_weight_amplitude < 1:
        parser.error("edge weight amplitude must be in (0, 1)")
    if (args.edge_weight_amplitude != .5 or args.weighted_mean) and not (
        args.learn_edge_weights or args.endpoint_weights
    ):
        parser.error("edge weight options require learned message weights")
    if args.pseudo_from and (args.root_edge_features or args.propagate_labels or args.pretrain_epochs):
        parser.error("pseudo-labeling uses the teacher without root-only features or extra pretraining")
    if args.pseudo_from_test and args.pseudo_from is None:
        parser.error("test pseudo-labels require a teacher checkpoint")
    if args.task_attention_from and (not args.task_attention or args.pseudo_from or args.pretrain_epochs):
        parser.error("a fixed GraphConv checkpoint requires task attention without extra pretraining")
    if args.attention_root and not args.task_attention:
        parser.error("root attention requires --task-attention")
    if args.refit and args.model not in GRAPH_MODELS:
        parser.error("refit requires one GNN model")
    if args.model != "graphconv" and (
        args.rank_weight or args.edge_flow != "incoming" or args.root_edge_features
        or args.edge_dropout or args.compact_batches or args.pretrain_epochs or args.root_skip
        or args.positive_weight != 1.0 or args.width != 256 or args.normalize_nodes or args.piecewise_nodes
        or args.ema_decay or args.schedule != "multistep"
        or args.learn_edge_weights or args.patience is not None
        or args.propagate_labels
        or args.separate_directions or args.pretrain_objective != "masked" or args.activation != "relu"
        or args.pseudo_from is not None or args.shared_aggregation or args.sum_power
        or args.endpoint_weights or args.batch_normalization or args.shared_head
        or args.spread_aggregation or args.node_topology or args.split_edge_feature
        or args.split_neighbor_types
        or args.rank_temperature or args.sam_radius or args.encoder_learning_rate is not None
        or args.shuffle_train or args.shared_risk or args.graph_residual_head or args.cross_readout
        or args.cross_task_weight or args.feature_dropout or args.edge_values_in_messages
        or args.consistency_weight or args.edge_weight_amplitude != .5 or args.weighted_mean
        or args.root_feature_mask
        or args.task_attention or args.third_hop
        or args.adamw or args.weight_decay != 5e-5 or args.label_smoothing != .001 or args.mixup_weight
    ):
        parser.error("the additional GraphConv options require --model graphconv")
    if args.learning_rate is not None and (
        not np.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("learning rate must be finite and positive")
    if args.encoder_learning_rate is not None and (
        not np.isfinite(args.encoder_learning_rate) or args.encoder_learning_rate <= 0
    ):
        parser.error("encoder learning rate must be finite and positive")

    ids, columns, x = load_nodes(args.data)
    train, test, sample = load_tasks(args.data, ids)
    labels = train.pivot(index="row", columns="label_type", values="y").reindex(columns=LABELS)
    official_order = np.argsort(ids.to_numpy()[labels.index])
    labeled = labels.index.to_numpy()[official_order]
    train_nodes, valid_nodes = train_test_split(
        labeled, test_size=0.2, random_state=args.split_seed, stratify=labels.max(axis=1).loc[labeled]
    )
    if args.refit:
        train_nodes = np.r_[train_nodes, valid_nodes]
        valid_nodes = valid_nodes[:0]
    fit_train = train[train["row"].isin(train_nodes)]
    valid = train[train["row"].isin(valid_nodes)]
    test_nodes = test["row"].unique()
    requested = np.union1d(labeled, test_nodes)
    print(
        f"nodes={len(x):,} train_nodes={len(train_nodes):,} "
        f"validation_nodes={len(valid_nodes):,} test_nodes={len(test_nodes):,} "
        f"train_test_overlap={np.intersect1d(labeled, test_nodes).size:,}", flush=True
    )
    if not fit_train.groupby("label_type")["y"].nunique().reindex(LABELS).eq(2).all():
        raise ValueError("The training split must contain both classes for each task")
    if len(valid) and not valid.groupby("label_type")["y"].nunique().reindex(LABELS).eq(2).all():
        raise ValueError("The validation split must contain both classes for each task")

    for name in (MODELS if args.model == "all" else [args.model]):
        started = perf_counter()
        output = args.output / name
        if args.refit and (output / "validation.csv").exists():
            parser.error("choose a separate --output for the full-data refit")
        output.mkdir(parents=True, exist_ok=True)
        print(f"Running {name}", flush=True)

        if name in GRAPH_MODELS:
            import torch

            parquet, source, target = load_edges(args.data, ids)
            valid_rows = pd.Index(valid_nodes).get_indexer(valid["row"])
            test_rows = pd.Index(test_nodes).get_indexer(test["row"])
            valid_tasks = valid["task"].to_numpy()
            targets = labels.fillna(-100).to_numpy(dtype=np.int64)

            def score_validation(scores):
                return metrics(valid, scores[valid_rows, valid_tasks])

            settings = (args.epochs, args.batch_size, args.threads, args.device)
            if name == "graphconv":
                from graphconv import train_baseline

                if args.node_topology:
                    x = add_node_topology(x, source, target)
                edge_features = None
                if args.root_edge_features:
                    edge_features = edge_features_at_nodes(
                        parquet, source, target, len(x), requested
                    )
                if args.propagate_labels:
                    from label_propagation import label_propagation_features

                    propagated = label_propagation_features(
                        source, target, len(x), requested, train_nodes,
                        targets[np.searchsorted(labels.index.to_numpy(), train_nodes)],
                    )
                    edge_features = (
                        propagated if edge_features is None
                        else np.concatenate((edge_features, propagated), axis=1)
                    )
                attributes = None
                if args.learn_edge_weights:
                    edge_columns = [
                        column for column in parquet.schema_arrow.names
                        if column.startswith("edge_feature_")
                    ]
                    attributes = read_numeric(parquet, edge_columns)
                directions = None
                if args.separate_directions:
                    reverse = source != target
                    directions = np.r_[np.zeros(len(source), dtype=bool), np.ones(reverse.sum(), dtype=bool)]
                    if attributes is not None:
                        attributes = np.concatenate((attributes, attributes[reverse]))
                    source, target = np.r_[source, target[reverse]], np.r_[target, source[reverse]]
                elif args.split_edge_feature:
                    flags = read_numeric(parquet, [args.split_edge_feature]).ravel()
                    if not np.isin(flags, (0, 1)).all():
                        raise ValueError(f"{args.split_edge_feature} must be binary")
                    directions = flags.astype(bool)
                else:
                    source, target, attributes = graph_directions(
                        source, target, len(x), args.edge_flow, attributes
                    )
                    if args.split_neighbor_types:
                        directions = x[source, 0].astype(bool)
                pseudo_mask = None
                if args.pseudo_from_test:
                    pseudo_mask = np.zeros((len(test_nodes), len(LABELS)), dtype=bool)
                    pseudo_mask[test_rows, test["task"].to_numpy()] = True
                model, validation_grid, test_grid, info = train_baseline(
                    x, source, target, train_nodes, valid_nodes, test_nodes,
                    targets, score_validation, *settings,
                    dropout=args.dropout, learning_rate=args.learning_rate or 0.01,
                    rank_weight=args.rank_weight, edge_features=edge_features,
                    edge_dropout=args.edge_dropout, compact_batches=args.compact_batches,
                    pretrain_epochs=args.pretrain_epochs, pretrain_samples=args.pretrain_samples,
                    pretrain_objective=args.pretrain_objective,
                    root_skip=args.root_skip, positive_weight=args.positive_weight,
                    width=args.width, normalize_nodes=args.normalize_nodes,
                    ema_decay=args.ema_decay, schedule=args.schedule,
                    edge_attributes=attributes, patience=args.patience,
                    edge_directions=directions,
                    activation=args.activation,
                    pseudo_from=args.pseudo_from,
                    shared_aggregation=args.shared_aggregation,
                    sum_power=args.sum_power,
                    endpoint_weights=args.endpoint_weights,
                    batch_normalization=args.batch_normalization,
                    shared_head=args.shared_head,
                    spread_aggregation=args.spread_aggregation,
                    sam_radius=args.sam_radius,
                    rank_temperature=args.rank_temperature,
                    encoder_learning_rate=args.encoder_learning_rate,
                    shuffle_train=args.shuffle_train,
                    shared_risk=args.shared_risk,
                    residual_head=args.graph_residual_head,
                    cross_readout=args.cross_readout,
                    cross_task_weight=args.cross_task_weight,
                    feature_dropout=args.feature_dropout,
                    residual_rank_weight=args.residual_rank_weight,
                    edge_values_in_messages=args.edge_values_in_messages,
                    consistency_weight=args.consistency_weight,
                    edge_weight_amplitude=args.edge_weight_amplitude,
                    weighted_mean=args.weighted_mean,
                    pseudo_test_mask=pseudo_mask,
                    task_attention=args.task_attention,
                    task_attention_from=args.task_attention_from,
                    residual_candidates=args.residual_candidates,
                    third_hop=args.third_hop,
                    recalibrate_from=args.recalibrate_from,
                    adamw=args.adamw,
                    weight_decay=args.weight_decay,
                    label_smoothing=args.label_smoothing,
                    mixup_weight=args.mixup_weight,
                    root_feature_mask=args.root_feature_mask,
                    attention_root=args.attention_root,
                    piecewise_nodes=args.piecewise_nodes,
                )
                info["edge_flow"] = args.edge_flow
                info["node_topology"] = args.node_topology
                info["separate_directions"] = args.separate_directions
                info["split_edge_feature"] = args.split_edge_feature
                info["split_neighbor_types"] = args.split_neighbor_types
                info["root_edge_features"] = args.root_edge_features
                info["propagate_labels"] = args.propagate_labels
            else:
                from gnn_experiments import train_neighborhood_model

                model, validation_grid, test_grid, info = train_neighborhood_model(
                    x, source, target, parquet, train_nodes, valid_nodes, test_nodes,
                    targets, score_validation, *settings, kind=name,
                    fanouts=args.fanouts or (None, None), seed=args.gnn_seed, dropout=args.dropout,
                    learning_rate=args.learning_rate or 0.003,
                )
            validation_scores = validation_grid[valid_rows, valid_tasks]
            test_scores = test_grid[test_rows, test["task"].to_numpy()]
            torch.save(model.state_dict(), output / "model.pt")
        else:
            if name == "catboost_graph":
                parquet, source, target = load_edges(args.data, ids)
                values = graph_features(x, columns, requested, parquet, source, target)
            else:
                values = pd.DataFrame(x[requested], index=requested, columns=columns)
                values = values.replace([np.inf, -np.inf], np.nan)
            variants = {}
            for variant in ("pooled", "per_label"):
                variants[variant] = catboost_fit(
                    values, fit_train, valid, test, args.threads, args.iterations,
                    per_label=(variant == "per_label"),
                )
                print(variant, metrics(valid, variants[variant][1]), flush=True)
            comparison = {variant: metrics(valid, result[1]) for variant, result in variants.items()}
            best_variant = max(comparison, key=lambda variant: comparison[variant]["pooled"])
            models, validation_scores, test_scores = variants[best_variant]
            for label, model in models.items():
                model.save_model(output / f"{label}.cbm")
            info = {"variant": best_variant, "variants": comparison,
                    "iterations": {label: model.tree_count_ for label, model in models.items()}}
        write_output(
            output, name, valid, validation_scores, test, test_scores, sample,
            dict(info, split_seed=args.split_seed, train_nodes=len(train_nodes),
                 elapsed_seconds=round(perf_counter() - started, 1)),
        )


if __name__ == "__main__":
    main()
