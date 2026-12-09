"""Train and evaluate UI-OSSM on fixed multi-omics train/test splits."""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from data_loader import (
    feature_counts,
    load_raw_train_test,
    normalize_from_training,
)
from mask_strategy import legacy_random_availability
from ui_ossm import UncertaintyInterpolatedOmicsSSM


MASK_CONFIGS = [
    "All",
    "mRNA+DNAm",
    "mRNA+miRNA",
    "DNAm+miRNA",
    "mRNA",
    "DNAm",
    "miRNA",
]

MASK_PATTERNS = {
    "All": [True, True, True],
    "mRNA+DNAm": [True, True, False],
    "mRNA+miRNA": [True, False, True],
    "DNAm+miRNA": [False, True, True],
    "mRNA": [True, False, False],
    "DNAm": [False, True, False],
    "miRNA": [False, False, True],
}

TWO_OMICS_MASK_CONFIGS = ["All", "mRNA", "DNAm"]

TWO_OMICS_MASK_PATTERNS = {
    "All": [True, True],
    "mRNA": [True, False],
    "DNAm": [False, True],
}


def configure_omics_names(n_omics, omics_names):
    global MASK_CONFIGS
    global MASK_PATTERNS
    global TWO_OMICS_MASK_CONFIGS
    global TWO_OMICS_MASK_PATTERNS

    names = list(omics_names)
    if len(names) != n_omics:
        raise ValueError(
            f"Expected {n_omics} omics names, got {len(names)}"
        )
    if len(set(names)) != len(names):
        raise ValueError("Omics names must be unique")
    if any(name in {"All", "Mixed"} or "+" in name for name in names):
        raise ValueError(
            "Omics names cannot be All/Mixed or contain '+'"
        )

    if n_omics == 3:
        first, second, third = names
        MASK_CONFIGS = [
            "All",
            f"{first}+{second}",
            f"{first}+{third}",
            f"{second}+{third}",
            first,
            second,
            third,
        ]
        patterns = [
            [True, True, True],
            [True, True, False],
            [True, False, True],
            [False, True, True],
            [True, False, False],
            [False, True, False],
            [False, False, True],
        ]
        MASK_PATTERNS = dict(zip(MASK_CONFIGS, patterns))
    elif n_omics == 2:
        first, second = names
        TWO_OMICS_MASK_CONFIGS = ["All", first, second]
        patterns = [
            [True, True],
            [True, False],
            [False, True],
        ]
        TWO_OMICS_MASK_PATTERNS = dict(
            zip(TWO_OMICS_MASK_CONFIGS, patterns)
        )
    else:
        raise ValueError(
            "Mixed-mask training supports exactly two or three omics types"
        )


def mask_schema(n_omics):
    if n_omics == 3:
        return MASK_CONFIGS, MASK_PATTERNS
    if n_omics == 2:
        return TWO_OMICS_MASK_CONFIGS, TWO_OMICS_MASK_PATTERNS
    raise ValueError(
        "Mixed-mask training supports exactly two or three omics types"
    )


class AverageMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    @property
    def average(self):
        return self.total / self.count if self.count else 0.0

    def update(self, value, count):
        self.total += float(value) * count
        self.count += count


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_availability(
    batch_size,
    config,
    device,
    probabilities=None,
    n_omics=3,
    generator=None,
):
    mask_configs, mask_patterns = mask_schema(n_omics)
    if config == "mixed":
        patterns = torch.tensor(
            [mask_patterns[name] for name in mask_configs],
            dtype=torch.bool,
            device=device,
        )
        weights = torch.tensor(
            probabilities
            or (
                [0.25, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10]
                if n_omics == 3
                else [0.50, 0.25, 0.25]
            ),
            dtype=torch.float32,
            device=device,
        )
        sampling_weights = weights.cpu() if generator is not None else weights
        sampled = torch.multinomial(
            sampling_weights, batch_size, replacement=True, generator=generator,
        ).to(device)
        return patterns[sampled]
    pattern = torch.tensor(
        mask_patterns[config], dtype=torch.bool, device=device
    )
    return pattern.view(1, -1).expand(batch_size, -1).clone()


def fixed_mixed_availability(
    num_samples,
    probabilities,
    seed,
    n_omics=3,
):
    mask_configs, mask_patterns = mask_schema(n_omics)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    expected_counts = probabilities * num_samples
    counts = np.floor(expected_counts).astype(np.int64)
    remaining = num_samples - int(counts.sum())
    if remaining:
        remainder_order = np.argsort(
            -(expected_counts - counts), kind="stable"
        )
        counts[remainder_order[:remaining]] += 1

    assignments = np.concatenate(
        [
            np.full(count, pattern_id, dtype=np.int64)
            for pattern_id, count in enumerate(counts)
        ]
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(assignments)
    patterns = np.asarray(
        [mask_patterns[name] for name in mask_configs],
        dtype=np.bool_,
    )
    return patterns[assignments], counts


def sample_feature_permutations(feat_counts, device, generator=None):
    return [
        torch.randperm(count, device="cpu" if generator is not None else device,
                       generator=generator).to(device)
        for count in feat_counts
    ]


def symmetric_prediction_kl(first_logits, second_logits):
    first_log_probabilities = torch.log_softmax(
        first_logits.float(), dim=-1
    )
    second_log_probabilities = torch.log_softmax(
        second_logits.float(), dim=-1
    )
    first_probabilities = first_log_probabilities.exp()
    second_probabilities = second_log_probabilities.exp()
    first_to_second = torch.nn.functional.kl_div(
        first_log_probabilities,
        second_probabilities,
        reduction="batchmean",
    )
    second_to_first = torch.nn.functional.kl_div(
        second_log_probabilities,
        first_probabilities,
        reduction="batchmean",
    )
    return 0.5 * (first_to_second + second_to_first)


def missing_imputation_consistency(
    first_completed,
    second_completed,
    availability,
    target_availability=None,
):
    loss = first_completed[0].new_zeros(())
    missing_modalities = 0
    for omics_id, (first, second) in enumerate(
        zip(first_completed, second_completed)
    ):
        missing_samples = ~availability[:, omics_id]
        if target_availability is not None:
            missing_samples = (
                missing_samples & target_availability[:, omics_id]
            )
        if not missing_samples.any():
            continue
        loss = loss + torch.nn.functional.mse_loss(
            first[missing_samples],
            second[missing_samples],
        )
        missing_modalities += 1
    if missing_modalities:
        loss = loss / missing_modalities
    return loss


def numpy_batch(omics_list, labels, indices, device):
    omics = [
        torch.from_numpy(matrix[indices, :, None]).to(device)
        for matrix in omics_list
    ]
    targets = torch.from_numpy(labels[indices]).to(device)
    return omics, targets


def safe_auc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return None
    if scores.shape[1] == 2:
        try:
            return float(roc_auc_score(labels, scores[:, 1]))
        except ValueError:
            return None

    auc_values = []
    class_weights = []
    for class_id in range(scores.shape[1]):
        binary_labels = labels == class_id
        positive_count = int(binary_labels.sum())
        if positive_count == 0 or positive_count == len(labels):
            continue
        auc_values.append(
            roc_auc_score(binary_labels, scores[:, class_id])
        )
        class_weights.append(positive_count)
    if not auc_values:
        return None
    return float(np.average(auc_values, weights=class_weights))


def classification_metrics(labels, predicted_labels, prediction_scores):
    labels = np.asarray(labels)
    predicted_labels = np.asarray(predicted_labels)
    prediction_scores = np.asarray(prediction_scores)
    if len(labels) == 0:
        return {
            "acc": None,
            "f1_weighted": None,
            "f1_macro": None,
            "auc": None,
            "imputation_rmse": None,
            "imputation_mae": None,
            "uncertainty_error_corr": None,
            "mean_reliability": None,
            "sample_count": 0,
        }
    return {
        "acc": float(accuracy_score(labels, predicted_labels)),
        "f1_weighted": float(
            f1_score(
                labels,
                predicted_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                labels,
                predicted_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "auc": safe_auc(labels, prediction_scores),
        "imputation_rmse": None,
        "imputation_mae": None,
        "uncertainty_error_corr": None,
        "mean_reliability": None,
        "sample_count": int(len(labels)),
    }


def uncertainty_correlation(variances, squared_errors):
    if len(variances) < 2:
        return None
    variance_array = np.concatenate(variances)
    error_array = np.concatenate(squared_errors)
    if np.std(variance_array) < 1e-12 or np.std(error_array) < 1e-12:
        return None
    return float(np.corrcoef(variance_array, error_array)[0, 1])


@torch.no_grad()
def evaluate(
    model,
    omics_list,
    labels,
    batch_size,
    mask_config,
    device,
    include_imputation_diagnostics=True,
    feature_permutations=None,
    fixed_availability=None,
    return_predictions=False,
):
    model.eval()
    true_labels = []
    predicted_labels = []
    prediction_scores = []
    squared_errors = []
    absolute_errors = []
    variances = []
    reliabilities = []

    for start in range(0, len(labels), batch_size):
        end = min(start + batch_size, len(labels))
        indices = np.arange(start, end)
        omics, targets = numpy_batch(
            omics_list, labels, indices, device
        )
        if fixed_availability is None:
            availability = build_availability(
                end - start,
                mask_config,
                device,
                n_omics=model.n_omics,
            )
        else:
            availability = torch.as_tensor(
                fixed_availability[start:end],
                dtype=torch.bool,
                device=device,
            )
        logits, completed, diagnostics, _ = model(
            omics,
            availability,
            feature_permutations=feature_permutations,
        )

        true_labels.extend(targets.cpu().numpy())
        predicted_labels.extend(logits.argmax(dim=-1).cpu().numpy())
        prediction_scores.extend(logits.softmax(dim=-1).cpu().numpy())

        if not include_imputation_diagnostics:
            continue

        for omics_id in range(model.n_omics):
            missing = ~availability[:, omics_id]
            if not missing.any():
                continue
            prediction = completed[omics_id][missing]
            target = omics[omics_id][missing]
            error = prediction - target
            variance = torch.exp(
                diagnostics["log_variances"][omics_id][missing]
            )
            reliability = diagnostics["reliabilities"][omics_id][missing]

            squared_errors.append(
                error.pow(2).flatten().cpu().numpy()
            )
            absolute_errors.append(
                error.abs().flatten().cpu().numpy()
            )
            variances.append(variance.flatten().cpu().numpy())
            reliabilities.append(
                reliability.flatten().cpu().numpy()
            )

    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)
    prediction_scores = np.asarray(prediction_scores)
    metrics = classification_metrics(
        true_labels,
        predicted_labels,
        prediction_scores,
    )
    if squared_errors:
        all_squared_errors = np.concatenate(squared_errors)
        all_absolute_errors = np.concatenate(absolute_errors)
        all_reliabilities = np.concatenate(reliabilities)
        metrics.update(
            {
                "imputation_rmse": float(
                    np.sqrt(all_squared_errors.mean())
                ),
                "imputation_mae": float(all_absolute_errors.mean()),
                "uncertainty_error_corr": uncertainty_correlation(
                    variances, squared_errors
                ),
                "mean_reliability": float(all_reliabilities.mean()),
            }
        )
    if return_predictions:
        return (
            metrics,
            true_labels,
            predicted_labels,
            prediction_scores,
        )
    return metrics


def grouped_mixed_results(
    mixed_metrics,
    true_labels,
    predicted_labels,
    prediction_scores,
    fixed_availability,
):
    results = {"Mixed": mixed_metrics}
    fixed_availability = np.asarray(fixed_availability, dtype=np.bool_)
    mask_configs, mask_patterns = mask_schema(fixed_availability.shape[1])
    for config in mask_configs:
        pattern = np.asarray(mask_patterns[config], dtype=np.bool_)
        selected = np.all(fixed_availability == pattern, axis=1)
        results[config] = classification_metrics(
            true_labels[selected],
            predicted_labels[selected],
            prediction_scores[selected],
        )
    return results


def train_epoch(
    model,
    omics_list,
    labels,
    batch_size,
    optimizer,
    device,
    lambda_impute,
    lambda_uncertainty,
    lambda_permutation,
    lambda_permutation_impute,
    permutation_mode,
    mask_strategy,
    mask_probabilities,
    use_amp,
    scaler,
    observed_availability=None,
    classification_weight=1.0,
    data_seed=None,
):
    model.train()
    if data_seed is None:
        indices = np.random.permutation(len(labels))
        data_generator = None
    else:
        if mask_strategy != "probabilistic":
            raise ValueError("Independent data RNG requires probabilistic masks")
        indices = np.random.default_rng(data_seed).permutation(len(labels))
        data_generator = torch.Generator(device="cpu").manual_seed(data_seed)
    total_meter = AverageMeter()
    classification_meter = AverageMeter()
    imputation_meter = AverageMeter()
    uncertainty_meter = AverageMeter()
    permutation_meter = AverageMeter()
    correct_predictions = 0
    prediction_count = 0

    for start in range(0, len(labels), batch_size):
        batch_indices = indices[start : start + batch_size]
        omics, targets = numpy_batch(
            omics_list, labels, batch_indices, device
        )
        if mask_strategy == "legacy_random":
            availability = legacy_random_availability(
                len(batch_indices),
                model.n_omics,
                device,
            )
        else:
            availability = build_availability(
                len(batch_indices),
                "mixed",
                device,
                mask_probabilities,
                n_omics=model.n_omics,
                generator=data_generator,
            )
        target_availability = None
        if observed_availability is not None:
            target_availability = torch.as_tensor(
                observed_availability[batch_indices],
                dtype=torch.bool,
                device=device,
            )
            availability = availability & target_availability
            empty_samples = ~availability.any(dim=1)
            if empty_samples.any():
                availability[empty_samples] = target_availability[
                    empty_samples
                ]
        optimizer.zero_grad(set_to_none=True)

        amp_enabled = use_amp and device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            if permutation_mode == "none":
                permutations = None
            else:
                permutations = sample_feature_permutations(
                    model.feat_counts, device, data_generator
                )
            logits, completed, _, losses = model(
                omics,
                availability,
                targets,
                feature_permutations=permutations,
                target_availability=target_availability,
            )
            permutation_loss = logits.new_zeros(())

            if permutation_mode == "consistency":
                second_permutations = sample_feature_permutations(
                    model.feat_counts, device, data_generator
                )
                (
                    second_logits,
                    second_completed,
                    _,
                    second_losses,
                ) = model(
                    omics,
                    availability,
                    targets,
                    feature_permutations=second_permutations,
                    target_availability=target_availability,
                )
                classification_loss = 0.5 * (
                    losses["classify"]
                    + second_losses["classify"]
                )
                imputation_loss = 0.5 * (
                    losses["impute"] + second_losses["impute"]
                )
                uncertainty_loss = 0.5 * (
                    losses["uncertainty"]
                    + second_losses["uncertainty"]
                )
                permutation_loss = (
                    symmetric_prediction_kl(logits, second_logits)
                    + lambda_permutation_impute
                    * missing_imputation_consistency(
                        completed,
                        second_completed,
                        availability,
                        target_availability,
                    )
                )
                accuracy_logits = 0.5 * (logits + second_logits)
            else:
                classification_loss = losses["classify"]
                imputation_loss = losses["impute"]
                uncertainty_loss = losses["uncertainty"]
                accuracy_logits = logits

            total_loss = (
                classification_weight * classification_loss
                + lambda_impute * imputation_loss
                + lambda_uncertainty * uncertainty_loss
                + lambda_permutation * permutation_loss
            )

        if scaler is not None:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        count = len(batch_indices)
        total_meter.update(total_loss.item(), count)
        classification_meter.update(classification_loss.item(), count)
        imputation_meter.update(imputation_loss.item(), count)
        uncertainty_meter.update(uncertainty_loss.item(), count)
        permutation_meter.update(permutation_loss.item(), count)
        correct_predictions += (
            accuracy_logits.detach().argmax(dim=1) == targets
        ).sum().item()
        prediction_count += count

    return {
        "loss": total_meter.average,
        "classify": classification_meter.average,
        "impute": imputation_meter.average,
        "uncertainty": uncertainty_meter.average,
        "permutation": permutation_meter.average,
        "acc": correct_predictions / prediction_count,
    }


def selection_score(
    model,
    omics_list,
    labels,
    batch_size,
    device,
    metric,
    mixed_availability=None,
):
    if metric == "mixed_imputation_rmse":
        if mixed_availability is None:
            raise ValueError("mixed_imputation_rmse requires fixed mixed availability")
        measured = evaluate(
            model,
            omics_list,
            labels,
            batch_size,
            "mixed",
            device,
            include_imputation_diagnostics=True,
            fixed_availability=mixed_availability,
        )["imputation_rmse"]
        if measured is None:
            raise ValueError("No hidden targets available for imputation selection")
        return -measured
    if metric == "mixed_acc":
        if mixed_availability is None:
            raise ValueError(
                "mixed_acc requires a fixed mixed availability matrix"
            )
        return evaluate(
            model,
            omics_list,
            labels,
            batch_size,
            "mixed",
            device,
            include_imputation_diagnostics=False,
            fixed_availability=mixed_availability,
        )["acc"]
    if metric == "all_acc":
        return evaluate(
            model,
            omics_list,
            labels,
            batch_size,
            "All",
            device,
            include_imputation_diagnostics=False,
        )["acc"]
    mask_configs, _ = mask_schema(model.n_omics)
    scores = [
        evaluate(
            model,
            omics_list,
            labels,
            batch_size,
            config,
            device,
            include_imputation_diagnostics=False,
        )["acc"]
        for config in mask_configs
    ]
    return float(np.mean(scores))


def save_normalization(path, statistics):
    arrays = {}
    for omics_id, item in enumerate(statistics):
        arrays[f"minimum_{omics_id}"] = item["minimum"]
        arrays[f"scale_{omics_id}"] = item["scale"]
    np.savez(path, **arrays)


def model_configuration(args, counts, n_subtypes):
    return {
        "n_omics": args.n_omics,
        "feat_counts": counts,
        "d_model": args.d_model,
        "context_layers": args.context_layers,
        "refinement_layers": args.refinement_layers,
        "n_subtypes": n_subtypes,
        "d_state": args.d_state,
        "dropout": args.dropout,
        "cls_arch": args.cls_arch,
        "reliability_temperature": args.reliability_temperature,
        "minimum_reliability": args.minimum_reliability,
        "detach_reliability": not args.reliability_grad,
        "interpolation_mode": args.interpolation_mode,
        "omics_switch": not args.shared_ssm,
        "boundary_gate": not args.disable_boundary_gate,
        "missing_token_mode": args.missing_token_mode,
        "use_refinement": not args.disable_refinement,
        "classification_fusion": args.classification_fusion,
        "scan_order": args.scan_order,
        "uncertainty_target": args.uncertainty_target,
        "cross_omics_context": args.cross_omics_context,
        "disable_refinement_ssm_interpolation": getattr(
            args, "disable_refinement_ssm_interpolation", False
        ),
        "backbone": getattr(args, "backbone", "ssm"),
        "backbone_ffn_dim": getattr(args, "backbone_ffn_dim", 128),
        "mixer_token_dim": getattr(args, "mixer_token_dim", 8),
        "attention_heads": getattr(args, "attention_heads", 4),
    }


def run_seed(
    args,
    raw_train_omics,
    raw_train_labels,
    raw_test_omics,
    raw_test_labels,
    raw_train_availability,
    raw_test_availability,
    n_subtypes,
    device,
    seed,
    seed_dir,
):
    set_seed(seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    mask_configs, _ = mask_schema(args.n_omics)

    if args.select_on_test:
        fit_raw = raw_train_omics
        fit_labels = raw_train_labels
        fit_availability = raw_train_availability
        validation_labels = np.empty(0, dtype=raw_train_labels.dtype)
        validation_availability = None
        fit_omics, normalized_splits, statistics = (
            normalize_from_training(
                fit_raw,
                raw_test_omics,
                train_availability=fit_availability,
                other_availabilities=[raw_test_availability],
            )
        )
        test_omics = normalized_splits[0]
        validation_omics = None
    else:
        all_indices = np.arange(len(raw_train_labels))
        stratification = raw_train_labels
        if args.use_dataset_availability:
            availability_patterns = np.asarray(
                [
                    "".join(row.astype(np.int64).astype(str))
                    for row in raw_train_availability
                ]
            )
            joint_stratification = np.asarray(
                [
                    f"{label}_{pattern}"
                    for label, pattern in zip(
                        raw_train_labels, availability_patterns
                    )
                ]
            )
            _, stratum_counts = np.unique(
                joint_stratification, return_counts=True
            )
            if stratum_counts.min() >= 2:
                stratification = joint_stratification
        train_indices, validation_indices = train_test_split(
            all_indices,
            test_size=args.val_ratio,
            stratify=stratification,
            random_state=seed,
        )
        fit_raw = [
            matrix[train_indices] for matrix in raw_train_omics
        ]
        validation_raw = [
            matrix[validation_indices] for matrix in raw_train_omics
        ]
        fit_labels = raw_train_labels[train_indices]
        validation_labels = raw_train_labels[validation_indices]
        fit_availability = raw_train_availability[train_indices]
        validation_availability = raw_train_availability[
            validation_indices
        ]
        fit_omics, normalized_splits, statistics = (
            normalize_from_training(
                fit_raw,
                validation_raw,
                raw_test_omics,
                train_availability=fit_availability,
                other_availabilities=[
                    validation_availability,
                    raw_test_availability,
                ],
            )
        )
        validation_omics, test_omics = normalized_splits
    save_normalization(seed_dir / "normalization.npz", statistics)

    test_mixed_availability = None
    validation_mixed_availability = None
    test_mask_counts = None
    if args.test_protocol == "mixed_once":
        if args.use_dataset_availability:
            test_mixed_availability = raw_test_availability.copy()
            _, mask_patterns = mask_schema(args.n_omics)
            test_mask_counts = np.asarray(
                [
                    np.all(
                        test_mixed_availability
                        == np.asarray(mask_patterns[name], dtype=bool),
                        axis=1,
                    ).sum()
                    for name in mask_configs
                ],
                dtype=np.int64,
            )
        else:
            test_mixed_availability, test_mask_counts = (
                fixed_mixed_availability(
                    len(raw_test_labels),
                    args.mask_probabilities,
                    seed,
                    n_omics=args.n_omics,
                )
            )
        np.save(
            seed_dir / "test_mixed_availability.npy",
            test_mixed_availability,
        )
        print(
            f"  Fixed mixed test masks (seed={seed}): "
            + ", ".join(
                f"{name}={count}"
                for name, count in zip(
                    mask_configs, test_mask_counts.tolist()
                )
            )
        )
        if validation_omics is not None:
            if args.use_dataset_availability:
                validation_mixed_availability = (
                    validation_availability.copy()
                )
            else:
                validation_mixed_availability, _ = (
                    fixed_mixed_availability(
                        len(validation_labels),
                        args.mask_probabilities,
                        seed + 2_000_003,
                        n_omics=args.n_omics,
                    )
                )

    counts = feature_counts(fit_omics)
    configuration = model_configuration(args, counts, n_subtypes)
    model = UncertaintyInterpolatedOmicsSSM(
        **configuration
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.lr * 0.01,
        )
        if args.lr_decay == "cosine"
        else None
    )
    scaler = (
        torch.amp.GradScaler("cuda")
        if args.amp and device.type == "cuda"
        else None
    )
    training_start = time.time()

    for pretrain_epoch in range(1, args.imputation_pretrain_epochs + 1):
        pretrain_metrics = train_epoch(
            model,
            fit_omics,
            fit_labels,
            args.batch_size,
            optimizer,
            device,
            args.lambda_impute,
            args.lambda_uncertainty,
            0.0,
            args.lambda_permutation_impute,
            "none",
            args.mask_strategy,
            args.mask_probabilities,
            args.amp,
            scaler,
            fit_availability if args.use_dataset_availability else None,
            classification_weight=0.0,
        )
        if pretrain_epoch == 1 or pretrain_epoch % 10 == 0:
            print(
                f"  Imputation pretrain {pretrain_epoch}/"
                f"{args.imputation_pretrain_epochs}: "
                f"loss={pretrain_metrics['loss']:.4f}, "
                f"impute={pretrain_metrics['impute']:.4f}",
                flush=True,
            )

    if args.select_on_test:
        selection_omics = test_omics
        selection_labels = raw_test_labels
        selection_name = "test"
        selection_mixed_availability = test_mixed_availability
    else:
        selection_omics = validation_omics
        selection_labels = validation_labels
        selection_name = "validation"
        selection_mixed_availability = validation_mixed_availability

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    print(
        f"  Train={len(fit_labels)}, Val={len(validation_labels)}, "
        f"Test={len(raw_test_labels)}, Params={parameter_count:,}"
    )
    header = (
        f"  {'Epoch':>5} {'loss':>8} {'cls':>8} {'imp':>8} "
        f"{'unc':>8} {'perm':>8} {'train_acc':>9} "
        f"{'score':>8} {'best':>8} "
        f"{'lr':>9} {'time':>7}"
    )
    print(header)
    print("-" * len(header))

    best_score = -float("inf")
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_metrics = train_epoch(
            model,
            fit_omics,
            fit_labels,
            args.batch_size,
            optimizer,
            device,
            args.lambda_impute,
            args.lambda_uncertainty,
            args.lambda_permutation,
            args.lambda_permutation_impute,
            args.permutation_mode,
            args.mask_strategy,
            args.mask_probabilities,
            args.amp,
            scaler,
            fit_availability
            if args.use_dataset_availability
            else None,
            data_seed=(None if getattr(args, "data_seed", None) is None
                       else args.data_seed + seed * 1_000_003 + epoch),
        )
        if scheduler is not None:
            scheduler.step()

        score = selection_score(
            model,
            selection_omics,
            selection_labels,
            args.batch_size,
            device,
            args.selection_metric,
            selection_mixed_availability,
        )
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            stale_epochs = 0
            checkpoint = {
                "state_dict": model.state_dict(),
                "model_config": configuration,
                "epoch": epoch,
                "selection_score": score,
                "selection_source": selection_name,
                "selection_metric": args.selection_metric,
                "training_config": vars(args),
            }
            torch.save(checkpoint, seed_dir / "model_best.pt")
        else:
            stale_epochs += 1

        elapsed = time.time() - epoch_start
        marker = "*" if improved else " "
        print(
            f"  {epoch:5d} {train_metrics['loss']:8.4f} "
            f"{train_metrics['classify']:8.4f} "
            f"{train_metrics['impute']:8.4f} "
            f"{train_metrics['uncertainty']:8.4f} "
            f"{train_metrics['permutation']:8.4f} "
            f"{train_metrics['acc']:9.4f} "
            f"{score:8.4f}{marker} {best_score:8.4f} "
            f"{optimizer.param_groups[0]['lr']:9.2e} {elapsed:6.1f}s"
        )

        if args.patience > 0 and stale_epochs >= args.patience:
            print(
                f"  Early stopping at epoch {epoch}; "
                f"best epoch={best_epoch}"
            )
            break

    checkpoint = torch.load(
        seed_dir / "model_best.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["state_dict"])

    if args.test_protocol == "mixed_once":
        (
            mixed_metrics,
            mixed_labels,
            mixed_predictions,
            mixed_scores,
        ) = evaluate(
            model,
            test_omics,
            raw_test_labels,
            args.batch_size,
            "mixed",
            device,
            fixed_availability=test_mixed_availability,
            include_imputation_diagnostics=(
                not args.use_dataset_availability
            ),
            return_predictions=True,
        )
        test_results = grouped_mixed_results(
            mixed_metrics,
            mixed_labels,
            mixed_predictions,
            mixed_scores,
            test_mixed_availability,
        )
        evaluation_configs = ["Mixed"] + mask_configs
    else:
        test_results = {
            config: evaluate(
                model,
                test_omics,
                raw_test_labels,
                args.batch_size,
                config,
                device,
            )
            for config in mask_configs
        }
        evaluation_configs = mask_configs
    selection_info = {
        "source": selection_name,
        "metric": args.selection_metric,
        "best_score": float(best_score),
        "best_epoch": int(best_epoch),
        "test_protocol": args.test_protocol,
        "test_mask_counts": (
            dict(zip(mask_configs, test_mask_counts.tolist()))
            if test_mask_counts is not None
            else None
        ),
    }
    with open(seed_dir / "test_results.json", "w", encoding="utf-8") as file:
        json.dump(test_results, file, indent=2, allow_nan=False)
    with open(seed_dir / "selection.json", "w", encoding="utf-8") as file:
        json.dump(selection_info, file, indent=2)

    total_minutes = (time.time() - training_start) / 60
    selection_label = (
        "test_acc"
        if selection_name == "test"
        and args.selection_metric == "all_acc"
        else f"{selection_name}_{args.selection_metric}"
    )
    print(
        f"\nLoaded best model from epoch {best_epoch} "
        f"({selection_label}={best_score:.4f})"
    )
    print(f"  Seed {seed} total time: {total_minutes:.1f}m")
    print(f"\n  Seed {seed} results:")
    for config in evaluation_configs:
        metrics = test_results[config]
        print(
            f"    {config:<14} "
            f"ACC={format_metric(metrics['acc'])}  "
            f"F1_w={format_metric(metrics['f1_weighted'])}  "
            f"F1_m={format_metric(metrics['f1_macro'])}  "
            f"AUC={format_metric(metrics['auc'])}"
        )
    return test_results, selection_info


def mean_std(values):
    array = np.asarray(values, dtype=np.float64)
    return float(np.mean(array)), float(
        np.std(array, ddof=1) if len(array) > 1 else 0.0
    )


def format_metric(value):
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:.4f}"


def format_mean_std(mean, std):
    if mean is None or std is None:
        return "N/A"
    return f"{mean:.4f}±{std:.4f}"


def summarize(all_results, evaluation_configs):
    summary = {}
    metric_names = [
        "acc",
        "f1_weighted",
        "f1_macro",
        "auc",
        "imputation_rmse",
        "imputation_mae",
        "uncertainty_error_corr",
        "mean_reliability",
    ]
    for config in evaluation_configs:
        config_summary = {}
        for metric in metric_names:
            values = [
                result[config][metric]
                for result in all_results
                if result[config][metric] is not None
                and np.isfinite(result[config][metric])
            ]
            if values:
                mean, std = mean_std(values)
                config_summary[f"{metric}_mean"] = mean
                config_summary[f"{metric}_std"] = std
            else:
                config_summary[f"{metric}_mean"] = None
                config_summary[f"{metric}_std"] = None
        summary[config] = config_summary
    return summary


def parse_arguments():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config", type=Path,
        help="Load training arguments from an archived summary.json. CLI values override them.",
    )
    config_args, _ = config_parser.parse_known_args()
    parser = argparse.ArgumentParser(parents=[config_parser])
    script_dir = Path(__file__).resolve().parent
    default_data = script_dir
    parser.add_argument("--data_path", default=str(default_data))
    parser.add_argument("--dataset", default="BRCA")
    parser.add_argument("--save_path", default=str(script_dir / "runs"))
    parser.add_argument("--n_omics", type=int, default=3)
    parser.add_argument(
        "--omics_names",
        nargs="+",
        default=None,
        help="Display names in the same order as omics view files.",
    )
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--backbone", choices=["ssm", "mlp_mixer", "transformer"], default="ssm")
    parser.add_argument("--backbone_ffn_dim", type=int, default=128)
    parser.add_argument("--mixer_token_dim", type=int, default=8)
    parser.add_argument("--attention_heads", type=int, default=4)
    parser.add_argument("--data_seed", type=int, default=None,
                        help="Optional independent batch/mask/permutation RNG; legacy default unchanged.")
    parser.add_argument("--context_layers", type=int, default=1)
    parser.add_argument("--refinement_layers", type=int, default=1)
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument(
        "--cls_arch",
        choices=["res_mlp", "light", "linear"],
        default="res_mlp",
    )
    parser.add_argument(
        "--interpolation_mode",
        choices=["full", "bc_only", "delta_only", "none"],
        default="full",
    )
    parser.add_argument(
        "--reliability_temperature", type=float, default=0.25
    )
    parser.add_argument(
        "--disable_refinement_ssm_interpolation",
        action="store_true",
        help=(
            "Use target-omics delta/B/C/D only in refinement SSM scans; "
            "preserve context dynamics and all other reliability pathways."
        ),
    )
    parser.add_argument(
        "--minimum_reliability", type=float, default=0.02
    )
    parser.add_argument("--reliability_grad", action="store_true")
    parser.add_argument(
        "--shared_ssm",
        action="store_true",
        help="Share observed-omics SSM dynamics instead of switching them.",
    )
    parser.add_argument(
        "--disable_boundary_gate",
        action="store_true",
        help="Disable learned gates at boundaries between omics blocks.",
    )
    parser.add_argument(
        "--missing_token_mode",
        choices=["learnable", "zero"],
        default="learnable",
    )
    parser.add_argument(
        "--disable_refinement",
        action="store_true",
        help="Use one-stage probabilistic imputation without refinement.",
    )
    parser.add_argument(
        "--classification_fusion",
        choices=["none", "gated_residual"],
        default="gated_residual",
        help=(
            "Fuse pooled SSM states into subtype logits so complete "
            "and incomplete inputs both receive SSM classification gradients."
        ),
    )
    parser.add_argument(
        "--scan_order",
        choices=["fixed", "observed_first"],
        default="observed_first",
        help="Scan observed omics before missing omics for each patient.",
    )
    parser.add_argument(
        "--uncertainty_target",
        choices=["preliminary", "refined"],
        default="preliminary",
        help="Prediction whose reconstruction error supervises log variance.",
    )
    parser.add_argument(
        "--cross_omics_context",
        action="store_true",
        help="Inject pooled observed-omics embeddings directly into missing tokens.",
    )
    parser.add_argument("--lambda_impute", type=float, default=0.1)
    parser.add_argument("--lambda_uncertainty", type=float, default=0.05)
    parser.add_argument("--lambda_permutation", type=float, default=0.05)
    parser.add_argument(
        "--lambda_permutation_impute", type=float, default=1.0
    )
    parser.add_argument(
        "--permutation_mode",
        choices=["none", "augment", "consistency"],
        default="consistency",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument(
        "--imputation_pretrain_epochs",
        type=int,
        default=0,
        help="Optional masked reconstruction warmup before joint training.",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--lr_decay", choices=["none", "cosine"], default="none"
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument(
        "--selection_metric",
        choices=["all_acc", "mean7_acc", "mixed_acc", "mixed_imputation_rmse"],
        default="mean7_acc",
    )
    parser.add_argument(
        "--test_protocol",
        choices=["seven_masks", "mixed_once"],
        default="seven_masks",
    )
    parser.add_argument("--select_on_test", action="store_true")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 142, 242, 342, 442],
    )
    parser.add_argument(
        "--mask_strategy",
        choices=["probabilistic", "legacy_random"],
        default="probabilistic",
        help=(
            "Training mask strategy: sample the available two- or "
            "three-omics patterns from --mask_probabilities, or use "
            "legacy random masking."
        ),
    )
    parser.add_argument(
        "--mask_probabilities",
        nargs="+",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--use_dataset_availability",
        action="store_true",
        help=(
            "Use availability_tr.npy and availability_te.npy as true "
            "observed-view masks. Synthetic training masks are "
            "intersected with these masks, and unavailable views are "
            "excluded from imputation supervision."
        ),
    )
    if config_args.config is not None:
        with config_args.config.open(encoding="utf-8") as handle:
            saved_args = json.load(handle)["arguments"]
        # Resolve data and new output locally, even when the archive came from WSL.
        saved_args.pop("data_path", None)
        saved_args.pop("save_path", None)
        saved_args.pop("config", None)
        complete_percent = round(100 * saved_args["mask_probabilities"][0])
        saved_args["save_path"] = str(script_dir / "runs" / f"All-{complete_percent}%")
        parser.set_defaults(**saved_args)
    args = parser.parse_args()
    # The training code serializes the namespace as JSON in each summary.
    if args.config is not None:
        args.config = str(args.config)
    if min(args.backbone_ffn_dim, args.mixer_token_dim, args.attention_heads) < 1:
        parser.error("Backbone dimensions must be positive")
    if args.backbone == "transformer" and args.d_model % args.attention_heads:
        parser.error("d_model must be divisible by attention_heads")
    if args.backbone != "ssm" and args.disable_refinement_ssm_interpolation:
        parser.error("--disable_refinement_ssm_interpolation requires --backbone ssm")
    if args.data_seed is not None and (args.data_seed < 0 or args.mask_strategy != "probabilistic"
                                       or args.imputation_pretrain_epochs):
        parser.error("--data_seed requires nonnegative seed, probabilistic masks and no pretraining")

    if args.omics_names is None:
        args.omics_names = (
            ["mRNA", "DNAm", "miRNA"]
            if args.n_omics == 3
            else ["mRNA", "DNAm"]
        )
    try:
        configure_omics_names(args.n_omics, args.omics_names)
    except ValueError as error:
        parser.error(str(error))
    mask_configs, _ = mask_schema(args.n_omics)
    if args.mask_probabilities is None:
        args.mask_probabilities = (
            [0.25, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10]
            if args.n_omics == 3
            else [0.50, 0.25, 0.25]
        )
    if len(args.mask_probabilities) != len(mask_configs):
        parser.error(
            f"--mask_probabilities requires {len(mask_configs)} values "
            f"when --n_omics={args.n_omics}, got "
            f"{len(args.mask_probabilities)}"
        )

    probability_sum = sum(args.mask_probabilities)
    if any(value < 0 for value in args.mask_probabilities):
        parser.error("Mask probabilities must be non-negative")
    if not np.isclose(probability_sum, 1.0):
        parser.error(
            f"Mask probabilities must sum to 1, got {probability_sum}"
        )
    if not 0.0 < args.val_ratio < 1.0:
        parser.error("--val_ratio must be between 0 and 1")
    if args.imputation_pretrain_epochs < 0:
        parser.error("--imputation_pretrain_epochs must be non-negative")
    if args.lambda_permutation < 0:
        parser.error("--lambda_permutation must be non-negative")
    if args.lambda_permutation_impute < 0:
        parser.error(
            "--lambda_permutation_impute must be non-negative"
        )
    if (
        args.selection_metric in {"mixed_acc", "mixed_imputation_rmse"}
        and args.test_protocol != "mixed_once"
    ):
        parser.error(
            "Mixed selection metrics require "
            "--test_protocol mixed_once"
        )
    if args.selection_metric == "mixed_imputation_rmse" and args.use_dataset_availability:
        parser.error("Imputation selection requires complete ground truth before synthetic masking")
    if args.use_dataset_availability and args.test_protocol != "mixed_once":
        parser.error(
            "--use_dataset_availability requires "
            "--test_protocol mixed_once"
        )
    return args


def main():
    args = parse_arguments()
    mask_configs, _ = mask_schema(args.n_omics)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    (
        raw_train_omics,
        train_labels,
        raw_test_omics,
        test_labels,
        train_availability,
        test_availability,
    ) = load_raw_train_test(
        args.data_path,
        args.dataset,
        n_omics=args.n_omics,
        return_availability=True,
    )
    n_subtypes = int(max(train_labels.max(), test_labels.max())) + 1
    result_dir = Path(args.save_path) / args.dataset
    result_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}")
    print(f"Omics: {args.omics_names}")
    print(
        f"Train={len(train_labels)}, Test={len(test_labels)}, "
        f"Classes={n_subtypes}"
    )
    print(
        f"Architecture: UI-OSSM, d_model={args.d_model}, "
        f"context_layers={args.context_layers}, "
        f"refinement_layers={args.refinement_layers}, "
        f"d_state={args.d_state}"
    )
    print(
        f"Interpolation={args.interpolation_mode}, "
        f"permutation={args.permutation_mode}, "
        f"selection={args.selection_metric}, seeds={args.seeds}"
    )
    print(f"Training mask strategy={args.mask_strategy}")
    if args.disable_refinement_ssm_interpolation:
        print("Refinement SSM parameter interpolation=False (other reliability pathways unchanged)")
    print(
        f"Scan order={args.scan_order}, "
        f"uncertainty target={args.uncertainty_target}"
    )
    if args.use_dataset_availability:
        print("Dataset availability masks=True")
    print(f"Test protocol={args.test_protocol}")
    print(
        f"Omics switch={not args.shared_ssm}, "
        f"boundary gate={not args.disable_boundary_gate}, "
        f"MISS={args.missing_token_mode}, "
        f"refinement={not args.disable_refinement}, "
        f"classification fusion={args.classification_fusion}"
    )
    if args.select_on_test:
        print(
            "WARNING: test-set model selection is exploratory and "
            "not an independent final evaluation."
        )

    all_results = []
    all_selection = []
    start_time = time.time()
    for repeat_index, seed in enumerate(args.seeds, start=1):
        print("\n" + "=" * 72)
        print(
            f"  Repeat {repeat_index}/{len(args.seeds)}  seed={seed}"
        )
        print("=" * 72)
        results, selection = run_seed(
            args,
            raw_train_omics,
            train_labels,
            raw_test_omics,
            test_labels,
            train_availability,
            test_availability,
            n_subtypes,
            device,
            seed,
            result_dir / f"seed_{seed}",
        )
        all_results.append(results)
        all_selection.append(selection)

    evaluation_configs = (
        ["Mixed"] + mask_configs
        if args.test_protocol == "mixed_once"
        else mask_configs
    )
    summary = summarize(all_results, evaluation_configs)
    selection_scores = [
        item["best_score"] for item in all_selection
    ]
    selection_epochs = [
        item["best_epoch"] for item in all_selection
    ]
    selection_mean, selection_std = mean_std(selection_scores)
    epoch_mean, epoch_std = mean_std(selection_epochs)

    print("\n" + "=" * 94)
    print(
        f"  {args.dataset} UI-OSSM {len(args.seeds)}-Seed Summary"
    )
    print("=" * 94)
    print(
        f"  {'Mask':<14} {'ACC':>15} {'F1_w':>15} "
        f"{'F1_m':>15} {'AUC':>15}"
    )
    print("  " + "-" * 88)
    for config in evaluation_configs:
        item = summary[config]
        print(
            f"  {config:<14} "
            f"{format_mean_std(item['acc_mean'], item['acc_std']):>15} "
            f"{format_mean_std(item['f1_weighted_mean'], item['f1_weighted_std']):>15} "
            f"{format_mean_std(item['f1_macro_mean'], item['f1_macro_std']):>15} "
            f"{format_mean_std(item['auc_mean'], item['auc_std']):>15}"
        )

    output = {
        "architecture": "UI-OSSM-v1",
        "dataset": args.dataset,
        "seeds": args.seeds,
        "selection": {
            "source": "test" if args.select_on_test else "validation",
            "metric": args.selection_metric,
            "score_mean": selection_mean,
            "score_std": selection_std,
            "best_epoch_mean": epoch_mean,
            "best_epoch_std": epoch_std,
        },
        "arguments": vars(args),
        "summary": summary,
        "per_seed": all_results,
        "elapsed_minutes": (time.time() - start_time) / 60,
    }
    with open(
        result_dir / "summary.json", "w", encoding="utf-8"
    ) as file:
        json.dump(output, file, indent=2, allow_nan=False)
    print(f"\nSummary saved to: {result_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
