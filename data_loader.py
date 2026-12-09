"""Standalone loading and leakage-free normalization for multi-omics data."""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def _load_matrix(path):
    matrix = np.loadtxt(path, delimiter=",")
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    return matrix.astype(np.float32)


def _load_labels(path):
    labels = np.loadtxt(path, delimiter=",").astype(np.int64).ravel()
    return labels


def load_raw_train_test(
    data_path,
    dataset_name,
    n_omics=3,
    test_size=0.3,
    split_seed=42,
    return_availability=False,
):
    dataset_dir = Path(data_path) / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    has_fixed_split = all(
        (dataset_dir / f"{view}_tr.csv").exists()
        and (dataset_dir / f"{view}_te.csv").exists()
        for view in range(1, n_omics + 1)
    )

    if has_fixed_split:
        train_omics = [
            _load_matrix(dataset_dir / f"{view}_tr.csv")
            for view in range(1, n_omics + 1)
        ]
        test_omics = [
            _load_matrix(dataset_dir / f"{view}_te.csv")
            for view in range(1, n_omics + 1)
        ]
        train_labels = _load_labels(dataset_dir / "labels_tr.csv")
        test_labels = _load_labels(dataset_dir / "labels_te.csv")
        train_availability_path = dataset_dir / "availability_tr.npy"
        test_availability_path = dataset_dir / "availability_te.npy"
        if train_availability_path.exists() != test_availability_path.exists():
            raise FileNotFoundError(
                "Both availability_tr.npy and availability_te.npy are required"
            )
        if train_availability_path.exists():
            train_availability = np.load(train_availability_path).astype(bool)
            test_availability = np.load(test_availability_path).astype(bool)
        else:
            train_availability = np.ones(
                (len(train_labels), n_omics), dtype=bool
            )
            test_availability = np.ones(
                (len(test_labels), n_omics), dtype=bool
            )
    else:
        all_omics = [
            _load_matrix(dataset_dir / f"{view}.csv")
            for view in range(1, n_omics + 1)
        ]
        labels = _load_labels(dataset_dir / "labels.csv")
        indices = np.arange(len(labels))
        train_indices, test_indices = train_test_split(
            indices,
            test_size=test_size,
            stratify=labels,
            random_state=split_seed,
        )
        train_omics = [
            matrix[train_indices] for matrix in all_omics
        ]
        test_omics = [
            matrix[test_indices] for matrix in all_omics
        ]
        train_labels = labels[train_indices]
        test_labels = labels[test_indices]
        train_availability = np.ones(
            (len(train_labels), n_omics), dtype=bool
        )
        test_availability = np.ones(
            (len(test_labels), n_omics), dtype=bool
        )

    label_minimum = min(train_labels.min(), test_labels.min())
    if label_minimum == 1:
        train_labels = train_labels - 1
        test_labels = test_labels - 1

    sample_counts = {
        len(matrix) for matrix in train_omics
    } | {len(train_labels)}
    if len(sample_counts) != 1:
        raise ValueError("Training omics and labels have inconsistent sizes")
    test_counts = {
        len(matrix) for matrix in test_omics
    } | {len(test_labels)}
    if len(test_counts) != 1:
        raise ValueError("Test omics and labels have inconsistent sizes")

    expected_train_shape = (len(train_labels), n_omics)
    expected_test_shape = (len(test_labels), n_omics)
    if train_availability.shape != expected_train_shape:
        raise ValueError(
            f"Expected training availability {expected_train_shape}, "
            f"got {train_availability.shape}"
        )
    if test_availability.shape != expected_test_shape:
        raise ValueError(
            f"Expected test availability {expected_test_shape}, "
            f"got {test_availability.shape}"
        )
    if (~train_availability.any(axis=1)).any():
        raise ValueError("Every training sample must have at least one omics view")
    if (~test_availability.any(axis=1)).any():
        raise ValueError("Every test sample must have at least one omics view")

    outputs = (train_omics, train_labels, test_omics, test_labels)
    if return_availability:
        return outputs + (train_availability, test_availability)
    return outputs


def normalize_from_training(
    train_omics,
    *other_splits,
    train_availability=None,
    other_availabilities=None,
):
    normalized_train = []
    normalized_others = [[] for _ in other_splits]
    statistics = []

    if train_availability is None:
        train_availability = np.ones(
            (len(train_omics[0]), len(train_omics)), dtype=bool
        )
    if other_availabilities is None:
        other_availabilities = [None] * len(other_splits)
    if len(other_availabilities) != len(other_splits):
        raise ValueError(
            "other_availabilities must match the number of other splits"
        )

    for omics_id, train_matrix in enumerate(train_omics):
        observed_train = train_availability[:, omics_id]
        if not observed_train.any():
            raise ValueError(
                f"Training split has no observed samples for omics {omics_id + 1}"
            )
        fitted_matrix = train_matrix[observed_train]
        minimum = fitted_matrix.min(axis=0, keepdims=True)
        maximum = fitted_matrix.max(axis=0, keepdims=True)
        scale = np.maximum(maximum - minimum, 1e-8)

        normalized = ((train_matrix - minimum) / scale).astype(np.float32)
        normalized[~observed_train] = 0.0
        normalized_train.append(normalized)
        for split_index, split in enumerate(other_splits):
            normalized = (
                (split[omics_id] - minimum) / scale
            ).astype(np.float32)
            split_availability = other_availabilities[split_index]
            if split_availability is not None:
                normalized[~split_availability[:, omics_id]] = 0.0
            normalized_others[split_index].append(normalized)
        statistics.append(
            {
                "minimum": minimum.astype(np.float32),
                "scale": scale.astype(np.float32),
            }
        )

    return normalized_train, normalized_others, statistics


def feature_counts(omics_list):
    return [matrix.shape[1] for matrix in omics_list]
