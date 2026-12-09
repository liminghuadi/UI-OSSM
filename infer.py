"""Evaluate a saved UI-OSSM checkpoint on supported availability masks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_loader import load_raw_train_test
from train import configure_omics_names, evaluate, mask_schema
from ui_ossm import UncertaintyInterpolatedOmicsSSM


def load_normalization(path, n_omics):
    archive = np.load(path)
    return [
        {
            "minimum": archive[f"minimum_{omics_id}"],
            "scale": archive[f"scale_{omics_id}"],
        }
        for omics_id in range(n_omics)
    ]


def apply_normalization(omics_list, statistics):
    return [
        ((matrix - statistics[omics_id]["minimum"])
         / statistics[omics_id]["scale"]).astype(np.float32)
        for omics_id, matrix in enumerate(omics_list)
    ]


def parse_arguments():
    parser = argparse.ArgumentParser()
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--normalization",
        default=None,
        help="Defaults to normalization.npz beside the checkpoint",
    )
    parser.add_argument("--data_path", default=str(script_dir))
    parser.add_argument("--dataset", help="Defaults to the dataset saved in the checkpoint")
    parser.add_argument("--batch_size", type=int, help="Defaults to the archived batch size")
    parser.add_argument("--mixed", action="store_true",
                        help="Evaluate the saved per-patient test masks used in the paper")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main():
    args = parse_arguments()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint_path = Path(args.checkpoint).resolve()
    normalization_path = (
        Path(args.normalization).resolve()
        if args.normalization
        else checkpoint_path.parent / "normalization.npz"
    )

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model = UncertaintyInterpolatedOmicsSSM(
        **checkpoint["model_config"]
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    training_config = checkpoint.get("training_config", {})
    omics_names = training_config.get("omics_names")
    if omics_names is None:
        omics_names = (
            ["mRNA", "DNAm", "miRNA"]
            if model.n_omics == 3
            else ["mRNA", "DNAm"]
        )
    configure_omics_names(model.n_omics, omics_names)

    _, _, raw_test_omics, test_labels = load_raw_train_test(
        args.data_path,
        args.dataset or training_config.get("dataset", "BRCA"),
        n_omics=model.n_omics,
    )
    statistics = load_normalization(
        normalization_path, model.n_omics
    )
    test_omics = apply_normalization(raw_test_omics, statistics)
    mask_configs, _ = mask_schema(model.n_omics)

    batch_size = args.batch_size or training_config.get("batch_size", 32)
    fixed_availability = None
    if args.mixed:
        fixed_availability = np.load(checkpoint_path.parent / "test_mixed_availability.npy")
        if fixed_availability.shape != (len(test_labels), model.n_omics):
            raise ValueError("Test-mask dimensions do not match the dataset")
        mask_configs = ["Mixed"]
    results = {
        config: evaluate(
            model,
            test_omics,
            test_labels,
            batch_size,
            config,
            device,
            fixed_availability=fixed_availability,
        )
        for config in mask_configs
    }

    print(
        f"Checkpoint: {checkpoint_path}\n"
        f"Omics: {omics_names}\n"
        f"Best epoch: {checkpoint['epoch']}\n"
        f"Selection: {checkpoint['selection_source']} "
        f"{checkpoint['selection_metric']}="
        f"{checkpoint['selection_score']:.4f}"
    )
    print(
        f"\n  {'Mask':<14} {'ACC':>8} {'F1_w':>8} "
        f"{'F1_m':>8} {'AUC':>8} {'RMSE':>8} {'U-E corr':>9}"
    )
    print("  " + "-" * 76)
    for config in mask_configs:
        metrics = results[config]
        rmse = (
            f"{metrics['imputation_rmse']:.4f}"
            if metrics["imputation_rmse"] is not None
            else "-"
        )
        correlation = (
            f"{metrics['uncertainty_error_corr']:.4f}"
            if metrics["uncertainty_error_corr"] is not None
            else "-"
        )
        print(
            f"  {config:<14} {metrics['acc']:8.4f} "
            f"{metrics['f1_weighted']:8.4f} "
            f"{metrics['f1_macro']:8.4f} "
            f"{metrics['auc']:8.4f} {rmse:>8} "
            f"{correlation:>9}"
        )

    if args.mixed and args.output is None:
        return
    output_path = (
        Path(args.output).resolve()
        if args.output
        else checkpoint_path.parent / "inference_results.json"
    )
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, allow_nan=False)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
