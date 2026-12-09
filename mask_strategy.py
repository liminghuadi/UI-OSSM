"""Training-time omics availability strategies."""

import torch


def legacy_random_availability(batch_size, n_omics, device):
    """Randomly hide one or two omics types for every training sample."""
    if n_omics < 2:
        raise ValueError(
            "legacy_random requires at least two omics types"
        )

    availability = torch.ones(
        batch_size,
        n_omics,
        dtype=torch.bool,
        device=device,
    )
    maximum_missing = min(2, n_omics - 1)

    for sample_id in range(batch_size):
        missing_count = torch.randint(
            1,
            maximum_missing + 1,
            (1,),
            device=device,
        ).item()
        missing_ids = torch.randperm(
            n_omics,
            device=device,
        )[:missing_count]
        availability[sample_id, missing_ids] = False

    return availability
