from __future__ import annotations

import math
import random
from importlib import import_module
from typing import Any, Callable

from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler

DATASET_REGISTRY = {
    "nuplan": ("data.nuplan_dataset", "NuPlanDataset"),
    "nuplan_wam": ("data.wam_dataset", "WAMDataset"),
    "navsim_wam": ("data.navsim_dataset", "NavSimWAMDataset"),
}


class CombinedDataset(Dataset):
    def __init__(self, datasets: list[Dataset]) -> None:
        self.datasets = datasets
        self.offsets = []

        offset = 0
        for dataset in datasets:
            if len(dataset) <= 0:
                raise ValueError("Each dataset must contain at least one sample.")
            self.offsets.append(offset)
            offset += len(dataset)
        self.total_length = offset

    def __len__(self) -> int:
        return self.total_length

    def __getitem__(self, index: int) -> Any:
        dataset_index = self._find_dataset_index(index)
        local_index = index - self.offsets[dataset_index]
        sample = self.datasets[dataset_index][local_index]
        if isinstance(sample, dict):
            sample = dict(sample)
            sample["mixture_dataset_index"] = dataset_index
        return sample

    def set_epoch(self, epoch: int) -> None:
        for dataset in self.datasets:
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)

    def global_index(self, dataset_index: int, local_index: int) -> int:
        return self.offsets[dataset_index] + local_index

    def _find_dataset_index(self, index: int) -> int:
        for dataset_index in range(len(self.offsets) - 1, -1, -1):
            if index >= self.offsets[dataset_index]:
                return dataset_index
        raise IndexError(f"Index {index} is out of range.")


class RatioSampler(Sampler[int]):
    def __init__(
        self,
        dataset: CombinedDataset,
        ratios: list[float],
        num_samples: int,
        seed: int = 0,
        rank: int = 0,
        num_replicas: int = 1,
    ) -> None:
        if len(dataset.datasets) != len(ratios):
            raise ValueError("The number of datasets must match the number of ratios.")
        if any(ratio <= 0 for ratio in ratios):
            raise ValueError("All dataset ratios must be positive.")

        self.dataset = dataset
        self.ratios = ratios
        self.num_samples = num_samples
        self.seed = seed
        self.rank = rank
        self.num_replicas = num_replicas
        self.epoch = 0

        self._samples_per_replica = self.num_samples // self.num_replicas

    def __len__(self) -> int:
        return self._samples_per_replica

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        print(f"[RatioSampler.set_epoch] epoch={epoch}, rank={self.rank}", flush=True)

    def __iter__(self):
        # Offset seed by rank so each replica produces different random indices
        rng = random.Random(self.seed + self.epoch * 1_000_003 + self.rank * 1_000_007)
        dataset_indices = list(range(len(self.dataset.datasets)))
        for _ in range(self._samples_per_replica):
            dataset_index = rng.choices(dataset_indices, weights=self.ratios, k=1)[0]
            local_index = rng.randrange(len(self.dataset.datasets[dataset_index]))
            yield self.dataset.global_index(dataset_index, local_index)


def nested_sequence_collate(batch: list[Any]) -> list[Any]:
    """
    Keep the nested multi-frame / multi-camera structure unchanged.
    """
    return batch


def build_dataset(dataset_cfg: dict[str, Any]) -> Dataset:
    dataset_type = dataset_cfg["type"]
    if dataset_type not in DATASET_REGISTRY:
        raise KeyError(f"Unsupported dataset type: {dataset_type}")

    module_name, class_name = DATASET_REGISTRY[dataset_type]
    if dataset_type == "nuplan_wam" and dataset_cfg.get("mapping_file") is not None:
        module_name, class_name = ("data.mapped_wam_dataset", "MappedWAMDataset")
    dataset_cls = getattr(import_module(module_name), class_name)
    dataset_kwargs = {
        key: value
        for key, value in dataset_cfg.items()
        if key not in {"type", "ratio"}
    }
    return dataset_cls(**dataset_kwargs)


def build_datasets(dataset_cfgs: list[dict[str, Any]]) -> list[Dataset]:
    return [build_dataset(dataset_cfg) for dataset_cfg in dataset_cfgs]


def _attach_set_epoch(
    dataloader: DataLoader,
    dataset: Dataset,
    sampler: Sampler[int] | None = None,
) -> DataLoader:
    def _set_epoch(epoch: int) -> None:
        print(f"[_set_epoch] epoch={epoch}, has_dataset_set_epoch={hasattr(dataset, 'set_epoch')}, has_sampler_set_epoch={sampler is not None and hasattr(sampler, 'set_epoch')}", flush=True)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

    dataloader.set_epoch = _set_epoch  # type: ignore[attr-defined]
    return dataloader


def build_dataloader(
    dataset_cfgs: list[dict[str, Any]],
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = True,
    drop_last: bool = False,
    samples_per_epoch: int | None = None,
    seed: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    collate_fn: Callable[[list[Any]], Any] | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    datasets = build_datasets(dataset_cfgs)
    collate_fn = collate_fn or nested_sequence_collate

    if len(datasets) == 1:
        dataset = datasets[0]
        if world_size > 1:
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                seed=seed,
                drop_last=drop_last,
            )
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers if num_workers > 0 else False,
                collate_fn=collate_fn,
            )
        else:
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                drop_last=drop_last,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers if num_workers > 0 else False,
                collate_fn=collate_fn,
            )
        return _attach_set_epoch(dataloader, dataset, sampler if world_size > 1 else None)

    ratios = [dataset_cfg.get("ratio", 1.0) for dataset_cfg in dataset_cfgs]
    combined_dataset = CombinedDataset(datasets)

    if samples_per_epoch is None:
        samples_per_epoch = sum(len(dataset) for dataset in datasets)
    if drop_last:
        samples_per_epoch = (samples_per_epoch // batch_size) * batch_size
    else:
        samples_per_epoch = math.ceil(samples_per_epoch / batch_size) * batch_size

    sampler = RatioSampler(
        dataset=combined_dataset,
        ratios=ratios,
        num_samples=samples_per_epoch,
        seed=seed,
        rank=rank,
        num_replicas=world_size,
    )
    dataloader = DataLoader(
        combined_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        collate_fn=collate_fn,
    )
    return _attach_set_epoch(dataloader, combined_dataset, sampler)
