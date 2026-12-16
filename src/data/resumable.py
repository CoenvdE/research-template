"""Data order that depends on (seed, epoch, position) only: resumable and GPU-count independent.

Ported from platonic-subq (src/data_loading/resumable.py), with plain torch DataLoaders:

- The order of epoch e is a permutation seeded by (seed, e), never by the global RNG, so a run
  resumed from a checkpoint draws the same order as one that was not interrupted.
- The GLOBAL batch is formed first and then split over the ranks, so the samples in step s are
  the same on 1, 2 or 4 GPUs (requires trainer.use_distributed_sampler: false, set in
  configs/base.yaml). data.batch_size is therefore the global batch.
- ResumableDataModule saves the position (epoch, batches trained) through the DATAMODULE's
  state_dict, not the loader's. Lightning restores a datamodule before configure_optimizers,
  but a loader only after it: a scheduler that reads trainer.estimated_stepping_batches builds
  the train loader and its first iterator inside configure_optimizers, after which Lightning
  never hands the loader its saved state, and the resumed run replays the epoch start (found by
  tests/test_resume.py). Every datamodule subclasses ResumableDataModule and builds its loaders
  with batch_sampler().

Both positions come from Lightning's own counters, read when an iterator is built (not lazily at
the first next(): with workers the DataLoader prefetches at construction):
- the epoch from fit_loop.epoch_progress, not from set_epoch. On a resume from a checkpoint
  taken after an epoch's last batch, Lightning does not restore the loader state and builds the
  first iterator BEFORE it calls set_epoch, so a sampler that waited for set_epoch would replay
  epoch 0's order (found by platonic-subq's determinism tests).
- the batch within the epoch from batch_progress.current.processed, not from a count of batches
  the iterator yielded: Lightning's data fetcher reads one batch ahead.

The checkpoint also holds a fingerprint of the training data (dataset_fingerprint): a resume on
data that changed raises instead of continuing the old position in a different dataset.

Other randomness during training (augmentation, noise, dropout masks you draw yourself) must be
seeded the same way: torch.Generator().manual_seed(derive_seed(run_seed(), global_step, ...)),
never from the global RNG, or a resumed run draws different numbers.
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import Callable, Optional

import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.utilities.seed import isolate_rng
from lightning_utilities.core.apply_func import apply_to_collection
from torch.utils.data import Sampler, default_convert

FINGERPRINT_SAMPLES = 16
# Float32 rounding is about 1e-7 relative; normalization recomputed on another CPU adds a few
# such errors. 1e-5 leaves room for that and still catches a rescaling of 0.01%.
FINGERPRINT_TOLERANCE = 1e-5


def derive_seed(*keys: int) -> int:
    """A 63-bit seed from integer keys (seed, epoch, step, ...); distinct keys, unrelated seeds."""
    digest = hashlib.blake2b(",".join(str(int(k)) for k in keys).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF


def run_seed(seed: Optional[int] = None) -> int:
    """`seed` if given, else seed_everything's seed (Lightning exports it as PL_GLOBAL_SEED)."""
    if seed is not None:
        return int(seed)
    seed_from_environment = os.environ.get("PL_GLOBAL_SEED")
    if seed_from_environment is None:
        raise RuntimeError(
            "No seed: set data.seed or seed_everything (a resumable data order needs a fixed seed)."
        )
    return int(seed_from_environment)


def _tensor_statistics(tensor: torch.Tensor) -> list[float]:
    """Mean, std and a position-weighted mean (which changes when values swap places)."""
    values = tensor.detach().cpu().double().flatten()
    position_weights = torch.linspace(0, 1, len(values), dtype=torch.float64)
    return [
        values.mean().item(),
        values.std(correction=0).item(),
        (values * position_weights).mean().item(),
    ]


def dataset_fingerprint(dataset) -> dict:
    """The dataset's length and statistics of evenly spaced samples, to notice changed data.

    Statistics instead of a hash: rounding differs between machines, and a hash would then refuse
    a valid resume. Only FINGERPRINT_SAMPLES samples are read, so an edit to another sample goes
    unnoticed. Samples drawn with the global RNG (random crops) are read with a fixed seed, and
    the RNG is restored afterwards.
    """
    num_samples = len(dataset)
    num_probed = min(FINGERPRINT_SAMPLES, num_samples)
    sample_statistics: list[list[float]] = []
    with isolate_rng():
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        for index in torch.linspace(0, num_samples - 1, num_probed).long().tolist():
            apply_to_collection(
                default_convert(dataset[index]),
                torch.Tensor,
                lambda tensor: sample_statistics.append(_tensor_statistics(tensor)),
            )
    return {"num_samples": num_samples, "sample_statistics": sample_statistics}


def fingerprints_match(saved: dict, current: dict) -> bool:
    saved_statistics = torch.tensor(saved["sample_statistics"], dtype=torch.float64)
    current_statistics = torch.tensor(current["sample_statistics"], dtype=torch.float64)
    return (
        saved["num_samples"] == current["num_samples"]
        and saved_statistics.shape == current_statistics.shape
        and torch.allclose(
            saved_statistics,
            current_statistics,
            rtol=FINGERPRINT_TOLERANCE,
            atol=FINGERPRINT_TOLERANCE,
            equal_nan=True,
        )
    )


class GlobalBatchSampler(Sampler[list[int]]):
    """Yields this rank's share of each global batch of `batch_size` samples.

    shuffle=True (training): epoch e uses the permutation seeded by (seed, e); the last
    incomplete global batch is dropped when drop_last, so every rank gets batch_size / world_size
    samples per step. shuffle=False (evaluation, or a fixed order for tests): dataset order;
    with drop_last=False nothing is dropped and nothing duplicated, and a rank whose share of the
    last batch is empty skips it.
    """

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        drop_last: bool = True,
        epoch_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        if batch_size % world_size != 0:
            raise ValueError(
                f"batch_size {batch_size} is the global batch and must be divisible by the "
                f"number of GPUs ({world_size})."
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world size {world_size}")
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch_fn = epoch_fn  # current epoch (the trainer's); None: self.epoch
        self.epoch = 0  # used without epoch_fn; set with set_epoch
        self.iterator_epoch = 0  # epoch of the iterator built last
        self._resume_position: Optional[tuple[int, int]] = None  # (epoch, batches to skip)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def resume(self, epoch: int, batches_done: int) -> None:
        """Continue epoch `epoch` after `batches_done` batches (the next epoch if it was done)."""
        if batches_done >= len(self):
            epoch, batches_done = epoch + 1, 0
        self._resume_position = (epoch, batches_done)

    def global_batches(self, epoch: int) -> list[torch.Tensor]:
        if self.shuffle:
            generator = torch.Generator().manual_seed(derive_seed(self.seed, epoch))
            order = torch.randperm(self.num_samples, generator=generator)
        else:
            order = torch.arange(self.num_samples)
        batches = list(order.split(self.batch_size))
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        return batches

    def shard(self, global_batch: torch.Tensor) -> list[int]:
        return torch.tensor_split(global_batch, self.world_size)[self.rank].tolist()

    def __len__(self) -> int:
        full_batches, remainder = divmod(self.num_samples, self.batch_size)
        # tensor_split gives rank r a non-empty share of the last batch iff r < remainder
        has_partial_share = not self.drop_last and remainder > 0 and self.rank < remainder
        return full_batches + int(has_partial_share)

    def __iter__(self):
        # Read the position now, when the DataLoader builds its iterator (see module docstring).
        epoch = self.epoch_fn() if self.epoch_fn is not None else self.epoch
        batches_to_skip = 0
        if self._resume_position is not None:
            # Not one-shot: with workers torch builds the sampler iterator twice per DataLoader
            # iterator (_BaseDataLoaderIter.__init__ and _MultiProcessingDataLoaderIter._reset).
            # Kept until the epoch moves past the resumed one.
            if epoch <= self._resume_position[0]:
                epoch, batches_to_skip = self._resume_position
            else:
                self._resume_position = None
        self.iterator_epoch = epoch
        shards = (self.shard(batch) for batch in self.global_batches(epoch)[batches_to_skip:])
        return (shard for shard in shards if shard)


class ResumableDataModule(pl.LightningDataModule):
    """Base for every datamodule: builds GlobalBatchSamplers and checkpoints the train position.

    Subclasses call super().__init__() and build each loader as
    DataLoader(dataset, batch_sampler=self.batch_sampler(dataset, is_training=...), ...).
    The data seed is hparams.seed if the subclass has one, else seed_everything's.
    On resume the training data must match the checkpoint's fingerprint (dataset_fingerprint).
    """

    def __init__(self) -> None:
        super().__init__()
        self._train_sampler: Optional[GlobalBatchSampler] = None
        self._train_fingerprint: Optional[dict] = None
        self._saved_train_position: Optional[tuple[int, int]] = None  # (epoch, batches_done)
        self._saved_train_fingerprint: Optional[dict] = None

    def batch_sampler(self, dataset, is_training: bool) -> GlobalBatchSampler:
        """Training: the (seed, epoch) order, resumed at the checkpoint's position if any.
        Evaluation: dataset order, nothing dropped."""
        rank, world_size, epoch_fn = 0, 1, None
        if self.trainer is not None:
            if is_training:
                epoch_fn = self._current_epoch
            rank, world_size = self.trainer.global_rank, self.trainer.world_size
            if world_size > 1 and self.trainer._accelerator_connector.use_distributed_sampler:
                raise ValueError(
                    "Set trainer.use_distributed_sampler: false; the datamodule splits each "
                    "global batch over the GPUs itself."
                )
        sampler = GlobalBatchSampler(
            len(dataset),
            self.hparams.batch_size,
            run_seed(self.hparams.get("seed")),
            rank=rank,
            world_size=world_size,
            shuffle=is_training and self.hparams.get("shuffle", True),
            drop_last=is_training,
            epoch_fn=epoch_fn,
        )
        if is_training:
            self._train_fingerprint = dataset_fingerprint(dataset)
            if self._saved_train_position is not None:
                if not fingerprints_match(self._saved_train_fingerprint, self._train_fingerprint):
                    raise ValueError(
                        "The training data changed since this checkpoint was saved (number of "
                        "samples, values or normalization), so the run cannot be resumed on it. "
                        "Restore the data, or start a new run; to start from these weights, use "
                        "load_module_from_checkpoint (src/train/checkpoints.py)."
                    )
                sampler.resume(*self._saved_train_position)
            self._train_sampler = sampler
        return sampler

    def _current_epoch(self) -> int:
        return self.trainer.fit_loop.epoch_progress.current.processed

    def state_dict(self) -> dict:
        """The train position and data fingerprint, read when Lightning saves a checkpoint."""
        if self._train_sampler is None or self.trainer is None:
            return {}
        return {
            "epoch": self._train_sampler.iterator_epoch,
            "batches_done": self.trainer.fit_loop.epoch_loop.batch_progress.current.processed,
            "fingerprint": self._train_fingerprint,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Called on resume before any loader exists; batch_sampler() applies it."""
        if state_dict:
            self._saved_train_position = (state_dict["epoch"], state_dict["batches_done"])
            self._saved_train_fingerprint = state_dict["fingerprint"]
