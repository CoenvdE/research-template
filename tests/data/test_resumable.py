"""The resumable data order (src/data/resumable.py): seeded per epoch, the same global batches on
any number of GPUs, and a resume continues at the right batch. Ported from platonic-subq's
tests/test_determinism.py (sampler part); the Lightning-level check is tests/test_resume.py."""

import pytest

from src.data.resumable import GlobalBatchSampler, derive_seed, run_seed


def epoch_batches(sampler, epoch):
    sampler.set_epoch(epoch)
    return list(sampler)


def test_epoch_order_is_seeded_permutation():
    sampler = GlobalBatchSampler(26, 4, seed=3)
    epoch_0, epoch_1 = epoch_batches(sampler, 0), epoch_batches(sampler, 1)
    assert len(epoch_0) == len(sampler) == 6  # 26 = 6 * 4 + 2 dropped
    assert len(set(sum(epoch_0, []))) == 24  # no sample twice
    assert epoch_0 != epoch_1  # control: epochs are reshuffled
    assert epoch_0 == epoch_batches(GlobalBatchSampler(26, 4, seed=3), 0)
    assert epoch_0 != epoch_batches(GlobalBatchSampler(26, 4, seed=4), 0)  # control: seed matters


@pytest.mark.parametrize("world_size", [2, 4])
def test_global_batch_independent_of_world_size(world_size):
    reference = epoch_batches(GlobalBatchSampler(40, 8, seed=3), 2)
    shares_per_rank = [
        epoch_batches(GlobalBatchSampler(40, 8, seed=3, rank=rank, world_size=world_size), 2)
        for rank in range(world_size)
    ]
    for step, global_batch in enumerate(reference):
        assert sum((shares[step] for shares in shares_per_rank), []) == global_batch
        assert all(len(shares[step]) == 8 // world_size for shares in shares_per_rank)


def test_resume_mid_epoch_and_at_epoch_end():
    current_epoch = [1]
    sampler = GlobalBatchSampler(24, 4, seed=3, epoch_fn=lambda: current_epoch[0])
    full_epoch = list(sampler)
    sampler.resume(1, 2)
    # Twice: with workers torch builds the sampler iterator twice per DataLoader iterator.
    assert list(sampler) == full_epoch[2:] and list(sampler) == full_epoch[2:]
    current_epoch[0] = 2
    assert list(sampler) == epoch_batches(GlobalBatchSampler(24, 4, seed=3), 2)
    sampler.resume(2, len(sampler))  # checkpoint after the last batch: continue with the next epoch
    assert list(sampler) == epoch_batches(GlobalBatchSampler(24, 4, seed=3), 3)


def test_eval_split_has_no_duplicates():
    shares = [
        GlobalBatchSampler(10, 4, seed=0, rank=rank, world_size=4, shuffle=False, drop_last=False)
        for rank in range(4)
    ]
    seen = [list(share) for share in shares]
    assert sorted(i for batches in seen for batch in batches for i in batch) == list(range(10))
    assert [len(batches) for batches in seen] == [len(share) for share in shares]


def test_batch_size_must_divide_over_gpus():
    with pytest.raises(ValueError, match="divisible"):
        GlobalBatchSampler(24, 6, seed=0, rank=0, world_size=4)


def test_seed_sources(monkeypatch):
    assert run_seed(5) == 5
    monkeypatch.setenv("PL_GLOBAL_SEED", "7")
    assert run_seed() == 7
    monkeypatch.delenv("PL_GLOBAL_SEED")
    with pytest.raises(RuntimeError, match="seed"):
        run_seed()
    assert derive_seed(3, 1) == derive_seed(3, 1) != derive_seed(3, 2)
