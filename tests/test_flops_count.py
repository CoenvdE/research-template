"""FlopsParamsCallback (DeepSpeed's FLOPs profiler) against the closed-form count of the MLP.

A linear layer in -> out costs in * out multiply-accumulates (MACs) per sample, so the MLP
8 -> 64 -> 64 -> 4 costs 8*64 + 64*64 + 64*4 = 4864 MACs. The callback swallows profiler errors so
a run never dies over counting; this test is what notices when counting silently stops working
(e.g. DeepSpeed missing): flops_per_sample is then None.
"""

import lightning.pytorch as pl

from src.callbacks import FlopsParamsCallback
from src.data.synthetic import SyntheticDataModule
from src.train.module import TemplateModule

IN_DIM, HIDDEN_DIM, OUT_DIM = 8, 64, 4
EXPECTED_MACS = IN_DIM * HIDDEN_DIM + HIDDEN_DIM * HIDDEN_DIM + HIDDEN_DIM * OUT_DIM


def test_forward_macs_match_the_closed_form(tmp_path):
    pl.seed_everything(0)
    counter = FlopsParamsCallback(write_module_profile=False)
    trainer = pl.Trainer(
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[counter],
    )
    model = TemplateModule(in_dim=IN_DIM, hidden_dim=HIDDEN_DIM, out_dim=OUT_DIM)
    datamodule = SyntheticDataModule(
        n_train=16, n_val=8, in_dim=IN_DIM, out_dim=OUT_DIM, batch_size=8
    )
    trainer.fit(model, datamodule)
    assert counter.flops_per_sample is not None, "FLOP counting failed (is deepspeed installed?)"
    assert counter.macs_per_sample == EXPECTED_MACS
    # a multiply-accumulate is two FLOPs; activations add a few more, never fewer
    assert counter.flops_per_sample >= 2 * EXPECTED_MACS
