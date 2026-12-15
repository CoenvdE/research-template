"""One generic FLOPs + parameter-count callback (replaces per-model copies).

Counts parameters exactly; measures forward FLOPs and MACs per sample with DeepSpeed's FLOPs
profiler (deepspeed.profiling.flops_profiler) on one real sample of the training data.
ThroughputCallback picks up `flops_per_sample` from here to compute MFU.

DeepSpeed's profiler patches torch.nn.functional and tensor operations during one forward pass,
so it counts what actually runs, including operations a static count misses, and breaks the
total down per module. With `write_module_profile` the per-module table goes to
<run folder>/flops_profile.txt. It counts a forward pass only; training (forward + backward) is
about 3x that, which is what ThroughputCallback uses.
"""

from pathlib import Path

from lightning.pytorch.callbacks import Callback
from lightning.pytorch.utilities import rank_zero_info, rank_zero_warn

FLOPS_PROFILE_FILE = "flops_profile.txt"


class FlopsParamsCallback(Callback):
    def __init__(self, write_module_profile: bool = True, module_depth: int = -1):
        """write_module_profile: write DeepSpeed's per-module table to the run folder.
        module_depth: how deep the table goes (-1: every level)."""
        self.write_module_profile = write_module_profile
        self.module_depth = module_depth
        self.flops_per_sample: float | None = None
        self.macs_per_sample: float | None = None

    def on_fit_start(self, trainer, pl_module):
        total = sum(p.numel() for p in pl_module.parameters())
        trainable = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        metrics = {"model/params_total": float(total), "model/params_trainable": float(trainable)}

        try:
            from deepspeed.profiling.flops_profiler import get_model_profile

            batch = next(iter(trainer.datamodule.train_dataloader()))
            one_sample = batch[0][:1].to(pl_module.device)
            profile_path = None
            if self.write_module_profile and trainer.is_global_zero and trainer.log_dir:
                Path(trainer.log_dir).mkdir(parents=True, exist_ok=True)
                profile_path = str(Path(trainer.log_dir) / FLOPS_PROFILE_FILE)
            was_training = pl_module.training
            pl_module.eval()
            flops, macs, _ = get_model_profile(
                pl_module,
                args=[one_sample],
                print_profile=profile_path is not None,
                detailed=True,
                module_depth=self.module_depth,
                warm_up=0,
                as_string=False,
                output_file=profile_path,
            )
            if was_training:
                pl_module.train()
            self.flops_per_sample = float(flops)
            metrics["model/forward_flops_per_sample"] = self.flops_per_sample
            self.macs_per_sample = float(macs)
            metrics["model/forward_macs_per_sample"] = self.macs_per_sample
        except Exception as e:  # counting must never kill a run
            rank_zero_warn(f"FLOP counting with DeepSpeed failed ({e}); continuing without it.")

        rank_zero_info(f"[flops_params] {metrics}")
        if trainer.logger is not None:
            trainer.logger.log_hyperparams(metrics)
