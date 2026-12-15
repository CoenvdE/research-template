"""Rebuild a trained module from its Lightning checkpoint, for scripts that evaluate or plot a
finished run with some hyperparameters changed (e.g. more samples at test time).

`uv run train test --ckpt_path ...` restores the checkpoint's own hyperparameters; this loads the
trained weights into a module built with some of them replaced. (From muzies.)
"""

import inspect

import torch


def load_module_from_checkpoint(checkpoint_path, module_class, **overrides):
    """The trained module_class module, in eval mode. overrides replace saved hyperparameters.
    Saved hyperparameters the class no longer accepts are dropped with a printed note, so a
    renamed option is not lost silently."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = checkpoint["hyper_parameters"]
    accepted = inspect.signature(module_class.__init__).parameters
    dropped = sorted(name for name in saved if name not in accepted)
    if dropped:
        print(f"{module_class.__name__} no longer accepts these saved hyperparameters: {dropped}")
    kept = {name: value for name, value in saved.items() if name in accepted}
    module = module_class(**{**kept, **overrides})
    module.load_state_dict(checkpoint["state_dict"])  # weights and buffers
    return module.eval()
