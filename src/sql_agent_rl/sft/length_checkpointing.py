"""ms-swift callback for single-GPU Qwen3.5 text-only LoRA training."""
import os

from swift.callbacks import TrainerCallback, callbacks_map
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel


def install_length_checkpointing(model, threshold):
    text, = (module for module in model.modules() if isinstance(module, Qwen3_5TextModel))
    if threshold <= 0 or not all(hasattr(layer, "_gradient_checkpointing_func") for layer in text.layers):
        raise ValueError("Enable gradient checkpointing before setting the length threshold")
    seen = set()

    def select_layers(module, args, kwargs):
        if not module.training:
            return
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        length = ids.shape[-1] if ids is not None else kwargs["inputs_embeds"].shape[-2]
        enabled = length > threshold
        for layer in module.layers:
            layer.gradient_checkpointing = enabled
        if enabled not in seen:
            print(f"[SFT] length={length} threshold={threshold} decoder_checkpointing={enabled}", flush=True)
            seen.add(enabled)

    return text.register_forward_pre_hook(select_layers, with_kwargs=True)


class LengthCheckpointing(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.handle = install_length_checkpointing(kwargs["model"], int(os.environ["SFT_GC_THRESHOLD"]))

    def on_train_end(self, args, state, control, **kwargs):
        self.handle.remove()


callbacks_map["length_checkpointing"] = LengthCheckpointing
