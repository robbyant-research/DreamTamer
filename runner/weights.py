"""Load DreamTamer adapter checkpoints (or merged full-model weights) into a backend."""
import torch


def load_weights(backend, kind, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "parameters" in checkpoint:
        if checkpoint["backend"] != type(backend).__name__:
            raise ValueError("Wrong backend in checkpoint")
        state = checkpoint["parameters"]
    elif kind == "ctrlworld":
        state = checkpoint.get("model", checkpoint)
        if any(name.startswith("unet.base_model.model.") for name in state):
            state = {k: v for k, v in state.items() if ".lora_A.old." not in k and ".lora_B.old." not in k}
            backend.model.load_state_dict(state, strict=True)
        else:
            backend.model.unet = backend.model.unet.merge_and_unload()
            backend.model.pipeline.unet = backend.model.unet
            backend.model.load_state_dict(state, strict=True)
        return
    else:
        raise ValueError("Unsupported policy checkpoint")
    parameters = {n: p for n, p in backend.model.named_parameters() if p.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError("Checkpoint trainable tensor names differ")
    with torch.no_grad():
        for name, p in parameters.items():
            if p.shape != state[name].shape:
                raise ValueError(f"Shape mismatch for {name}")
            p.copy_(state[name])
