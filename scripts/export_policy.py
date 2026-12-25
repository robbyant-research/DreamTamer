"""Export a lightweight inference-only policy checkpoint from a training checkpoint."""
import argparse
from pathlib import Path

import torch


def export_checkpoint(source: Path, output: Path, *, dtype: str | None = None) -> dict:
    """Strip optimizer and RNG state, keeping only inference policy parameters."""
    saved = torch.load(source, map_location="cpu", weights_only=True)
    if "parameters" not in saved or "backend" not in saved:
        raise ValueError("Expected a DreamTamer training checkpoint containing 'backend' and 'parameters'")
    target_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(dtype)
    if dtype is not None and target_dtype is None:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from fp32, fp16, bf16")
    parameters = {
        name: (tensor.detach().cpu().to(target_dtype) if target_dtype is not None else tensor.detach().cpu())
        for name, tensor in saved["parameters"].items()
    }
    payload = dict(
        backend=saved["backend"],
        parameters=parameters,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
    temporary.replace(output)
    return payload


def summarize_checkpoint(source: Path) -> dict:
    saved = torch.load(source, map_location="cpu", weights_only=True)
    params = saved.get("parameters", {})
    return dict(
        backend=saved.get("backend"),
        step=saved.get("step"),
        best_step=saved.get("best_step"),
        tensors=len(params),
        num_parameters=sum(int(t.numel()) for t in params.values()),
        has_optimizer="optimizer" in saved,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Input training checkpoint (e.g. best.pt)")
    parser.add_argument("--output", type=Path, help="Output path for the inference-only policy checkpoint")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], help="Optional parameter cast for export")
    parser.add_argument("--info", action="store_true", help="Print checkpoint metadata without exporting")
    args = parser.parse_args()

    info = summarize_checkpoint(args.checkpoint)
    if args.info or args.output is None:
        print(info)
        if args.output is None:
            return
    payload = export_checkpoint(args.checkpoint, args.output, dtype=args.dtype)
    print(f"Exported {len(payload['parameters'])} tensors ({payload['backend']}) to {args.output}")


if __name__ == "__main__":
    main()
