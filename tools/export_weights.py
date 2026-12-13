"""Export tensor-only model weights from a locally trained checkpoint."""

import argparse
import json
from pathlib import Path

import torch


def export(source: Path, destination: Path, state_key: str) -> dict:
    checkpoint = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint if state_key == "raw" else checkpoint[state_key]
    if not isinstance(state, dict) or not state or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError("Expected a state dictionary with tensor values only")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial")
    torch.save(dict(state), temporary)
    exported = torch.load(temporary, map_location="meta", weights_only=True)
    if exported.keys() != state.keys() or any(
        item.shape != state[key].shape or item.dtype != state[key].dtype
        for key, item in exported.items()
    ):
        raise ValueError("Exported tensor schema differs from the source")
    temporary.rename(destination)
    return {"file": destination.name,
            "bytes": destination.stat().st_size, "tensors": len(state), "source_state": state_key}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--state-key", choices=("ema", "model", "raw"), default="ema")
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output, args.state_key)))


if __name__ == "__main__":
    main()
