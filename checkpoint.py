"""
Reading and writing model checkpoints as .safetensors files.

A checkpoint is a dictionary: the weights under "model", and beside them whatever
the training script wants to remember (the model's settings, the step, the
validation loss, the vocabulary). In the file, the weights are stored as plain
tensors and everything else as JSON text in the file's header -- so loading a
checkpoint never runs code from the file, unlike a pickled .pt file.

    checkpoint.save({"model": model.state_dict(), "config": config, "iter": it}, path)
    ck = checkpoint.load(path, device)      # the same dictionary back

A GPTConfig under "config" is stored as a dictionary and rebuilt on loading.
Pickled .pt checkpoints load too (by file extension).

    python checkpoint.py old.pt [new.safetensors]     convert a .pt checkpoint
"""

import dataclasses
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open


def save(ckpt, path):
    meta = {}
    for k, v in ckpt.items():
        if k == "model":
            continue
        meta[k] = dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v
    # clone: tied weights share memory, which safetensors does not store
    weights = {k: v.detach().cpu().contiguous().clone() for k, v in ckpt["model"].items()}
    tmp = path + ".tmp"
    save_file(weights, tmp, metadata={"checkpoint": json.dumps(meta)})
    os.replace(tmp, path)


def load(path, device="cpu"):
    if not path.endswith(".safetensors"):
        from model import GPTConfig
        torch.serialization.add_safe_globals([GPTConfig])
        return torch.load(path, map_location=device, weights_only=False)
    with safe_open(path, framework="pt") as f:
        meta = json.loads((f.metadata() or {}).get("checkpoint", "{}"))
    if "config" in meta:
        from model import GPTConfig
        meta["config"] = GPTConfig(**meta["config"])
    # read on the processor; load_state_dict() copies the weights to wherever the model is
    meta["model"] = load_file(path)
    return meta


if __name__ == "__main__":
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + ".safetensors"
    save(load(src), dst)
    print(f"{src} -> {dst}")
