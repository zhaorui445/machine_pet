# -*- coding: utf-8 -*-
"""Merge the R75 LoRA adapter into the NF4 weights, in place, layer by layer.

The result keeps the exact 4-bit structure and inference path, so speed matches
the current model. v1 stays untouched for rollback.
"""
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\机器")
DEPS = ROOT / "data/petlm/experiments/xiaoman-qwen-last-answer-r1/deps"
sys.path[:0] = [str(DEPS), str(ROOT)]
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import bitsandbytes as bnb
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

V1 = ROOT / "data/petlm/runtime/inference-cache/qwen3-4b-nf4-v1"
V2 = ROOT / "data/petlm/runtime/inference-cache/qwen3-4b-nf4-v2"
ADAPTER = ROOT / "data/petlm/experiments/xiaoman-r75-tone-block/adapter"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


tokenizer = AutoTokenizer.from_pretrained(V1, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(V1, local_files_only=True, dtype=torch.bfloat16,
                                             device_map={"": 0}, attn_implementation="sdpa",
                                             low_cpu_mem_usage=True)
peft = PeftModel.from_pretrained(model, ADAPTER)
print("attached", flush=True)

merged = 0
from peft.tuners.lora import LoraLayer

for name, module in peft.named_modules():
    if not isinstance(module, LoraLayer):
        continue
    base = module.base_layer
    if not isinstance(base, bnb.nn.Linear4bit):
        raise RuntimeError(f"unexpected base layer at {name}: {type(base)}")
    scaling = module.scaling["default"]
    weight4 = base.weight
    state = weight4.quant_state
    weight = bnb.functional.dequantize_4bit(weight4.data, quant_state=state).to(torch.bfloat16)
    delta = (module.lora_B["default"].weight.to(torch.bfloat16)
             @ module.lora_A["default"].weight.to(torch.bfloat16)) * scaling
    if weight.shape != delta.shape:
        raise RuntimeError(f"shape mismatch at {name}: {weight.shape} vs {delta.shape}")
    updated = (weight + delta).to(torch.bfloat16)
    packed, new_state = bnb.functional.quantize_4bit(
        updated, blocksize=state.blocksize, quant_type=state.quant_type,
        compress_statistics=getattr(state, "state2", None) is not None, quant_storage=torch.uint8)
    weight4.data = packed
    weight4.quant_state = new_state
    merged += 1
    del weight, delta, updated
    if merged % 36 == 0:
        print(f"merged {merged} layers", flush=True)
print("merged layers:", merged, flush=True)

# Remove the LoRA wrappers so the saved state dict has plain module names.
layers = [(name, module) for name, module in peft.named_modules() if isinstance(module, LoraLayer)]
for name, module in layers:
    parent_name, _, child = name.rpartition(".")
    parent = peft.get_submodule(parent_name) if parent_name else peft
    setattr(parent, child, module.base_layer)
print("unwrapped layers:", len(layers), flush=True)

hf = peft.base_model.model
V2.mkdir(parents=True, exist_ok=True)
hf.save_pretrained(V2, safe_serialization=True, max_shard_size="1GB")
tokenizer.save_pretrained(V2)

source = json.loads((V1 / "cache-manifest.json").read_text(encoding="utf-8"))["source"]
files = {path.name: sha(path) for path in sorted(V2.iterdir()) if path.is_file()}
(V2 / "cache-manifest.json").write_text(
    json.dumps({"schema": 1, "source": source, "files": files}, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8")
print(json.dumps({"layer_count": merged, "files": len(files), "size_mb":
                  round(sum((V2 / name).stat().st_size for name in files) / 1e6)}, ensure_ascii=False))

del peft, hf, model
gc.collect()
torch.cuda.empty_cache()
