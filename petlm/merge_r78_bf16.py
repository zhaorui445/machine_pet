# -*- coding: utf-8 -*-
"""Merge the R75 LoRA adapter into bf16 weights for GGUF conversion.

The NF4 layer is dequantized once per target module, the LoRA delta is added in
bf16, and the result replaces the 4-bit module with a plain bf16 Linear. The
saved model has no quantization_config, so llama.cpp can convert it.
"""
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\机器")
DEPS = ROOT / "data/petlm/experiments/xiaoman-qwen-last-answer-r1/deps"
sys.path[:0] = [str(DEPS), str(ROOT)]
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn as nn
import bitsandbytes as bnb
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from peft.tuners.lora import LoraLayer

V1 = ROOT / "data/petlm/runtime/inference-cache/qwen3-4b-nf4-v1"
ADAPTER = ROOT / "data/petlm/experiments/xiaoman-r78-child-block/adapter"
OUT = ROOT / "data/petlm/runtime/merged/qwen3-4b-tone-r78-bf16"

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

tokenizer = AutoTokenizer.from_pretrained(V1, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(V1, local_files_only=True, dtype=torch.bfloat16,
                                             device_map={"": 0}, attn_implementation="sdpa",
                                             low_cpu_mem_usage=True)
model = PeftModel.from_pretrained(model, ADAPTER)
print("attached", flush=True)

hf = model.base_model.model
merged = 0
for name, module in list(hf.named_modules()):
    if not isinstance(module, bnb.nn.Linear4bit):
        continue
    parent_name, _, child = name.rpartition(".")
    parent = hf.get_submodule(parent_name) if parent_name else hf
    weight = module.weight
    weight_bf16 = bnb.functional.dequantize_4bit(weight.data, quant_state=weight.quant_state).to(torch.bfloat16)
    bias = None if module.bias is None else module.bias.detach().to(torch.bfloat16).cpu()
    linear = nn.Linear(weight_bf16.shape[1], weight_bf16.shape[0], bias=bias is not None, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(weight_bf16.cpu())
        if bias is not None:
            linear.bias.copy_(bias)
    setattr(parent, child, linear)
    del weight_bf16
    merged += 1
    if merged % 36 == 0:
        print(f"dequantized {merged}", flush=True)
print("dequantized modules:", merged, flush=True)

# Apply the LoRA delta in bf16 for the target modules.
layers = [(name, module) for name, module in model.named_modules() if isinstance(module, LoraLayer)]
print("lora layers:", len(layers), flush=True)
for name, module in layers:
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    base = module.base_layer
    weight = base.weight.detach().float().cpu()
    delta = ((module.lora_B["default"].weight.float() @ module.lora_A["default"].weight.float()) * module.scaling["default"]).cpu()
    updated = (weight + delta).to(torch.bfloat16)
    linear = nn.Linear(updated.shape[1], updated.shape[0], bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(updated)
    setattr(parent, child, linear)
    del weight, delta, updated
    gc.collect()
print("applied lora:", len(layers), flush=True)

model.to("cpu")
hf = model.base_model.model if hasattr(model, "base_model") else model
cfg = hf.config
cfg.__dict__.pop("quantization_config", None)
for key in ("dtype", "torch_dtype"):
    value = getattr(cfg, key, None)
    if isinstance(value, torch.dtype):
        setattr(cfg, key, "bfloat16")
try:
    json.dumps(cfg.to_dict())
except TypeError as exc:
    print("config not serializable:", exc, flush=True)
    for key in list(cfg.to_dict()):
        value = getattr(cfg, key, None)
        if isinstance(value, torch.dtype):
            setattr(cfg, key, "bfloat16")
    json.dumps(cfg.to_dict())
hf.save_pretrained(OUT, safe_serialization=True, max_shard_size="2GB")
tokenizer.save_pretrained(OUT)
size = sum(path.stat().st_size for path in OUT.iterdir())
print(json.dumps({"saved": str(OUT), "gb": round(size / 1e9, 2)}, ensure_ascii=False))
