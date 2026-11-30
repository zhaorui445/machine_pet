"""Verified local serialization of the existing NF4 model, never training weights.

The original loader verifies the original base before building this cache. Every
cached file is hashed again before loading; incomplete/stale caches fall back to
the original loader. All cache inputs are local, and no adapter is accepted.
"""
import hashlib
import json
from pathlib import Path
import time
import uuid


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(loader_path, base_dir):
    return {name: sha(path) for name, path in {
        'base_source': base_dir / 'base-source.json',
        'base_loader': base_dir / 'run.py',
        'parent_loader': loader_path,
    }.items()}


def validate_cache(directory, expected):
    manifest = json.loads((directory / 'cache-manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 1 or manifest.get('source') != expected:
        raise ValueError('Inference cache source changed')
    files = manifest.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('Empty inference cache')
    actual = {p.name for p in directory.iterdir() if p.name != 'cache-manifest.json'}
    if actual != set(files) or not {'config.json', 'tokenizer_config.json'}.issubset(files):
        raise ValueError('Incomplete inference cache')
    if not any(name.endswith('.safetensors') for name in files):
        raise ValueError('Missing safe model weights')
    for name, digest in files.items():
        path = directory / name
        if (Path(name).name != name or '/' in name or '\\' in name
                or path.is_symlink() or not path.is_file() or sha(path) != digest):
            raise ValueError('Inference cache integrity failure: ' + name)
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    quant = config.get('quantization_config', {})
    if (quant.get('quant_method') != 'bitsandbytes' or quant.get('bnb_4bit_quant_type') != 'nf4'
            or not quant.get('bnb_4bit_use_double_quant')
            or not quant.get('load_in_4bit', quant.get('_load_in_4bit'))):
        raise ValueError('Unexpected inference cache quantization')
    return manifest


def write_cache(model, tokenizer, directory, source):
    if getattr(model, 'peft_config', None):
        raise ValueError('Adapters must not enter the base inference cache')
    directory.parent.mkdir(parents=True, exist_ok=True)
    building = directory.with_name(directory.name + '.building-' + uuid.uuid4().hex)
    building.mkdir()
    model.save_pretrained(building, safe_serialization=True, max_shard_size='1GB')
    tokenizer.save_pretrained(building)
    manifest = {'schema': 1, 'source': source,
                'files': {p.name: sha(p) for p in sorted(building.iterdir()) if p.is_file()}}
    (building / 'cache-manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    # No overwrite: an interrupted build never becomes the live cache.
    building.rename(directory)
    return manifest


def load_model(loader, base_dir, directory, *, build=False):
    started = time.perf_counter()
    base_dir, directory = Path(base_dir), Path(directory)
    source = identity(Path(loader.__file__), base_dir)
    if directory.is_dir():
        try:
            validate_cache(directory, source)
        except (OSError, ValueError, TypeError) as exc:
            print('Inference cache rejected; loading verified original:', str(exc), flush=True)
        else:
            prior = loader.load_prior()  # Set the same offline dependency path.
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError('CUDA and bf16 are required')
            tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                directory, local_files_only=True, dtype=torch.bfloat16,
                device_map={'': 0}, attn_implementation='sdpa', low_cpu_mem_usage=True)
            print(f'Checked inference cache loaded in {time.perf_counter() - started:.2f}s', flush=True)
            return model, tokenizer, prior
    model, tokenizer, prior = loader.load_model()
    if build and not directory.exists():
        write_cache(model, tokenizer, directory, source)
        print(f'Inference cache created in {time.perf_counter() - started:.2f}s', flush=True)
    return model, tokenizer, prior
