# SPDX-License-Identifier: Apache-2.0
"""The official Drama 3 checkpoint (block-FP8 routed experts, bf16 elsewhere) -> 4-bit weights.

No calibration data. One scale per group of weights along the input dimension, each group's scale
picked by a search for the least error:
- the routed experts (FP8 with 128 x 128 block scales, dequantized first), groups of 128, as
  HIGGS (Malinovskii et al., "Pushing the Limits of Large Language Model Quantization"): each
  block of 128 inputs rotated by a randomized Hadamard matrix (outliers spread over the block,
  the weights become near Gaussian), then rounded to the 16 levels with the least error for a
  Gaussian. The engine rotates the experts' inputs the same way, so their outputs are unchanged.
  tools/convert_drama3_higgs.py writes the same files without this package (a test keeps them
  equal). Older prebuilt downloads have only the INT4 shards.
  Teacher-forced on real speech, this won back about three quarters of what plain 4-bit rounding
  of the experts cost (GPTQ, calibrated on speech, about half);
- full attention Q/K/V/O: symmetric INT8 directly from BF16, groups of 128;
- linear attention in_proj_qkv / in_proj_z / out_proj: symmetric INT4, groups of 32.
The shared experts stay bf16 (4 bits there breaks the model: its gate and up errors multiply).
Everything else is copied unchanged.

INT4 layout: ``qweight`` int32 [K/8, N] (value k at bits 4 * (k % 8) of word k // 8) and ``scales``
fp16 [K/G, N]. The dense linears' values are stored + 8 with ``qzeros`` (all 8) and a sorted
``g_idx`` (as GPTQ readers expect); the experts' are indices into the grid in the config, their
rotation's signs stored as ``quant.hadamard_signs.<K>``. (``experts="int4"`` writes the experts as
the dense linears: the community drama-3-int4 builds' layout.)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

GROUP = 128  # the experts'
DENSE_GROUP = 32
ATTENTION_GROUP = 128
CLIPS = (1.0, 0.81, 20)  # torch.linspace: amax / 7 down to 0.81 x that
EXPERT = re.compile(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$")
DENSE = re.compile(r"\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))\.weight$")
DENSE_TARGETS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
]  # fmt: skip
ZERO_POINTS = -2004318072  # 0x88888888: eight 4-bit zero points of 8
SHARD_BYTES = 2_000_000_000
STATS = "quant_stats.json"  # written last: a folder with it is complete
# The experts' 16 levels: least squared error for a standard Gaussian (Lloyd-Max).
GRID = (-2.7326, -2.0690, -1.6181, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
        0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326)  # fmt: skip
GRID_SCALES = (1.0, 0.5, 26)  # torch.linspace of the group's amax / GRID[-1] tried as its scale
ROTATION = 128  # Hadamard block = the experts' group
SIGNS = "quant.hadamard_signs.{}"  # the rotation's random signs for an input size K
NOTICE = "NOTICE"  # the attribution and the changes, as the Fish Audio Community License asks of a Derivative Work


def notice(experts: str = "higgs", dense_group: int = DENSE_GROUP) -> str:
    """The build's NOTICE text: the license's attribution line, then how the weights were changed."""
    expert_change = (
        "each block of 128 input weights rotated by a randomized Hadamard matrix, then rounded to 16\n"
        "  levels fitted to a Gaussian, with one fp16 scale per group of 128 (the HIGGS method). The sign\n"
        '  vectors of the rotation are stored as "quant.hadamard_signs.<K>".'
        if experts == "higgs"
        else f"symmetric 4-bit integers with one fp16 scale per group of {GROUP}."
    )
    full = (
        "8 bits in groups of 128"
        if experts == "higgs" and dense_group == DENSE_GROUP
        else f"4 bits in groups of {dense_group}"
    )
    return (
        "These Fish Audio Materials are licensed under the Fish Audio Community License, Version 1.0. "
        "Copyright © 39 AI, INC. All Rights Reserved.\n\n"
        "Built with Fish Audio.\n\n"
        "This is a Derivative Work of Fish Audio Drama 3 (https://huggingface.co/fishaudio/drama-3). The\n"
        "attribution above applies to the Fish Audio Materials. Changes made to them:\n\n"
        f"- The routed experts' weights (FP8 with block scales in the original) were converted to 4 bits:\n  {expert_change}\n"
        f"- Full attention Q/K/V/O converted from BF16 to symmetric {full}.\n"
        f"- Linear attention in_proj_qkv / in_proj_z / out_proj converted from BF16 to symmetric INT4 G{dense_group}.\n"
        '- config.json gained a "quantization_config" describing these formats; quant_stats.json records\n'
        "  the conversion's weight errors.\n"
        "- Everything else (shared experts, routers, embeddings, output head, the codebook decoder, the\n"
        "  audio codec, the tokenizer files and the chat template) is unchanged.\n\n"
        "Converted with convert_drama3_higgs.py (Apache-2.0).\n"
    )


def hadamard(n: int = ROTATION, device=None):
    """The orthonormal Hadamard matrix [n, n] (Sylvester), float32."""
    import torch

    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / math.sqrt(n)).to(device)


def rotation_signs(k: int):
    """The rotation's ±1 per input position (fixed per K; stored with the weights anyway)."""
    import torch

    g = torch.Generator().manual_seed(k)
    return (torch.randint(0, 2, (k,), generator=g) * 2 - 1).to(torch.float32)


def rotate(x, signs, h=None):
    """x [..., K] times blockdiag(diag(signs) H) along K, in float32 (returned in x's dtype). The
    same for weights [N, K] and for the inputs they multiply: x W^T = rotate(x) rotate(W)^T."""
    k = x.shape[-1]
    h = hadamard(ROTATION, x.device) if h is None else h
    y = (x.float() * signs.to(x.device)).reshape(*x.shape[:-1], k // ROTATION, ROTATION) @ h
    return y.reshape(x.shape).to(x.dtype)


def unrotate(x, signs, h=None):
    """rotate's inverse."""
    k = x.shape[-1]
    h = hadamard(ROTATION, x.device) if h is None else h
    y = (x.float().reshape(*x.shape[:-1], k // ROTATION, ROTATION) @ h.T).reshape(x.shape)
    return (y * signs.to(x.device)).to(x.dtype)


def quantize_grid(w, grid=GRID, group: int = GROUP):
    """float32 [N, K] -> (q uint8 [N, K]: indices into ``grid``, scales float32 [N, K / group])."""
    import torch

    n, k = w.shape
    wg = w.view(n, k // group, group)
    levels = torch.tensor(grid, device=w.device)
    edges = (levels[1:] + levels[:-1]) / 2
    base = wg.abs().amax(-1, keepdim=True).clamp_min(1e-12) / levels.abs().max()
    best_err = torch.full_like(base, float("inf"))
    best_s = base.clone()
    for c in torch.linspace(*GRID_SCALES).tolist():
        s = (base * c).half().float()  # as stored
        err = ((levels[torch.bucketize(wg / s, edges)] * s - wg) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    q = torch.bucketize(wg / best_s, edges)
    return q.view(n, k).to(torch.uint8), best_s.squeeze(-1)


def restore_grid(q, s, grid=GRID):
    """quantize_grid's output -> float32 [N, K]."""
    import torch

    group = q.shape[1] // s.shape[1]
    return torch.tensor(grid, device=q.device)[q.long()] * s.float().repeat_interleave(group, 1)


def dequant_fp8(w, s):
    """FP8 [N, K] with block scales [ceil(N/128), ceil(K/128)] -> float32 [N, K]."""
    n, k = w.shape
    s = s.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return w.float() * s


def quantize(w, group: int = GROUP):
    """float32 [N, K] -> (q uint8 [N, K] in 0..15, scales float32 [N, K / group])."""
    import torch

    n, k = w.shape
    wg = w.view(n, k // group, group)
    amax = wg.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_err = torch.full_like(amax, float("inf"))
    best_s = amax / 7.0
    for c in torch.linspace(*CLIPS).tolist():
        s = amax * c / 7.0
        err = (((wg / s).round().clamp(-8, 7) * s - wg) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    q = (wg / best_s).round().clamp(-8, 7) + 8
    return q.view(n, k).to(torch.uint8), best_s.squeeze(-1)


def restore(q, s):
    """quantize's output -> float32 [N, K]."""
    group = q.shape[1] // s.shape[1]
    return (q.float() - 8) * s.float().repeat_interleave(group, 1)


def pack(q):
    """q uint8 [N, K] (0..15) -> int32 [K/8, N]."""
    import torch

    n, k = q.shape
    qt = q.t().contiguous().view(k // 8, 8, n).to(torch.int64)
    shifts = (torch.arange(8, device=q.device, dtype=torch.int64) * 4).view(1, 8, 1)
    word = (qt << shifts).sum(1)
    return (word - (word >= 2**31).to(torch.int64) * 2**32).to(torch.int32)


def unpack(qweight):
    """int32 [..., K/8, N] -> [..., K, N] in 0..15 (int32)."""
    import torch

    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    return ((qweight.unsqueeze(-2) >> shifts.view(8, 1)) & 0xF).flatten(-3, -2)


def dequant(qweight, scales, dtype=None, grid=None):
    """int32 [..., K/8, N] + fp16 [..., K/G, N] -> W [..., K, N] = (q - 8) x scale, or
    grid[q] x scale with a grid (a float32 tensor of 16 levels: the experts')."""
    import torch

    group = qweight.shape[-2] * 8 // scales.shape[-2]
    q = unpack(qweight)
    values = (q - 8).to(torch.float32) if grid is None else grid.to(q.device)[q.long()]
    w = values * scales.to(torch.float32).repeat_interleave(group, dim=-2)
    return w.to(dtype or torch.bfloat16)


def quantize_int8(weight, group: int = ATTENTION_GROUP):
    """Symmetric INT8 [K, N] with FP16 scales [K/group, N], as read by the GEMV kernel."""
    import torch

    n, k = weight.shape
    w = weight.t().float().reshape(k // group, group, n)
    scale = (w.abs().amax(1, keepdim=True) / 127.0).clamp_min(1e-12)
    q = (w / scale).round().clamp(-127, 127).to(torch.int8).reshape(k, n).contiguous()
    return q, scale.reshape(k // group, n).half().contiguous()


INDEX = "model.safetensors.index.json"
FOLDER = "fishaudio__drama-3__mixed"
ASSETS = (
    "codec.pth",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "LICENSE",
)
EXPERTS = tuple(f"experts-{i:05d}-of-00008" for i in range(1, 9))
MODULES = (
    *EXPERTS,
    "attention",
    "linear_attention",
    "shared_experts",
    "embeddings",
    "lm_head",
    "backbone",
    "audio_shared",
    "audio_mtp",
)
FILES = (
    *ASSETS,
    "config.json",
    INDEX,
    "manifest.json",
    "NOTICE",
    "quant_stats.json",
    *(f"{m}.safetensors" for m in MODULES),
)
FULL = dict(
    quant_method="int8",
    bits=8,
    group_size=128,
    sym=True,
    layout="KN",
    scale_dtype="float16",
    targets=[f"self_attn.{p}_proj" for p in "qkvo"],
)
LINEAR = dict(
    quant_method="gptq_marlin",
    bits=4,
    group_size=32,
    sym=True,
    desc_act=False,
    targets=[f"linear_attn.{p}" for p in ("in_proj_qkv", "in_proj_z", "out_proj")],
)
PREFIX = "model.language_model."
HIGGS = dict(
    quant_method="higgs",
    bits=4,
    group_size=128,
    grid=list(GRID),
    rotation=dict(kind="randomized_hadamard", block=ROTATION, signs=SIGNS.format("<K>")),
)
V2 = dict(quant_method="drama3-mixed", format_version=2, experts=HIGGS, linear_attention=LINEAR, full_attention=FULL)


def dimensions(text):
    """Q includes the output gate. Return [K, N] for every full-attention projection."""
    h = text["hidden_size"]
    q = text["head_dim"] * text["num_attention_heads"]
    kv = text["head_dim"] * text["num_key_value_heads"]
    shapes = {"q": (h, 2 * q), "k": (h, kv), "v": (h, kv), "o": (q, h)}
    return {
        f"{PREFIX}layers.{i}.self_attn.{p}_proj": shape
        for i, kind in enumerate(text["layer_types"])
        if kind == "full_attention"
        for p, shape in shapes.items()
    }


def module(key):
    if key.startswith("quant.hadamard_signs."):
        return EXPERTS[0]
    if ".mlp.experts." in key:
        return EXPERTS[int(key.split(".layers.")[1].split(".")[0]) // 5]
    if ".self_attn." in key and key.endswith(("_proj.weight", "_proj.qweight", "_proj.scales")):
        return "attention"
    if ".linear_attn." in key:
        return "linear_attention"
    if ".mlp.shared_expert" in key:
        return "shared_experts"
    if key.startswith("audio_decoder_mtp."):
        return "audio_mtp"
    if key.startswith(("audio_decoder.", "audio_decoder_mtp_shared.")):
        return "audio_shared"
    if key == "lm_head.weight":
        return "lm_head"
    if key == PREFIX + "embed_tokens.weight":
        return "embeddings"
    if key.startswith(PREFIX) and key.endswith(("norm.weight", ".mlp.gate.weight")):
        return "backbone"
    raise ValueError(f"Unknown tensor {key}")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_index(cfg, mapping):
    keys = {f"{b}.{s}" for b in dimensions(cfg["text_config"]) for s in ("qweight", "scales")}
    required = keys | {SIGNS.format(512), SIGNS.format(2048)}
    if len(keys) != 80 or len(mapping) != 62557 or not required <= mapping.keys():
        raise ValueError("Incomplete v2 index")
    for key, file in mapping.items():
        expected = module(key)
        if file != expected + ".safetensors":
            raise ValueError(f"Wrong shard for {key}")


def validate(root, cfg, mapping, *, verify_hashes=False):
    """Check the index before pinning memory. Full verification is for installation."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    files = manifest["files"]
    if manifest.get("format_version") != 2 or set(files) != set(FILES) - {"manifest.json"}:
        raise ValueError("Invalid Drama 3 v2 manifest")
    for name, record in files.items():
        path = root / name
        if path.stat().st_size != record["size"]:
            raise ValueError(f"Wrong size for {name}")
        if (verify_hashes or name in ("config.json", INDEX)) and digest(path) != record["sha256"]:
            raise ValueError(f"Wrong SHA-256 for {name}")
    check_index(cfg, mapping)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n")


def write_manifest(src, work, names):
    files = {
        f: dict(size=(work / f).stat().st_size, sha256=digest(work / f), module=Path(f).stem) for f in sorted(names)
    }
    build_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:24]
    sources = {name: digest(src / name) for name in ("config.json", INDEX)}
    write_json(work / "manifest.json", dict(format_version=2, build_id=build_id, sources=sources, files=files))


def _convert(
    src: Path,
    dst: Path,
    progress: Callable[[float], None] | None = None,
    device: str | None = None,
    dense_group: int = DENSE_GROUP,
    experts: str = "higgs",
) -> dict:
    """Write the 4-bit model of ``src`` into ``dst`` (built in ``dst.build`` and renamed when
    complete). ``progress(fraction)`` may raise to cancel. ``experts``: "higgs" (rotation + grid)
    or "int4" (as the dense linears, groups of 128). Returns the quantization error stats."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if experts not in ("higgs", "int4"):
        raise ValueError(f"unknown experts format {experts!r}")
    mixed = experts == "higgs" and dense_group == DENSE_GROUP
    if src.resolve() == dst.resolve():
        raise ValueError("Use a separate destination for the converted model")
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    h = hadamard(ROTATION, device)
    signs: dict[int, object] = {}  # input size -> the rotation's signs (written once each)
    progress = progress or (lambda fraction: None)
    weight_map = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    handles: dict[str, object] = {}

    def get(key):
        shard = weight_map[key]
        if shard not in handles:
            handles[shard] = safe_open(str(src / shard), "pt")
        return handles[shard].get_tensor(key)

    work = dst.with_name(dst.name + ".build")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    stats: dict[str, dict] = {}
    out: dict = {}
    out_bytes = total = 0
    current = None
    names: list[str] = []
    placed: dict[str, str] = {}

    def flush():
        nonlocal out, out_bytes
        if out:
            name = f"{current}.safetensors" if mixed else f"model-{len(names) + 1:05d}.safetensors"
            metadata = {"format": "pt"}
            if current == "attention":
                metadata = {
                    "notice": "Built with Fish Audio. Drama 3 full attention Q/K/V/O from BF16 to symmetric INT8 G128."
                }
            save_file(out, str(work / name), metadata=metadata)
            names.append(name)
            placed.update(dict.fromkeys(out, name))
            out, out_bytes = {}, 0

    def put(key, t):
        nonlocal out_bytes, total
        out[key] = t.contiguous().cpu()
        out_bytes += t.numel() * t.element_size()
        total += t.nbytes
        if not mixed and out_bytes > SHARD_BYTES:
            flush()

    def record(kind, w, back, src_bytes, packed_bytes):
        err = ((back - w).norm() / w.norm().clamp_min(1e-12)).item()
        st = stats.setdefault(
            kind, {"tensors": 0, "rel_err_sum": 0.0, "rel_err_max": 0.0, "src_bytes": 0, "packed_bytes": 0}
        )
        st["tensors"] += 1
        st["rel_err_sum"] += err
        st["rel_err_max"] = max(st["rel_err_max"], err)
        st["src_bytes"] += src_bytes
        st["packed_bytes"] += packed_bytes

    # Visit each module once, keeping at most one output shard in memory.
    keys = list(weight_map)
    if mixed:
        keys.sort(key=lambda k: MODULES.index(module(k)))
    with torch.inference_mode():
        for i, key in enumerate(keys):
            progress(i / len(keys))
            if mixed and module(key) != current:
                flush()
                current = module(key)
            if key.endswith(".weight_scale_inv") and EXPERT.search(key.removesuffix("_scale_inv")):
                continue
            base = key.removesuffix(".weight")
            if EXPERT.search(key):
                raw, block = get(key), get(key + "_scale_inv")
                if raw.dtype != torch.float8_e4m3fn:
                    raise ValueError(f"{key}: expected FP8 experts, found {raw.dtype}")
                w = dequant_fp8(raw.to(device), block.to(device))
                if experts == "higgs":
                    k = w.shape[1]
                    if k not in signs:
                        signs[k] = rotation_signs(k)
                        put(SIGNS.format(k), signs[k])
                    w = rotate(w, signs[k], h)
                    q, s = quantize_grid(w)
                else:
                    q, s = quantize(w)
                qw, sc = pack(q), s.t().contiguous().half()
                back = restore_grid(q, s) if experts == "higgs" else restore(q, s)
                record("experts", w, back, raw.nbytes + block.nbytes, qw.nbytes + sc.nbytes)
                put(base + ".qweight", qw)
                put(base + ".scales", sc)
            elif DENSE.search(key):
                raw = get(key)
                group = ATTENTION_GROUP if current == "attention" else dense_group
                if raw.dtype != torch.bfloat16 or raw.ndim != 2 or raw.shape[1] % group:
                    raise ValueError(f"{key}: unexpected {raw.dtype} {tuple(raw.shape)}")
                if current == "attention":
                    w = raw.to(device)
                    qw, sc = quantize_int8(w)
                    back = (qw.float() * sc.float().repeat_interleave(group, 0)).T
                    record("full_attention", w.float(), back, raw.nbytes, qw.nbytes + sc.nbytes)
                    put(base + ".qweight", qw)
                    put(base + ".scales", sc)
                    continue
                w = raw.to(device).float()
                q, s = quantize(w, dense_group)
                n, k = w.shape
                qw, sc = pack(q), s.t().contiguous().half()
                qz = torch.full((k // dense_group, math.ceil(n / 8)), ZERO_POINTS, dtype=torch.int32)
                gi = torch.arange(k, dtype=torch.int32) // dense_group
                record(
                    "linear_attention" if mixed else "dense",
                    w,
                    restore(q, s),
                    raw.nbytes,
                    qw.nbytes + qz.nbytes + sc.nbytes + gi.nbytes,
                )
                put(base + ".qweight", qw)
                put(base + ".qzeros", qz)
                put(base + ".scales", sc)
                put(base + ".g_idx", gi)
            else:
                t = get(key)
                if t.dtype == torch.float8_e4m3fn:
                    raise ValueError(f"{key}: an FP8 tensor this converter doesn't know")
                put(key, t)
        flush()
    handles.clear()
    if mixed:
        config["quantization_config"] = V2
        if "text_config" in config:
            check_index(config, placed)
    else:
        # Retain experimental non-default INT4 formats for comparison.
        n = len(names)
        for name in names:
            os.replace(work / name, work / name.replace(".safetensors", f"-of-{n:05d}.safetensors"))
        placed = {key: name.replace(".safetensors", f"-of-{n:05d}.safetensors") for key, name in placed.items()}
        config["quantization_config"] = dict(
            quant_method="drama3-int4",
            bits=4,
            group_size=GROUP,
            sym=True,
            desc_act=False,
            experts=HIGGS if experts == "higgs" else dict(quant_method="gptq", bits=4, group_size=GROUP, sym=True),
            dense=LINEAR | dict(group_size=dense_group, targets=DENSE_TARGETS),
        )
    write_json(work / INDEX, dict(metadata=dict(total_size=total), weight_map=placed))
    write_json(work / "config.json", config)
    (work / NOTICE).write_text(notice(experts, dense_group), encoding="utf-8")
    for name in ASSETS:
        try:
            os.link(src / name, work / name)
        except OSError:
            shutil.copy2(src / name, work / name)
    for st in stats.values():
        st["mean_rel_err"] = st["rel_err_sum"] / max(1, st["tensors"])
    write_json(work / STATS, stats)
    if mixed:
        write_manifest(src, work, (*ASSETS, "config.json", INDEX, NOTICE, STATS, *names))
    progress(1.0)
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(work, dst)
    return stats


def dequant_expert(qweight, scales):
    import torch

    return dequant(qweight, scales, torch.float32, torch.tensor(GRID, device=qweight.device))


def convert(src: Path, dst: Path, device: str | None = None, report=print) -> dict:
    """Standalone entry point. Report progress in whole percentages."""
    last = -1

    def progress(fraction):
        nonlocal last
        percent = int(fraction * 100)
        if percent != last:
            report(f"{percent:3d}%")
            last = percent

    return _convert(src, dst, progress, device)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path, nargs="?")
    parser.add_argument("--device")
    parser.add_argument("--verify", action="store_true", help="Check the SHA-256 hashes of an existing v2 directory")
    args = parser.parse_args()
    if args.verify:
        if args.dst:
            parser.error("--verify takes only the v2 folder")
        cfg = json.loads((args.src / "config.json").read_text(encoding="utf8"))
        if cfg["quantization_config"] != V2:
            parser.error("Unsupported v2 configuration")
        mapping = json.loads((args.src / INDEX).read_text(encoding="utf8"))["weight_map"]
        validate(args.src, cfg, mapping, verify_hashes=True)
        print(f"Verified {len(mapping)} tensor entries and {len(FILES) - 1} file hashes")
    elif args.dst is None:
        parser.error("Provide the destination folder")
    elif args.dst.exists():
        parser.error("Choose a fresh destination")
    else:
        print(json.dumps(convert(args.src, args.dst, device=args.device), indent=2))


if __name__ == "__main__":
    main()
