#!/usr/bin/env python3
"""Checks NemoChonk's native vision path against a NumPy reference.

  check_vision.py --prep <image> <stem>    (input for tools/vision_test)

Run gufo with NEMOCHONK_VISION_DUMP=<dir>, send an image, then:
  check_vision.py <checkpoint dir> <dump dir>/<sha256> [image file]

With the image file, the dumped pixels are compared with mistral_common's preprocessing (PIL alpha over white, cv2 INTER_CUBIC,
CLIP normalization; needs opencv and Pillow). The embeddings are always compared with a float32 forward of the Pixtral encoder
(vLLM's pixtral.py equations, Mistral checkpoint layout) on the dumped pixels.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
D, HEADS, HD, LAYERS, EPS, PATCH = 2048, 16, 128, 30, 1e-5, 14


class Checkpoint:
    def __init__(self, root: Path):
        self.root = root
        self.map = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}

    def __call__(self, name: str) -> np.ndarray:
        path = self.root / self.map[name]
        if path not in self.headers:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.headers[path] = (8 + n, json.loads(f.read(n)))
        base, header = self.headers[path]
        info = header[name]
        assert info["dtype"] == "BF16", (name, info["dtype"])
        a, b = info["data_offsets"]
        raw = np.fromfile(path, dtype=np.uint16, count=(b - a) // 2, offset=base + a)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])


# Rounds where the GPU path stores bf16: CHECK_VISION_BF16=all, or a comma list of patch,norm,qkv,probs,attn,act,merge.
EMULATE = set(__import__("os").environ.get("CHECK_VISION_BF16", "").split(","))


def rb(x, tag="all"):
    if "all" not in EMULATE and tag not in EMULATE:
        return x
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def bf16(x: np.ndarray) -> np.ndarray:
    return (x.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def rope_2d(rows: int, cols: int) -> np.ndarray:
    freqs = 1.0 / (10000.0 ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    h = np.outer(np.arange(rows), freqs[::2])
    w = np.outer(np.arange(cols), freqs[1::2])
    angles = np.concatenate([np.repeat(h[:, None, :], cols, 1), np.repeat(w[None, :, :], rows, 0)], -1)
    return np.exp(1j * angles.reshape(rows * cols, HD // 2))


def apply_rope(x, cis):  # x: N x heads x 128, interleaved pairs
    c = x.reshape(*x.shape[:-1], HD // 2, 2)
    z = (c[..., 0] + 1j * c[..., 1]) * cis[:, None, :]
    return np.stack([z.real, z.imag], -1).reshape(x.shape).astype(np.float32)


def encode(ck: Checkpoint, pixels: np.ndarray, rows: int, cols: int) -> np.ndarray:
    H, W = rows * 28, cols * 28
    pr, pc = H // PATCH, W // PATCH
    patches = pixels.reshape(3, pr, PATCH, pc, PATCH).transpose(1, 3, 0, 2, 4).reshape(pr * pc, -1)
    x = rb(patches, "patch") @ ck("vision_encoder.patch_conv.weight").reshape(D, -1).T
    x = rms(x, ck("vision_encoder.ln_pre.weight"))
    cis = rope_2d(pr, pc)
    for l in range(LAYERS):
        p = f"vision_encoder.transformer.layers.{l}."
        h = rb(rms(x, ck(p + "attention_norm.weight")), "norm")
        q = (h @ ck(p + "attention.wq.weight").T).reshape(-1, HEADS, HD)
        k = (h @ ck(p + "attention.wk.weight").T).reshape(-1, HEADS, HD)
        v = (h @ ck(p + "attention.wv.weight").T).reshape(-1, HEADS, HD)
        q, k, v = rb(apply_rope(q, cis), "qkv"), rb(apply_rope(k, cis), "qkv"), rb(v, "qkv")
        out = np.empty_like(q)
        for i in range(HEADS):
            s = q[:, i] @ k[:, i].T / np.sqrt(HD)
            s = np.exp(s - s.max(-1, keepdims=True))
            out[:, i] = rb(s / s.sum(-1, keepdims=True), "probs") @ v[:, i]
        x = x + rb(out.reshape(-1, D), "attn") @ ck(p + "attention.wo.weight").T
        h = rb(rms(x, ck(p + "ffn_norm.weight")), "norm")
        g, u = h @ ck(p + "feed_forward.w1.weight").T, h @ ck(p + "feed_forward.w3.weight").T
        x = x + rb(g / (1 + np.exp(-g)) * u, "act") @ ck(p + "feed_forward.w2.weight").T
        print(f"  layer {l} done", file=sys.stderr, end="\r")
    x = rb(rms(x, ck("pre_mm_projector_norm.weight")), "merge")
    grid = x.reshape(pr, pc, D).transpose(2, 0, 1)  # F.unfold(kernel 2, stride 2): channel-major c*4 + ki*2 + kj
    merged = grid.reshape(D, rows, 2, cols, 2).transpose(1, 3, 0, 2, 4).reshape(rows * cols, D * 4)
    x = rb(merged @ ck("patch_merger.merging_layer.weight").T, "merge")
    x = x @ ck("vision_language_adapter.w_in.weight").T
    x = 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))
    return rb(x, "merge") @ ck("vision_language_adapter.w_out.weight").T


def preprocess(path: Path, rows: int, cols: int) -> np.ndarray:
    import cv2
    from PIL import Image

    image = Image.open(path)
    if image.mode != "RGB":  # mistral_common's _convert_to_rgb
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, (255, 255, 255))
        white.paste(image, (0, 0), image)
        image = white.convert("RGB")
    a = cv2.resize(np.array(image, dtype=np.float32), (cols * 28, rows * 28), interpolation=cv2.INTER_CUBIC)
    return ((a / 255.0 - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def grid_of(path: Path):  # mistral_common ImageEncoder._image_to_num_tokens (max_image_size 1540, 14 px patches merged 2 x 2)
    from PIL import Image

    w, h = Image.open(path).size
    ratio = max(h / 1540, w / 1540)
    if ratio > 1:
        w, h = round(w / ratio), round(h / ratio)
    return (h - 1) // 28 + 1, (w - 1) // 28 + 1


def compare(name, got, want):
    got, want = got.astype(np.float64).ravel(), want.astype(np.float64).ravel()
    nmse = np.sum((got - want) ** 2) / np.sum(want ** 2)
    cos = got @ want / np.linalg.norm(got) / np.linalg.norm(want)
    print(f"{name}: nmse {nmse:.3e}, cosine {cos:.6f}, max abs diff {np.max(np.abs(got - want)):.4f}")


def main():
    if sys.argv[1] == "--prep":  # --prep <image> <stem>: mistral_common's preprocessing, for tools/vision_test
        image, stem = Path(sys.argv[2]), Path(sys.argv[3])
        rows, cols = grid_of(image)
        stem.with_suffix(".json").write_text(json.dumps({"rows": rows, "cols": cols}) + "\n")
        preprocess(image, rows, cols).tofile(stem.with_suffix(".pixels"))
        print(f"grid {rows} x {cols}")
        return
    root, stem = Path(sys.argv[1]), Path(sys.argv[2])
    grid = json.loads(stem.with_suffix(".json").read_text())
    rows, cols = grid["rows"], grid["cols"]
    pixels = np.fromfile(stem.with_suffix(".pixels"), np.float32)
    got = bf16(np.fromfile(stem.with_suffix(".rows"), np.uint16))
    print(f"grid {rows} x {cols} tokens")
    if len(sys.argv) > 3:
        print(f"mistral_common grid {grid_of(Path(sys.argv[3]))}")
        compare("pixels", pixels, preprocess(Path(sys.argv[3]), rows, cols))
    want = encode(Checkpoint(root), pixels, rows, cols)
    compare("embeddings", got, want)


if __name__ == "__main__":
    main()
