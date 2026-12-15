"""Paste the original background back into FakeFlickr inpainting edits.

An inpainting model (FLUX.1 Fill, SDXL Inpainting) regenerates the masked region, but it also passes the whole
image through its VAE, so pixels outside the mask change slightly as well (mean |edit - base| of about 4-6
intensity levels on FLUX.1 [dev] bases). A detector can learn this global re-encoding trace instead of
the edited content. A composite keeps the edited pixels inside the mask and the exact base pixels outside it:

    composite = mask * edit + (1 - mask) * base

so the only difference between a composite and its base is the edited region.

Three ways to use it, from the lowest to the highest level:

1. ``paste_background(edit, base, mask)``: a pure function on PIL images or numpy arrays.
2. ``PasteBackground()``: a transform for dict samples ``{"edit", "base", "mask"}``, for a ``.map()`` in
   WebDataset, Hugging Face ``datasets`` or your own ``Dataset.__getitem__``.
3. ``iter_composites(editor, base, split)``: a generator of ready samples, reading local WebDataset shards
   (after ``snapshot_download``) or streaming from the Hugging Face Hub; and a command line that writes the
   composites to WebDataset shards in the same layout as the dataset, for offline training:

    python -m fakeflickr.composite --editor flux_fill --base flux_1_dev --split train \\
        --data-dir fakeflickr_data --out fakeflickr_composites

   which writes ``fakeflickr_composites/data/flux_fill_flux_1_dev_composite/train-00000.tar, ...``.

Edits, bases and masks share the Flickr30k image id and have the same resolution. Masks are the dilated
binary masks (0/255) that were given to the inpainting model, in ``data/masks/<base>/``.
"""
import argparse
import io
import tarfile
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter

REPO = "marek-lechowicz/FakeFlickr"
EDITORS = ["flux_fill", "sdxl_inpaint"]
BASES = ["real_rescaled", "flux_1_dev", "sd_3_5_large"]
SPLITS = ["train", "validation", "test"]
_SHARD_PREFIX = {"train": "train", "validation": "val", "val": "val", "test": "test"}
_IMAGE_EXTS = ("png", "jpg", "jpeg", "webp")

ImageLike = Union[Image.Image, np.ndarray]


# ----------------------------------------------------------------------------------------------- core

def _to_rgb_array(x: ImageLike) -> np.ndarray:
    if isinstance(x, Image.Image):
        return np.asarray(x.convert("RGB"))
    x = np.asarray(x)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=-1)
    if x.ndim != 3 or x.shape[-1] not in (3, 4):
        raise ValueError(f"expected an HxWx3 image, got shape {x.shape}")
    return x[..., :3]


def _to_alpha(mask: ImageLike, feather: float, threshold: int) -> np.ndarray:
    """HxWx1 float alpha in [0, 1]: 1 inside the edited region."""
    m = mask if isinstance(mask, Image.Image) else Image.fromarray(np.asarray(mask).astype(np.uint8))
    m = m.convert("L").point(lambda v: 255 if v > threshold else 0)
    hard = np.asarray(m, dtype=np.float32) / 255.0
    if feather > 0:
        # soften the edge towards the inside only: pixels outside the mask stay exactly the base
        hard = hard * (np.asarray(m.filter(ImageFilter.GaussianBlur(feather)), dtype=np.float32) / 255.0)
    return hard[..., None]


def paste_background(edit: ImageLike, base: ImageLike, mask: ImageLike, feather: float = 0.0,
                     threshold: int = 127, return_array: bool = False) -> ImageLike:
    """Keep ``edit`` inside ``mask`` and ``base`` everywhere else.

    edit, base: PIL images or HxWx3 uint8 arrays of the same size. mask: PIL image or HxW array, edited
    region > ``threshold``. feather: Gaussian radius (px) for a soft transition just inside the mask edge;
    0 (default) is a hard paste. In both cases pixels outside the mask are bit-identical to the base. The
    FakeFlickr masks are already dilated around the object, so neither cuts into the edited content.
    """
    e, b = _to_rgb_array(edit), _to_rgb_array(base)
    if e.shape != b.shape:
        raise ValueError(f"edit {e.shape[:2]} and base {b.shape[:2]} differ in size")
    a = _to_alpha(mask, feather, threshold)
    if a.shape[:2] != e.shape[:2]:
        raise ValueError(f"mask {a.shape[:2]} and edit {e.shape[:2]} differ in size")
    if feather > 0:
        out = np.rint(a * e + (1.0 - a) * b).astype(np.uint8)
    else:
        out = np.where(a > 0.5, e, b)
    return out if return_array else Image.fromarray(out)


class PasteBackground:
    """Transform for dict samples: ``sample[out_key] = paste_background(edit, base, mask)``.

    Works with any loader that yields dicts, e.g. ``webdataset.WebDataset(...).map(PasteBackground())``,
    ``hf_iterable_dataset.map(PasteBackground())`` or a call inside ``Dataset.__getitem__``.
    Set ``drop_inputs=True`` to remove the edit and base images from the sample afterwards.
    """

    def __init__(self, edit_key="edit", base_key="base", mask_key="mask", out_key="image",
                 feather: float = 0.0, threshold: int = 127, drop_inputs: bool = False):
        self.edit_key, self.base_key, self.mask_key, self.out_key = edit_key, base_key, mask_key, out_key
        self.feather, self.threshold, self.drop_inputs = feather, threshold, drop_inputs

    def __call__(self, sample: dict) -> dict:
        sample = dict(sample)
        sample[self.out_key] = paste_background(sample[self.edit_key], sample[self.base_key],
                                                sample[self.mask_key], self.feather, self.threshold)
        if self.drop_inputs:
            for k in (self.edit_key, self.base_key):
                if k != self.out_key:
                    sample.pop(k, None)
        return sample


# -------------------------------------------------------------------------------------- data sources

def iter_local(data_dir: Union[str, Path], subset: str, split: str) -> Iterator[Tuple[str, Image.Image]]:
    """(image_id, PIL image) from local WebDataset shards ``<data_dir>/data/<subset>/<split>-*.tar``,
    in shard order (= sorted by id). For masks use subset ``masks/<base>``."""
    shards = sorted((Path(data_dir) / "data" / subset).glob(f"{_SHARD_PREFIX[split]}-*.tar"))
    if not shards:
        raise FileNotFoundError(f"no {split} shards in {Path(data_dir) / 'data' / subset}; download them first, e.g. "
                                f"snapshot_download('{REPO}', repo_type='dataset', "
                                f"allow_patterns=['data/{subset}/{_SHARD_PREFIX[split]}-*.tar'], local_dir=...)")
    for shard in shards:
        with tarfile.open(shard) as tf:
            for m in tf:
                if m.isfile():
                    key, ext = m.name.rsplit(".", 1)
                    if ext.lower() in _IMAGE_EXTS:
                        img = Image.open(io.BytesIO(tf.extractfile(m).read()))
                        img.load()
                        yield key, img


def iter_hub(config: str, split: str) -> Iterator[Tuple[str, Image.Image]]:
    """(image_id, PIL image) streamed from the Hugging Face Hub with ``datasets`` (no full download).
    ``config`` is a dataset config name, e.g. ``flux_fill_flux_1_dev`` or ``masks_flux_1_dev``."""
    from datasets import load_dataset
    split = "validation" if split == "val" else split
    for r in load_dataset(REPO, config, split=split, streaming=True):
        img = next(r[k] for k in _IMAGE_EXTS if k in r)
        yield r["__key__"], img


def join_by_key(*streams: Iterable[Tuple[str, object]]) -> Iterator[Tuple[str, tuple]]:
    """Merge-join iterators of (key, value) that are sorted by key; yields (key, (v1, v2, ...)) for keys
    present in every stream. All FakeFlickr shards are sorted by image id, so this streams in O(1) memory."""
    its = [iter(s) for s in streams]
    try:
        heads = [next(it) for it in its]
        while True:
            top = max(h[0] for h in heads)
            if all(h[0] == top for h in heads):
                yield top, tuple(h[1] for h in heads)
                heads = [next(it) for it in its]
            else:
                heads = [h if h[0] == top else _advance(it, top) for h, it in zip(heads, its)]
    except StopIteration:
        return


def _advance(it, key):
    h = next(it)
    while h[0] < key:
        h = next(it)
    return h


def iter_composites(editor: str, base: str, split: str, data_dir: Optional[Union[str, Path]] = None,
                    feather: float = 0.0, keep_inputs: bool = False) -> Iterator[dict]:
    """Yield ``{"__key__": image_id, "image": composite, "mask": mask}`` for every edit of one editor/base/split
    (plus ``"edit"`` and ``"base"`` when ``keep_inputs``). Reads local shards from ``data_dir`` if given,
    otherwise streams from the Hub."""
    if editor not in EDITORS or base not in BASES:
        raise ValueError(f"editor must be one of {EDITORS} and base one of {BASES}")
    if data_dir is not None:
        streams = [iter_local(data_dir, f"{editor}_{base}", split), iter_local(data_dir, base, split),
                   iter_local(data_dir, f"masks/{base}", split)]
    else:
        streams = [iter_hub(f"{editor}_{base}", split), iter_hub(base, split), iter_hub(f"masks_{base}", split)]
    tf = PasteBackground(feather=feather, drop_inputs=not keep_inputs)
    for key, (edit, base_img, mask) in join_by_key(*streams):
        yield tf({"__key__": key, "edit": edit, "base": base_img, "mask": mask})


# --------------------------------------------------------------------------------------------- CLI

def write_shards(samples: Iterable[dict], out_dir: Path, split: str, shard_bytes: int = 1_000_000_000) -> int:
    """Write composites as ``<out_dir>/<split>-NNNNN.tar`` with ``<image_id>.png`` members (lossless)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    idx, size, n, tf = 0, 0, 0, None
    try:
        for s in samples:
            if tf is None or size >= shard_bytes:
                if tf is not None:
                    tf.close()
                tf = tarfile.open(out_dir / f"{_SHARD_PREFIX[split]}-{idx:05d}.tar", "w")
                idx, size = idx + 1, 0
            buf = io.BytesIO()
            s["image"].save(buf, format="PNG")
            info = tarfile.TarInfo(f"{s['__key__']}.png")
            info.size = buf.tell()
            buf.seek(0)
            tf.addfile(info, buf)
            size += info.size
            n += 1
            if n % 500 == 0:
                print(f"  {n} images", flush=True)
    finally:
        if tf is not None:
            tf.close()
    return n


def main():
    ap = argparse.ArgumentParser(description="Write FakeFlickr inpainting edits with the original background "
                                             "pasted back outside the mask, as WebDataset shards.")
    ap.add_argument("--editor", required=True, choices=EDITORS)
    ap.add_argument("--base", required=True, choices=BASES)
    ap.add_argument("--split", nargs="+", default=SPLITS, choices=SPLITS)
    ap.add_argument("--data-dir", help="local dataset copy (from snapshot_download); omit to stream from the Hub")
    ap.add_argument("--download", action="store_true",
                    help="download the needed shards into --data-dir first (requires huggingface_hub)")
    ap.add_argument("--out", required=True, help="output root; shards go to <out>/data/<editor>_<base>_composite/")
    ap.add_argument("--feather", type=float, default=0.0, help="soft transition inside the mask edge, Gaussian radius in px")
    a = ap.parse_args()

    if a.download:
        if not a.data_dir:
            ap.error("--download needs --data-dir")
        from huggingface_hub import snapshot_download
        pats = [f"data/{s}/{_SHARD_PREFIX[sp]}-*.tar" for sp in a.split
                for s in (f"{a.editor}_{a.base}", a.base, f"masks/{a.base}")]
        snapshot_download(REPO, repo_type="dataset", allow_patterns=pats, local_dir=a.data_dir)

    out = Path(a.out) / "data" / f"{a.editor}_{a.base}_composite"
    for split in a.split:
        print(f"{a.editor}_{a.base} {split} -> {out}", flush=True)
        n = write_shards(iter_composites(a.editor, a.base, split, a.data_dir, a.feather), out, split)
        print(f"  done: {n} composites")


if __name__ == "__main__":
    main()
