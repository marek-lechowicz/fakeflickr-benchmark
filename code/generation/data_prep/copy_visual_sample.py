#!/usr/bin/env python3
"""Copy real and generated images for a given ID into ./data/visual_sample/{ID}/."""
import argparse
import shutil
import sys
from pathlib import Path

SRC_ROOT = Path("/absolute/path/to/FakeFlickr/data/fake-flickr")
DST_ROOT = Path("./data/visual_sample")


def find_image(directory: Path, image_id: str) -> Path | None:
    if not directory.is_dir():
        return None
    for path in directory.iterdir():
        if path.is_file() and path.stem == image_id:
            return path
    return None


def copy_for_id(image_id: str) -> None:
    dst_dir = DST_ROOT / image_id
    dst_dir.mkdir(parents=True, exist_ok=True)

    sources: list[tuple[str, Path]] = [
        ("real", SRC_ROOT / "real"),
        ("real_rescaled", SRC_ROOT / "real_rescaled"),
    ]
    generated_root = SRC_ROOT / "generated"
    if generated_root.is_dir():
        for sub in sorted(generated_root.iterdir()):
            if sub.is_dir():
                sources.append((sub.name, sub / "img"))

    found = 0
    for name, directory in sources:
        src = find_image(directory, image_id)
        if src is None:
            print(f"  [skip] {name}: no file for id {image_id}")
            continue
        dst = dst_dir / f"{name}{src.suffix}"
        shutil.copy2(src, dst)
        print(f"  [ok]   {name}: {src} -> {dst}")
        found += 1

    print(f"Copied {found} file(s) for id {image_id} into {dst_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+", help="Image id(s), e.g. 36979")
    args = parser.parse_args()
    for image_id in args.ids:
        copy_for_id(image_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
