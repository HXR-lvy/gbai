"""Align data_test skels (102 lines) with gloss/files (81 lines) taking first N paired rows.

Generates a .text file from .gloss content so the dataset follows the PHOENIX convention
(text, skels, gloss, files) even though only gloss labels are available.

Usage:
    python scripts/align_data_test.py --data_dir data_test
"""

from __future__ import annotations

import argparse
from pathlib import Path


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as h:
        return sum(1 for _ in h)


def align_split(data_dir: Path, prefix: str) -> None:
    gloss_path = data_dir / f"{prefix}.gloss"
    skels_path = data_dir / f"{prefix}.skels"
    files_path = data_dir / f"{prefix}.files"
    text_out = data_dir / f"{prefix}.text"

    if not gloss_path.exists():
        raise FileNotFoundError(f"{gloss_path} not found")
    if not skels_path.exists():
        raise FileNotFoundError(f"{skels_path} not found")

    gloss_lines = gloss_path.read_text(encoding="utf-8", errors="replace").splitlines()
    skels_lines = skels_path.read_text(encoding="utf-8", errors="replace").splitlines()

    n_gloss = len(gloss_lines)
    n_skels = len(skels_lines)
    n = min(n_gloss, n_skels)

    if n_gloss != n_skels:
        print(f"Line mismatch: gloss={n_gloss} skels={n_skels} -> aligning to first {n} rows")

    # Write aligned files
    gloss_path.write_text("\n".join(gloss_lines[:n]) + "\n", encoding="utf-8")
    skels_path.write_text("\n".join(skels_lines[:n]) + "\n", encoding="utf-8")
    text_out.write_text("\n".join(gloss_lines[:n]) + "\n", encoding="utf-8")

    if files_path.exists():
        files_lines = files_path.read_text(encoding="utf-8", errors="replace").splitlines()
        files_path.write_text("\n".join(files_lines[:n]) + "\n", encoding="utf-8")

    print(f"{prefix}: aligned {n} rows, wrote {text_out.name} from gloss")


def main() -> None:
    parser = argparse.ArgumentParser(description="Align data_test skels with gloss/files.")
    parser.add_argument("--data_dir", type=Path, default=Path("data_test"))
    parser.add_argument("--prefix", default="my_custom_dataset")
    args = parser.parse_args()

    align_split(args.data_dir, args.prefix)

    # Validate
    for ext in [".text", ".skels", ".gloss"]:
        path = args.data_dir / f"{args.prefix}{ext}"
        if path.exists():
            n = count_lines(path)
            print(f"  {path.name}: {n} lines")

    print("Alignment complete.")


if __name__ == "__main__":
    main()
