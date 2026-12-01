"""Copy the 15 selected PPO checkpoints into a portable models/selected folder.

Run from RL-explore root after checkpoint selection:
    python collect_selected_models.py

Does not delete or modify original checkpoint files.
"""

import csv
import shutil
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parent
SOURCE_CSV = ROOT / "evaluation" / "final_checkpoints_H2" / "selected_checkpoints.csv"
DEST_DIR = ROOT / "models" / "selected"
DEST_CSV = DEST_DIR / "selected_checkpoints.csv"
EXPECTED_REWARDS = {"area", "area_distance", "potential"}
EXPECTED_SEEDS = {42, 123, 456, 789, 2026}


def source_path(raw: str) -> Path:
    # CSV contains Windows-style backslashes; work on Windows and other OSes.
    parts = PureWindowsPath(raw).parts
    if not parts or parts[0].lower() != "models" or ".." in parts:
        raise ValueError(f"Unexpected checkpoint path in CSV: {raw}")
    return ROOT.joinpath(*parts)


def main() -> None:
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(f"Missing selection file: {SOURCE_CSV}")

    with SOURCE_CSV.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"reward", "train_seed", "checkpoint"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain reward, train_seed and checkpoint columns")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    if len(rows) != 15:
        raise ValueError(f"Expected 15 selected checkpoints, found {len(rows)}")

    expected = {(reward, seed) for reward in EXPECTED_REWARDS for seed in EXPECTED_SEEDS}
    actual = {(r["reward"], int(r["train_seed"])) for r in rows}
    if actual != expected or len(actual) != len(rows):
        raise ValueError("Expected exactly one checkpoint per reward and training seed")

    # Check all sources before copying anything.
    copies = []
    for row in rows:
        source = source_path(row["checkpoint"])
        if not source.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {source}")
        filename = f'{row["reward"]}_seed{int(row["train_seed"])}.zip'
        copies.append((source, DEST_DIR / filename, row))

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    updated_rows = []
    for source, destination, row in copies:
        shutil.copy2(source, destination)
        updated = dict(row)
        updated["original_checkpoint"] = row["checkpoint"]
        updated["checkpoint"] = destination.relative_to(ROOT).as_posix()
        updated_rows.append(updated)
        print(f"Copied: {source.relative_to(ROOT)} -> {destination.relative_to(ROOT)}")

    with DEST_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + ["original_checkpoint"])
        writer.writeheader()
        writer.writerows(updated_rows)

    print(f"\nCopied {len(copies)} models to {DEST_DIR.relative_to(ROOT)}/")
    print(f"Portable manifest: {DEST_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
