"""Disk-safe PartialSpoof v1.2 downloader & extractor for Windows / Linux (Zenodo record 5766198).

Downloads requested archives one by one, extracts directly into project root (`database/...`),
and deletes each `.tar.gz` immediately after extraction so disk usage stays minimal.

Usage:
  python -m script.hubert_branch.download_partialspoof --splits protocols vad segment_labels dev train
  python -m script.hubert_branch.download_partialspoof --splits eval
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path

from .config import PROJECT_ROOT


ZENODO_BASE = "https://zenodo.org/api/records/5766198/files"
ARCHIVES = {
    "protocols": ("database_protocols.tar.gz", 5.14),
    "vad": ("database_vad.tar.gz", 9.77),
    "segment_labels": ("database_segment_labels_v1.2.tar.gz", 73.04),
    "dev": ("database_dev.tar.gz", 1934.03),
    "train": ("database_train.tar.gz", 1933.19),
    "eval": ("database_eval.tar.gz", 5534.95),
}


def _already_present(root: Path, key: str) -> bool:
    db = root / "database"
    if key == "protocols":
        return (db / "protocols" / "PartialSpoof_LA_cm_protocols" / "PartialSpoof.LA.cm.train.trl.txt").exists()
    if key == "vad":
        return (db / "vad" / "dev").exists()
    if key == "segment_labels":
        return (db / "segment_labels" / "dev_seglab_0.16.npy").exists()
    if key in ("train", "dev", "eval"):
        wav_dir = db / key / "con_wav"
        return wav_dir.exists() and any(wav_dir.glob("*.wav"))
    return False


def download_and_extract(key: str, root: Path, force: bool = False) -> None:
    if not force and _already_present(root, key):
        print(f"[SKIP] '{key}' is already extracted under {root / 'database'}.")
        return

    fname, size_mb = ARCHIVES[key]
    url = f"{ZENODO_BASE}/{fname}/content"
    archive_path = root / fname

    free_gb = shutil.disk_usage(root).free / (1024 ** 3)
    needed_gb = (size_mb / 1024.0) * 3.0
    print(f"[{key}] Downloading {fname} ({size_mb:.1f} MB) | Free disk: {free_gb:.2f} GB")
    if free_gb < needed_gb:
        raise RuntimeError(f"Insufficient disk space ({free_gb:.2f} GB free, ~{needed_gb:.1f} GB recommended).")

    cmd = [
        "curl.exe" if shutil.which("curl.exe") else "curl",
        "-L",
        "-C",
        "-",
        "--retry",
        "20",
        "--retry-delay",
        "5",
        "--retry-all-errors",
        "-o",
        str(archive_path),
        url,
    ]
    subprocess.run(cmd, check=True)

    print(f"[{key}] Extracting {fname}...")
    tar_bin = shutil.which("tar.exe") or shutil.which("tar")
    if tar_bin:
        subprocess.run([tar_bin, "-zxf", str(archive_path)], cwd=str(root), check=True)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(path=root)

    archive_path.unlink(missing_ok=True)
    print(f"[{key}] Extracted and cleaned temporary archive {fname}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & extract PartialSpoof v1.2 splits")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["protocols", "vad", "segment_labels", "dev", "train"],
        choices=list(ARCHIVES.keys()),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for sp in args.splits:
        download_and_extract(sp, PROJECT_ROOT, force=args.force)


if __name__ == "__main__":
    main()
