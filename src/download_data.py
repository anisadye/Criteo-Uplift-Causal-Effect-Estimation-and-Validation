"""Download the Criteo Uplift v2.1 dataset and prepare it for the team.

Owner: Person A.

What this script does
    1. Downloads criteo-research-uplift-v2.1.csv.gz (~300 MB) into data/raw/.
       Tries the official Criteo URL first, then a GitHub mirror.
    2. Verifies the SHA-256 checksum, so everyone has the identical file.
    3. Converts the CSV to data/criteo_full.parquet with compact dtypes
       (float32 features, int8 flags), reading in chunks so it fits in
       laptop memory.
    4. Prints a sanity summary (rows, treatment ratio, visit/conversion rates).
    5. Draws the 20k dev sample -> data/dev_sample.parquet.

Usage (from the repo root)
    python src/download_data.py              # full pipeline
    python src/download_data.py --skip-download   # raw file already in data/raw/
    python src/download_data.py --force      # redo every step

Raw data and Parquet files are gitignored. Do not commit them.

Dataset citation
    Diemert, Betlei, Renaudin, Amini. "A Large Scale Benchmark for Uplift
    Modeling." AdKDD & TargetAd Workshop, KDD 2018.
    https://ailab.criteo.com/criteo-uplift-prediction-dataset/
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings. Paths and the seed come from config.py when it exists, so the
# whole team uses one source of truth; the defaults below are fallbacks.
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
try:
    import config  # type: ignore

    DATA_DIR = Path(getattr(config, "DATA_DIR", REPO_ROOT / "data"))
    SEED = int(getattr(config, "SEED", 42))
    DEV_N = int(getattr(config, "DEV_SAMPLE_SIZE", 20_000))
except ImportError:
    DATA_DIR = REPO_ROOT / "data"
    SEED = 42
    DEV_N = 20_000

RAW_DIR = DATA_DIR / "raw"
RAW_FILE = RAW_DIR / "criteo-research-uplift-v2.1.csv.gz"
FULL_PARQUET = DATA_DIR / "criteo_full.parquet"
DEV_PARQUET = DATA_DIR / "dev_sample.parquet"

URLS = [
    "https://go.criteo.net/criteo-research-uplift-v2.1.csv.gz",  # official
    "https://github.com/jszymon/uplift_sklearn_data/releases/download/"
    "Criteo/criteo-research-uplift-v2.1.csv.gz",  # mirror (often faster)
]
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"

FEATURES = [f"f{i}" for i in range(12)]
FLAGS = ["treatment", "conversion", "visit", "exposure"]
DTYPES = {**{f: "float32" for f in FEATURES}, **{c: "int8" for c in FLAGS}}

EXPECTED_ROWS = 13_979_592  # v2.1, per TFDS / the 2021 benchmark paper
EXPECTED_TREAT_RATIO = 0.85


# ---------------------------------------------------------------------------
def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _progress(block_num: int, block_size: int, total: int) -> None:
    done = block_num * block_size
    if total > 0:
        pct = min(100.0, done * 100 / total)
        print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)", end="")
    else:
        print(f"\r  {done / 1e6:7.1f} MB", end="")


def download(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists() and not force:
        print(f"[download] {RAW_FILE.name} already exists, skipping download.")
        return

    tmp = RAW_FILE.with_suffix(".part")
    for url in URLS:
        print(f"[download] Trying {url}")
        try:
            urllib.request.urlretrieve(url, tmp, reporthook=_progress)
            print()
            tmp.replace(RAW_FILE)
            return
        except Exception as e:  # network errors, 404, etc.
            print(f"\n[download] Failed: {e}")
            tmp.unlink(missing_ok=True)
    sys.exit(
        "[download] All sources failed. Download the file manually from\n"
        "  https://ailab.criteo.com/criteo-uplift-prediction-dataset/\n"
        f"and put it at {RAW_FILE}, then rerun with --skip-download."
    )


def verify() -> None:
    print("[verify] Computing SHA-256 (takes a few seconds)...")
    digest = sha256_of(RAW_FILE)
    if digest != SHA256:
        sys.exit(
            f"[verify] Checksum mismatch!\n  expected {SHA256}\n  got      {digest}\n"
            "The file is corrupt or a different version. Delete it and rerun."
        )
    print("[verify] Checksum OK (Criteo Uplift v2.1).")


def to_parquet(force: bool = False, chunksize: int = 2_000_000) -> None:
    if FULL_PARQUET.exists() and not force:
        print(f"[parquet] {FULL_PARQUET.name} already exists, skipping conversion.")
        return
    import pyarrow as pa
    import pyarrow.parquet as pq

    print(f"[parquet] Converting CSV -> {FULL_PARQUET.name} in chunks of {chunksize:,}...")
    writer = None
    n = 0
    try:
        for chunk in pd.read_csv(RAW_FILE, dtype=DTYPES, chunksize=chunksize):
            missing = set(FEATURES + FLAGS) - set(chunk.columns)
            if missing:
                sys.exit(f"[parquet] Unexpected columns; missing {sorted(missing)}")
            chunk = chunk[FEATURES + FLAGS]
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(FULL_PARQUET, table.schema, compression="snappy")
            writer.write_table(table)
            n += len(chunk)
            print(f"\r  {n:,} rows written", end="")
    finally:
        if writer is not None:
            writer.close()
    print()


def summarize(df: pd.DataFrame) -> None:
    n = len(df)
    t = df["treatment"].mean()
    print("\n[summary] ---------------------------------------------")
    print(f"  rows                 {n:,}  (expected {EXPECTED_ROWS:,})")
    print(f"  treatment ratio      {t:.4f}  (expected ~{EXPECTED_TREAT_RATIO})")
    print(f"  visit rate           {df['visit'].mean():.5f}")
    print(f"  conversion rate      {df['conversion'].mean():.5f}")
    print(f"  missing values       {int(df.isna().sum().sum())}")
    ctrl_exposed = df.loc[df["treatment"] == 0, "exposure"].mean()
    print(f"  exposure in control  {ctrl_exposed:.5f}  (should be 0 for one-sided noncompliance)")
    rates = df.groupby("treatment")["visit"].mean()
    print(f"  visit | control      {rates.get(0, np.nan):.5f}")
    print(f"  visit | treated      {rates.get(1, np.nan):.5f}")
    print(f"  naive ATE (visit)    {rates.get(1, np.nan) - rates.get(0, np.nan):.5f}")
    print("  ------------------------------------------------------")
    if n != EXPECTED_ROWS:
        print("  WARNING: row count differs from v2.1. Check the version before going on.")


def dev_sample(df: pd.DataFrame, force: bool = False) -> None:
    if DEV_PARQUET.exists() and not force:
        print(f"[dev] {DEV_PARQUET.name} already exists, skipping.")
        return
    dev = df.sample(n=DEV_N, random_state=SEED).reset_index(drop=True)
    dev.to_parquet(DEV_PARQUET, index=False)
    print(
        f"[dev] Saved {len(dev):,} rows to {DEV_PARQUET} "
        f"(seed={SEED}, treatment ratio {dev['treatment'].mean():.3f})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true", help="raw .csv.gz is already in data/raw/")
    ap.add_argument("--skip-verify", action="store_true", help="skip the checksum check")
    ap.add_argument("--force", action="store_true", help="redo every step even if outputs exist")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_download:
        download(force=args.force)
    if not RAW_FILE.exists():
        sys.exit(f"Raw file not found at {RAW_FILE}")
    if not args.skip_verify:
        verify()
    to_parquet(force=args.force)

    print("[load] Reading full Parquet...")
    df = pd.read_parquet(FULL_PARQUET)
    summarize(df)
    dev_sample(df, force=args.force)
    print("\nDone. Next: run the sampling/scenario script to build the 200k sample, hold-out, S1/S2/S3.")


if __name__ == "__main__":
    main()
