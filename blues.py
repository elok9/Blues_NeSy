"""
extract_blues_by_artist_terms.py

Purpose:
    Filter the LMD-matched dataset to keep only tracks whose Million Song
    Dataset (MSD) metadata contains a blues-related term in the
    `metadata/artist_terms` field. Only `artist_terms` is inspected;
    no other genre fields (e.g., title, artist name) are used.

Inputs (all required):
    --lmd_h5_dir     : directory containing the LMD-matched metadata HDF5 files,
                       laid out as <lmd_h5_dir>/<c2>/<c3>/<c4>/<MSD_ID>.h5
                       (this is the standard LMD-matched metadata layout,
                        where c2, c3, c4 are the 3rd, 4th, 5th characters
                        of the MSD ID; e.g. TRN C Z V -> N/C/Z/...)
    --lmd_matched_dir: directory containing the LMD-matched MIDI files,
                       laid out as <lmd_matched_dir>/<c2>/<c3>/<c4>/<MSD_ID>/<MD5>.mid
    --output_dir     : where blues MIDI files will be copied

Outputs:
    - <output_dir>/<MSD_ID>/<MD5>.mid   : copied blues MIDI files
    - <output_dir>/blues_manifest.csv   : one row per copied file, with the
                                          matched artist_terms recorded.

Design notes:
    * We read HDF5 lazily and tolerate missing/broken files.
    * `artist_terms` is a variable-length string array in MSD HDF5.
    * Matching is case-insensitive substring match on each term, so
      "blues", "delta blues", "electric blues", "blues rock", etc. all match.
      You can tighten this later to an exact set if you want strict blues only.
"""

import argparse
import csv
import os
import shutil
from pathlib import Path

import h5py
from tqdm import tqdm


# ---------------------------------------------------------------------------
# 1. CLI arguments
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Extract LMD-matched MIDI files whose artist_terms contain 'blues'."
    )
    p.add_argument("--lmd_h5_dir", required=True,
                   help="Directory of LMD-matched HDF5 metadata files.")
    p.add_argument("--lmd_matched_dir", required=True,
                   help="Directory of LMD-matched MIDI files.")
    p.add_argument("--output_dir", required=True,
                   help="Where to copy blues MIDI files and write the manifest.")
    p.add_argument("--keyword", default="blues",
                   help="Substring to search for in artist_terms (default: blues).")
    p.add_argument("--max_ids", type=int, default=-1,
                   help="Process at most this many MSD IDs (-1 = all). "
                        "Use a small number first to sanity-check timing.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 2. Path helpers for the MSD ID -> directory layout
# ---------------------------------------------------------------------------
def msd_id_to_h5_path(root: Path, msd_id: str) -> Path:
    """
    MSD IDs look like 'TRNCZVX128F92F9018'.
    The official layout splits the first 3 characters into nested dirs:
        <root>/<c2>/<c3>/<c4>/<msd_id>.h5
    where c2 = msd_id[0], c3 = msd_id[1], c4 = msd_id[2].
    """
    return root / msd_id[2] / msd_id[3] / msd_id[4] / f"{msd_id}.h5"


def msd_id_to_midi_dir(root: Path, msd_id: str) -> Path:
    """
    LMD-matched MIDI layout:
        <root>/<c2>/<c3>/<c4>/<msd_id>/
    Each MIDI file inside is named by its MD5, e.g. <md5>.mid.
    """
    return root / msd_id[2] / msd_id[3] / msd_id[4] / msd_id


# ---------------------------------------------------------------------------
# 3. Enumerate MSD IDs by walking the HDF5 tree
# ---------------------------------------------------------------------------
def iter_msd_ids_from_h5(lmd_h5_dir: Path):
    """
    Yield MSD IDs by scanning the nested HDF5 layout.
    This avoids requiring a separate list of IDs; the HDF5 tree itself is
    the authoritative list of LMD-matched entries.
    """
    for h5_path in lmd_h5_dir.rglob("*.h5"):
        yield h5_path.stem


# ---------------------------------------------------------------------------
# 4. Read artist_terms from a single HDF5 file
# ---------------------------------------------------------------------------
def read_artist_terms(h5_path: Path) -> list[str]:
    """
    Return the list of artist_terms as lowercase Python strings.
    Returns [] on any failure (missing file, missing field, decode error).
    """
    try:
        with h5py.File(h5_path, "r") as f:
            if "metadata/artist_terms" not in f:
                return []
            raw = f["metadata/artist_terms"][:]
    except (OSError, KeyError):
        return []

    terms = []
    for t in raw:
        # h5py returns bytes for fixed/vlen string datasets.
        if isinstance(t, bytes):
            try:
                t = t.decode("utf-8")
            except UnicodeDecodeError:
                continue
        if isinstance(t, str):
            terms.append(t.lower().strip())
    return terms


# ---------------------------------------------------------------------------
# 5. Main loop
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    h5_root = Path(args.lmd_h5_dir)
    midi_root = Path(args.lmd_matched_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "blues_manifest.csv"
    keyword = args.keyword.lower()

    # Snapshot the ID list so we can progress-bar over it.
    print("Scanning HDF5 tree for MSD IDs ...", flush=True)
    h5_files = list(h5_root.rglob("*.h5"))
    if args.max_ids > 0:
        h5_files = h5_files[: args.max_ids]
    for h5_path in tqdm(h5_files, desc="Filtering by artist_terms"):
        msd_id = h5_path.stem
        terms = read_artist_terms(h5_path)

    manifest_rows = []
    n_with_terms = 0
    n_blues = 0
    n_copied = 0
    n_missing_midi_dir = 0

    for h5_path in tqdm(h5_files, desc="Filtering by artist_terms"):
        msd_id = h5_path.stem
        terms = read_artist_terms(h5_path)
        if not terms:
            continue
        n_with_terms += 1

        # Case-insensitive substring match on any artist_term.
        matched = [t for t in terms if keyword in t]
        if not matched:
            continue
        n_blues += 1

        # Locate the MIDI directory for this MSD ID.
        midi_dir = msd_id_to_midi_dir(midi_root, msd_id)
        if not midi_dir.is_dir():
            n_missing_midi_dir += 1
            continue

        # Copy every MIDI file under this MSD ID.
        dst_dir = out_root / msd_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        for midi_file in midi_dir.glob("*.mid"):
            dst = dst_dir / midi_file.name
            try:
                shutil.copy2(midi_file, dst)
            except OSError:
                continue
            n_copied += 1
            manifest_rows.append({
                "msd_id": msd_id,
                "midi_filename": midi_file.name,
                "matched_artist_terms": ";".join(matched),
                "all_artist_terms": ";".join(terms),
            })

    # -----------------------------------------------------------------------
    # 6. Write manifest
    # -----------------------------------------------------------------------
    fieldnames = ["msd_id", "midi_filename",
                  "matched_artist_terms", "all_artist_terms"]
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\nDone.")
    print(f"  HDF5 files inspected       : {len(h5_files)}")
    print(f"  Had any artist_terms       : {n_with_terms}")
    print(f"  Had a blues-related term   : {n_blues}")
    print(f"  MIDI dirs missing on disk  : {n_missing_midi_dir}")
    print(f"  MIDI files copied          : {n_copied}")
    print(f"  Manifest                   : {manifest_path}")


if __name__ == "__main__":
    main()