"""
filter_hardcore_blues.py

Reads blues_manifest.csv, keeps only rows whose matched_artist_terms
contain at least one hardcore blues subgenre tag, collapses to ONE MIDI
file per MSD ID (first alphabetically), drops files already used by another
MSD ID, copies those MIDI files into a
new folder, and writes hardcore_blues_manifest.csv.

Run:  python filter_hardcore_blues.py
"""

import csv
import shutil
from pathlib import Path

# ---- Paths (edit if your layout differs) -----------------------------------
SRC_MANIFEST = Path(r"C:\Users\ikenn\Blues_NeSy\blues_files\blues_manifest.csv")
SRC_MIDI_ROOT = Path(r"C:\Users\ikenn\Blues_NeSy\blues_files")
DST_ROOT = Path(r"C:\Users\ikenn\Blues_NeSy\hardcore_blues")
DST_MANIFEST = DST_ROOT / "hardcore_blues_manifest.csv"

# ---- Hardcore subgenre tags ------------------------------------------------
HARDCORE = {
    "delta blues", "country blues", "acoustic blues",
    "traditional blues", "pre-war blues", "prewar blues",
    "chicago blues", "electric blues",
    "piano blues",
}

# ---- Read source manifest --------------------------------------------------
with open(SRC_MANIFEST, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Keep only rows with at least one hardcore tag.
hard_rows = []
for r in rows:
    terms = {t.strip().lower() for t in r["matched_artist_terms"].split(";")}
    matched_hard = sorted(terms & HARDCORE)
    if matched_hard:
        r["hardcore_subgenres"] = ";".join(matched_hard)
        hard_rows.append(r)

print(f"Total rows in source manifest : {len(rows)}")
print(f"Hardcore rows (before dedup)  : {len(hard_rows)}")

# ---- Option B: one MIDI per MSD ID (first alphabetically) ------------------
by_id = {}
for r in hard_rows:
    msd_id = r["msd_id"]
    if msd_id not in by_id or r["midi_filename"] < by_id[msd_id]["midi_filename"]:
        by_id[msd_id] = r
hard_rows = list(by_id.values())

print(f"Unique MSD IDs (after dedup)  : {len(hard_rows)}")

# ---- Drop the same MIDI file listed under several MSD IDs ------------------
# LMD file names are the MD5 of the contents, so equal names mean equal files.
by_file = {}
for r in sorted(hard_rows, key=lambda r: r["msd_id"]):
    by_file.setdefault(r["midi_filename"], r)
hard_rows = list(by_file.values())

print(f"Unique MIDI files             : {len(hard_rows)}")

# ---- Copy MIDI files and build new manifest --------------------------------
DST_ROOT.mkdir(parents=True, exist_ok=True)

copied = 0
missing = 0
out_rows = []

for r in hard_rows:
    src_midi = SRC_MIDI_ROOT / r["msd_id"] / r["midi_filename"]
    if not src_midi.is_file():
        missing += 1
        continue

    dst_dir = DST_ROOT / r["msd_id"]
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_midi = dst_dir / r["midi_filename"]

    try:
        shutil.copy2(src_midi, dst_midi)
    except OSError as e:
        print(f"WARN: copy failed {src_midi}: {e}")
        missing += 1
        continue

    copied += 1
    out_rows.append({
        "msd_id": r["msd_id"],
        "midi_filename": r["midi_filename"],
        "hardcore_subgenres": r["hardcore_subgenres"],
        "matched_artist_terms": r["matched_artist_terms"],
        "all_artist_terms": r.get("all_artist_terms", ""),
        "midi_path": str(dst_midi),
    })

# ---- Write new manifest ----------------------------------------------------
fieldnames = [
    "msd_id", "midi_filename", "hardcore_subgenres",
    "matched_artist_terms", "all_artist_terms", "midi_path",
]
with open(DST_MANIFEST, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(out_rows)

print("\nDone.")
print(f"  MIDI files copied : {copied}")
print(f"  Missing on disk   : {missing}")
print(f"  New manifest      : {DST_MANIFEST}")
print(f"  New MIDI root     : {DST_ROOT}")
