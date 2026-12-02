"""Print the structure of a local highD copy (no data rows), to set up the pipeline.

Usage (from the repository root):
    python scripts/inspect_highd.py data/raw/highD
"""

import glob
import os
import sys

import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "data/raw/highD"
tracks = sorted(glob.glob(os.path.join(root, "**", "*_tracks.csv"), recursive=True))
print(f"Folder: {os.path.abspath(root)}")
print(f"Recordings found: {len(tracks)}")
if not tracks:
    sys.exit("No *_tracks.csv found. Check the folder.")
print(f"First: {os.path.relpath(tracks[0], root)}   Last: {os.path.relpath(tracks[-1], root)}")

first = tracks[0]
files = {
    "tracks": first,
    "tracksMeta": first.replace("_tracks.csv", "_tracksMeta.csv"),
    "recordingMeta": first.replace("_tracks.csv", "_recordingMeta.csv"),
}
for name, path in files.items():
    print(f"\n== {name}: {os.path.basename(path)} exists={os.path.exists(path)}")
    if not os.path.exists(path):
        continue
    df = pd.read_csv(path)
    print(f"rows {len(df):,}")
    print("columns:", list(df.columns))
    num = df.select_dtypes("number")
    if name == "recordingMeta":
        print(df.T.to_string(header=False))  # one row of metadata, no vehicle data
    else:
        desc = num.describe().T[["min", "50%", "max"]].round(2)
        print(desc.to_string())
    if name == "tracksMeta":
        for col in ("class", "drivingDirection"):
            if col in df:
                print(f"{col} counts:", df[col].value_counts().to_dict())
    if name == "tracks" and "laneId" in df:
        print("laneId values:", sorted(df["laneId"].unique().tolist()))

sizes = sum(os.path.getsize(t) for t in tracks) / 1e9
print(f"\nTotal size of all *_tracks.csv: {sizes:.1f} GB")
