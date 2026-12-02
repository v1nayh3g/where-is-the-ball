"""Convert the TrackNet tennis dataset into one compact .npz (frames at 256x144, labels normalised to [0,1])."""
import csv, glob, os, sys
import cv2
import numpy as np
from tqdm import tqdm

ROOT = sys.argv[1]
OUT = os.path.join(os.path.dirname(__file__), "data", "tennis_256x144.npz")
W, H = 256, 144

frames, labels, clip_ids, games, names = [], [], [], [], []
label_files = sorted(glob.glob(os.path.join(ROOT, "**", "Label.csv"), recursive=True))
print(len(label_files), "clips")
for cid, lf in enumerate(tqdm(label_files)):
    clip_dir = os.path.dirname(lf)
    game = os.path.basename(os.path.dirname(clip_dir))
    with open(lf, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r = {k.strip().lower(): (v or "").strip() for k, v in r.items()}
        img = cv2.imread(os.path.join(clip_dir, r["file name"]))
        if img is None:
            continue
        h0, w0 = img.shape[:2]
        vis = int(float(r["visibility"] or 0))
        x = float(r["x-coordinate"] or 0) / w0 if vis else 0.0
        y = float(r["y-coordinate"] or 0) / h0 if vis else 0.0
        frames.append(cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        labels.append((x, y, 1.0 if vis else 0.0))
        clip_ids.append(cid)
        games.append(game)
    names.append(f"{game}/{os.path.basename(clip_dir)}")

np.savez(OUT, frames=np.stack(frames), labels=np.array(labels, np.float32),
         clip=np.array(clip_ids, np.int32), game=np.array(games), clip_names=np.array(names))
print("saved", OUT, len(frames), "frames")
