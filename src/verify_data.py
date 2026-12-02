"""Check that prep.py produced the dataset used in the paper (run from src/)."""
import os, sys
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tennis_256x144.npz")
d = np.load(path, mmap_mode="r")
g, clip, lab = d["game"], d["clip"], np.asarray(d["labels"])
games = sorted(set(g.tolist()), key=lambda s: int("".join(c for c in s if c.isdigit())))
split = {x: ("test" if i >= len(games) - 2 else "val" if i == len(games) - 3 else "train") for i, x in enumerate(games)}
clips = {"train": set(), "val": set(), "test": set()}
for c, gg in zip(clip, g):
    clips[split[gg]].add(int(c))
test = np.array([split[x] == "test" for x in g])
got = dict(frames=len(g), shape=tuple(d["frames"].shape[1:]), clips=len(set(clip.tolist())),
           train_clips=len(clips["train"]), val_clips=len(clips["val"]), test_clips=len(clips["test"]),
           test_frames=int(test.sum()), test_visible=int((lab[test, 2] > 0.5).sum()))
want = dict(frames=19835, shape=(144, 256, 3), clips=95, train_clips=65, val_clips=9, test_clips=21,
            test_frames=3717, test_visible=3625)
ok = True
for k in want:
    flag = "OK " if got[k] == want[k] else "MISMATCH"
    ok &= got[k] == want[k]
    print(f"{flag} {k}: {got[k]} (expected {want[k]})")
print("dataset matches the paper" if ok else "dataset differs from the paper: check the download and prep.py")
sys.exit(0 if ok else 1)
