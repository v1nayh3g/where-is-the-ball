"""Per-frame predictions of the released checkpoints on the test clips, for the qualitative figures
(teaser and trajectory plot). Uses the exact degradation seeds of the test evaluation in exp.py.

    python dump_predictions.py [--data data/tennis_256x144.npz]   ->  ../out/predictions.npz   (GPU, ~2 min)
"""
import argparse, os
import numpy as np
import torch
import exp

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=exp.DATA)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
exp.DATA = args.data

CKPT = os.path.join(exp.HERE, "..", "checkpoints")
MODELS = {"tracknet": "tracknet", "hintNLTF": "hint", "hintNLCT": "hint", "hintNL": "hint"}
CONDS = [("clean", 0), ("blur", 2.0), ("jpeg", 20), ("lowlight", 0.12)]

dev = torch.device("cuda")
frames, labels, clips, _ = exp.load_data(dev)
test = clips["test"]
out = {"labels": labels.cpu().numpy(), "clips": np.array(test)}
exp.CFG.update(no_lstm=1, refiner=0)
for tag, kind in MODELS.items():
    model = exp.Tracker(kind).to(dev)
    model.load_state_dict(torch.load(os.path.join(CKPT, f"{tag}_s{args.seed}.pt"), weights_only=True))
    model.eval()
    for cond in CONDS:
        ci = exp.TEST_CONDITIONS.index(cond)
        preds = []
        with torch.no_grad():
            for k, (s, n) in enumerate(test):
                preds.append(exp.predict_clip(model, frames, s, n, cond, args.seed * 1000 + ci * 100 + k).cpu().numpy())
        out[f"{tag}|{cond[0]}_{cond[1]}"] = np.concatenate(preds)
        print(tag, cond, flush=True)
os.makedirs(os.path.join(exp.HERE, "..", "out"), exist_ok=True)
np.savez_compressed(os.path.join(exp.HERE, "..", "out", "predictions.npz"), **out)
print("saved")
