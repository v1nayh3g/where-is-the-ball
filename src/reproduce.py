"""Run the experiments of the paper, with automatic checkpoint download for Tier 2.

Usage (from src/):
  python reproduce.py download          # download the 12 released v1 checkpoints (with SHA-256 verification)
  python reproduce.py eval              # Tier 2: download (if missing) & evaluate checkpoints on 14 test conditions
  python reproduce.py train             # Tier 3: train + test every model of the paper, 3 seeds (many GPU hours)
  python reproduce.py train hintNL      # train one model only, all 3 seeds
  python reproduce.py --dry-run train   # print the commands without running them
  python reproduce.py --source hf eval  # prefer Hugging Face Hub mirror instead of GitHub Releases

Results go to ../results/reproduced/<tag>.json (training also writes <tag>.pt). Runs whose JSON already exists
are skipped, so jobs can be stopped and resumed. Compare with:
  python make_tables.py ../results/reproduced
"""
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "reproduced")
CKPT = os.path.join(ROOT, "checkpoints")
MANIFEST = os.path.join(ROOT, "weights_manifest.json")

# Result tag -> (paper name, exact exp.py flags recorded in results/v1_tennis/final/*.json)
MODELS = {
    "hintNL":     ("Hint-SS (proposed)", "--model hint --no_lstm 1 --refiner 0 --lr 6e-4"),
    "hintNLTF":   ("Hint-TF",            "--model hint --no_lstm 1 --refiner 0 --lr 6e-4 --floor 1.0"),
    "hintNLCT":   ("Hint-Noise",         "--model hint --no_lstm 1 --refiner 0 --lr 6e-4 --floor 1.0 --ct_noise 1"),
    "hint":       ("Hint-SS + LSTM",     "--model hint --lr 6e-4"),
    "tracknet":   ("TrackNet-style",     "--model tracknet --lr 6e-4 --eval_every 750"),
    "tracknetv2": ("TrackNetV2",         "--model tracknetv2 --batch 16 --lr 1e-3 --steps 12000 --eval_every 2000"),
    "frame":      ("Per-frame (+ EMA)",  "--model frame --lr 3e-4"),
    "ours":       ("Earlier LSTM design (App. D)", "--model orig_ss --lr 6e-4 --eval_every 750"),
}
RELEASED = ["hintNL", "hintNLTF", "hintNLCT", "tracknet"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_checkpoint(filename, source="github", dry=False):
    os.makedirs(CKPT, exist_ok=True)
    dst = os.path.join(CKPT, filename)
    manifest = json.load(open(MANIFEST))
    entry = manifest["files"].get(filename)
    if entry is None:
        return None
    if os.path.exists(dst):
        if sha256_file(dst) == entry["sha256"]:
            return dst
        print(f"checksum mismatch on {filename}; re-downloading...", flush=True)
    urls = [entry["urls"][source], entry["urls"]["hf" if source == "github" else "github"]]
    if dry:
        print(f"[dry-run] download {filename} <- {urls[0]}", flush=True)
        return dst
    last_err = None
    for url in urls:
        try:
            print(f"downloading {filename} ({entry['bytes'] / 1e6:.1f} MB) from {url} ...", flush=True)
            tmp = dst + ".part"
            urllib.request.urlretrieve(url, tmp)
            got = sha256_file(tmp)
            if got != entry["sha256"]:
                os.remove(tmp)
                raise ValueError(f"SHA-256 mismatch for {filename}: got {got}, expected {entry['sha256']}")
            os.replace(tmp, dst)
            return dst
        except Exception as e:
            last_err = e
            print(f"  failed ({e}); trying fallback mirror...", flush=True)
    raise RuntimeError(f"Could not download {filename}: {last_err}")


def run(cmd, dry):
    print(" ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, cwd=HERE, check=True)


def main():
    raw = sys.argv[1:]
    dry = "--dry-run" in raw
    source = "github"
    args = []
    i = 0
    while i < len(raw):
        if raw[i] == "--dry-run":
            i += 1
        elif raw[i] == "--source" and i + 1 < len(raw):
            source = raw[i + 1]
            i += 2
        else:
            args.append(raw[i])
            i += 1

    if not args or args[0] not in ("download", "eval", "train"):
        sys.exit(__doc__)

    mode = args[0]
    names = args[1:] or (RELEASED if mode in ("download", "eval") else list(MODELS))

    if mode == "download":
        for name in names:
            for seed in range(3):
                fname = f"{name}_s{seed}.pt"
                ensure_checkpoint(fname, source=source, dry=dry)
        print("all requested checkpoints verified in", CKPT)
        return

    os.makedirs(OUT, exist_ok=True)
    for name in names:
        if name not in MODELS:
            sys.exit(f"Unknown model '{name}'. Choose from: {', '.join(MODELS)}")
        flags = MODELS[name][1].split()
        for seed in range(3):
            tag = f"{name}_s{seed}"
            if os.path.exists(os.path.join(OUT, tag + ".json")):
                print("skip (done):", tag)
                continue
            cmd = [sys.executable, "exp.py", *flags, "--seed", str(seed), "--tag", tag, "--out", OUT]
            if mode == "eval":
                ck = ensure_checkpoint(tag + ".pt", source=source, dry=dry)
                if ck is None:
                    print("no released checkpoint:", tag)
                    continue
                cmd += ["--eval_only", ck]
            run(cmd, dry)


if __name__ == "__main__":
    main()
