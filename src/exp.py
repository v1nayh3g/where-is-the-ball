"""Scheduled-sampled position hints for ball tracking in degraded video (TrackNet tennis dataset).

Train + test:   python exp.py --model hint --no_lstm 1 --refiner 0 --lr 6e-4 --seed 0 --tag hintNL_s0
Test only:      python exp.py --model hint --no_lstm 1 --refiner 0 --eval_only ../checkpoints/hintNL_s0.pt --tag hintNL_s0
See README.md for the exact command of every model in the paper. Model names used in the paper:
  hint --no_lstm 1 --refiner 0                  Hint-SS (proposed): previous prediction drawn as a 10th input channel,
                                                trained with scheduled sampling
  hint --no_lstm 1 --refiner 0 --floor 1.0      Hint-TF (hint always ground truth during training)
  ... --floor 1.0 --ct_noise 1                  Hint-Noise (ground truth + CenterTrack-style corruption)
  hint                                          Hint-SS + LSTM (LSTM on the fed-back position + causal Transformer)
  tracknet                                      TrackNet-style: same detector, 3 frames, no hint
  tracknetv2                                    TrackNetV2 architecture + WBCE loss (use --batch 16 --lr 1e-3 --steps 12000)
  frame                                         Per-frame detector (also writes frame_ema, a causally smoothed variant)
  orig_ss                                       earlier design (App. D): LSTM fed the previous position, features added
                                                to its output, causal Transformer refiner
  featlstm, ar_tf, ar_fr, ar_ss                 exploratory variants, not reported in the paper
"""
import argparse, json, math, os, random, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.transforms.functional import gaussian_blur

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "tennis_256x144.npz")
FULL_W, FULL_H = 1280, 720
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

TEST_CONDITIONS = [("clean", 0)] + [("down", s) for s in (2, 4, 8)] + [("noise", s) for s in (0.05, 0.1, 0.2)] \
    + [("blur", s) for s in (1.0, 2.0, 4.0)] + [("jpeg", q) for q in (20, 8)] + [("lowlight", g) for g in (0.3, 0.12)]
VAL_CONDITIONS = [("clean", 0), ("down", 4), ("noise", 0.1), ("blur", 2.0)]


# ---------------------------------------------------------------- data
def load_data(device):
    d = np.load(DATA)
    games = d["game"]
    clip = d["clip"]
    uniq = sorted(set(games.tolist()), key=lambda g: int("".join(c for c in g if c.isdigit()) or 0))
    split = {g: ("test" if i >= len(uniq) - 2 else "val" if i == len(uniq) - 3 else "train") for i, g in enumerate(uniq)}
    frames = torch.from_numpy(d["frames"]).permute(0, 3, 1, 2).contiguous().to(device)  # uint8 N,3,H,W
    labels = torch.from_numpy(d["labels"]).to(device)
    clips = {"train": [], "val": [], "test": []}
    for c in np.unique(clip):
        idx = np.nonzero(clip == c)[0]
        clips[split[games[idx[0]]]].append((int(idx[0]), len(idx)))
    return frames, labels, clips, split


def degrade(x, kind, lvl, gen=None):
    """x: float (N,3,H,W) in [0,1]. Same parameters applied to every frame of a clip."""
    H, W = x.shape[-2:]
    if kind == "down":
        x = F.interpolate(F.interpolate(x, scale_factor=1 / lvl, mode="area"), size=(H, W), mode="bilinear", align_corners=False)
    elif kind == "noise":
        x = x + torch.randn(x.shape, device=x.device, generator=gen) * lvl
    elif kind == "blur":
        k = 2 * math.ceil(3 * lvl) + 1
        x = gaussian_blur(x, [k, k], [lvl, lvl])
    elif kind == "lowlight":
        x = x * lvl + torch.randn(x.shape, device=x.device, generator=gen) * 0.02
    elif kind == "jpeg":
        arr = (x.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        out = [cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(lvl)])[1], cv2.IMREAD_UNCHANGED) for a in arr]
        x = torch.from_numpy(np.stack(out)).to(x.device).permute(0, 3, 1, 2).float() / 255
    return x.clamp(0, 1)


def random_train_degradation():
    r = random.random()
    if r < 0.2:
        return "clean", 0
    if r < 0.47:
        return "down", random.choice([2, 4, 8])
    if r < 0.74:
        return "noise", random.uniform(0.02, 0.25)
    return "blur", random.uniform(0.5, 4.0)


# ---------------------------------------------------------------- models
def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    """ResNet-18 U-Net -> 36x64 heatmap. Returns soft-argmax coordinates, the heatmap logits, and a per-frame
    feature vector [coords, peak confidence, heatmap-weighted features, global features] for the temporal model."""
    def __init__(self, d=256):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)  # 64ch, /4
        self.l2, self.l3 = r.layer2, r.layer3  # 128ch /8, 256ch /16
        self.d3 = conv(256 + 128, 128)
        self.d2 = conv(128 + 64, 64)
        self.hm = nn.Conv2d(64, 1, 1)
        self.fc = nn.Sequential(nn.Linear(3 + 64 + 64, d), nn.ReLU())

    def forward(self, x):
        s1 = self.stem(x); s2 = self.l2(s1); s3 = self.l3(s2)
        u = self.d3(torch.cat([F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        u = self.d2(torch.cat([F.interpolate(u, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        logits = self.hm(u).flatten(1).float()  # N, 36*64
        prob = logits.softmax(1)
        Hh, Wh = u.shape[-2:]
        ys, xs = torch.meshgrid((torch.arange(Hh, device=x.device) + 0.5) / Hh,
                                (torch.arange(Wh, device=x.device) + 0.5) / Wh, indexing="ij")
        coords = torch.stack([(prob * xs.flatten()).sum(1), (prob * ys.flatten()).sum(1)], 1)
        conf = prob.max(1, keepdim=True).values
        uf = u.flatten(2).float()
        att = (uf * prob[:, None]).sum(-1)
        glob = uf.mean(-1)
        feat = self.fc(torch.cat([coords, conf * 10, att, glob], 1))
        return torch.cat([coords, conf * 10], 1), logits, feat


class TrackNetV2(nn.Module):
    """TrackNetV2 tracking network, layer for layer from the TrackNet class of the official TrackNetV3 repo
    (github.com/qaz812345/TrackNetV3, model.py, MIT): VGG16-style U-Net, Conv3x3-BN-ReLU blocks 2/2/3 + 3 (bottleneck),
    nearest upsampling with skips, 1x1 conv + sigmoid, WBCE loss. Protocol choices: 3 frames in (t-2..t, 9 ch), one
    heatmap out for the current frame (causal), heatmap at input resolution (144x256). Deviation: encoder convs are
    initialised from ImageNet VGG16 (the official code trains from scratch) to match our ImageNet-pretrained models."""
    def __init__(self, k=3):
        super().__init__()
        blk = lambda i, o, n: nn.Sequential(*[conv(i if j == 0 else o, o) for j in range(n)])
        self.d1, self.d2, self.d3, self.bott = blk(3 * k, 64, 2), blk(64, 128, 2), blk(128, 256, 3), blk(256, 512, 3)
        self.u1, self.u2, self.u3 = blk(768, 256, 3), blk(384, 128, 2), blk(192, 64, 2)
        self.pred = nn.Conv2d(64, 1, 1)
        vgg = [m for m in torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features
               if isinstance(m, nn.Conv2d)]
        mine = [layer[0] for b in (self.d1, self.d2, self.d3, self.bott) for layer in b]
        for a, b in zip(mine, vgg):  # first 10 VGG16 convs map 1:1 onto the encoder
            w = b.weight.data
            a.weight.data = w.repeat(1, k, 1, 1) / k if a.in_channels == 3 * k else w.clone()

    def heat(self, x):  # heatmap logits N,1,H,W
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")
        x1 = self.d1(x); x2 = self.d2(F.max_pool2d(x1, 2)); x3 = self.d3(F.max_pool2d(x2, 2))
        u = self.bott(F.max_pool2d(x3, 2))
        u = self.u1(torch.cat([up(u), x3], 1))
        u = self.u2(torch.cat([up(u), x2], 1))
        u = self.u3(torch.cat([up(u), x1], 1))
        return self.pred(u)

    def forward(self, x):
        """Returns ([x, y, 10*peak], flat heatmap probs, dummy features). Position = probability-weighted centroid
        within 4 px of the heatmap peak (stands in for TrackNet's threshold + contour centroid, which yields no
        position when nothing exceeds 0.5; our metric needs a position on every visible frame)."""
        p = torch.sigmoid(self.heat(x).float())[:, 0]
        N, H, W = p.shape
        flat = p.flatten(1)
        peak, idx = flat.max(1)
        py, px = (idx // W).float()[:, None, None], (idx % W).float()[:, None, None]
        yy = torch.arange(H, device=x.device).view(1, H, 1).float()
        xx = torch.arange(W, device=x.device).view(1, 1, W).float()
        m = (((yy - py) ** 2 + (xx - px) ** 2) <= 16).float() * p
        s = m.sum((1, 2)).clamp(min=1e-6)
        cx = (m * (xx + 0.5)).sum((1, 2)) / s / W
        cy = (m * (yy + 0.5)).sum((1, 2)) / s / H
        return torch.stack([cx, cy, peak * 10], 1), flat, p.new_zeros(N, 1)


def wbce(p, y):
    """Weighted BCE from the TrackNetV2 paper (official utils/metric.py WBCELoss)."""
    return (-(torch.square(1 - p) * y * torch.log(p.clamp(1e-7, 1))
              + torch.square(p) * (1 - y) * torch.log((1 - p).clamp(1e-7, 1)))).mean()


def disc_target(y, H, W, r=2.5):
    """Binary disc heatmap (as in the official dataset code) around the label; all zeros when invisible."""
    yy = torch.arange(H, device=y.device).view(1, H, 1).float() + 0.5
    xx = torch.arange(W, device=y.device).view(1, 1, W).float() + 0.5
    d = (xx - y[:, 0, None, None] * W) ** 2 + (yy - y[:, 1, None, None] * H) ** 2
    return (d <= r * r).float() * (y[:, 2, None, None] > 0.5).float()


def head(d):
    return nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 3))  # x, y, visibility logit


def as_feedback(out):
    return torch.cat([out[:, :2], torch.sigmoid(out[:, 2:3])], 1)


# Variant switches for the tuning loop (set from the command line in main()).
CFG = dict(frames_in=1, coin="batch", refiner=1, conf_fb=0, floor=0.0, sched="linear", fb_noise=0.0, detach_fb=0,
           ct_noise=0, ct_jitter=0.02, ct_fn=0.4, ct_fp=0.1, no_lstm=0)
# no_lstm=1 (hint only; use with --refiner 0): drop the LSTM recurrence. The only loop left is the hint channel
# (previous landmark drawn as a Gaussian input channel); the output head sees the current frame features only.
# ct_noise=1 (use with --floor 1.0): CenterTrack-style training of the hint. The fed-back landmark is ALWAYS the ground
# truth, corrupted by location jitter (std ct_jitter, normalised coords), a dropped hint with prob ct_fn (false negative)
# and a random location with prob ct_fp (false positive). Never the model's own prediction. Rates follow CenterTrack's
# defaults (lost 0.4, fp 0.1); jitter is a fixed fraction of the frame because the ball has no meaningful box size.
# --floor 1.0 alone (ct_noise=0) = teacher forcing: the hint is always the clean ground truth.


def stack_frames(x, k):
    """x: B,T,C,H,W -> B,T,k*C,H,W with frames [t-k+1 .. t] (causal; the first frame is repeated as padding)."""
    if k == 1:
        return x
    pad = torch.cat([x[:, :1].expand(-1, k - 1, -1, -1, -1), x], 1)
    return torch.cat([pad[:, i:i + x.shape[1]] for i in range(k)], 2)


class Tracker(nn.Module):
    def __init__(self, kind, d=256):
        super().__init__()
        self.kind = kind
        self.k = 3 if kind in ("tracknet", "hint", "tracknetv2") else CFG["frames_in"]
        self.enc = TrackNetV2(self.k) if kind == "tracknetv2" else Encoder(d)
        extra = 1 if kind == "hint" else 0  # "hint": previous landmark rendered as an extra input channel
        if kind != "tracknetv2" and (self.k > 1 or extra):
            w = self.enc.stem[0].weight.data
            conv1 = nn.Conv2d(3 * self.k + extra, 64, 7, 2, 3, bias=False)
            conv1.weight.data = torch.cat([w.repeat(1, self.k, 1, 1) / self.k, torch.zeros(64, extra, 7, 7)], 1)
            self.enc.stem[0] = conv1
        self.fb_dim = 4 if CFG["conf_fb"] else 3
        self.head = head(d)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        if kind == "featlstm":
            self.rnn = nn.LSTM(d, d, batch_first=True)
        elif kind.startswith("ar_"):
            self.cell = nn.LSTMCell(d + 3, d)
            self.start = nn.Parameter(torch.zeros(1, 3))
        elif kind in ("orig_ss", "hint"):
            self.cell = nn.LSTMCell(self.fb_dim, d)
            self.start = nn.Parameter(torch.randn(1, self.fb_dim) * 0.1)
            if CFG["refiner"]:
                layer = nn.TransformerEncoderLayer(d, 4, 512, 0.1, batch_first=True)
                self.refiner = nn.TransformerEncoder(layer, 2)

    def hint_forward(self, x, gt=None, p=0.0, sigma_px=4.0):
        """LSTM wiring of the earlier design, but the fed-back landmark is ALSO drawn as a Gaussian 'hint' channel into the CNN input,
        so the detector knows where to look. Frames are processed sequentially because each hint depends on the
        previous (scheduled-sampled) landmark. x: B,T,3,H,W normalised. Returns (out B,T,3, heatmap logits B,T,HW)."""
        x = stack_frames(x, self.k)
        B, T, _, H, W = x.shape
        D = self.head[0].in_features
        yy = torch.arange(H, device=x.device).view(1, H, 1).float()
        xx = torch.arange(W, device=x.device).view(1, 1, W).float()
        h = x.new_zeros(B, D, dtype=torch.float); c = x.new_zeros(B, D, dtype=torch.float)
        prev = self.start.expand(B, -1).float()
        states, coords_all, logits_all = [], [], []
        for t in range(T):
            px, py, pv = prev[:, 0:1, None] * W, prev[:, 1:2, None] * H, prev[:, 2:3, None].clamp(0, 1)
            hint = (torch.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * sigma_px ** 2)) * pv)[:, None]
            coords, logits, f = self.enc(torch.cat([x[:, t], hint.to(x.dtype)], 1))
            coords, f = coords.float(), f.float()
            coords_all.append(coords[:, :2]); logits_all.append(logits)
            if CFG["no_lstm"]:
                hf = f
            else:
                h, c = self.cell(prev, (h, c))
                hf = h + f
            states.append(hf)
            o = self.head(hf)
            pred = as_feedback(torch.cat([coords[:, :2] + o[:, :2], o[:, 2:]], 1))
            if gt is not None and p > 0:
                if CFG["coin"] == "batch":
                    m = torch.full((B, 1), float(random.random() < p), device=x.device)
                else:
                    m = (torch.rand(B, 1, device=x.device) < p).float()
                g = gt[:, t].float()
                if CFG["ct_noise"]:
                    xy = (g[:, :2] + torch.randn_like(g[:, :2]) * CFG["ct_jitter"]).clamp(0, 1)
                    fp = (torch.rand(B, 1, device=x.device) < CFG["ct_fp"]).float()
                    xy = fp * torch.rand_like(xy) + (1 - fp) * xy
                    keep = (torch.rand(B, 1, device=x.device) >= CFG["ct_fn"]).float()
                    g = torch.cat([xy, g[:, 2:3] * keep], 1)
                prev = m * g + (1 - m) * pred
            else:
                prev = pred
        s = torch.stack(states, 1)
        if CFG["refiner"]:
            s = self.refiner(s, mask=torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1))
        o = self.head(s)
        out = torch.cat([torch.stack(coords_all, 1) + o[..., :2], o[..., 2:]], -1)
        return out, torch.stack(logits_all, 1)

    def features(self, x):  # x: B,T,3,H,W float normalised
        x = stack_frames(x, self.k)
        B, T = x.shape[:2]
        coords, logits, feat = self.enc(x.flatten(0, 1))
        return coords.view(B, T, 3), logits.view(B, T, -1), feat.view(B, T, -1)

    def forward(self, coords, f, gt=None, p=0.0):
        """Outputs (x, y, vis_logit) with x, y = per-frame detection + learned correction.
        coords: B,T,3 (x, y, detector confidence). f: B,T,D features. gt: B,T,3 labels (training only).
        p: probability of feeding ground truth."""
        f, coords = f.float(), coords.float()
        conf, coords = coords[..., 2:3], coords[..., :2]
        absolute = lambda o, t: torch.cat([coords[:, t] + o[:, :2], o[:, 2:]], 1)
        B, T, D = f.shape
        if self.kind == "tracknetv2":
            return torch.cat([coords, (conf / 10 - 0.5) * 20], -1)  # visibility logit from the peak (0.5 threshold)
        if self.kind in ("frame", "tracknet"):
            o = self.head(f)
            return torch.cat([coords + o[..., :2], o[..., 2:]], -1)
        if self.kind == "featlstm":
            o = self.head(self.rnn(f)[0])
            return torch.cat([coords + o[..., :2], o[..., 2:]], -1)
        h = f.new_zeros(B, D); c = f.new_zeros(B, D)
        prev = self.start.expand(B, -1)
        outs, states = [], []
        batch_coin = [random.random() < p for _ in range(T)]
        for t in range(T):
            if self.kind == "orig_ss":
                h, c = self.cell(prev, (h, c))
                hf = h + f[:, t]
                states.append(hf)
                out = absolute(self.head(hf), t)
                pred = as_feedback(out)
                if CFG["detach_fb"]:
                    pred = pred.detach()
                if gt is not None and p > 0:
                    g = gt[:, t]
                    if CFG["fb_noise"] > 0:
                        g = torch.cat([g[:, :2] + torch.randn_like(g[:, :2]) * CFG["fb_noise"], g[:, 2:]], 1)
                    if CFG["coin"] == "batch":
                        m = torch.full((B, 1), float(batch_coin[t]), device=f.device)
                    else:
                        m = (torch.rand(B, 1, device=f.device) < p).float()
                    nxt = m * g + (1 - m) * pred
                else:
                    nxt = pred
                if CFG["conf_fb"]:
                    nxt = torch.cat([nxt, conf[:, t]], 1)
                prev = nxt
            else:
                h, c = self.cell(torch.cat([f[:, t], prev], 1), (h, c))
                out = absolute(self.head(h), t)
                outs.append(out)
                if gt is not None and p > 0:
                    m = (torch.rand(B, 1, device=f.device) < p).float()
                    prev = m * gt[:, t] + (1 - m) * as_feedback(out)
                else:
                    prev = as_feedback(out)
        if self.kind == "orig_ss":
            s = torch.stack(states, 1)
            if CFG["refiner"]:
                mask = torch.triu(torch.full((T, T), float("-inf"), device=f.device), 1)
                s = self.refiner(s, mask=mask)
            o = self.head(s)
            return torch.cat([coords + o[..., :2], o[..., 2:]], -1)
        return torch.stack(outs, 1)


def tf_ratio(kind, step, steps):
    if kind == "ar_tf":
        return 1.0
    if kind in ("ar_ss", "orig_ss", "hint"):
        r = min(1.0, step / (0.75 * steps))  # decay finishes at 75% of training
        if CFG["sched"] == "invsig":
            p = 1 / (1 + math.exp(12 * (r - 0.5)))
        else:
            p = 1.0 - r
        p = max(CFG["floor"], p) if r < 1.0 else CFG["floor"]
        return p if p > 1e-3 else 0.0
    return 0.0


# ---------------------------------------------------------------- evaluation
def to_input(raw, device):
    return ((raw.float() / 255) - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def predict_clip(model, frames, start, n, cond, seed):
    gen = torch.Generator(device=frames.device).manual_seed(seed)
    xs = []
    for i in range(0, n, 128):
        x = degrade(frames[start + i:start + min(n, i + 128)].float() / 255, *cond, gen=gen)
        xs.append((x - MEAN.to(x.device)) / STD.to(x.device))
    if model.kind == "hint":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.hint_forward(torch.cat(xs)[None])[0][0].float()
    x = stack_frames(torch.cat(xs)[None], model.k)[0]
    cs, fs = [], []
    bs = 32 if model.kind == "tracknetv2" else 128  # full-resolution U-Net: smaller chunks
    for i in range(0, n, bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c, _, f = model.enc(x[i:i + bs])
        cs.append(c.float()); fs.append(f.float())
    return model(torch.cat(cs)[None], torch.cat(fs)[None])[0].float()  # free-running, causal


def ema(pred, a):
    out = pred.clone()
    for t in range(1, len(pred)):
        out[t] = a * pred[t] + (1 - a) * out[t - 1]
    return out


def clip_metrics(pred, lab):
    vis = lab[:, 2] > 0.5
    dx = (pred[:, 0] - lab[:, 0]) * FULL_W
    dy = (pred[:, 1] - lab[:, 1]) * FULL_H
    err = torch.sqrt(dx ** 2 + dy ** 2)[vis]
    p = torch.stack([pred[:, 0] * FULL_W, pred[:, 1] * FULL_H], 1)
    g = torch.stack([lab[:, 0] * FULL_W, lab[:, 1] * FULL_H], 1)
    v3 = vis[2:] & vis[1:-1] & vis[:-2]
    acc_err = ((p[2:] - 2 * p[1:-1] + p[:-2]) - (g[2:] - 2 * g[1:-1] + g[:-2])).norm(dim=1)[v3]
    return err.cpu().numpy(), acc_err.cpu().numpy()


def evaluate(model, frames, labels, clips, conditions, ema_alpha=None, seed=0):
    model.eval()
    res = {}
    for ci, cond in enumerate(conditions):
        per_clip, all_err, all_acc = [], [], []
        for k, (s, n) in enumerate(clips):
            pred = predict_clip(model, frames, s, n, cond, seed * 1000 + ci * 100 + k)
            if ema_alpha is not None:
                pred = ema(pred, ema_alpha)
            e, a = clip_metrics(pred, labels[s:s + n])
            if len(e):
                per_clip.append(float(e.mean())); all_err.append(e); all_acc.append(a)
        e = np.concatenate(all_err); a = np.concatenate(all_acc)
        res[f"{cond[0]}_{cond[1]}"] = dict(mean_px=float(e.mean()), median_px=float(np.median(e)),
                                         acc10=float((e <= 10).mean()), acc20=float((e <= 20).mean()),
                                         accel_err=float(a.mean()) if len(a) else None, per_clip=per_clip)
    model.train()
    return res


def val_score(res):
    return float(np.mean([v["mean_px"] for v in res.values()]))


# ---------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tag", default="", help="run name (default: <model>_s<seed>)")
    ap.add_argument("--no_test", action="store_true", help="tuning trial: validation only, never touch the test games")
    ap.add_argument("--data", default=DATA, help="path to tennis_256x144.npz written by prep.py")
    ap.add_argument("--eval_only", default="", help="path to a checkpoint: skip training, evaluate it on the test games")
    for k, v in CFG.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    args = ap.parse_args()
    for k in CFG:
        CFG[k] = getattr(args, k)
    globals()["DATA"] = args.data

    if args.model == "tracknetv2":
        args.T = 3  # frame-wise model: each sample is one 3-frame window, loss on its last frame
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    frames, labels, clips, split = load_data(dev)
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or f"{args.model}_s{args.seed}"
    ckpt = args.eval_only or os.path.join(args.out, tag + ".pt")

    model = Tracker(args.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    train_clips = [c for c in clips["train"] if c[1] >= args.T]
    best, t0, log = float("inf"), time.time(), []

    for step in range(0 if args.eval_only else args.steps):  # --eval_only: no training
        xs, ys = [], []
        for _ in range(args.batch):
            s, n = random.choice(train_clips)
            o = s + random.randint(0, n - args.T)
            x = degrade(frames[o:o + args.T].float() / 255, *random_train_degradation())
            y = labels[o:o + args.T].clone()
            if random.random() < 0.5:
                x = x.flip(-1)
                y[:, 0] = torch.where(y[:, 2] > 0.5, 1 - y[:, 0], y[:, 0])
            xs.append((x - MEAN.to(dev)) / STD.to(dev)); ys.append(y)
        x = torch.stack(xs); y = torch.stack(ys)
        p = tf_ratio(args.model, step, args.steps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.model == "tracknetv2":
                loss = wbce(torch.sigmoid(model.enc.heat(stack_frames(x, 3)[:, -1]).float())[:, 0],
                            disc_target(y[:, -1], x.shape[-2], x.shape[-1]))
            elif args.model == "hint":
                out, logits = model.hint_forward(x, gt=y, p=p)
                out = out.float()
            else:
                coords, logits, feat = model.features(x)
                out = model(coords, feat, gt=y, p=p).float()
        if args.model != "tracknetv2":
            vis = y[..., 2]
            nv = vis.sum().clamp(min=1)
            loss_xy = ((out[..., :2] - y[..., :2]).abs().sum(-1) * vis).sum() / nv
            cell = ((y[..., 1] * 36).long().clamp(0, 35) * 64 + (y[..., 0] * 64).long().clamp(0, 63))
            loss_hm = (F.cross_entropy(logits.flatten(0, 1).float(), cell.flatten(), reduction="none") * vis.flatten()).sum() / nv
            loss = 10 * loss_xy + loss_hm + 0.1 * F.binary_cross_entropy_with_logits(out[..., 2], vis)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            v = val_score(evaluate(model, frames, labels, clips["val"], VAL_CONDITIONS, seed=99))
            log.append(dict(step=step + 1, loss=float(loss), p=p, val_px=v, min=(time.time() - t0) / 60))
            print(log[-1], flush=True)
            # checkpoint selection only once the schedule has finished decaying (test-time regime)
            decayed = args.model not in ("ar_ss", "orig_ss", "hint") or step + 1 >= 0.75 * args.steps
            if v < best and decayed:
                best = v
                torch.save(model.state_dict(), ckpt)

    results = {"model": args.model, "tag": tag, "seed": args.seed, "lr": args.lr, "cfg": dict(CFG),
               "steps": args.steps, "best_val_px": best, "log": log, "split": split}
    if args.no_test:
        json.dump(results, open(os.path.join(args.out, tag + ".json"), "w"))
        print("done", tag, f"best_val={best:.1f}", f"{(time.time() - t0) / 60:.1f} min")
        return
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    results["test"] = evaluate(model, frames, labels, clips["test"], TEST_CONDITIONS, seed=args.seed)
    if args.model == "frame":
        alphas = [0.3, 0.5, 0.7, 0.9]
        scores = [val_score(evaluate(model, frames, labels, clips["val"], VAL_CONDITIONS, a, seed=99)) for a in alphas]
        a = alphas[int(np.argmin(scores))]
        ema_res = {"model": "frame_ema", "seed": args.seed, "alpha": a,
                   "test": evaluate(model, frames, labels, clips["test"], TEST_CONDITIONS, a, seed=args.seed)}
        json.dump(ema_res, open(os.path.join(args.out, f"frame_ema_s{args.seed}.json"), "w"))
    json.dump(results, open(os.path.join(args.out, tag + ".json"), "w"))
    print("done", tag, f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
