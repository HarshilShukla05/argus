"""Train `DyadNet` on converted clips.

    python -m argus.train --clips data/ntu120/clips --out runs/ntu60

Split discipline
----------------
NTU's standard **cross-subject** protocol (D8): the people in the test set never
appear in training. This is stricter and more honest than a random split, which
would let the model memorise how a specific individual throws a punch and report
that as generalisation.

Windows overlap, so they are correlated within a clip. Splitting is therefore by
*subject*, never by window -- and `--limit` subsamples clips, never windows,
for the same reason.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from argus.core.model import DyadNet, augment_swap, dyad_loss
from argus.data.featurize import clip_to_windows

#: NTU-60 cross-subject training subjects (Shahroudy et al., CVPR 2016).
NTU60_TRAIN_SUBJECTS = frozenset(
    {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}
)

#: NTU-120 adds subjects up to P106. The NTU-60 list alone therefore dumps every
#: new subject into test -- measured: 20 subjects train, 86 test, giving a test
#: split larger than train and a different class balance in each.
#:
#: The official NTU-120 cross-subject protocol uses 53 training subjects, but the
#: exact ids could not be confirmed against a primary source, so they are not
#: hard-coded here. We do not need benchmark comparability -- we need the
#: property that no individual appears in both splits, so the model cannot
#: memorise how one person throws a punch and have that scored as
#: generalisation. A deterministic split delivers exactly that and is fully
#: verifiable.
#:
#: Consequence: our numbers are NOT comparable to published NTU-120 results and
#: must never be reported as if they were.
def train_subjects(subjects: set[int]) -> frozenset[int]:
    """Deterministic ~50/50 cross-subject split covering whatever is present.

    NTU-60 subjects keep their standard assignment so runs on the NTU-60 subset
    stay consistent with earlier results; subjects beyond it are split by parity,
    which is stable, inspectable, and independent of file ordering.
    """
    ntu60 = {s for s in subjects if s <= 40}
    extra = {s for s in subjects if s > 40}
    return frozenset((ntu60 & NTU60_TRAIN_SUBJECTS) | {s for s in extra if s % 2 == 1})

def _violent_actions() -> frozenset[str]:
    """Positive action names, derived from the converter rather than restated.

    A hand-maintained copy drifts: it was missing `wield_knife` and `aim_gun`,
    so two *positive* classes were reported in the hard-negative table and their
    correct detections were printed as G2 failures at 33% and 21%.
    """
    from argus.data.ntu import NTU_MUTUAL_ACTIONS, action_for

    return frozenset(
        m.action for a in NTU_MUTUAL_ACTIONS if (m := action_for(a)) and m.label == 1
    )


VIOLENT_ACTIONS = _violent_actions()


def parse_subject(name: str) -> int | None:
    m = re.search(r"P(\d{3})", name)
    return int(m.group(1)) if m else None


def mocap_split(name: str) -> str:
    """Hold out whole mocap *dyads*, never individual camera views.

    Each dyad is rendered from several angles. Splitting per clip would put
    eight views of one composition on both sides of the split and report
    memorisation as generalisation -- the same leak the cross-subject rule
    prevents for NTU.
    """
    dyad = name.rsplit("_v", 1)[0]
    return "test" if sum(map(ord, dyad)) % 3 == 0 else "train"


def build_dataset(
    clip_dirs: list[Path], limit: int | None = None, stride: int = 6,
    roll_aug: int = 0, roll_max_deg: float = 12.0,
):
    """Featurize clips from one or more sources, split without leakage.

    Args:
        roll_aug: Extra camera-roll copies to add per *training* clip. Measured
            motivation: G2 failures are a generalisation gap, not a feature gap
            -- high-five false-fire is 2.7% on training subjects against 12.7%
            on unseen ones, while the median high-five scores 0.000 in both.
            The features carry the information; the model fails to apply it to
            unfamiliar viewpoints and people.
        roll_max_deg: Roll range. Kept modest because real CCTV is mounted
            roughly level; a 45-degree roll would be augmentation into a
            distribution no camera produces.
    """
    files: list[Path] = []
    for d in clip_dirs:
        files.extend(sorted(d.glob("*.npz")))
    if limit:
        rng = np.random.default_rng(0)
        files = [files[i] for i in rng.permutation(len(files))[:limit]]

    subjects = {s for f in files if (s := parse_subject(f.name)) is not None}
    train_ids = train_subjects(subjects)
    print(f"  subjects {len(subjects)}  ->  train {len(train_ids)}  test {len(subjects)-len(train_ids)}")

    out = {"train": [], "test": []}
    skipped = 0
    rng_aug = np.random.default_rng(1234)
    t0 = time.time()
    for i, f in enumerate(files):
        subj = parse_subject(f.name)
        if subj is None:
            # No subject id means a non-NTU source, currently mocap, which is
            # split by dyad instead.
            if "_v" not in f.stem:
                skipped += 1
                continue
        d = np.load(f, allow_pickle=True)
        source = str(d["source"]) if "source" in d else "unknown"
        w = clip_to_windows(
            d["xy"], d["conf"], d["t"], int(d["label"]), str(d["action"]), f.stem,
            stride=stride, source=source,
        )
        if w is None:
            skipped += 1
            continue
        # Must use the computed `train_ids`, not the raw NTU-60 constant: on
        # NTU-120 the constant covers only 20 of 106 subjects and dumps the
        # other 86 into test, giving a test split larger than train.
        split = (
            "train" if subj in train_ids else "test"
        ) if subj is not None else mocap_split(f.stem)
        out[split].append(w)

        # Augment training clips only. Rolling the test set would measure the
        # model on views it will not face and quietly inflate the numbers.
        if split == "train" and roll_aug:
            for k in range(roll_aug):
                deg = float(rng_aug.uniform(-roll_max_deg, roll_max_deg))
                wa = clip_to_windows(
                    d["xy"], d["conf"], d["t"], int(d["label"]), str(d["action"]),
                    f"{f.stem}#roll{k}", stride=stride, source=source, roll_deg=deg,
                )
                if wa is not None:
                    out["train"].append(wa)
        if (i + 1) % 4000 == 0:
            print(f"  featurized {i+1}/{len(files)}  ({time.time()-t0:.0f}s)", flush=True)

    print(f"  skipped {skipped} clips", flush=True)
    return out


def stack(ws: list) -> dict[str, np.ndarray]:
    return {
        "x": np.concatenate([w.x for w in ws]),
        "y_now": np.concatenate([w.y_now for w in ws]),
        "y_ant": np.concatenate([w.y_anticipate for w in ws]),
        "tto": np.concatenate([w.time_to_onset for w in ws]),
        "action": np.concatenate([[w.action] * len(w.y_now) for w in ws]),
        "clip": np.concatenate([[w.clip_id] * len(w.y_now) for w in ws]),
        # Read from the npz `source` field, never inferred from the filename:
        # NTU view suffixes also contain "_v", so a filename heuristic labelled
        # all 116k windows "mocap" and silently disabled source balancing.
        "source": np.concatenate([[w.source] * len(w.y_now) for w in ws]),
    }


def evaluate(net: DyadNet, data: dict, device: str, batch: int = 4096) -> dict:
    """Score the test split and report the metrics that decide shipping."""
    from argus.eval.metrics import recall_at_fpr, roc_auc

    net.eval()
    xs = torch.from_numpy(data["x"])
    scores = []
    with torch.no_grad():
        for i in range(0, len(xs), batch):
            out = net(xs[i : i + batch].to(device), symmetrize=True)
            scores.append(out.p_now.cpu().numpy())
    s = np.concatenate(scores)
    y = data["y_now"]

    res: dict = {"auc": float(roc_auc(y, s)), "n_windows": int(len(y))}
    op = recall_at_fpr(y, s, max_fpr=0.03)
    res["recall_at_fpr3"] = float(op.recall)
    res["threshold"] = float(op.threshold)
    res["fpr"] = float(op.fpr)

    # The metric that actually decides shipping: per-action false-fire rate on
    # hard negatives, at the operating point G1 selects.
    thr = op.threshold
    per_action = {}
    for a in sorted(set(data["action"])):
        # Only genuinely non-violent actions. Quiet windows from a punch clip
        # are labelled 0, but counting them here would report a "hard-negative
        # rate for punch", which is meaningless and hides the real numbers.
        if a in VIOLENT_ACTIONS:
            continue
        m = data["action"] == a
        if m.sum() == 0:
            continue
        # Clip-level: one spurious window is one alarm an operator sees.
        by_clip: dict[str, float] = {}
        for c, sc in zip(data["clip"][m], s[m]):
            by_clip[c] = max(by_clip.get(c, 0.0), float(sc))
        fired = sum(v >= thr for v in by_clip.values())
        per_action[a] = {"clips": len(by_clip), "fired": fired, "rate": fired / len(by_clip)}
    res["hard_negatives"] = per_action
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=["data/ntu120/clips"],
                    help="one or more clip directories")
    ap.add_argument("--balance-sources", action="store_true",
                    help="oversample the scarce source; mocap is ~0.2%% of clips "
                         "by count and is otherwise drowned out entirely")
    ap.add_argument("--minor-share", type=float, default=0.25,
                    help="target batch share for the scarce source (default 0.25)")
    ap.add_argument("--roll-aug", type=int, default=0,
                    help="extra camera-roll copies per training clip (train only)")
    ap.add_argument("--init-from", default=None,
                    help="start from a trained checkpoint instead of scratch")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="train only the heads; the encoder keeps the relational "
                         "structure it learned from the larger source")
    ap.add_argument("--out", default="runs/ntu60")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[1/3] featurizing clips...", flush=True)
    split = build_dataset([Path(c) for c in args.clips], args.limit, args.stride,
                          roll_aug=args.roll_aug)
    tr, te = stack(split["train"]), stack(split["test"])
    print(f"  train {tr['x'].shape}  pos {tr['y_now'].mean():.1%}")
    print(f"  test  {te['x'].shape}  pos {te['y_now'].mean():.1%}")
    print(f"  train clips {len(set(tr['clip']))}  test clips {len(set(te['clip']))}")

    net = DyadNet().to(device)

    if args.init_from:
        # Fine-tuning, not mixing. The scarce source (mocap, ~2.7k windows)
        # cannot outvote 113k NTU windows in a from-scratch run whatever the
        # sampling weights -- it just gets averaged away. Starting from the NTU
        # model means the encoder already carries the relational structure, and
        # the scarce data only has to move the decision boundary.
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        print(f"  initialised from {args.init_from}")
        # Normalisation statistics stay as fitted on the original corpus:
        # refitting them on a tiny, differently-distributed sample would shift
        # every feature under the pretrained weights.
    else:
        net.norm.fit(torch.from_numpy(tr["x"]))

    if args.freeze_encoder:
        for m_ in (net.proj, net.gru):
            for prm in m_.parameters():
                prm.requires_grad = False
        n_train = sum(p_.numel() for p_ in net.parameters() if p_.requires_grad)
        n_all = sum(p_.numel() for p_ in net.parameters())
        print(f"  encoder frozen: training {n_train}/{n_all} params")

    net = net.to(device)

    ds = TensorDataset(
        torch.from_numpy(tr["x"]),
        torch.from_numpy(tr["y_now"]),
        torch.from_numpy(tr["y_ant"]),
        torch.from_numpy(np.nan_to_num(tr["tto"], posinf=99.0)),
    )
    if args.balance_sources:
        # Weight each window by the inverse frequency of its source, so a
        # handful of mocap dyads carrying the only correct velocity ordering we
        # have are not swamped by 80k NTU clips that carry an inverted one.
        src = tr["source"]
        counts = {s_: int((src == s_).sum()) for s_ in set(src)}
        print("  source mix: " + "  ".join(f"{k} {v}" for k, v in sorted(counts.items())))

        # Not pure inverse frequency. With ~1.5k mocap windows against ~116k
        # NTU, equal sampling would make mocap half of every batch -- a ~40x
        # oversample of 23 compositions, which memorises them rather than
        # learning from them. A bounded share keeps the correct velocity
        # ordering present in every batch without letting it dominate.
        minor = min(counts, key=counts.get) if len(counts) > 1 else None
        if minor is None:
            w = np.ones(len(src), dtype=np.float64)
        else:
            share = float(np.clip(args.minor_share, 0.01, 0.9))
            per = {
                s_: (share if s_ == minor else (1.0 - share) / max(len(counts) - 1, 1)) / counts[s_]
                for s_ in counts
            }
            w = np.array([per[s_] for s_ in src], dtype=np.float64)
            print(f"  oversampling '{minor}' to {share:.0%} of each batch "
                  f"({counts[minor]} windows -> ~{share * len(src):.0f} draws/epoch)")
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.from_numpy(w), num_samples=len(w), replacement=True
        )
        dl = DataLoader(ds, batch_size=args.batch, sampler=sampler, drop_last=True)
    else:
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)

    pos_rate = float(tr["y_now"].mean())
    pos_weight = (1 - pos_rate) / max(pos_rate, 1e-6)
    opt = torch.optim.AdamW(
        [p_ for p_ in net.parameters() if p_.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(dl)
    )

    print(f"[2/3] training on {device}  (pos_weight {pos_weight:.2f})", flush=True)
    for ep in range(args.epochs):
        net.train()
        agg = {}
        for x, yn, ya, tto in dl:
            x = augment_swap(x.to(device))  # D1: symmetry by construction
            out_ = net(x)
            loss, parts = dyad_loss(
                out_, yn.to(device), ya.to(device), tto.to(device), pos_weight=pos_weight
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
        print(f"  epoch {ep+1}/{args.epochs}  " +
              "  ".join(f"{k} {v/len(dl):.4f}" for k, v in agg.items()), flush=True)

    print("[3/3] evaluating (cross-subject)...", flush=True)
    res = evaluate(net, te, device)
    torch.save({"model": net.state_dict(), "eval": res}, out / "dyadnet.pt")
    (out / "eval.json").write_text(json.dumps(res, indent=2))

    print(f"\n  AUC                 {res['auc']:.4f}")
    print(f"  recall @ FPR<=3%    {res['recall_at_fpr3']:.1%}  (thr {res['threshold']:.3f})")
    print("\n  hard-negative fire rate (clip-level, at that threshold):")
    for a, v in sorted(res["hard_negatives"].items(), key=lambda kv: -kv[1]["rate"]):
        flag = "  <-- G2 FAIL" if v["rate"] > 0.01 else ""
        print(f"    {a:<14} {v['fired']:>4}/{v['clips']:<5} {v['rate']:>7.2%}{flag}")


if __name__ == "__main__":
    main()
