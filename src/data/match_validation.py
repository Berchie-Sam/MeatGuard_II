"""Validation of the specimen matching (revision R3).

Subcommands:
  distributions  Inlier counts of geometrically verified nearest-neighbour pairs in the same class (candidates that can
                 be the same piece of meat) and in the other class (a negative control: a fresh and a spoiled photograph
                 cannot show the same piece). Uses neighbours.csv from src.data.specimen_check, in which every query
                 image is verified against its top-k DINOv2 neighbours in both pools. Also reports the DINOv2 cosine of
                 both pools, to show that global similarity alone does not separate them, and the inliers of the
                 candidate edges (edges.csv) that built the specimen groups.

  ungated        What the candidate gate misses. For --queries random query images (half per class), the --top same-class
                 images from other capture sessions (by DINOv2 cosine) are all verified, instead of only the top 6 at
                 cosine >= 0.7. Reports the share of verified matches (>= 15/20/30 inliers) that lie outside the gate,
                 and among those the share already in the same specimen group (harmless) or in another group, and
                 crossing the train/held-out boundary (missed leakage). Resumable (rows are appended per query).
  recall         Recall of the matching on synthetic re-photographs of --n images: each crop is flipped, rotated
                 (+-30 deg), cropped (60-90 % of the side), colour-jittered, rescaled (0.5-1.0) and saved as JPEG (q 70),
                 then verified against its original. Reports the share with >= 15/20/30 inliers, overall and by
                 transform strength; with --gate also whether the original is among the synthetic image's 6 nearest
                 same-class DINOv2 neighbours at cosine >= 0.7 (needs torch and the DINOv2 weights).

Usage:
    python -m src.data.match_validation distributions --check runs/specimen_check --out runs_specimen/R1/match_validation
    python -m src.data.match_validation ungated --data <crops> --check runs/specimen_check --out runs_specimen/R1/match_validation
    python -m src.data.match_validation recall --data <crops> --check runs/specimen_check --gate --out runs_specimen/R1/match_validation
Writes inlier_distributions.{csv,json} and inlier_distributions.{pdf,tiff,png}; ungated_pairs.csv and
ungated_summary.json; recall_pairs.csv and recall_summary.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

THRESHOLDS = (10, 15, 20, 30, 50)


def pool_stats(df):
    rows = []
    for pool, g in df.groupby("pool"):
        inl = g["inliers"].to_numpy()
        row = {"pool": pool, "n_pairs": len(g), "n_query_images": g["query"].nunique(), "max_inliers": int(inl.max()),
               "median_inliers": float(np.median(inl)), "p99_inliers": float(np.percentile(inl, 99)),
               "median_cosine": float(g["cosine"].median()), "share_cosine_ge_0.7": float((g["cosine"] >= 0.7).mean())}
        for t in THRESHOLDS:
            row[f"pairs_ge_{t}"] = int((inl >= t).sum())
            row[f"share_ge_{t}"] = float((inl >= t).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def figure(df, path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    fig, (a, b) = style.figure("double", height_mm=62, ncols=2)
    colours = {"same_class": style.OKABE_ITO["vermillion"], "other_class": style.OKABE_ITO["blue"]}
    labels = {"same_class": "Same class", "other_class": "Other class (control)"}
    t_grid = np.arange(1, int(df["inliers"].max()) + 2)
    for pool in ("same_class", "other_class"):
        v = np.sort(df.loc[df["pool"] == pool, "inliers"].to_numpy())
        surv = 1 - np.searchsorted(v, t_grid, side="left") / len(v)        # share of pairs with >= t inliers
        keep = surv > 0
        a.step(t_grid[keep], surv[keep], where="post", lw=1.3, color=colours[pool], label=labels[pool])
        c = df.loc[df["pool"] == pool, "cosine"].to_numpy()
        b.hist(c, bins=np.linspace(0.3, 1.0, 36), histtype="step", lw=1.3, color=colours[pool], label=labels[pool])
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylim(1 / len(df) * 0.8, 1.3)
    for t, ls in ((15, ":"), (20, "--"), (30, "-")):
        a.axvline(t, color="k", lw=0.7, ls=ls)
        a.text(t * 1.04, 0.03, str(t), ha="left", va="bottom", fontsize=7)
    a.set_xlabel("Inlier threshold t (AKAZE + RANSAC)")
    a.set_ylabel("Share of pairs with ≥ t inliers")
    a.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    b.axvline(0.7, color="k", lw=0.7, ls="--")
    b.set_xlabel("DINOv2 cosine similarity")
    b.set_ylabel("Verified neighbour pairs")
    style.panel_labels([a, b])
    return style.save(fig, path)


def distributions(args):
    check = Path(args.check)
    n = pd.read_csv(check / "neighbours.csv")
    stats = pool_stats(n)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / "inlier_distributions.csv", index=False)
    summary = {"pools": stats.to_dict(orient="records"), "pairs_by_direction": n.groupby(["pair", "pool"]).size().to_dict()}
    e_path = check / "edges.csv"
    if e_path.exists():
        e = pd.read_csv(e_path)
        summary["edges"] = {"n_candidate_edges": len(e), "linked": int(e["linked"].sum()),
                            "min_inliers_linked": int(e.loc[e["linked"], "inliers"].min()),
                            "median_inliers_linked": float(e.loc[e["linked"], "inliers"].median()),
                            "unlinked_with_15_19_inliers": int(((~e["linked"]) & e["inliers"].between(15, 19)).sum())}
    summary["pairs_by_direction"] = {f"{k[0]}|{k[1]}": int(v) for k, v in summary["pairs_by_direction"].items()}
    if not args.no_figure:
        summary["figure"] = [Path(p).name for p in figure(n, out / "inlier_distributions")]
    (out / "inlier_distributions.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 220)
    print(stats.round(4).T.to_string())
    print(json.dumps(summary.get("edges", {}), indent=1))
    return summary


# --------------------------------------------------------------------------------------------- ungated
def load_check(check):
    """specimens.csv and the DINOv2 embeddings of src.data.specimen_check, in the same row order."""
    check = Path(check)
    spec = pd.read_csv(check / "specimens.csv")
    npz = np.load(check / "embeddings.npz")
    emb, emb_flip = npz["emb"].astype(np.float32), npz["emb_flip"].astype(np.float32)
    if len(emb) != len(spec):
        raise ValueError(f"{len(emb)} embeddings for {len(spec)} images: specimens.csv and embeddings.npz differ")
    return spec, emb, emb_flip


def gate_pairs(spec, emb, emb_flip, k=6, min_cos=0.7):
    """The candidate pairs of src.data.specimen_groups (same class, other capture session, k nearest, cosine >= min_cos)
    as a set of (i, j) with i < j."""
    from src.data.specimen_groups import candidates
    table = spec.rename(columns={"session": "group"}).rename(columns={"capture_session": "session"})
    c = candidates(table, emb, emb_flip, k, min_cos)
    return set(zip(c["i"].astype(int), c["j"].astype(int)))


def sample_queries(spec, n, seed):
    rng = np.random.default_rng(seed)
    per = {c: n // 2 + (n % 2 if i == 0 else 0) for i, c in enumerate(sorted(spec["class"].unique()))}
    return np.sort(np.concatenate([rng.choice(spec.index[spec["class"] == c].to_numpy(), m, replace=False)
                                   for c, m in per.items()]))


def top_other_session(spec, emb, emb_flip, q, top):
    """The `top` same-class images from other capture sessions with the highest cosine (best orientation)."""
    pool = spec.index[(spec["class"] == spec.at[q, "class"]) &
                      (spec["capture_session"] != spec.at[q, "capture_session"])].to_numpy()
    sim = np.maximum(emb[pool] @ emb[q], emb[pool] @ emb_flip[q])
    order = np.argsort(-sim)[:top]
    return pool[order], sim[order]


def summarise_ungated(pairs, thresholds=(15, 20, 30)):
    held_out = pairs["query_split"].ne(pairs["match_split"]) & (pairs[["query_split", "match_split"]] == "train").any(axis=1)
    out = {"n_queries": int(pairs["query"].nunique()), "n_pairs": int(len(pairs)),
           "pairs_in_gate": int(pairs["in_gate"].sum())}
    for t in thresholds:
        m = pairs["inliers"] >= t
        outside = m & ~pairs["in_gate"]
        missed = outside & ~pairs["same_group"]
        out[f"ge{t}"] = {"matches": int(m.sum()), "outside_gate": int(outside.sum()),
                         "share_outside_gate": float(outside.sum() / m.sum()) if m.sum() else float("nan"),
                         "outside_gate_same_group": int((outside & pairs["same_group"]).sum()),
                         "outside_gate_other_group": int(missed.sum()),
                         "other_group_train_vs_heldout": int((missed & held_out).sum()),
                         "queries_with_missed_train_heldout_match": int(pairs.loc[missed & held_out, "query"].nunique())}
    return out


def ungated(args):
    from src.data.specimen_check import Verifier
    spec, emb, emb_flip = load_check(args.check)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("candidate gate ...", flush=True)
    gate = gate_pairs(spec, emb, emb_flip, args.k, args.min_cos)
    queries = sample_queries(spec, args.queries, args.seed)
    path = out / "ungated_pairs.csv"
    done = set(pd.read_csv(path)["query"]) if path.exists() and not args.restart else set()
    if args.restart and path.exists():
        path.unlink()
    verifier = Verifier(Path(args.data), max_cache=args.cache)
    for n, q in enumerate(queries):
        if spec.at[q, "path"] in done:
            continue
        idx, cos = top_other_session(spec, emb, emb_flip, q, args.top)
        rows = []
        for rank, (j, c) in enumerate(zip(idx, cos)):
            inl, flipped = verifier.best(spec.at[q, "path"], spec.at[j, "path"])
            rows.append({"query": spec.at[q, "path"], "match": spec.at[j, "path"], "rank": rank, "cosine": round(float(c), 4),
                         "inliers": int(inl), "flipped": bool(flipped), "in_gate": (min(q, j), max(q, j)) in gate,
                         "same_group": bool(spec.at[q, "session"] == spec.at[j, "session"]),
                         "query_split": spec.at[q, "split"], "match_split": spec.at[j, "split"]})
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(queries)} queries", flush=True)
    pairs = pd.read_csv(path)
    summary = {"settings": {"queries": args.queries, "top": args.top, "gate_k": args.k, "gate_min_cos": args.min_cos,
                            "seed": args.seed}, **summarise_ungated(pairs)}
    (out / "ungated_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))
    return summary


# --------------------------------------------------------------------------------------------- recall
def synthetic_view(img, rng):
    """A random re-photograph of a crop and its parameters: flip, rotation, crop, colour jitter, rescale."""
    from PIL import Image, ImageEnhance
    p = {"flip": bool(rng.random() < 0.5), "rotation": float(rng.uniform(-30, 30)), "crop": float(rng.uniform(0.6, 0.9)),
         "scale": float(rng.uniform(0.5, 1.0)), "brightness": float(rng.uniform(0.8, 1.2)),
         "contrast": float(rng.uniform(0.8, 1.2)), "saturation": float(rng.uniform(0.8, 1.2))}
    if p["flip"]:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.rotate(p["rotation"], resample=Image.BILINEAR, fillcolor=(124, 116, 104))
    w, h = img.size
    cw, ch = int(w * p["crop"]), int(h * p["crop"])
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
    img = ImageEnhance.Brightness(img).enhance(p["brightness"])
    img = ImageEnhance.Contrast(img).enhance(p["contrast"])
    img = ImageEnhance.Color(img).enhance(p["saturation"])
    img = img.resize((max(8, int(w * p["scale"])), max(8, int(h * p["scale"]))), Image.BILINEAR)
    return img, p


def summarise_recall(pairs, thresholds=(15, 20, 30)):
    out = {"n": int(len(pairs))}
    for t in thresholds:
        out[f"recall_ge{t}"] = float((pairs["inliers"] >= t).mean())
    strata = {"scale<0.7": pairs["scale"] < 0.7, "crop<0.7": pairs["crop"] < 0.7,
              "|rotation|>15": pairs["rotation"].abs() > 15, "flipped": pairs["flip"].astype(bool)}
    out["by_stratum"] = {k: {"n": int(m.sum()), "recall_ge20": float((pairs.loc[m, "inliers"] >= 20).mean())
                             if m.any() else float("nan")} for k, m in strata.items()}
    if "gate" in pairs:
        out["gate_recall"] = float(pairs["gate"].mean())
        out["gate_and_ge20"] = float((pairs["gate"] & (pairs["inliers"] >= 20)).mean())
        out["median_cosine_to_original"] = float(pairs["cosine"].median())
    return out


def recall(args):
    from PIL import Image
    from src.data.specimen_check import Verifier
    spec, emb, emb_flip = load_check(args.check)
    data = Path(args.data).resolve()
    out = Path(args.out)
    syn_dir = (out / "synthetic").resolve()
    rng = np.random.default_rng(args.seed)
    idx = sample_queries(spec, args.n, args.seed)
    verifier = Verifier(Path("."), max_cache=args.cache)            # absolute paths below
    rows = []
    for n, i in enumerate(idx):
        rel = spec.at[i, "path"]
        img, p = synthetic_view(Image.open(data / rel).convert("RGB"), rng)
        target = syn_dir / Path(rel).with_suffix(".jpg")
        target.parent.mkdir(parents=True, exist_ok=True)
        img.save(target, quality=70)
        inl, flipped = verifier.best(str(target), str(data / rel))
        rows.append({"index": int(i), "path": rel, "synthetic": str(target.relative_to(syn_dir)), "inliers": int(inl),
                     "matched_flipped": bool(flipped), **p})
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(idx)}", flush=True)
    pairs = pd.DataFrame(rows)
    if args.gate:
        import torch
        from src.data.specimen_check import embed, load_dinov2
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_dinov2().to(device).eval()
        e, ef = embed([syn_dir / s for s in pairs["synthetic"]], Path("."), model, device)
        gate, cosine = [], []
        for r, (i, rel) in enumerate(zip(pairs["index"], pairs["path"])):
            # the original among same-class images of *other* capture sessions (its burst frames are not
            # candidates in the real pipeline either)
            pool = spec.index[(spec["class"] == spec.at[i, "class"]) &
                              ((spec["capture_session"] != spec.at[i, "capture_session"]) | (spec.index == i))].to_numpy()
            sim = np.maximum(emb[pool] @ e[r], emb[pool] @ ef[r])
            rank = int((sim > sim[pool == i][0]).sum())
            c = float(sim[pool == i][0])
            gate.append(rank < args.k and c >= args.min_cos)
            cosine.append(c)
        pairs["gate"], pairs["cosine"] = gate, cosine
    pairs.to_csv(out / "recall_pairs.csv", index=False)
    summary = {"settings": {"n": args.n, "seed": args.seed, "jpeg_quality": 70, "gate": bool(args.gate),
                            "gate_k": args.k, "gate_min_cos": args.min_cos}, **summarise_recall(pairs)}
    (out / "recall_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("distributions")
    d.add_argument("--check", default="runs/specimen_check")
    d.add_argument("--out", default="runs_specimen/R1/match_validation")
    d.add_argument("--no-figure", action="store_true")
    for name in ("ungated", "recall"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True, help="crops/ ImageFolder root")
        p.add_argument("--check", default="runs/specimen_check", help="specimens.csv and embeddings.npz")
        p.add_argument("--out", default="runs_specimen/R1/match_validation")
        p.add_argument("--k", type=int, default=6, help="gate: candidate neighbours per image")
        p.add_argument("--min-cos", type=float, default=0.7, help="gate: minimum cosine")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--cache", type=int, default=2000, help="AKAZE feature sets kept in memory")
    u = sub.choices["ungated"]
    u.add_argument("--queries", type=int, default=300)
    u.add_argument("--top", type=int, default=50)
    u.add_argument("--restart", action="store_true", help="discard ungated_pairs.csv and start over")
    r = sub.choices["recall"]
    r.add_argument("--n", type=int, default=300)
    r.add_argument("--gate", action="store_true", help="also test the DINOv2 gate (torch, DINOv2 weights)")
    args = ap.parse_args(argv)
    return {"distributions": distributions, "ungated": ungated, "recall": recall}[args.cmd](args)


if __name__ == "__main__":
    main()
