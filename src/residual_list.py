"""List the residual train matches of the held-out images of the specimen-level split (revision R1, comment 3).

The final residual check of specimen_groups reports only counts (residual_final.json / groups_report.json: 20 test and
11 validation images at >= 15 inliers). This script repeats the same-class part of that check with the same settings -
for every validation and test image, its k most similar training images of the same class by DINOv2 cosine (best of
both orientations), verified with AKAZE + RANSAC - and writes the best match of each image, so that the images can be
named and passed to src.residual_impact (--residual-list).

Usage (needs the crops; CPU is enough):
    python -m src.residual_list --data <crops> --check runs/specimen_check --out runs/specimen_check/residual_list.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd


def best_matches(spec, emb, emb_flip, verify, k=3, splits=("val", "test")):
    """Per held-out image: best inliers among its k nearest same-class training images, and that training image."""
    train = spec.index[spec["split"] == "train"].to_numpy()
    tcls = spec.loc[train, "class"].to_numpy()
    rows = []
    for name in splits:
        for cls in sorted(spec["class"].unique()):
            q = spec.index[(spec["split"] == name) & (spec["class"] == cls)].to_numpy()
            pool = train[tcls == cls]
            if len(q) == 0 or len(pool) == 0:
                continue
            sim = np.maximum(emb[q] @ emb[pool].T, emb_flip[q] @ emb[pool].T)
            top = np.argsort(-sim, axis=1)[:, :k]
            for r, i in enumerate(q):
                res = [(verify(spec.at[i, "path"], spec.at[pool[c], "path"]), pool[c]) for c in top[r]]
                inl, j = max(res, key=lambda t: t[0])
                rows.append({"split": name, "path": spec.at[i, "path"], "class": cls,
                             "best_train": spec.at[j, "path"], "inliers": int(inl)})
    return pd.DataFrame(rows)


def robust(verify, data_dir, retries=3, wait=2.0):
    """Wrap verify(a, b): retry unreadable files (Drive mounts drop reads) and score a pair -1 if one stays missing."""
    missing = set()

    def f(a, b):
        for attempt in range(retries + 1):
            try:
                return verify(a, b)
            except Exception:                               # cv2.error when imread returns None
                gone = [p for p in (a, b) if not (Path(data_dir) / p).is_file()]
                if gone or attempt == retries:
                    missing.update(p for p in (a, b) if not (Path(data_dir) / p).is_file())
                    return -1
                time.sleep(wait)
    f.missing = missing
    return f


def counts(df, thresholds=(15, 20, 30, 50)):
    return {s: {f"inliers>={t}": int((d["inliers"] >= t).sum()) for t in thresholds} for s, d in df.groupby("split")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="crops/ ImageFolder root")
    ap.add_argument("--check", default="runs/specimen_check", help="specimens.csv and embeddings.npz")
    ap.add_argument("--k", type=int, default=3, help="as --residual-k of specimen_groups")
    ap.add_argument("--cache", type=int, default=2000)
    ap.add_argument("--allow-missing", action="store_true", help="continue when crops are missing (not recommended)")
    ap.add_argument("--out", default=None, help="default: <check>/residual_list.csv")
    args = ap.parse_args(argv)
    from src.data.specimen_check import Verifier

    check = Path(args.check)
    spec = pd.read_csv(check / "specimens.csv").reset_index(drop=True)
    npz = np.load(check / "embeddings.npz")
    emb, emb_flip = npz["emb"].astype(np.float32), npz["emb_flip"].astype(np.float32)
    assert len(emb) == len(spec), "embeddings do not match specimens.csv"
    verifier = Verifier(Path(args.data), max_cache=args.cache)
    absent = [p for p in spec["path"] if not (Path(args.data) / p).is_file()]
    print(f"{len(spec)} images in specimens.csv, {len(absent)} not found under {args.data}", absent[:10])
    if absent and not args.allow_missing:
        raise SystemExit(f"{len(absent)} images of the split are missing under {args.data}: the crops folder is "
                         "incomplete. Use the complete copy (e.g. the notebook's full.zip) or pass --allow-missing.")
    verify = robust(lambda a, b: verifier.best(a, b)[0], args.data)
    df = best_matches(spec, emb, emb_flip, verify, args.k)
    failed = int((df["inliers"] < 0).sum())
    if failed:
        print(f"WARNING: {failed} held-out images had an unreadable best candidate; missing files:",
              sorted(verify.missing)[:20])
    out = Path(args.out) if args.out else check / "residual_list.csv"
    df.sort_values(["split", "inliers"], ascending=[True, False]).to_csv(out, index=False)
    print("same-class residual matches:", counts(df))
    print("expected from the final residual check: test >=15: 20, >=20: 0; val >=15: 11, >=20: 1")
    print(df[df["inliers"] >= 15].sort_values("inliers", ascending=False).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
