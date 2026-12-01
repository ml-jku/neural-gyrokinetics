"""Fetch parts of the GyroSplat GKW dataset and re-evaluate its stored codes.

The dataset holds the 39 GKW snapshots of the paper and the stored code of every method at every size that was kept
(`index/codes.csv`). This module downloads only the parts you ask for, decodes each code with the dataset's own tool
(`tools/gkw_codes.py`), recomputes field PSNR, potential PSNR, heat-flux error and kappa with this repository's
backend and integrals (`neugk.gyrosplat.backends.gkw`, `neugk.physics`), and compares them with the paper's rows.

Examples, from the repository root:

    # one GyroSplat code of the main table, on the CPU
    python -m neugk.gyrosplat.eval.hf_dataset --method gyrosplat --group comparison --budget 302x --seed 0 \
        --snapshot iteration_13_t100

    # every PCA code of the sweep at 142x, on a GPU
    python -m neugk.gyrosplat.eval.hf_dataset --method pca --group rate_distortion --budget 142x --device cuda

    # list what a selection would download, without downloading the codes
    python -m neugk.gyrosplat.eval.hf_dataset --method zfp --list

    # a copy of the dataset that is already on disk
    python -m neugk.gyrosplat.eval.hf_dataset --local /path/to/dataset --method fourier --limit 3

Requirements: torch, numpy, huggingface_hub (for the download). Wavelet codes need pywavelets, ZFP codes zfpy, SZ3
codes pysz. The AE, VAE and VQ-VAE latents also download the decoder halves in `decoders/` and need the autoencoder
code of this repository (`neugk.pinc.autoencoders`).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time

from neugk.gyrosplat.datasets.gkw import HF_CACHE, HF_REPO

METRICS = ("psnr_f", "psnr_phi", "flux_rel_l1", "kappa_rel")
# How closely a decode on another machine is expected to repeat a stored row. On the machines the rows were checked on
# the agreement is tighter (see DETAILS.md of the dataset); other CPUs, GPUs and library versions move the last digits.
TOLERANCE = {"psnr_f": 1e-4, "psnr_phi": 1e-3, "flux_rel_l1": 2e-6}
KAPPA_TOLERANCE = 1e-5          # relative, times kappa_rel where that is above one


# ------------------------------------------------------------------------------------------- download
def fetch(patterns, cache: str) -> str:
    """Download the files that match `patterns` (glob patterns relative to the dataset root) into `cache`."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=HF_REPO, repo_type="dataset", allow_patterns=list(patterns), local_dir=cache)


def snapshot_patterns(snapshot: str):
    trajectory, step = snapshot.rsplit("_t", 1)
    base = f"snapshots/{trajectory}_ifft_realpotens"
    return [f"{base}/metadata.npz", f"{base}/metadata.json", f"{base}/data/timestep_{int(step):05d}.bin"]


def needs_decoder(entry):
    return entry["format"] in ("latent", "latent_indices")


# ------------------------------------------------------------------------------------------- selection
def read_index(root: str):
    with open(os.path.join(root, "index", "codes.csv"), newline="") as fh:
        codes = list(csv.DictReader(fh))
    own = {}
    path = os.path.join(root, "index", "own_rows.csv")
    if os.path.exists(path):
        with open(path, newline="") as fh:
            own = {r["file"]: r for r in csv.DictReader(fh)}
    return codes, own


def select(codes, args):
    out = []
    for c in codes:
        if args.method and c["method"] != args.method:
            continue
        if args.group and c["group"] != args.group:
            continue
        if args.budget and c["budget"] != args.budget and f"/{args.budget}/" not in c["file"]:
            continue
        if args.seed is not None and c["seed"] != str(args.seed):
            continue
        if args.snapshot and c["snapshot"] != args.snapshot:
            continue
        if args.origin and c["origin"] != args.origin:
            continue
        if args.file and c["file"] != args.file:
            continue
        out.append(c)
    return out[: args.limit] if args.limit else out


# ------------------------------------------------------------------------------------------- paper rows
_ROWS = {}


def _rows(root: str, rel: str):
    if rel not in _ROWS:
        with open(os.path.join(root, rel)) as fh:
            _ROWS[rel] = [json.loads(line) for line in fh if line.strip()]
    return _ROWS[rel]


def _one(rows, **key):
    hit = [r for r in rows if all(r.get(k) == v for k, v in key.items())]
    return hit[0] if len(hit) == 1 else None


def paper_row(root: str, entry: dict, own: dict):
    """(reference row, paper row or None, label). A file with its own row is compared with that row, and the paper
    row is shown beside it. Every other file is compared with the paper row of the first row file that lists it."""
    parts = entry["file"].split("/")
    snap = entry["snapshot"]
    if entry["file"] in own:
        o = own[entry["file"]]
        return ({m: float(o[f"{m}_this_file"]) for m in METRICS},
                {m: float(o[f"{m}_paper"]) for m in METRICS}, "own row")
    budget = int(entry["budget"][:-1]) if entry["budget"].endswith("x") else None
    seed = int(entry["seed"]) if entry["seed"] != "" else None
    method = entry["method"]
    for rel in entry["rows"].split():
        rows = _rows(root, rel)
        name = os.path.basename(rel)
        r = None
        if name == "seeds.jsonl":
            r = _one(rows, method=method, tier=budget, seed=seed if seed is not None else 0, snapshot=snap)
        elif name == "byte_matched.jsonl":
            r = _one(rows, method=method, tier=budget, snapshot=snap)
        elif name == "rate_distortion.jsonl":
            r = _one(rows, method=method, budget=budget, seed=seed if seed is not None else 0, snapshot=snap)
        elif name == "latent_refinement.jsonl":
            if entry["group"] == "latent_refinement":
                steps, stage = parts[3].split("_", 1)
                r = _one(rows, model=method, snapshot=snap, adam_steps=int(steps[len("adam"):]), stage=stage)
            else:
                r = _one(rows, model=method, snapshot=snap, adam_steps=400, stage="initial")
        elif name == "heldout_modes.jsonl":
            r = _one(rows, fitted=method.split("_")[0], snapshot=snap)
        elif name == "gkw_rows.jsonl":
            if entry["group"] == "ablation":
                r = _one(rows, snapshot=snap, tier=budget, recipe=method, method=None, stage=None)
            else:
                r = _one(rows, snapshot=snap, tier=budget, method=method, stage=None)
        if r is not None:
            return {m: r[m] for m in METRICS}, None, os.path.relpath(rel, "results")
    return None, None, "no paper row found"


def agrees(new, ref):
    ok = True
    for m in METRICS:
        d = abs(new[m] - ref[m])
        tol = TOLERANCE.get(m)
        if m == "kappa_rel":
            d, tol = d / abs(ref[m]), KAPPA_TOLERANCE * max(1.0, abs(ref[m]))
        ok = ok and d <= tol
    return ok


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m neugk.gyrosplat dataset", description=__doc__.split("\n\n")[0])
    ap.add_argument("--local", help="dataset root already on disk (no download)")
    ap.add_argument("--cache", default=os.path.expanduser(HF_CACHE), help="download directory")
    ap.add_argument("--method", help="code family, a folder name of codes/ (gyrosplat, fourier, pca, ...)")
    ap.add_argument("--group", help="comparison, rate_distortion, single_fits, latent_refinement, ablation, heldout_modes")
    ap.add_argument("--budget", help="nominal compression ratio, e.g. 302x")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--snapshot", help="e.g. iteration_13_t100")
    ap.add_argument("--origin", help="archived, regenerated, or 'regenerated, own row'")
    ap.add_argument("--file", help="one file, as listed in index/codes.csv")
    ap.add_argument("--limit", type=int, default=0, help="at most this many codes (0: all that match)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--list", action="store_true", help="only list the selected files and the bytes to download")
    ap.add_argument("--out", help="write one JSON line per code to this file")
    args = ap.parse_args(argv)

    root = args.local or fetch(["index/*", "tools/*", "results/**", "README.md"], args.cache)
    codes, own = read_index(root)
    chosen = select(codes, args)
    if not chosen:
        print("no code matches the selection")
        return 1
    snaps = sorted({c["snapshot"] for c in chosen})
    print(f"{len(chosen)} codes on {len(snaps)} snapshots, {sum(int(c['bytes']) for c in chosen):,} bytes of codes "
          f"plus {len(snaps) * 89_128_960:,} bytes of snapshots at most")
    if args.list:
        for c in chosen:
            print(" ", c["file"], c["origin"])
        return 0
    if not args.local:
        patterns = [c["file"] for c in chosen] + [p for s in snaps for p in snapshot_patterns(s)]
        for model in sorted({c["method"] for c in chosen if needs_decoder(c)}):
            patterns.append(f"decoders/{model}/*")
        fetch(patterns, args.cache)

    spec = importlib.util.spec_from_file_location("gkw_codes", os.path.join(root, "tools", "gkw_codes.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    out = open(args.out, "a") if args.out else None
    header = f"{'file':64s} {'reference':34s} {'PSNR_f ref/new':>19s} {'PSNR_phi ref/new':>19s} " \
             f"{'flux ref/new':>21s} {'kappa ref/new':>17s}  agrees"
    print(header)
    n_ok = n_ref = 0
    for c in chosen:
        t0 = time.time()
        row = tool.score(os.path.join(root, c["file"]), root=root, device=args.device, snapshot=c["snapshot"])
        new = {m: float(row[m]) for m in METRICS}
        ref, paper, label = paper_row(root, c, own)
        sec = time.time() - t0
        if ref is None:
            print(f"{c['file'][-64:]:64s} {label:34s} " + "  ".join(f"{new[m]:.6g}" for m in METRICS))
        else:
            ok = agrees(new, ref)
            n_ok += ok
            n_ref += 1
            print(f"{c['file'][-64:]:64s} {label:34s} {ref['psnr_f']:9.4f}/{new['psnr_f']:9.4f} "
                  f"{ref['psnr_phi']:9.4f}/{new['psnr_phi']:9.4f} {ref['flux_rel_l1']:10.3e}/{new['flux_rel_l1']:10.3e} "
                  f"{ref['kappa_rel']:8.4f}/{new['kappa_rel']:8.4f}  {'yes' if ok else 'NO'}")
            if paper is not None:
                print(f"{'':64s} {'paper row':34s} {paper['psnr_f']:9.4f}{'':10s} {paper['psnr_phi']:9.4f}{'':10s} "
                      f"{paper['flux_rel_l1']:10.3e}{'':11s} {paper['kappa_rel']:8.4f}")
        print(f"{'':64s} {sec:.1f} s", flush=True)
        if out:
            out.write(json.dumps({"file": c["file"], "reference": label, "reference_row": ref, "paper_row": paper,
                                  "recomputed": new, "seconds": sec}) + "\n")
    if out:
        out.close()
    print(f"{n_ok} of {n_ref} codes agree with their reference row (field PSNR within {TOLERANCE['psnr_f']:g} dB, "
          f"potential PSNR within {TOLERANCE['psnr_phi']:g} dB, flux error within {TOLERANCE['flux_rel_l1']:g}, "
          f"kappa within {KAPPA_TOLERANCE:g} relative, times kappa_rel above one)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
