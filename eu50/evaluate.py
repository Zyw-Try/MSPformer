#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate MSPformer EU-50 predictions and write CSV/XLSX tables.

The detailed CSV includes TP, FP, FN, and TN. The XLSX groups rows by the four
paper thresholds and writes both HSS conventions. Undefined categorical rates
are written as NA. If multiple prediction entries are supplied through a JSON
registry, MSPformer is placed last and the best value in each threshold group
is bolded automatically.

Single-model example
--------------------
python eu50/evaluate.py \
  --pred ./outputs/eu50/MSPformer_preds_mm.npy \
  --truth ./outputs/eu50/MSPformer_trues_mm.npy \
  --out_dir ./outputs/eu50/evaluation

Registry example
----------------
python eu50/evaluate.py --registry ./configs/prediction_registry.json \
  --out_dir ./outputs/eu50/evaluation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics import DEFAULT_THRESHOLDS, evaluate_arrays, write_evaluation_outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred")
    p.add_argument("--truth")
    p.add_argument("--model", default="MSPformer")
    p.add_argument("--registry", help="JSON list under key 'models': name/pred/truth")
    p.add_argument("--out_dir", default="./outputs/eu50/evaluation")
    p.add_argument("--thresholds", default="0.2,0.5,2,5")
    args = p.parse_args()

    entries = []
    model_order = None
    if args.registry:
        obj = json.loads(Path(args.registry).read_text(encoding="utf-8"))
        entries = obj["models"]
        model_order = [e["name"] for e in entries if e["name"] != "MSPformer"] + ["MSPformer"]
    else:
        if not args.pred or not args.truth:
            p.error("Provide --pred and --truth, or --registry")
        entries = [{"name": args.model, "pred": args.pred, "truth": args.truth}]

    thresholds = [float(x) for x in args.thresholds.split(",")]
    global_rows, threshold_rows = [], []
    reference = None
    for e in entries:
        pred = np.load(e["pred"], mmap_mode="r")
        truth = np.load(e["truth"], mmap_mode="r")
        if reference is None:
            reference = np.asarray(truth)
        elif reference.shape != truth.shape or np.max(np.abs(reference - np.asarray(truth))) > 1e-4:
            raise RuntimeError(f"Truth mismatch for {e['name']}")
        g, t = evaluate_arrays(pred, truth, model=e["name"], thresholds=thresholds, compute_ssim=True)
        global_rows.append(g)
        threshold_rows.extend(t)

    xlsx = write_evaluation_outputs(global_rows, threshold_rows, args.out_dir, model_order=model_order)
    print(f"[DONE] {xlsx}")


if __name__ == "__main__":
    main()
