#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluation metrics."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font

try:
    from skimage.metrics import structural_similarity as _ssim
except Exception:
    _ssim = None

DEFAULT_THRESHOLDS = (0.2, 0.5, 2.0, 5.0)


def flatten_field(a):
    a = np.asarray(a)
    if a.ndim == 5:
        return a[:, 0, 0]
    if a.ndim == 4:
        return a[:, 0]
    if a.ndim == 3:
        return a
    raise ValueError(f"Unsupported field shape: {a.shape}")


def _safe_ratio(num, den):
    return float(num / den) if den > 0 else float("nan")


def confusion(truth, pred, threshold):
    t = np.asarray(truth) >= float(threshold)
    p = np.asarray(pred) >= float(threshold)
    tp = int(np.logical_and(t, p).sum())
    fp = int(np.logical_and(~t, p).sum())
    fn = int(np.logical_and(t, ~p).sum())
    tn = int(np.logical_and(~t, ~p).sum())
    return tp, fp, fn, tn


def categorical_scores(tp, fp, fn, tn):
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * tp, 2 * tp + fp + fn)
    csi = _safe_ratio(tp, tp + fp + fn)
    far = _safe_ratio(fp, tp + fp)
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss_manuscript = _safe_ratio(tp * tn - fp * fn, den)
    hss_standard = _safe_ratio(2 * (tp * tn - fp * fn), den)
    return {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "CSI": csi,
        "FAR": far,
        "HSS": hss_manuscript,
        "HSS_standard": hss_standard,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }


def evaluate_arrays(pred, truth, model="MSPformer", thresholds=DEFAULT_THRESHOLDS, compute_ssim=True):
    pred = flatten_field(pred).astype(np.float32)
    truth = flatten_field(truth).astype(np.float32)
    if pred.shape != truth.shape:
        raise ValueError(f"Prediction/truth shape mismatch: {pred.shape} vs {truth.shape}")

    diff = pred.astype(np.float64) - truth.astype(np.float64)
    mse = float(np.mean(diff * diff))
    global_row = {
        "Model": model,
        "MSE": mse,
        "MAE": float(np.mean(np.abs(diff))),
        "RMSE": float(math.sqrt(mse)),
    }
    if compute_ssim and _ssim is not None:
        data_range = max(float(np.max(truth) - np.min(truth)), 1e-6)
        global_row["SSIM"] = float(np.mean([
            _ssim(truth[i], pred[i], data_range=data_range) for i in range(len(truth))
        ]))

    rows = []
    for threshold in thresholds:
        tp, fp, fn, tn = confusion(truth, pred, threshold)
        rows.append({
            "Threshold_mm_h": float(threshold),
            "Model": model,
            **categorical_scores(tp, fp, fn, tn),
        })
    return global_row, rows


def threshold_label(v):
    v = float(v)
    if v.is_integer():
        return f"≥{int(v)} mm/h"
    return f"≥{v:g} mm/h"


def _model_sort_key(name, model_order=None):
    if model_order:
        order = {m: i for i, m in enumerate(model_order)}
        return order.get(name, len(order) + 100)
    return 10**6 if name == "MSPformer" else 0


def write_evaluation_outputs(
    global_rows,
    threshold_rows,
    out_dir,
    model_order: Sequence[str] | None = None,
    xlsx_name="evaluation_tables.xlsx",
):
    """Write detailed CSV files and a grouped XLSX table.

    The CSV keeps TP/FP/FN/TN. The XLSX uses the manuscript-style columns:
    Recall, F1, CSI, FAR, HSS, and HSS_standard.
    Undefined rates are stored as NaN and displayed as NA in Excel.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    gdf = pd.DataFrame(global_rows)
    tdf = pd.DataFrame(threshold_rows)

    if not gdf.empty:
        gdf = gdf.sort_values("Model", key=lambda s: s.map(lambda x: _model_sort_key(x, model_order)))
    if not tdf.empty:
        tdf = tdf.copy()
        tdf["_order"] = tdf["Model"].map(lambda x: _model_sort_key(x, model_order))
        tdf = tdf.sort_values(["Threshold_mm_h", "_order"]).drop(columns="_order")

    gdf.to_csv(out / "global_metrics.csv", index=False)
    tdf.to_csv(out / "threshold_metrics_detailed.csv", index=False)

    display_rows = []
    thresholds = list(dict.fromkeys(tdf["Threshold_mm_h"].tolist())) if not tdf.empty else []
    for ti, thr in enumerate(thresholds):
        group = tdf[tdf["Threshold_mm_h"] == thr]
        for ri, (_, r) in enumerate(group.iterrows()):
            display_rows.append({
                "Threshold": threshold_label(thr) if ri == 0 else "",
                "Model": r["Model"],
                "Recall↑": r["Recall"],
                "F1↑": r["F1"],
                "CSI↑": r["CSI"],
                "FAR↓": r["FAR"],
                "HSS↑": r["HSS"],
                "HSS_standard↑": r["HSS_standard"],
            })
        if ti != len(thresholds) - 1:
            display_rows.append({k: "" for k in [
                "Threshold", "Model", "Recall↑", "F1↑", "CSI↑", "FAR↓", "HSS↑", "HSS_standard↑"
            ]})
    ddf = pd.DataFrame(display_rows)

    xlsx = out / xlsx_name
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        gdf.to_excel(writer, sheet_name="Global", index=False, na_rep="NA")
        ddf.to_excel(writer, sheet_name="Thresholds", index=False, na_rep="NA")
        tdf.to_excel(writer, sheet_name="Detailed", index=False, na_rep="NA")

    wb = load_workbook(xlsx)
    ws = wb["Thresholds"]
    headers = {cell.value: cell.column for cell in ws[1]}
    metric_headers = ["Recall↑", "F1↑", "CSI↑", "FAR↓", "HSS↑", "HSS_standard↑"]

    # Identify threshold groups by the displayed threshold labels.
    start_rows = []
    for row in range(2, ws.max_row + 1):
        val = ws.cell(row=row, column=headers["Threshold"]).value
        if isinstance(val, str) and val.startswith("≥"):
            start_rows.append(row)
    start_rows.append(ws.max_row + 2)

    for gi in range(len(start_rows) - 1):
        start = start_rows[gi]
        stop = start_rows[gi + 1] - 1
        data_rows = [r for r in range(start, stop + 1) if ws.cell(r, headers["Model"]).value]
        if not data_rows:
            continue
        for h in metric_headers:
            col = headers[h]
            vals = [(r, ws.cell(r, col).value) for r in data_rows]
            vals = [(r, float(v)) for r, v in vals if isinstance(v, (int, float)) and np.isfinite(v)]
            if not vals:
                continue
            best = min(v for _, v in vals) if h == "FAR↓" else max(v for _, v in vals)
            for r, v in vals:
                if abs(v - best) <= 1e-12:
                    ws.cell(r, col).font = Font(bold=True)
            for r, _ in vals:
                ws.cell(r, col).number_format = "0.0000"

    for sheet in wb.worksheets:
        sheet.freeze_panes = "A2"
        for col_cells in sheet.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells)
            sheet.column_dimensions[col_cells[0].column_letter].width = min(max(width + 2, 10), 24)
    wb.save(xlsx)
    return xlsx
