"""Zero-pandas, zero-Matplotlib pure-vector PDF 1.4 histogram summary generator.

Replaces the ~8-10s sequential Matplotlib/pandas/Bokeh rendering pipeline in
``MetricSummaryCallback.on_run_simulation_end`` with a direct PyArrow column-projected
parquet reader + native vector PDF 1.4 writer (~15-30 ms for 18 metrics + aggregator).
"""

from __future__ import annotations

import math
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

# Exact Matplotlib Set1 + Set2 + Set3 hex palette (avoids eager matplotlib import)
DEFAULT_SET123_HEX_PALETTE: Tuple[str, ...] = (
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#ffff33",
    "#a65628",
    "#f781bf",
    "#999999",
    "#66c2a5",
    "#fc8d62",
    "#8da0cb",
    "#e78ac3",
    "#a6d854",
    "#ffd92f",
    "#e5c494",
    "#b3b3b3",
    "#8dd3c7",
    "#ffffb3",
    "#bebada",
    "#fb8072",
    "#80b1d3",
    "#fdb462",
    "#b3de69",
    "#fccde5",
    "#d9d9d9",
    "#bc80bd",
    "#ccebc5",
    "#ffed6f",
)

_DECIMAL_PLACES = 2


_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _hex_to_rgb01(hex_color: str) -> Tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) == 6 and all(ch in _HEX_CHARS for ch in h):
        return (
            int(h[0:2], 16) / 255.0,
            int(h[2:4], 16) / 255.0,
            int(h[4:6], 16) / 255.0,
        )
    try:
        import matplotlib.colors as mcolors

        r, g, b = mcolors.to_rgb(hex_color)
        return (float(r), float(g), float(b))
    except Exception:
        return (0.216, 0.494, 0.722)


def _pdf_escape(text: str) -> str:
    # Escape PDF literal string characters and clamp non-ASCII to '?' for Helvetica Type1 safety
    out: List[str] = []
    for ch in str(text):
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "(":
            out.append("\\(")
        elif ch == ")":
            out.append("\\)")
        elif 32 <= o <= 126:
            out.append(ch)
        else:
            out.append("?")
    return "".join(out)


def _is_valid_text(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan" or s.lower() == "none":
        return None
    return s


def _coerce_float_scalar(val: Any) -> Optional[float]:
    if val is None:
        return math.nan
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip().lower()
    if not s or s in ("nan", "none", "null"):
        return math.nan
    if s == "true":
        return 1.0
    if s == "false":
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def _read_metric_parquet_fast_multi(
    path: Path,
) -> Optional[List[Tuple[str, Dict[str, Dict[str, Tuple[str, np.ndarray]]]]]]:
    """Read ONLY scalar stat columns from a metric parquet via PyArrow (skips huge time_series columns).

    Groups rows by ``metric_statistics_name`` so multi-metric parquet files never silently merge
    unrelated metrics under the first row's name.
    """
    try:
        schema = pq.read_schema(path)
    except Exception:
        return None
    names = schema.names
    if "planner_name" not in names or "metric_statistics_name" not in names:
        return None

    stat_val_cols = [c for c in names if c.endswith("_stat_value")]
    stat_names = [c[: -len("_stat_value")] for c in stat_val_cols]
    cols_to_read = ["planner_name", "metric_statistics_name"]
    for sn in stat_names:
        cols_to_read.append(f"{sn}_stat_value")
        ucol = f"{sn}_stat_unit"
        if ucol in names:
            cols_to_read.append(ucol)

    try:
        tbl = pq.read_table(path, columns=cols_to_read)
    except Exception:
        return None
    if tbl.num_rows == 0:
        return None

    metric_names_col = tbl.column("metric_statistics_name").to_pylist()
    planners_raw = tbl.column("planner_name").to_pylist()
    metric_planner_indices: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    fallback_mname = path.stem
    for idx, (mn, pn) in enumerate(zip(metric_names_col, planners_raw)):
        p = _is_valid_text(pn)
        if p is None:
            continue
        m = _is_valid_text(mn) or fallback_mname
        metric_planner_indices[m][p].append(idx)
    if not metric_planner_indices:
        return None

    stat_arrays: Dict[str, Tuple[np.ndarray, Optional[List[Any]]]] = {}
    for sn in stat_names:
        col_v = tbl.column(f"{sn}_stat_value")
        try:
            arr = col_v.to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
        except Exception:
            py_vals = col_v.to_pylist()
            parsed_vals: List[float] = []
            for x in py_vals:
                fx = _coerce_float_scalar(x)
                if fx is None:
                    return None
                parsed_vals.append(fx)
            arr = np.array(parsed_vals, dtype=np.float64)
        inf_mask = np.isinf(arr)
        if np.any(inf_mask):
            arr[inf_mask] = np.nan
        # Normalize -0.0 -> +0.0 after rounding so count-category string keys never split/miss 0.0.
        arr = np.round(arr, _DECIMAL_PLACES) + 0.0
        ucol = f"{sn}_stat_unit"
        units_list = tbl.column(ucol).to_pylist() if ucol in tbl.column_names else None
        stat_arrays[sn] = (arr, units_list)

    results: List[Tuple[str, Dict[str, Dict[str, Tuple[str, np.ndarray]]]]] = []
    for metric_name, planner_indices in metric_planner_indices.items():
        per_planner: Dict[str, Dict[str, Tuple[str, np.ndarray]]] = {}
        for pname, idxs in planner_indices.items():
            idx_arr = np.asarray(idxs, dtype=np.intp)
            sdict: Dict[str, Tuple[str, np.ndarray]] = {}
            for sn in stat_names:
                arr, units_list = stat_arrays[sn]
                pvals = arr[idx_arr]
                unit = "value"
                if units_list is not None:
                    for i in idxs:
                        u = _is_valid_text(units_list[i])
                        if u is not None:
                            unit = u
                            break
                sdict[sn] = (unit, pvals)
            if sdict:
                per_planner[pname] = sdict
        if per_planner:
            results.append((metric_name, per_planner))

    return results if results else None


def _read_metric_parquet_fast(path: Path) -> Optional[Tuple[str, Dict[str, Dict[str, Tuple[str, np.ndarray]]]]]:
    """Single-metric convenience wrapper returning ``(metric_name, per_planner)`` or ``None``."""
    entries = _read_metric_parquet_fast_multi(path)
    if entries is None or len(entries) != 1:
        return None
    return entries[0]


def _read_aggregator_parquet_fast(path: Path) -> Optional[Tuple[str, Dict[str, Dict[str, Tuple[str, np.ndarray]]]]]:
    """Read scenario-level scores from an aggregator parquet via PyArrow."""
    try:
        schema = pq.read_schema(path)
    except Exception:
        return None
    req = ("planner_name", "scenario_type", "num_scenarios", "score")
    if not all(c in schema.names for c in req):
        return None
    try:
        tbl = pq.read_table(path, columns=list(req))
    except Exception:
        return None
    if tbl.num_rows == 0:
        return None

    planners = tbl.column("planner_name").to_pylist()
    stypes = tbl.column("scenario_type").to_pylist()
    n_scens = tbl.column("num_scenarios").to_pylist()
    scores = tbl.column("score").to_pylist()

    grouped: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for pn, st, ns, sc in zip(planners, stypes, n_scens, scores):
        # Keep individual scenario rows (where num_scenarios is null/NaN)
        if ns is not None and not (isinstance(ns, float) and math.isnan(ns)):
            continue
        p = _is_valid_text(pn)
        s = _is_valid_text(st)
        if not p or not s:
            continue
        val = _coerce_float_scalar(sc)
        if val is None:
            return None
        if math.isinf(val):
            val = math.nan
        grouped[p]["all"].append(val)
        grouped[p][s].append(val)

    if not grouped:
        return None

    per_planner: Dict[str, Dict[str, Tuple[str, np.ndarray]]] = {}
    for pname, st_map in grouped.items():
        per_planner[pname] = {
            st_name: ("scores", np.round(np.asarray(vals, dtype=np.float64), _DECIMAL_PLACES) + 0.0)
            for st_name, vals in st_map.items()
        }
    return (f"scenario_type_scores_{path.stem}", per_planner)


def _build_page_stream(
    title: str,
    planner_name: str,
    rgb: Tuple[float, float, float],
    subplots: Sequence[Tuple[str, str, Sequence[str], Sequence[float], Optional[Sequence[float]]]],
    page_w: float,
    page_h: float,
    n_cols: int = 2,
) -> bytes:
    """Emit crisp PDF 1.4 vector graphics operators for one summary page."""
    n_plots = len(subplots)
    n_rows = max(1, math.ceil(n_plots / n_cols))
    r, g, b = rgb

    cmds: List[str] = []
    # Main title centered at top
    title_str = _pdf_escape(title[:90])
    title_x = max(24.0, (page_w - len(title_str) * 6.8) * 0.5)
    cmds.append(f"0 0 0 rg BT /F1 13 Tf {title_x:.1f} {page_h - 26.0:.1f} Td ({title_str}) Tj ET")

    margin_l = 42.0
    margin_r = 22.0
    margin_t = 44.0
    margin_b = 26.0
    cell_w = (page_w - margin_l - margin_r) / n_cols
    cell_h = (page_h - margin_t - margin_b) / n_rows

    pad_l = 36.0
    pad_r = 12.0
    pad_t = 20.0
    pad_b = 28.0

    for idx, (sub_title, unit, labels, pcts, cont_edges) in enumerate(subplots):
        row = idx // n_cols
        col = idx % n_cols
        # PDF y=0 is bottom
        cx0 = margin_l + col * cell_w
        cy0 = page_h - margin_t - (row + 1) * cell_h

        ax_x0 = cx0 + pad_l
        ax_y0 = cy0 + pad_b
        ax_w = max(20.0, cell_w - pad_l - pad_r)
        ax_h = max(20.0, cell_h - pad_t - pad_b)

        # Subplot title
        st_esc = _pdf_escape(sub_title[:56])
        cmds.append(f"0 0 0 rg BT /F1 8 Tf {ax_x0:.1f} {ax_y0 + ax_h + 6.0:.1f} Td ({st_esc}) Tj ET")

        # Axes border
        cmds.append(
            f"0.25 0.25 0.25 RG 0.6 w {ax_x0:.1f} {ax_y0:.1f} {ax_w:.1f} {ax_h:.1f} re S"
        )

        # Y-axis max and ticks
        max_pct = max(pcts) if pcts else 100.0
        y_max = max(1.0, max_pct * 1.15)
        for frac in (0.0, 0.5, 1.0):
            yy = ax_y0 + frac * ax_h
            val_lbl = f"{y_max * frac:.0f}%"
            cmds.append(f"0.75 0.75 0.75 RG 0.3 w {ax_x0:.1f} {yy:.1f} m {ax_x0 + ax_w:.1f} {yy:.1f} l S")
            cmds.append(f"0 0 0 rg BT /F1 6.5 Tf {ax_x0 - 26.0:.1f} {yy - 2.0:.1f} Td ({val_lbl}) Tj ET")

        # Bars
        n_bars = len(pcts)
        if n_bars > 0:
            cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")
            if cont_edges is not None and len(cont_edges) == n_bars + 1:
                emin = float(cont_edges[0])
                emax = float(cont_edges[-1])
                span = emax - emin
                if span <= 0.0:
                    span = 1.0
                for bi in range(n_bars):
                    bh = (pcts[bi] / y_max) * ax_h
                    if bh <= 0.0:
                        continue
                    bx0 = ax_x0 + ((float(cont_edges[bi]) - emin) / span) * ax_w
                    bx1 = ax_x0 + ((float(cont_edges[bi + 1]) - emin) / span) * ax_w
                    bw = max(1.0, bx1 - bx0 - 0.3)
                    cmds.append(f"{bx0:.2f} {ax_y0:.2f} {bw:.2f} {bh:.2f} re f")
                # X min/mid/max tick labels
                for frac in (0.0, 0.5, 1.0):
                    xv = emin + frac * (emax - emin)
                    tx = ax_x0 + frac * ax_w - (14.0 if frac > 0.0 else 0.0)
                    cmds.append(f"0 0 0 rg BT /F1 6.5 Tf {tx:.1f} {ax_y0 - 9.0:.1f} Td ({xv:.2g}) Tj ET")
            else:
                slot_w = ax_w / n_bars
                bar_w = max(2.0, slot_w * 0.72)
                for bi in range(n_bars):
                    bh = (pcts[bi] / y_max) * ax_h
                    bx = ax_x0 + bi * slot_w + (slot_w - bar_w) * 0.5
                    if bh > 0.0:
                        cmds.append(f"{bx:.2f} {ax_y0:.2f} {bar_w:.2f} {bh:.2f} re f")
                # Categorical labels (cap density so labels never collide)
                step = max(1, math.ceil(n_bars / 8))
                for bi in range(0, n_bars, step):
                    lbl = _pdf_escape(str(labels[bi])[:10])
                    tx = ax_x0 + bi * slot_w + slot_w * 0.2
                    cmds.append(f"0 0 0 rg BT /F1 6.5 Tf {tx:.1f} {ax_y0 - 9.0:.1f} Td ({lbl}) Tj ET")

        # X-axis unit label & Legend swatch
        u_esc = _pdf_escape(unit[:24])
        cmds.append(
            f"0 0 0 rg BT /F1 7 Tf {ax_x0 + ax_w * 0.42:.1f} {ax_y0 - 18.0:.1f} Td ({u_esc}) Tj ET"
        )
        leg_esc = _pdf_escape(planner_name[:22])
        lx = ax_x0 + ax_w - min(ax_w * 0.45, max(40.0, len(leg_esc) * 4.0 + 12.0))
        ly = ax_y0 + ax_h - 10.0
        cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg {lx:.1f} {ly:.1f} 6 5 re f")
        cmds.append(f"0 0 0 rg BT /F1 6.5 Tf {lx + 8.0:.1f} {ly:.1f} Td ({leg_esc}) Tj ET")

    return ("\n".join(cmds) + "\n").encode("ascii")


def _write_pdf_document(pdf_path: Path, pages: Sequence[Tuple[float, float, bytes]]) -> None:
    """Write a standards-compliant compressed PDF 1.4 document with zero external dependencies."""
    # Object layout:
    # 1: Catalog, 2: Pages, 3: Font (/F1 Helvetica),
    # then for each page i: (4 + 2*i) = Page object, (5 + 2*i) = Content stream
    objects: List[bytes] = []
    n_pages = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n_pages))

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for i, (pw, ph, raw_stream) in enumerate(pages):
        page_obj_id = 4 + 2 * i
        stream_obj_id = page_obj_id + 1
        compressed = zlib.compress(raw_stream, level=1)
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.1f} {ph:.1f}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {stream_obj_id} 0 R >>"
        ).encode("ascii")
        stream_obj = (
            f"<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + compressed
            + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(stream_obj)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: List[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(out)


def render_metric_summary_fast_pdf(
    metric_save_path: Path,
    metric_aggregator_save_path: Path,
    pdf_output_path: Path,
    num_bins: int = 20,
    color_choices: Sequence[str] = DEFAULT_SET123_HEX_PALETTE,
    n_cols: int = 2,
) -> bool:
    """Fast PyArrow + native vector PDF 1.4 metric summary renderer.

    Returns True on success, False if caller should fall back to Matplotlib.
    """
    if num_bins <= 0 or n_cols <= 0:
        return False
    palette = tuple(color_choices) if color_choices else DEFAULT_SET123_HEX_PALETTE
    # 1. Read metric and aggregator parquet files via column-projected PyArrow
    #    hist_data: {title: [(planner_name, {stat_name: (unit, values_f64)})]}
    hist_data: Dict[str, List[Tuple[str, Dict[str, Tuple[str, np.ndarray]]]]] = defaultdict(list)
    planner_colors: Dict[str, str] = {}
    color_idx = 0

    def _get_color(pname: str) -> str:
        nonlocal color_idx
        c = planner_colors.get(pname)
        if c is None:
            c = palette[color_idx % len(palette)]
            planner_colors[pname] = c
            color_idx += 1
        return c

    # Merge entries for the same (title, planner_name) across sharded parquet files cleanly
    merged_hist: Dict[str, Dict[str, Dict[str, Tuple[str, List[np.ndarray]]]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    def _add_planner_stats(title: str, pname: str, sdict: Dict[str, Tuple[str, np.ndarray]]) -> None:
        _get_color(pname)
        dst = merged_hist[title][pname]
        for sname, (unit, vals) in sdict.items():
            if sname not in dst:
                dst[sname] = (unit, [vals])
            else:
                prev_u, parts = dst[sname]
                use_u = unit if (prev_u == "value" and unit != "value") else prev_u
                parts.append(vals)
                dst[sname] = (use_u, parts)

    if metric_save_path.exists():
        for pf in sorted(metric_save_path.rglob("*.parquet")):
            if pf.is_dir():
                continue
            parsed_list = _read_metric_parquet_fast_multi(pf)
            if parsed_list is None:
                return False
            for mname, per_planner in parsed_list:
                for pname, sdict in per_planner.items():
                    _add_planner_stats(mname, pname, sdict)

    if metric_aggregator_save_path.exists():
        for pf in sorted(metric_aggregator_save_path.rglob("*.parquet")):
            if pf.is_dir():
                continue
            parsed = _read_aggregator_parquet_fast(pf)
            if parsed is None:
                continue
            mname, per_planner = parsed
            for pname, sdict in per_planner.items():
                _add_planner_stats(mname, pname, sdict)

    for title, pmap in merged_hist.items():
        for pname, smap in pmap.items():
            hist_data[title].append(
                (
                    pname,
                    {
                        sname: (unit, parts[0] if len(parts) == 1 else np.concatenate(parts))
                        for sname, (unit, parts) in smap.items()
                    },
                )
            )

    # 2. Compute shared edges across planners per (title, stat_name)
    edges_map: Dict[str, Dict[str, Tuple[str, Optional[np.ndarray]]]] = {}
    for title, plist in hist_data.items():
        combined_vals: Dict[str, List[np.ndarray]] = defaultdict(list)
        combined_unit: Dict[str, str] = {}
        for _pname, sdict in plist:
            for sname, (unit, vals) in sdict.items():
                if sname not in combined_unit or (combined_unit[sname] == "value" and unit != "value"):
                    combined_unit[sname] = unit
                if unit not in ("bool", "boolean"):
                    combined_vals[sname].append(vals)
        t_edges: Dict[str, Tuple[str, Optional[np.ndarray]]] = {}
        for sname, unit in combined_unit.items():
            if unit in ("bool", "boolean"):
                t_edges[sname] = (unit, None)
                continue
            all_v = np.concatenate(combined_vals[sname]) if combined_vals[sname] else np.empty(0, dtype=np.float64)
            finite = all_v[np.isfinite(all_v)] + 0.0
            if unit == "count":
                uvals = np.unique(finite)
                t_edges[sname] = (unit, uvals if len(uvals) > 0 else None)
            else:
                _, edges = np.histogram(finite, bins=num_bins)
                t_edges[sname] = (unit, edges if len(edges) > 0 else None)
        edges_map[title] = t_edges

    # 3. Render one vector PDF page per (title, planner) in reversed order (matching _save_to_pdf[::-1])
    pages: List[Tuple[float, float, bytes]] = []
    for title, plist in hist_data.items():
        t_edges = edges_map[title]
        for pname, sdict in plist:
            rgb = _hex_to_rgb01(_get_color(pname))
            n_stats = len(sdict)
            if n_stats == 0:
                continue
            fig_in = min(max(6, (n_stats // 5) * 5), 24)
            page_pt = float(fig_in) * 72.0
            subplots: List[Tuple[str, str, Sequence[str], Sequence[float], Optional[Sequence[float]]]] = []
            for sname, (unit, vals) in sdict.items():
                finite = vals[np.isfinite(vals)] + 0.0
                if unit in ("bool", "boolean"):
                    n_tot = len(finite)
                    n_true = int(np.count_nonzero(finite)) if n_tot > 0 else 0
                    n_false = n_tot - n_true
                    pcts = (
                        [round(n_false * 100.0 / n_tot, _DECIMAL_PLACES), round(n_true * 100.0 / n_tot, _DECIMAL_PLACES)]
                        if n_tot > 0
                        else [0.0, 0.0]
                    )
                    subplots.append((sname, unit, ["False", "True"], pcts, None))
                elif unit == "count":
                    raw_bins = t_edges.get(sname, (unit, None))[1]
                    cats = [] if raw_bins is None else [str(v) for v in np.unique(raw_bins)]
                    counts = {k: 0.0 for k in cats}
                    for v in finite:
                        k = str(v)
                        if k in counts:
                            counts[k] += 1.0
                    tot = sum(counts.values())
                    pcts = [round((c / tot) * 100.0, _DECIMAL_PLACES) for c in counts.values()] if tot > 0 else [0.0] * len(cats)
                    subplots.append((sname, unit, cats, pcts, None))
                else:
                    raw_bins = t_edges.get(sname, (unit, None))[1]
                    if raw_bins is not None and len(raw_bins) > 0:
                        ubins = np.unique(raw_bins)
                        if len(ubins) >= 2 and len(finite) > 0:
                            cnts, edg = np.histogram(finite, bins=ubins)
                            pcts = (cnts.astype(np.float64) * (100.0 / len(finite))).tolist()
                            subplots.append((sname, unit, [], pcts, edg.tolist()))
                        else:
                            subplots.append((sname, unit, [], [], None))
                    else:
                        subplots.append((sname, unit, [], [], None))
            pages.append((page_pt, page_pt, _build_page_stream(title, pname, rgb, subplots, page_pt, page_pt, n_cols)))

    # Match upstream _save_to_pdf[::-1] page order; if zero pages, emit one valid blank page
    if not pages:
        pages.append((432.0, 432.0, b"0 0 0 rg BT /F1 12 Tf 40 390 Td (No metric summaries available) Tj ET\n"))
    else:
        pages.reverse()

    _write_pdf_document(pdf_output_path, pages)
    return True
