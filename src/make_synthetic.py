"""Make a synthetic, deliberately messy copy of the main datasets, for EDA practice.

Reads the real files in datasets/ (never writes to them) and writes under datasets/synthetic/:
  csv/          same layout as the real files, with errors added (give this to students)
  highlighted/  .xlsx copies: changed cells yellow, duplicated rows yellow, a 'changes' sheet
  answer_key/   every change: line, column, original value, new value, type, note

Run:  python -m src.make_synthetic              all files
      python -m src.make_synthetic --only utci  one file (quick test)
The seed is fixed, so the same command always gives the same files.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill

from . import config as C

SEED = 20261208
OUT = C.RAW_DIR / "synthetic"
YELLOW = PatternFill("solid", fgColor="FFF176")
BOLD = Font(bold=True)
NUMBER = re.compile(r"-?\d+(\.\d+)?$")
KELVIN_WORDS = ("temperature", "dewpoint", "utci")

# Share of eligible cells (or of rows, for row-level errors) hit by each error type.
RATE = {"missing": 0.004, "decimal": 0.001, "negative": 0.0006, "text": 0.0005, "spike": 0.001,
        "unit_mix": 0.003, "total": 0.003, "date": 0.002, "label": 0.002,
        "dup": 0.003, "conflict": 0.001, "drop": 0.001, "swap": 0.0005}
STUCK_RUNS = 6   # flat-lined sensor runs per wide file
DROP_RUNS = 6    # runs of 1-4 missing days per wide file

# key, source file, layout, date column, numeric columns (None = all but the date), label columns
FILES = [
    ("ember_monthly", C.EMBER_DIR / C.EMBER_MONTHLY, "long", "Date", ["Value"], ["State", "Category", "Unit"]),
    ("ember_yearly", C.EMBER_DIR / C.EMBER_YEARLY, "long", "Year", ["Value"], ["State", "Category", "Unit"]),
    ("demand_energy_met", C.DEMAND_DIR / C.DEMAND_FILES["energy_met_mu"], "wide", "Date", None, []),
    ("demand_peak_met", C.DEMAND_DIR / C.DEMAND_FILES["peak_met_mw"], "wide", "Date", None, []),
    ("demand_peak_unmet", C.DEMAND_DIR / C.DEMAND_FILES["peak_unmet_mw"], "wide", "Date", None, []),
    ("weather_delhi", C.DEMAND_DIR / "NCT_of_Delhi.csv", "wide", "date", None, []),
    ("weather_jammu_kashmir", C.DEMAND_DIR / "Jammu_and_Kashmir.csv", "wide", "date", None, []),
    ("utci_india", C.DEMAND_DIR / C.WEATHER_NATIONAL, "wide", "date", None, []),
]

README_LINES = [
    "Synthetic copy of the project datasets with deliberate errors (for EDA practice).",
    "Yellow cell = this cell was changed. The 'changes' sheet has the original value and the type of error.",
    "Whole row yellow = exact copy of an earlier row (duplicate).",
    "Yellow date cell = one or more rows were removed just above this row (a gap).",
    "Line numbers in the 'changes' sheet are row numbers in the 'data' sheet and the CSV (row 1 = header).",
    "The real data in datasets/ is unchanged.",
]


def count(rate: str, n: int) -> int:
    return int(round(RATE[rate] * n))


def fmt(x) -> str:
    s = f"{float(x):.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def pick(rng, mask, k):
    """k random (row, col) positions where mask is True."""
    flat = np.flatnonzero(mask)
    if k <= 0 or flat.size == 0:
        return []
    chosen = rng.choice(flat, size=min(k, flat.size), replace=False)
    rows, cols = np.divmod(chosen, mask.shape[1])
    return list(zip(rows.tolist(), cols.tolist()))


def pick_list(rng, items, k):
    if k <= 0 or not items:
        return []
    idx = rng.choice(len(items), size=min(k, len(items)), replace=False)
    return [items[i] for i in idx]


def label_variant(s: str, rng) -> str:
    opts = [s.lower(), s.upper(), s + " ", s.replace(" ", "  ", 1) if " " in s else s + "  "]
    return str(rng.choice([o for o in opts if o != s]))


def date_variant(s: str) -> str:
    if len(s) == 4:                       # year only -> two digits
        return s[2:]
    y, m, d = s.split("-")
    return f"{d}/{m}/{y}"                 # day-first: can be mistaken for month-first


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def conv(v: str):
    """Text cell -> Excel value: plain numbers become numbers, blanks stay blank."""
    if v == "":
        return None
    if NUMBER.match(v):
        return float(v) if "." in v else int(v)
    return v


def write_xlsx(path, full, cols, hdr, marks, whole, ak):
    wb = Workbook(write_only=True)
    readme = wb.create_sheet("READ_ME")
    for line in README_LINES:
        readme.append([line])
    ws = wb.create_sheet("data")
    head = []
    for c in cols:
        cell = WriteOnlyCell(ws, value=hdr.get(c, c))
        cell.font = BOLD
        if ("HEADER", c) in marks:
            cell.fill = YELLOW
        head.append(cell)
    ws.append(head)
    for tup in full[cols + ["_key"]].itertuples(index=False, name=None):
        key, line = tup[-1], []
        for c, v in zip(cols, tup[:-1]):
            val = conv(v)
            if key in whole or (key, c) in marks:
                cell = WriteOnlyCell(ws, value=val)
                cell.fill = YELLOW
                line.append(cell)
            else:
                line.append(val)
        ws.append(line)
    cs = wb.create_sheet("changes")
    cs.append(list(ak.columns))
    for row in ak.itertuples(index=False, name=None):
        cs.append([x.item() if isinstance(x, np.generic) else x for x in row])
    wb.save(path)


def build(idx, key, src, layout, date_col, num_cols, label_cols):
    h0 = sha256(src)
    rng = np.random.default_rng([SEED, idx])
    raw = pd.read_csv(src, dtype=str, keep_default_na=False, na_filter=False)
    cols, n = list(raw.columns), len(raw)
    if num_cols is None:
        num_cols = [c for c in cols if c != date_col]
    df = raw.copy()
    df["_key"] = [str(i) for i in range(n)]
    df["_pos"] = np.arange(n)
    df["_sub"] = 0
    df["_ctype"] = "orig"
    colpos = {c: df.columns.get_loc(c) for c in cols}
    base = df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    ok = ~np.isnan(base)
    nz = ok & (base != 0)
    kelvin = np.array([any(w in c for w in KELVIN_WORDS) for c in num_cols])
    ent = [i for i, c in enumerate(num_cols) if c != "Total"]
    n_ok = int(ok.sum())
    chg, row_notes, copy_of = {}, {}, {}   # chg: (key, column) -> (original, new, type, note)

    def record(k, col, orig, new, ctype, note):
        chg[(k, col)] = (orig, new, ctype, note)

    # 1. rows removed, duplicated or conflicting: chosen first, then kept out of the value edits
    dropped, runs = set(), []
    if layout == "wide":
        for _ in range(DROP_RUNS):
            length = int(rng.integers(1, 5))
            start = int(rng.integers(0, n - length - 1))
            span = set(range(start, start + length))
            if not span & dropped:
                dropped |= span
                runs.append((start, start + length))
    else:
        for p in rng.choice(n, size=count("drop", n), replace=False):
            dropped.add(int(p))
            runs.append((int(p), int(p) + 1))
    keep = np.ones(n, dtype=bool)
    keep[np.array(sorted(dropped), dtype=int)] = False
    n_dup, n_conf = count("dup", n), count("conflict", n)
    picked = rng.choice(np.flatnonzero(keep), size=n_dup + n_conf, replace=False)
    dup_pos, conf_pos = picked[:n_dup], picked[n_dup:]
    blocked = ~keep
    blocked[dup_pos] = True
    blocked[conf_pos] = True
    used = np.zeros(base.shape, dtype=bool)
    used[blocked, :] = True

    # 2. copies come from the untouched rows, so exact copies stay exact
    cp_dup = df.iloc[dup_pos].copy()
    cp_dup["_key"] = [f"{p}_dup" for p in dup_pos]
    cp_dup["_sub"], cp_dup["_ctype"] = 1, "exact"
    cp_conf = df.iloc[conf_pos].copy()
    cp_conf["_key"] = [f"{p}_cdup" for p in conf_pos]
    cp_conf["_sub"], cp_conf["_ctype"] = 1, "conflict"
    copy_of.update({f"{p}_dup": str(p) for p in dup_pos})
    copy_of.update({f"{p}_cdup": str(p) for p in conf_pos})
    for i, p in enumerate(conf_pos):
        cands = np.flatnonzero(ok[p])
        if cands.size:
            c = int(rng.choice(cands))
            cp = colpos[num_cols[c]]
            orig = cp_conf.iat[i, cp]
            new = fmt(base[p, c] * 1.25)
            cp_conf.iat[i, cp] = new
            record(f"{p}_cdup", num_cols[c], orig, new, "conflicting_duplicate", "copy differs from the original row")

    # 3. value errors in the original rows
    def inject(ctype, mask, k, fn, note):
        for r, c in pick(rng, mask & ~used, k):
            cp = colpos[num_cols[c]]
            orig = df.iat[r, cp]
            new = fn(base[r, c])
            if new != orig:
                df.iat[r, cp] = new
                used[r, c] = True
                record(str(r), num_cols[c], orig, new, ctype, note)

    def text_fn(x):
        opts = ["N/A", "-", "n.a."] + ([f"{x:,.1f}"] if x >= 1000 else [])
        return str(rng.choice(opts))

    inject("missing_value", ok, count("missing", n_ok), lambda x: "", "value left blank")
    inject("decimal_slip", nz, count("decimal", n_ok),
           lambda x: fmt(x * rng.choice([10, 100, 0.1])), "decimal point in the wrong place")
    inject("negative_value", nz & (base > 0), count("negative", n_ok),
           lambda x: fmt(-x), "negative where it is impossible")
    inject("text_in_number", ok, count("text", n_ok), text_fn, "text written into a number cell")
    inject("spike", nz, count("spike", n_ok),
           lambda x: fmt(x * rng.choice([1.5, 2, 3, 5])), "value multiplied (spike)")
    if kelvin.any():
        inject("unit_mix_K_vs_C", ok & kelvin & (base > 150), count("unit_mix", n_ok),
               lambda x: fmt(x - 273.15), "Celsius value in a Kelvin column")
    if "Total" in num_cols:
        t = num_cols.index("Total")
        tmask = np.zeros(base.shape, dtype=bool)
        tmask[:, t] = ok[:, t]
        inject("total_not_sum", tmask, count("total", n),
               lambda x: fmt(x * rng.uniform(1.05, 1.2)), "Total no longer equals the sum of the states")
    if layout == "wide":
        for _ in range(STUCK_RUNS):
            c = int(rng.choice(ent))
            r0 = int(rng.integers(0, n - 12))
            cp = colpos[num_cols[c]]
            if not ok[r0, c] or used[r0, c]:
                continue
            ref = df.iat[r0, cp]
            for r in range(r0 + 1, r0 + int(rng.integers(4, 11))):
                orig = df.iat[r, cp]
                if ok[r, c] and not used[r, c] and orig != ref:
                    df.iat[r, cp] = ref
                    used[r, c] = True
                    record(str(r), num_cols[c], orig, ref, "stuck_sensor", "value repeats an earlier day")
        for _ in range(max(1, count("swap", n))):
            r = int(rng.integers(n))
            cands = [c for c in ent if ok[r, c] and not used[r, c]]
            if len(cands) < 2:
                continue
            c1, c2 = (int(v) for v in rng.choice(cands, size=2, replace=False))
            p1, p2 = colpos[num_cols[c1]], colpos[num_cols[c2]]
            v1, v2 = df.iat[r, p1], df.iat[r, p2]
            if v1 != v2:
                df.iat[r, p1], df.iat[r, p2] = v2, v1
                used[r, c1] = used[r, c2] = True
                record(str(r), num_cols[c1], v1, v2, "swapped_value", f"holds the value of {num_cols[c2]}")
                record(str(r), num_cols[c2], v2, v1, "swapped_value", f"holds the value of {num_cols[c1]}")

    # 4. dates, labels and header names
    free = [r for r in range(n) if not blocked[r]]
    dci = colpos[date_col]
    cands = [r for r in free if df.iat[r, dci] != ""]
    for r in pick_list(rng, cands, count("date", n)):
        orig = df.iat[r, dci]
        new = date_variant(orig)
        df.iat[r, dci] = new
        record(str(r), date_col, orig, new, "date_format", "day-first date or two-digit year")
    for col in label_cols:
        lci = colpos[col]
        cands = [r for r in free if df.iat[r, lci] != "" and (str(r), col) not in chg]
        for r in pick_list(rng, cands, count("label", n)):
            orig = df.iat[r, lci]
            new = label_variant(orig, rng)
            df.iat[r, lci] = new
            record(str(r), col, orig, new, "label_variant", "spelling, case or spacing changed")
    hdr = {}
    if layout == "wide" and "Total" in cols:
        cands = [c for c in num_cols if c != "Total" and len(c) > 4]
        col = str(rng.choice(cands))
        i = int(rng.integers(2, len(col) - 2))
        new = col[:i] + col[i + 1:]
        if new not in cols:
            hdr[col] = new
            record("HEADER", col, col, new, "header_typo", "column name misspelt (one letter dropped)")

    # 5. assemble: copies sit right after their originals, removed rows are gone
    full = pd.concat([df, cp_dup, cp_conf], ignore_index=True)
    full = full[keep[full["_pos"].to_numpy()]]
    full = full.sort_values(["_pos", "_sub"], kind="stable").reset_index(drop=True)
    for start, end in runs:
        after = np.flatnonzero(full["_pos"].to_numpy() >= end)
        if after.size:
            j = int(after[0])
            k2 = full.at[j, "_key"]
            if layout == "wide":
                note = f"{end - start} day(s) removed just above this row"
            else:
                note = "record removed just above this row"
            prev = row_notes.get(k2, (None, None))[0]
            row_notes[k2] = ((prev + "; " if prev else "") + note, full.at[j, date_col])
    full["_line"] = np.arange(len(full)) + 2
    line_of = dict(zip(full["_key"], full["_line"]))

    # 6. answer key: one row per change, line numbers as they are in the output file
    rows = []
    for (k, col), (orig, new, ctype, note) in chg.items():
        line = 1 if k == "HEADER" else line_of.get(k)
        if line is None:
            continue
        if ctype == "conflicting_duplicate":
            note = f"copy of line {line_of[copy_of[k]]}: {note}"
        rows.append([line, col, orig, new, ctype, note])
    for k, (note, val) in row_notes.items():
        rows.append([line_of[k], date_col, val, val, "missing_rows", note])
    whole = [k for k in copy_of if k.endswith("_dup") and k in line_of]
    for k in whole:
        rows.append([line_of[k], "(whole row)", "", "", "duplicate_row",
                     f"exact copy of line {line_of[copy_of[k]]}"])
    ak = pd.DataFrame(rows, columns=["line", "column", "original_value", "new_value", "change_type", "note"])
    ak["line"] = ak["line"].astype(int)
    ak = ak.sort_values(["line", "column"], kind="stable").reset_index(drop=True)

    # 7. write the three outputs
    csv_path = OUT / "csv" / src.parent.name / f"{src.stem}_synthetic.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out = full[cols].copy()
    out.columns = [hdr.get(c, c) for c in cols]
    out.to_csv(csv_path, index=False, lineterminator="\n")

    xlsx_path = OUT / "highlighted" / f"{src.stem}_highlighted.xlsx"
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    marks = set(chg) | {(k, date_col) for k in row_notes}
    write_xlsx(xlsx_path, full, cols, hdr, marks, set(whole), ak)

    key_dir = OUT / "answer_key"
    key_dir.mkdir(parents=True, exist_ok=True)
    ak.insert(0, "file", csv_path.name)
    ak.to_csv(key_dir / f"{key}_changes.csv", index=False)

    assert sha256(src) == h0, f"{src.name} changed while it was being read"
    cells = int((~ak["change_type"].isin(["duplicate_row", "missing_rows"])).sum())
    return ak, {"file": key, "rows_in": n, "rows_out": len(full), "cell_changes": cells}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="run only the files whose key contains this text")
    only = ap.parse_args().only
    (OUT / "answer_key").mkdir(parents=True, exist_ok=True)
    frames = []
    for idx, spec in enumerate(FILES):
        if only and only not in spec[0]:
            continue
        ak, st = build(idx, *spec)
        frames.append(ak)
        print(f"{st['file']}: {st['rows_in']:,} rows -> {st['rows_out']:,}, {st['cell_changes']:,} cell changes")
    if not only:
        allk = pd.concat(frames, ignore_index=True)
        allk.to_csv(OUT / "answer_key" / "changes_all.csv", index=False)
        allk.groupby(["file", "change_type"]).size().unstack(fill_value=0).to_csv(
            OUT / "answer_key" / "summary.csv")
    print("Done. Original files were only read (checked with sha256).")


if __name__ == "__main__":
    main()
