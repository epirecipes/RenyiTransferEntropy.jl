#!/usr/bin/env python3
"""
Stream-aggregate NHS-EAD long-format CSVs (dev + validation) into compact
daily midday-aligned wide CSVs strictly following competition rules:
  - Entries with time <= 12:00:00 UTC belong to `date`; entries > 12:00:00 UTC belong to `date + 1`.
  - Feature keys combine `metric_name` and `coverage_label` so multi-site metrics stay distinct!
  - Dummy `-9999` values are treated as missing.
  - Strictly causal (no future-looking Kalman smoothing).
"""
import csv
import datetime
import math
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("data/nhs-ead")


def parse_dt_midday(dt_str: str):
    # Handles "2023-03-16 13:00:00", "2023-03-16", and "2025-10-01T00:00:00Z"
    s = dt_str.strip().replace("T", " ").rstrip("Z")
    if len(s) == 10:
        d = datetime.date.fromisoformat(s)
        return d, False
    d = datetime.date.fromisoformat(s[:10])
    t = s[11:19]
    after_midday = t > "12:00:00"
    if after_midday:
        d = d + datetime.timedelta(days=1)
    return d, after_midday


def aggregate_file(path: Path, cutoff_start: datetime.date, cutoff_end: datetime.date):
    sums = defaultdict(float)
    cnts = defaultdict(int)
    days_set = set()
    cols_set = set()
    target_days = {}

    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            v_str = row["value"]
            if v_str in ("", "NA", "NaN", "nan", "null"):
                continue
            try:
                val = float(v_str)
            except ValueError:
                continue
            if not math.isfinite(val) or val == -9999.0:
                continue

            mname = row["metric_name"].strip()
            cov = row["coverage_label"].strip()
            vtype = row["variable_type"].strip()

            if vtype == "outcome" or mname == "estimated_avoidable_deaths":
                # Outcome is daily date-stamped (midnight or date-only), do NOT shift by midday
                s = row["dt"].strip().replace("T", " ").rstrip("Z")
                d = datetime.date.fromisoformat(s[:10])
                if cutoff_start <= d <= cutoff_end:
                    target_days[d] = val
                    days_set.add(d)
            else:
                d, _ = parse_dt_midday(row["dt"])
                if cutoff_start <= d <= cutoff_end:
                    key = f"{mname} [{cov}]" if cov else mname
                    sums[(d, key)] += val
                    cnts[(d, key)] += 1
                    days_set.add(d)
                    cols_set.add(key)

    return sums, cnts, sorted(days_set), sorted(cols_set), target_days


def main():
    print("Aggregating NHS-EAD development dataset (2023-03-16 .. 2025-09-30)...")
    dev_sums, dev_cnts, dev_days, dev_cols, dev_y = aggregate_file(
        DATA_DIR / "turingAI_forecasting_challenge_dataset.csv",
        datetime.date(2023, 3, 16),
        datetime.date(2025, 9, 30),
    )
    print(f"  Dev days: {len(dev_days)} ({dev_days[0]} .. {dev_days[-1]}), target days: {len(dev_y)}, features: {len(dev_cols)}")

    print("Aggregating NHS-EAD validation dataset (2025-10-01 .. 2026-02-17)...")
    val_sums, val_cnts, val_days, val_cols, val_y = aggregate_file(
        DATA_DIR / "turingAI_forecasting_challenge_validation_dataset.csv",
        datetime.date(2025, 10, 1),
        datetime.date(2026, 2, 17),
    )
    print(f"  Val days: {len(val_days)} ({val_days[0]} .. {val_days[-1]}), target days: {len(val_y)}, features: {len(val_cols)}")

    # Keep common features present in BOTH dev and val with >= 50% dev coverage
    common_cols = sorted(set(dev_cols) & set(val_cols))
    print(f"  Common features across dev & val: {len(common_cols)}")

    # Build continuous daily date spine from 2023-03-16 to 2026-02-17
    all_days = []
    cur = datetime.date(2023, 3, 16)
    end = datetime.date(2026, 2, 17)
    while cur <= end:
        all_days.append(cur)
        cur += datetime.timedelta(days=1)

    # Filter features with >= 60% non-missing coverage in dev AND >= 60% in val
    dev_n = (datetime.date(2025, 9, 30) - datetime.date(2023, 3, 16)).days + 1
    val_n = (datetime.date(2026, 2, 17) - datetime.date(2025, 10, 1)).days + 1
    kept_cols = []
    for col in common_cols:
        d_cov = sum(1 for d in dev_days if (d, col) in dev_cnts) / dev_n
        v_cov = sum(1 for d in val_days if (d, col) in val_cnts) / val_n
        if d_cov >= 0.60 and v_cov >= 0.60:
            kept_cols.append(col)
    print(f"  Kept features (>=60% coverage in both dev & val): {len(kept_cols)}")

    out_path = DATA_DIR / "nhs_ead_daily_midday.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "split", "estimated_avoidable_deaths"] + kept_cols)
        for d in all_days:
            split = "dev" if d <= datetime.date(2025, 9, 30) else "val"
            y = dev_y.get(d, val_y.get(d, float("nan")))
            row = [d.isoformat(), split, "" if math.isnan(y) else f"{y:.6f}"]
            s_map = dev_sums if split == "dev" else val_sums
            c_map = dev_cnts if split == "dev" else val_cnts
            for col in kept_cols:
                c = c_map.get((d, col), 0)
                if c > 0:
                    row.append(f"{s_map[(d, col)] / c:.6f}")
                else:
                    row.append("NaN")
            w.writerow(row)
    print(f"Wrote combined daily table to {out_path} ({len(all_days)} rows x {len(kept_cols)} features)")


if __name__ == "__main__":
    main()
