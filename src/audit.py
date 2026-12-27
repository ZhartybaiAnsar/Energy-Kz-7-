"""Дерек сапасын бастапқы жолдарда, статистиканы бірегей кілттерде есептеу."""
import numpy as np
import pandas as pd

from .prepare import ROOT
from .schema import KEY, REGIONS


def name_key(value):
    return " ".join(value.split()).casefold()


def normalize_regions(frame):
    reference = pd.read_csv(ROOT / "data/reference/region_aliases.csv")
    lookup = {name_key(r.alias): r.region for r in reference.itertuples()}
    mapping = frame.region.value_counts(sort=False).rename_axis("source").reset_index(name="rows")
    mapping["canonical"] = mapping.source.map(lambda v: lookup.get(name_key(v)))
    if mapping.canonical.isna().any():
        raise ValueError(f"Өңір анықтамалықта жоқ: {mapping.loc[mapping.canonical.isna(), 'source'].tolist()}")
    frame = frame.copy()
    frame["region"] = frame.region.map(dict(zip(mapping.source, mapping.canonical)))
    if (frame.region.eq("Қарағанды облысы") & frame.month.lt("2022-06-01")).any():
        raise ValueError("2022 жылғы шекара өзгерісіне дейінгі Қарағанды дерегіне аумақтық салыстыру қажет.")
    return frame, mapping


def audit_columns(frame):
    return pd.DataFrame({
        "column": frame.columns, "dtype": frame.dtypes.astype(str).to_list(),
        "rows": len(frame), "missing": frame.isna().sum().to_list(),
        "missing_pct": (100 * frame.isna().mean()).to_list(),
    })


def scores(frame):
    result = frame[KEY + ["consumption"]].copy()
    s = result.consumption
    center = s.median()
    mad = (s - center).abs().median()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    sd = s.std(ddof=0)
    result["z"] = (s - s.mean()) / sd if sd > 0 else np.nan
    result["robust_z"] = .67448975 * (s - center) / mad if mad > 0 else np.nan
    result["iqr_flag"] = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
    result["z_flag"] = result.z.abs() > 3
    result["mad_flag"] = result.robust_z.abs() > 3.5
    result["all_three"] = result[["iqr_flag", "z_flag", "mad_flag"]].all(axis=1)
    return result


def missing_tables(frame):
    grid = frame[KEY].copy()
    grid["missing"] = frame.consumption.isna().astype(int)
    tables = {}
    for name, groups in [("region", ["region"]), ("month", ["month"]), ("region_month", KEY)]:
        out = grid.groupby(groups, as_index=False).agg(rows=("missing", "size"), missing=("missing", "sum"))
        out["missing_pct"] = 100 * out.missing / out.rows
        tables[name] = out
    return tables


def threshold_table(validated, population):
    """Барлық өңір-айдың салмағын сақтайтын, екі шектен кесу сынағы."""
    s = validated.consumption
    med = s.median()
    mad = (s - med).abs().median()
    person_months = validated.region.map(population).sum()
    baseline = 100000 * s.sum() / person_months
    rows = []
    for threshold in [3., 3.5, 4.]:
        if mad > 0:
            half_width = threshold * mad / .67448975
            trial = s.clip(lower=max(0, med - half_width), upper=med + half_width)
        else:
            trial = s.copy()
        indicator = 100000 * trial.sum() / person_months
        rows.append([threshold, int(trial.ne(s).sum()), baseline, indicator, indicator - baseline,
                     100 * (indicator / baseline - 1) if baseline else np.nan])
    return pd.DataFrame(rows, columns=["mad_threshold", "clipped", "baseline", "indicator", "delta", "delta_pct"])


def calendar_gaps(frame, start, end):
    expected = pd.MultiIndex.from_product([REGIONS, pd.date_range(start, end, freq="MS")], names=KEY)
    observed = pd.MultiIndex.from_frame(frame[KEY])
    return len(expected.difference(observed)), len(observed.difference(expected))
