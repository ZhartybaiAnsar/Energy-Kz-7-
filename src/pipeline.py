"""Негізгі кесте мен оқу мысалын бірдей ережелермен, бөлек өңдеу."""
import numpy as np
import pandas as pd
from pandera.errors import SchemaErrors

from .audit import audit_columns, calendar_gaps, missing_tables, normalize_regions, scores, threshold_table
from .prepare import CLEAN, RAW, ROOT, TRAIN
from .schema import KEY, SCHEMA


def save(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8", float_format="%.6f", date_format="%Y-%m-%d")


def initial_failures(frame):
    try:
        SCHEMA.validate(frame, lazy=True)
    except SchemaErrors as errors:
        return errors.failure_cases
    return pd.DataFrame(columns=["schema_context", "column", "check", "check_number", "failure_case", "index"])


def resolve_peaks(observed, flags, evidence):
    review = flags.loc[flags.all_three].copy()
    neighbors = observed.groupby("region").consumption
    review["previous_month"] = neighbors.shift(1).reindex(review.index)
    review["next_month"] = neighbors.shift(-1).reindex(review.index)
    review = review.merge(evidence, on=KEY, how="left", validate="one_to_one")
    review["decision"] = "Дерек жеткіліксіз"
    known = review.verified.notna()
    if not review.loc[known, "reading"].eq(review.loc[known, "consumption"]).all():
        raise ValueError("Бақылау журналының бастапқы көрсеткіші сәйкес емес.")
    same = review.verified.eq(review.consumption)
    review.loc[known & same, "decision"] = "Расталған шың"
    review.loc[known & ~same, "decision"] = "Енгізу қатесі"
    fixed = observed.copy().set_index(KEY)
    corrections = review.loc[known & ~same].set_index(KEY).verified
    fixed.loc[corrections.index, "consumption"] = corrections.astype(float)
    return fixed.reset_index(), review


def run_case(input_dir, reports, start, end, evidence):
    reports.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(input_dir / "main.parquet")
    columns = audit_columns(raw)
    save(columns, reports / "columns.csv")
    stage = raw.assign(region=raw.region.astype(object), consumption=raw.consumption.astype(float),
                       consumption_imputed=False)
    before = initial_failures(stage)
    save(before, reports / "schema_before.csv")
    named, mapping = normalize_regions(stage)
    save(mapping, input_dir / "name_map.csv")

    unique = named.drop_duplicates().sort_values(KEY).reset_index(drop=True)
    if unique.duplicated(KEY).any():
        raise ValueError("Бір кілтке әртүрлі мән берілген. Бастапқы жазбаларды салыстыру қажет.")
    missing = missing_tables(unique)
    for name, table in missing.items():
        save(table, reports / f"missing_by_{name}.csv")
    missing_keys, extra_keys = calendar_gaps(unique, start, end)
    invalid = unique.consumption.notna() & ((unique.consumption < 0) | ~np.isfinite(unique.consumption))
    observed = unique.copy()
    observed.loc[invalid, "consumption"] = np.nan
    flags = scores(observed)
    save(flags, reports / "outlier_flags.csv")

    fixed, review = resolve_peaks(observed, flags, evidence)
    save(review, reports / "outlier_review.csv")
    needs_fill = fixed.consumption.isna()
    fixed["consumption_imputed"] = needs_fill
    mean_before = fixed.consumption.mean()
    # Кілт торы толық болса, жол аралығы бір күнтізбелік айға тең.
    if missing_keys or extra_keys:
        raise ValueError("Өңір-ай торы толық емес. Интерполяция алдында уақыт осін тексеріңіз.")
    medians = fixed.groupby("region").consumption.median()
    fixed["consumption"] = fixed.groupby("region").consumption.transform(
        lambda series: series.interpolate(method="linear", limit_area="inside")
    )
    # Шеткі бос ай үшін тек сол өңірдің бақыланған мәндерінің медианасы қолданылады.
    fixed["consumption"] = fixed.consumption.fillna(fixed.region.map(medians))
    validated = SCHEMA.validate(fixed, lazy=True)
    validated.to_parquet(input_dir / "main_validated.parquet", index=False)

    changes = unique[KEY + ["consumption"]].rename(columns={"consumption": "before"}).merge(
        validated, on=KEY, validate="one_to_one"
    )
    save(changes.loc[changes.consumption_imputed | changes.before.ne(changes.consumption)], reports / "changes.csv")
    population = pd.read_csv(RAW / "demo_regions.csv").set_index("region").population
    sensitivity = threshold_table(validated, population)
    save(sensitivity, reports / "sensitivity.csv")

    method_counts = flags[["iqr_flag", "z_flag", "mad_flag", "all_three"]].sum()
    save(method_counts.rename_axis("method").reset_index(name="rows"), reports / "methods.csv")
    summary = {
        "raw_rows": len(raw), "validated_rows": len(validated),
        "full_duplicates": int(raw.duplicated().sum()),
        "key_duplicates_raw": int(raw.duplicated(KEY).sum()),
        "key_duplicates_canonical": int(named.duplicated(KEY).sum()),
        "range_violations": int(invalid.sum()), "missing_original": int(unique.consumption.isna().sum()),
        "imputed": int(needs_fill.sum()), "imputed_pct": 100 * needs_fill.mean(),
        "mean_before_imputation": mean_before, "mean_after_imputation": validated.consumption.mean(),
        "missing_month_keys": missing_keys, "unexpected_month_keys": extra_keys,
        "schema_failure_cases_before": len(before), "schema_failure_cases_after": 0,
    }
    save(pd.DataFrame([summary]), reports / "summary.csv")
    return summary


def main():
    evidence = pd.read_csv(TRAIN / "meter_checks.csv", parse_dates=["month"])
    core = run_case(CLEAN, ROOT / "docs/tables", "2025-01-01", "2025-12-01", evidence.iloc[:0])
    demo = run_case(TRAIN, TRAIN / "tables", "2023-01-01", "2025-12-01", evidence)
    print(f"Pandera OK: EnergyKZ {core['validated_rows']} rows; training {demo['validated_rows']} rows.")


if __name__ == "__main__":
    main()
