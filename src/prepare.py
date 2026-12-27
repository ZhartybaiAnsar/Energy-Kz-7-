"""№2 жұмыстың бастапқы кестесі және жеке оқу сценарийі."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
CLEAN = ROOT / "data/clean"
TRAIN = ROOT / "examples/training"


def prepare():
    CLEAN.mkdir(parents=True, exist_ok=True)
    wide = pd.read_csv(RAW / "demo_energy.csv")
    main = wide.melt(id_vars="region", var_name="month", value_name="consumption")
    main["month"] = pd.to_datetime(main["month"], format="%Y-%m")
    main["region"] = main["region"].astype("category")
    main.to_parquet(CLEAN / "main.parquet", index=False)

    # Үш жылға арналған жасанды мысал. 2025 жылғы негізгі кесте бөлек сақталады.
    years = []
    for year in (2023, 2024, 2025):
        part = main.copy()
        part["region"] = part["region"].astype(object)
        part["month"] = part["month"] + pd.DateOffset(years=year - 2025)
        part["consumption"] = (part["consumption"] + (year - 2025) * 3).astype(float)
        years.append(part)
    demo = pd.concat(years, ignore_index=True)
    events = pd.read_csv(TRAIN / "meter_checks.csv", parse_dates=["month"])
    for row in events.itertuples():
        mask = demo["region"].eq(row.region) & demo["month"].eq(row.month)
        demo.loc[mask, "consumption"] = row.reading
    # Бос мәннің механизмі тек белгілі өңір мен күнтізбелік айға тәуелді.
    missing = demo.region.eq("Астана") & demo.month.dt.month.isin([2, 3])
    demo.loc[missing, "consumption"] = float("nan")
    demo.loc[demo.region.eq("Қарағанды облысы") & demo.month.eq("2024-09-01"), "consumption"] = -18

    aliases = {"Алматы": " алматы қ. ", "Астана": "Нұр-Сұлтан",
               "Қарағанды облысы": "ҚАРАҒАНДЫ ОБЛ.", "Павлодар облысы": "Павлодар  обл."}
    use_alias = demo.month.dt.month.isin([1, 7, 10])
    demo.loc[use_alias, "region"] = demo.loc[use_alias, "region"].map(aliases)
    exact = demo.iloc[[0, 1]].copy()
    alternate = demo.iloc[[2]].assign(region="Қарағанды облысы")
    pd.concat([demo, exact, alternate], ignore_index=True).to_parquet(TRAIN / "main.parquet", index=False)


if __name__ == "__main__":
    prepare()
