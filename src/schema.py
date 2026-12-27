import numpy as np
import pandas as pd
import pandera.pandas as pa

from .prepare import RAW

REGIONS = pd.read_csv(RAW / "demo_regions.csv")["region"].tolist()
KEY = ["region", "month"]

SCHEMA = pa.DataFrameSchema(
    {
        "region": pa.Column(str, pa.Check.isin(REGIONS)),
        "month": pa.Column(pa.DateTime, pa.Check(lambda s: s.dt.is_month_start & s.eq(s.dt.normalize()), name="month_start")),
        "consumption": pa.Column(float, [pa.Check.ge(0), pa.Check(np.isfinite, name="finite")]),
        "consumption_imputed": pa.Column(bool),
    },
    unique=KEY,
    strict=True,
    coerce=False,
    name="EnergyKZ",
)
