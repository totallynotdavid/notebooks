```python hidden
import json
from pathlib import Path

import numpy as np
from quire import md, table
from quire import plot as P

DATA = json.loads(
    (Path(__file__).resolve().parent / "data" / "peru_earth_engine.json").read_text()
)
```

# Earth Engine over Peru

This article compares Lima, Cusco and Iquitos with three Google Earth Engine
products: SRTM elevation, MODIS MCD12Q1 land cover and MODIS MOD11A1 land
surface temperature.

Earth Engine queries need an account and a network connection, so the article
reads their results from `data/peru_earth_engine.json`. To repeat them, set
`EE_PROJECT` in `topics/remote-sensing/.env` and run `prepare_earth_engine.py`,
which rewrites that file.

```python hidden
md(
    f"""
    The file was generated on {DATA["generated_on"]}. All coordinates are in
    degrees, as longitude and latitude.
    """
)
```

## The three places

```python hidden
table(
    ["place", "region", "longitude", "latitude"],
    [
        [p["name"], p["description"], f"{p['longitude']:.4f}", f"{p['latitude']:.4f}"]
        for p in DATA["places"]
    ],
)
```

## SRTM elevation

```python hidden
elevation = DATA["datasets"]["elevation"]
md(
    f"""
    The SRTM mission measured elevation in February 2000. The
    `{elevation["id"]}` dataset has a resolution of one arc second, about 30 m.
    """
)
```

```python hidden
table(
    ["place", "elevation (m)"],
    [[e["place"], e["elevation_m"]] for e in DATA["elevation"]],
)
```

## MODIS land cover

```python hidden
land_cover = DATA["datasets"]["land_cover"]
md(
    f"""
    The class comes from the `LC_Type1` band (IGBP classification) of
    `{land_cover["id"]}`, dated {land_cover["date"]}, in the 500 m pixel that
    contains each point.
    """
)
```

```python hidden
table(
    ["place", "code", "class"],
    [[c["place"], c["class_code"], c["class_name"]] for c in DATA["land_cover"]],
)
```

## Monthly land surface temperature

MOD11A1 gives the daytime land surface temperature every day in 1 km pixels. The
page keeps only the pixels whose `QC_Day` has bits 0-1 at 00 (temperature
produced with good quality) and bit 2 at 0, which rules out the value 1 ("other
quality") of the data quality flag in bits 2-3. The values are multiplied by the
0.02 K scale and converted to °C. Each point is the mean, within a 5 km radius,
of the month's median composite.

```python
MONTHS = "January February March April May June July August September October November December".split()
places = [p["name"] for p in DATA["places"]]
lst = {
    place: np.array(
        [
            np.nan if r["lst_celsius"] is None else r["lst_celsius"]
            for r in DATA["land_surface_temperature"]
            if r["place"] == place
        ]
    )
    for place in places
}
```

```python hidden
month = np.arange(1, 13)
P.figure(
    *(P.line(x=month, y=lst[place], series=place, marker="circle") for place in places),
    title="MODIS MOD11A1: daytime land surface temperature in 2025",
    x={"label": "month of 2025 (1 = January)", "ticks": month.tolist()},
    y={"label": "temperature (°C)"},
    grid=True,
)
```

```python hidden
no_data = [MONTHS[i] for i in np.flatnonzero(np.isnan(lst["Lima"]))]
height = {e["place"]: e["elevation_m"] for e in DATA["elevation"]}
others = np.array([lst[place] for place in places if place != "Cusco"])
cusco_coldest = bool(np.all(lst["Cusco"] < np.nanmin(others, axis=0)))
spread = {place: np.nanmax(lst[place]) - np.nanmin(lst[place]) for place in places}
md(
    f"""
    In {", ".join(no_data[:-1])} and {no_data[-1]} no day passes the quality
    filter within Lima's radius, so those months are empty. Cusco, at
    {height["Cusco"]} m, is
    {"the coldest of the three in every month with data" if cusco_coldest else "colder than the other two only in some months"}.
    Between its warmest and coldest month, Cusco varies by {spread["Cusco"]:.1f}
    °C, Iquitos by {spread["Iquitos"]:.1f} °C and Lima, without its empty months,
    by {spread["Lima"]:.1f} °C.
    """
)
```
