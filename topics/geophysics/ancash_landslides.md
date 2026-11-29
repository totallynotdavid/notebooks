```python hidden
import json
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from quire import md, table
from quire import plot as P

DATA = Path(__file__).resolve().parent / "data" / "ancash"


def wrap(text, width=34):
    """Split a long label into lines; Plot draws each line of the axis."""
    return textwrap.fill(text, width)
```

# Landslides in Áncash

Geologists call landslides, rock falls and debris flows _mass movements_: rock,
soil or debris moving downslope under gravity. This article uses the national
inventory of geological hazards kept by INGEMMET, Peru's geological survey, to
answer three questions about the Áncash region:

- which mass movements have been recorded, and how often;
- which provinces hold the most records;
- which factors condition debris flows, the debris and mud flows known in Peru
  as _huaicos_.

## The data

The data are the layer `SERV_PELIGROS_GEOLOGICOS/MapServer/0` of GeoCatMin
(INGEMMET), filtered with `NM_DPTO='Ancash'`. A copy is stored next to the
article and `data/ancash/NOTE.md` describes it. To download the current data:

```sh
uv run --directory topics/geophysics python -m ingemmet_hazards.inventory
```

```python
inventory = json.loads((DATA / "ancash_hazards.geojson").read_text())
domains = json.loads((DATA / "domains.json").read_text())
english = json.loads((DATA / "english_names.json").read_text())
records = [f["properties"] for f in inventory["features"]]
lon, lat = np.array([f["geometry"]["coordinates"] for f in inventory["features"]]).T


def decode(code, field):
    if code in english.get(field, {}):
        return english[field][code]
    return domains[field].get(code, f"{code} (not in the domain)")


# Only codes 1504 and 1505 are debris and mud flows. Outburst floods and
# avalanches have other codes and are not counted.
DEBRIS_FLOW = {"1000|1500|1504", "1000|1500|1505"}

kind = [decode(r["TIP_PELIGRO"], "TIP_PELIGRO") for r in records]
subtype = [
    decode(r["NOM_PELIGRO"], "NOM_PELIGRO") if r["NOM_PELIGRO"] else "No subtype"
    for r in records
]
province = [r["NM_PROV"] for r in records]
debris_flow = np.array([r["NOM_PELIGRO"] in DEBRIS_FLOW for r in records])
```

```python hidden
md(
    f"""
    There are {len(records)} records, all points in WGS84 with
    {len(records[0])} attributes. The coded attributes (`TIP_PELIGRO`,
    `NOM_PELIGRO`, `FACT_SITIO`, `FACT_GEOGR`, `FACT_ANTRO`) are decoded with
    the layer's domains, which name each code in Spanish.
    `data/ancash/english_names.json` gives the English name of each code. A
    code the layer uses but its domain does not define is shown as it is,
    marked *not in the domain*, because there is no basis to invent a name for
    it.
    """
)
```

## Types of mass movement

```python hidden
codes = Counter(r["COD_PELIGRO"] for r in records)
split = ", ".join(f"`{c}` in {n}" for c, n in codes.most_common())
md(
    f"""
    {"`COD_PELIGRO` is `1000` (mass movements) in every record." if set(codes) == {"1000"} else f"`COD_PELIGRO` is {split} records."}
    `TIP_PELIGRO` separates the types and `NOM_PELIGRO` the subtypes.
    """
)
```

```python hidden
by_kind = Counter(kind).most_common()
table(
    ["type", "records", "share"],
    [[t, n, f"{n / len(kind):.1%}"] for t, n in by_kind],
)
```

```python hidden
by_subtype = Counter(subtype).most_common()
top = by_subtype[:12]
P.figure(
    P.barX(
        x=[n for _, n in top],
        y=[wrap(s) for s, _ in top],
        sort={"y": "-x"},
    ),
    title="The 12 most recorded subtypes",
    x={"label": "records", "grid": True},
    y={"label": None},
    marginLeft=230,
    height=420,
)
```

```python hidden
undefined = sum(n for s, n in by_subtype if "not in the domain" in s)
no_subtype = dict(by_subtype)["No subtype"]
largest = next(
    s for s, _ in by_subtype if "not in the domain" not in s and s != "No subtype"
)
md(
    f"""
    The most recorded named subtype is *{largest.lower()}*. {undefined}
    records carry a subtype code the layer's domain does not define, and
    {no_subtype} have no subtype.
    """
)
```

## The most affected provinces

The count uses the province named in each record (`NM_PROV`). The simplified
province polygons are used only to draw the map.

```python
by_province = Counter(province).most_common()
debris_flows_in = Counter(p for p, d in zip(province, debris_flow, strict=True) if d)
main_kind = {
    p: Counter(t for q, t in zip(province, kind, strict=True) if q == p).most_common(1)[
        0
    ][0]
    for p, _ in by_province
}
```

```python hidden
table(
    ["province", "records", "debris flows", "% debris flows", "main type"],
    [
        [p, n, debris_flows_in[p], f"{debris_flows_in[p] / n:.0%}", main_kind[p]]
        for p, n in by_province
    ],
)
```

```python hidden
names = [p for p, _ in by_province]
P.figure(
    P.barX(
        x=[debris_flows_in[p] for p in names]
        + [n - debris_flows_in[p] for p, n in by_province],
        y=names * 2,
        fill=["Debris flows"] * len(names) + ["Other movements"] * len(names),
    ),
    title="Records per province",
    x={"label": "records", "grid": True},
    y={"label": None, "domain": names},
    color={"legend": True},
    marginLeft=170,
    height=480,
)
```

## Map of the provinces

```python
peru = json.loads((DATA / "peru_provincial_simple.geojson").read_text())
counted = {p.upper(): n for p, n in by_province}
provinces = [
    f for f in peru["features"] if f["properties"]["NOMBPROV"].upper() in counted
]
shapes = [shapely.geometry.shape(f["geometry"]) for f in provinces]
# The simplified polygons need a 0.1° margin to take in points that fall just
# outside their borders.
region = shapely.union_all(shapes).buffer(0.1)
inside = shapely.contains_xy(region, lon, lat)
```

```python hidden
labels = [shape.representative_point() for shape in shapes]
name_of = {p.upper(): p for p, _ in by_province}
map_names = [name_of[f["properties"]["NOMBPROV"].upper()] for f in provinces]
bounds = shapely.union_all(shapes).bounds
most = max(counted.values())


def grey(n):
    """A darker grey the more records the province has."""
    level = round(240 - 110 * n / most)
    return f"#{level:02x}{level:02x}{level:02x}"


# Literal colours: the province fill and the points share Plot's colour scale,
# which does not mix numbers with categories.
group = np.where(debris_flow, "#d62728", "#1f77b4")
# Other movements go first so the debris flows are drawn on top.
order = np.argsort(debris_flow[inside], kind="stable")
P.figure(
    P.geo(
        [f["geometry"] for f in provinces],
        fill=[grey(counted[f["properties"]["NOMBPROV"].upper()]) for f in provinces],
        stroke="#888",
        strokeWidth=0.6,
        title=map_names,
    ),
    P.dot(
        x=lon[inside][order],
        y=lat[inside][order],
        stroke=group[inside][order],
        r=1.8,
        strokeOpacity=0.8,
        tip=False,
    ),
    P.text(
        x=[p.x for p in labels],
        y=[p.y for p in labels],
        text=[f"{p}\n{counted[p.upper()]}" for p in map_names],
        fontSize=9,
        fill="#222",
        stroke="white",
        strokeWidth=3,
        paintOrder="stroke",
    ),
    title="Records per province and the location of each point",
    projection={
        "type": "mercator",
        "domain": {
            "type": "MultiPoint",
            "coordinates": [list(corner) for corner in np.reshape(bounds, (2, 2))],
        },
    },
    color={"type": "identity"},
    width=560,
)
```

Red points are debris flows and blue points are the other movements. A
province's grey darkens with its number of records.

```python hidden
outside = [
    f"{r['COD_INV']} ({r['NM_PROV']})"
    for r, d in zip(records, inside, strict=True)
    if not d
]
md(
    f"""
    {len(outside)} record(s) have coordinates outside Áncash and are not
    drawn: {", ".join(outside)}. Their province still counts in the tables.
    """
)
```

## What conditions debris flows

Each record can cite several factors. The charts show the share of debris flows
that cite each factor, next to the share of the other mass movements, to see
which factors set debris flows apart.

- `FACT_SITIO`: ground conditions (rock, soil, slope).
- `FACT_GEOGR`: the geographic setting, which includes rainfall, glacier melt
  and seismicity.
- `FACT_ANTRO`: human intervention.

```python
def cited(field, record):
    """The distinct factors a record cites, decoded."""
    codes = {c.strip() for c in (record[field] or "").split(",") if c.strip()}
    return {decode(c, field) for c in codes}


def shares(field):
    """Percentage of debris flows and of other movements that cite each factor."""
    groups = {"Debris flows": debris_flow, "Other movements": ~debris_flow}
    result = {}
    for name, mask in groups.items():
        count = Counter(
            f for r, m in zip(records, mask, strict=True) if m for f in cited(field, r)
        )
        result[name] = {f: 100 * n / mask.sum() for f, n in count.items()}
    factors = sorted(
        set(result["Debris flows"]) | set(result["Other movements"]),
        key=lambda f: -result["Debris flows"].get(f, 0),
    )
    return {f: {g: result[g].get(f, 0.0) for g in groups} for f in factors}


site = shares("FACT_SITIO")
setting = shares("FACT_GEOGR")
human = shares("FACT_ANTRO")
```

```python hidden
def factor_chart(values, title):
    factors = list(values)
    labels = [wrap(f, 40) for f in factors]
    groups = ["Debris flows", "Other movements"]
    x = [values[f][g] for g in groups for f in factors]
    y = labels * 2
    return P.figure(
        P.ruleY(
            y=labels,
            x1=[values[f]["Debris flows"] for f in factors],
            x2=[values[f]["Other movements"] for f in factors],
            stroke="#999",
        ),
        P.dot(
            x=x,
            y=y,
            fill=[g for g in groups for _ in factors],
            r=4,
        ),
        title=title,
        x={
            "label": "% of the group's records that cite the factor",
            "grid": True,
            "domain": [0, 100],
        },
        y={"label": None, "domain": labels},
        color={"legend": True},
        marginLeft=270,
        height=40 * len(factors) + 70,
        digits=3,
    )


P.grid(
    factor_chart(site, "Site factors (FACT_SITIO)"),
    factor_chart(setting, "Geographic setting and triggers (FACT_GEOGR)"),
)
```

```python hidden
with_human = sum(1 for r in records if (r["FACT_ANTRO"] or "").strip())
md(
    f"""
    Only {with_human} of the {len(records)} records cite a human factor, so a
    table is enough:
    """
)
```

```python hidden
table(
    ["human factor (FACT_ANTRO)", "% of debris flows", "% of other movements"],
    [
        [f, f"{v['Debris flows']:.1f}", f"{v['Other movements']:.1f}"]
        for f, v in human.items()
    ],
)
```

```python hidden
n_debris_flows = int(debris_flow.sum())
no_human = sum(
    1 for r, d in zip(records, debris_flow, strict=True) if d and not r["FACT_ANTRO"]
)


def widest_gap(values):
    gaps = {
        f: v["Debris flows"] - v["Other movements"]
        for f, v in values.items()
        if "not in the domain" not in f
    }
    factor = max(gaps, key=gaps.get)
    return factor, gaps[factor]


site_factor, site_gap = widest_gap(site)
setting_factor, setting_gap = widest_gap(setting)
first_three = ", ".join(f"*{f.lower()}*" for f in list(site)[:3])
rainfall = {
    f: setting.get(f, {"Debris flows": 0.0})["Debris flows"]
    for f in ["Heavy rainfall", "Prolonged rainfall"]
}
code_11 = decode("11", "FACT_GEOGR")
md(
    f"""
    What the charts show, over {n_debris_flows} debris flows:

    - The site factors debris flows cite most are {first_three}.
    - The site factor with the widest lead for debris flows over the other
      movements is *{site_factor.lower()}*, at {site_gap:.0f} percentage
      points. In the geographic setting it is *{setting_factor.lower()}*, at
      {setting_gap:.0f} points.
    - Heavy rainfall appears in {rainfall["Heavy rainfall"]:.0f} % of debris
      flows and prolonged rainfall in {rainfall["Prolonged rainfall"]:.0f} %.
      Code `11` of `FACT_GEOGR` is cited by
      {setting[code_11]["Debris flows"]:.0f} % of debris flows, and the
      layer's domain does not define it, so it cannot be read as rainfall or
      as any other factor.
    - {no_human} of the {n_debris_flows} debris flows record no human factor,
      so that field describes few cases and cannot compare the groups.
    """
)
```

```python hidden
years = [r["FECHA"][:4] if r["FECHA"] else None for r in records]
year, n_year = Counter(years).most_common(1)[0]
study = Counter(
    r["TIESTU_ANO"] for r, y in zip(records, years, strict=True) if y == year
).most_common(1)[0][0]
md(
    f"""
    ## How to read these counts

    This is a field inventory, not a catalogue of events. {n_year} of the
    {len(records)} records ({n_year / len(records):.0%}) are dated {year}, and
    the most frequent study among them is «{study}». The differences between
    provinces reflect in part where the field work was done, as well as where
    the movements happen. The layer gives neither the volume nor the damage of
    each event, so a higher count does not mean a higher risk.
    """
)
```
