```python hidden
from pathlib import Path

import numpy as np
import rasterio
from quire import md
from quire import plot as P
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds

SCENE = (
    Path(__file__).resolve().parent / "data" / "landsat_scene_007068_20240427_dn.tif"
)
```

# Reading a Landsat raster with rasterio

Rasterio opens a raster as a _dataset_ with one or more bands. This article
opens a clip of a Landsat 8 scene, reads its metadata, loads the bands as NumPy
arrays and computes a vegetation index from them.

The clip is in `data/`. `prepare_landsat.py` generates it from Google Earth
Engine, with `EE_PROJECT` set in `topics/remote-sensing/.env`.

## Metadata

```python
with rasterio.open(SCENE) as dataset:
    bands = dataset.read()
    nodata = dataset.nodata
    metadata = {
        "count": dataset.count,
        "width": dataset.width,
        "height": dataset.height,
        "dtype": dataset.dtypes[0],
        "crs": dataset.crs,
        "transform": dataset.transform,
        "res": dataset.res,
        "descriptions": dataset.descriptions,
        "tags": dataset.tags(),
    }
```

```python hidden
t = metadata["transform"]
epsg = metadata["crs"].to_epsg()
hemisphere = {326: "north", 327: "south"}[epsg // 100]
negative_y = (
    ". The clip lies south of the equator, so its $y$ coordinate is negative"
    " in this zone"
    if hemisphere == "north" and t.f < 0
    else ""
)
md(
    f"""
    - Product: `{metadata["tags"]["LANDSAT_PRODUCT_ID"]}`, from the
      `{metadata["tags"]["EARTH_ENGINE_COLLECTION"]}` collection.
    - Size: {metadata["width"]} columns by {metadata["height"]} rows.
    - Bands: {metadata["count"]}, named `{", ".join(metadata["descriptions"])}`.
    - Data type: `{metadata["dtype"]}`. NoData value: `{nodata}`.
    - CRS: `{metadata["crs"]}`, UTM zone {epsg % 100} {hemisphere}{negative_y}.
    - Pixel size: {metadata["res"][0]:.0f} m. The top-left corner is at
      ({t.c:.0f}, {t.f:.0f}) m.
    """
)
```

The affine transform maps a row and a column to CRS coordinates. It locates any
pixel:

```python
row, column = 186, 219
x, y = metadata["transform"] * (column + 0.5, row + 0.5)
```

```python hidden
md(f"The centre of pixel ({row}, {column}) is at x = {x:.0f} m, y = {y:.0f} m.")
```

## NoData

Rasterio reports the NoData value but does not apply it: `read()` returns the
whole array. A NumPy masked array leaves those pixels out of every calculation.

```python
masked = np.ma.masked_equal(bands, nodata)
```

```python hidden
md(
    f"""
    This clip has {int(masked.mask.sum())} NoData pixels, so the mask excludes
    nothing. At the edge of a full scene, the value 0 marks the pixels outside
    the satellite's swath.
    """
)
```

## Band values

The collection is level 1: each value is a digital number (DN) quantised to 16
bits, not a reflectance. The median of each band in the clip is:

```python hidden
NAMES = {
    "B1": "coastal aerosol (0.44 µm)",
    "B2": "blue (0.48 µm)",
    "B3": "green (0.56 µm)",
    "B4": "red (0.65 µm)",
    "B5": "NIR (0.86 µm)",
    "B6": "SWIR 1 (1.61 µm)",
    "B7": "SWIR 2 (2.20 µm)",
}
median = np.ma.median(masked.reshape(len(bands), -1), axis=1)
P.figure(
    P.barY(
        x=[NAMES[b] for b in metadata["descriptions"]],
        y=np.asarray(median, dtype=float),
        fill="currentColor",
        fillOpacity=0.6,
    ),
    title="Median of each band",
    x={"label": None, "domain": list(NAMES.values()), "tickRotate": -20},
    y={"label": "DN", "grid": True},
    marginBottom=70,
)
```

## Vegetation index

The NDVI compares red light, which chlorophyll absorbs, with near infrared,
which leaves reflect:

$$\mathrm{NDVI} = \frac{\mathrm{NIR} - \mathrm{red}}{\mathrm{NIR} + \mathrm{red}}$$

Computed from DN, the index is not the reflectance NDVI. Each band has its own
gain and offset, so a pixel's value shifts and thresholds published for
reflectance do not apply as they stand.

```python
red = masked[3].astype(float)
nir = masked[4].astype(float)
ndvi = (nir - red) / (nir + red)
```

```python hidden
step = 2
view = ndvi[::step, ::step].filled(np.nan)
view_height, view_width = view.shape
P.figure(
    P.raster(
        fill=view.ravel(),
        width=view_width,
        height=view_height,
        x1=0,
        y1=0,
        x2=metadata["width"],
        y2=metadata["height"],
        imageRendering="pixelated",
    ),
    title="NDVI of the clip (every second pixel)",
    color={"scheme": "BrBG", "domain": [-0.5, 0.5], "legend": True, "label": "NDVI"},
    x={"label": "column", "domain": [0, metadata["width"]]},
    y={"label": "row", "domain": [metadata["height"], 0]},
    aspectRatio=1,
    width=560,
    digits=2,
)
```

```python hidden
bounds = array_bounds(metadata["height"], metadata["width"], metadata["transform"])
west, south, east, north = transform_bounds(metadata["crs"], "EPSG:4326", *bounds)
acquired = metadata["tags"]["LANDSAT_PRODUCT_ID"].split("_")[3]
negative = float((ndvi < 0).mean())
md(
    f"""
    The clip covers {(bounds[2] - bounds[0]) / 1000:.1f} km by
    {(bounds[3] - bounds[1]) / 1000:.1f} km of the central Peruvian Andes,
    centred on {-(south + north) / 2:.2f}° S and {-(west + east) / 2:.2f}° W.
    The scene was acquired on {acquired[:4]}-{acquired[4:6]}-{acquired[6:]}.
    The median index is {float(np.ma.median(ndvi)):.2f}, and
    {float((ndvi > 0.3).mean()):.0%} of the pixels exceed 0.3. In the
    {negative:.1%} with a negative index, the red DN is higher than the NIR DN.
    """
)
```
