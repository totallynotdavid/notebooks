```python hidden
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from xml.dom import minidom

import numpy as np
from correction import (
    BIAS,
    GAIN,
    XML_PATH,
    configure_sixs,
    load_clip,
    load_inputs,
    load_metadata,
    run_correction,
)
from gf1pms import BANDS
from Py6S import AtmosCorr, Wavelength
from quire import cache, md, table
from quire import plot as P

# Py6S deletes its temporary input after each run. Using the article's
# directory keeps it out of the system temporary directory.
tempfile.tempdir = str(Path(__file__).resolve().parent)


def colours(rgb, low, high):
    """Hex colours of a (3, rows, columns) image stretched between low and high."""
    scaled = np.clip((rgb - low) / (high - low), 0, 1)
    levels = np.round(np.nan_to_num(scaled) * 255).astype(int).reshape(3, -1)
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in levels.T]
```

# Atmospheric correction of a GaoFen-1 image with 6S

The PMS sensor on the Chinese GaoFen-1 satellite measures four multispectral
bands: blue, green, red and near infrared (NIR). It measures radiance at the top
of the atmosphere, which mixes the light the surface reflects with the light the
atmosphere scatters towards the sensor. Atmospheric correction estimates the
surface reflectance by removing that contribution with the 6S model, introduced
in [radiative transfer with 6S](../radiative-transfer-6s/).

The article uses a 512 × 512 pixel clip of a GF-1D scene over the Peruvian
Amazon, near Iquitos. The full scene is in a Google Drive folder. `prepare.py`
downloads it, cuts the clip and queries Earth Engine for the atmosphere on the
acquisition date.

## The scene

```python
sensor, profile = load_clip()
metadata = load_metadata()
inputs = load_inputs()
values = inputs["values"]
```

```python hidden
def solar_time(utc):
    """Mean solar time at the longitude of the scene centre."""
    local = utc + timedelta(hours=metadata["longitude"] / 15)
    return f"{local:%H:%M}"


md(
    f"""
    - Acquisition: {metadata["date"]:%Y-%m-%d %H:%M} UTC. The XML file gives
      China Standard Time (UTC+8), which is converted to UTC for 6S and Earth
      Engine. The mean solar time at the scene is then
      {solar_time(metadata["date"])}. Read as UTC, it would be
      {solar_time(metadata["date"] + timedelta(hours=8))}, and the Sun would
      not be {metadata["solar_zenith"]:.0f}° from the zenith.
    - Scene centre: {abs(metadata["latitude"]):.3f}° S,
      {abs(metadata["longitude"]):.3f}° W.
    - Clip: {sensor.shape[2]} × {sensor.shape[1]} pixels of
      {profile["transform"].a:.0f} m, in `{profile["crs"]}`.
    - Solar zenith angle: {metadata["solar_zenith"]:.1f}°. View zenith angle:
      {metadata["view_zenith"]:.1f}°.
    """
)
```

## Radiometric calibration

Each pixel stores a digital number (DN). The China Centre for Resources
Satellite Data and Application (CRESDA) publishes, every year and for each
satellite and band, a gain $g$ and an offset that convert DN to radiance in W
m⁻² sr⁻¹ µm⁻¹: $L = g \cdot \mathrm{DN} + \text{offset}$. For the GF-1D PMS the
offset is 0. Each row of the CRESDA table applies to one gain mode and one
integration level, and the row used must match those of the product.

```python hidden
xml = minidom.parse(str(XML_PATH))


def field(name):
    return xml.getElementsByTagName(name)[0].firstChild.data.strip()


md(
    f"""
    This scene's XML gives the gain modes `{field("GainMode")}` and the
    integration levels `{field("IntegrationLevel")}`, band by band. In tables 2
    to 5 of the CRESDA file `GF1D.docx` (annex 2, historical coefficients from
    2008 to 2025) they match the second 2020 row, for day 847 after launch. Its
    gains are the ones in `correction.py`.
    """
)
```

Three mistakes change the result without any warning: dividing the DN by the
gain instead of multiplying, using the GF-1 coefficients on a GF-1D scene, and
reading the XML time as UTC.

```python hidden
NAMES = ["blue", "green", "red", "NIR"]
table(
    ["band", "range (µm)", "gain", "median DN"],
    [
        [
            name,
            f"{BANDS[f'B{i + 1}'][0]:.3f}–{BANDS[f'B{i + 1}'][1]:.3f}",
            f"{GAIN[i]:.4f}",
            f"{np.median(sensor[i]):.0f}",
        ]
        for i, name in enumerate(NAMES)
    ],
)
```

## The atmosphere on the day

6S needs the state of the atmosphere over the scene. `prepare.py` takes it from
Earth Engine at the scene centre and the acquisition time:

```python hidden
sources = inputs["datasets"]
table(
    ["variable", "value", "Earth Engine dataset"],
    [
        ["elevation (km)", values["elevation_km"], f"`{sources['elevation']}`"],
        [
            "water vapour (g/cm²)",
            f"{values['water_vapour_g_cm2']:.2f}",
            f"`{sources['water_vapour']}`",
        ],
        ["ozone (cm-atm)", values["ozone_atm_cm"], f"`{sources['ozone']}`"],
        [
            "AOD at 550 nm",
            values["aerosol_optical_depth_550"],
            f"`{sources['aerosol']}`",
        ],
    ],
)
```

## Correction with 6S

6S runs once per band, with the sensor's spectral response. Each run gives the
path radiance $L_p$ (light the atmosphere scatters towards the sensor), the
upward gaseous and scattering transmittances $T_g$ and $T_s$, and the direct and
diffuse irradiance at the ground, $E_\mathrm{dir}$ and $E_\mathrm{dif}$. The
surface reflectance is

$$\rho = \frac{\pi \, (L - L_p)}{T_g \, T_s \, (E_\mathrm{dir} + E_\mathrm{dif})}$$

The formula assumes a Lambertian surface and leaves out the light that bounces
between the ground and the atmosphere. 6S's own Lambertian inversion includes it
through the atmosphere's spherical albedo $S$: it computes $y = x_a L - x_b$ and
gives $\rho = y / (1 + S\,y)$, with coefficients $x_a$ and $x_b$ from the same
run.

```python
@cache
def sixs_coefficients(band, metadata, values):
    sixs = configure_sixs(metadata, {"values": values})
    sixs.wavelength = Wavelength(*BANDS[band])
    sixs.run()
    o = sixs.outputs
    return SimpleNamespace(
        path=o.atmospheric_intrinsic_radiance,
        gases=o.trans["global_gas"].upward,
        scattering=o.trans["total_scattering"].upward,
        irradiance=o.direct_solar_irradiance + o.diffuse_solar_irradiance,
        # Factor that converts radiance to top-of-atmosphere reflectance.
        a_toa=o.apparent_reflectance / o.apparent_radiance,
    )


coefficients = [sixs_coefficients(f"B{i + 1}", metadata, values) for i in range(4)]
reflectance = run_correction(sensor, metadata, inputs)
```

```python hidden
radiance = sensor.astype(float) * GAIN[:, None, None] + BIAS[:, None, None]
fraction = [c.path / float(np.median(radiance[i])) for i, c in enumerate(coefficients)]
table(
    [
        "band",
        "median L",
        "L_p",
        "L_p / L",
        "T_g T_s",
        "E_dir + E_dif (W m⁻² µm⁻¹)",
    ],
    [
        [
            name,
            f"{np.median(radiance[i]):.1f}",
            f"{c.path:.1f}",
            f"{fraction[i]:.0%}",
            f"{c.gases * c.scattering:.3f}",
            f"{c.irradiance:.0f}",
        ]
        for i, (name, c) in enumerate(zip(NAMES, coefficients, strict=True))
    ],
)
```

```python hidden
md(
    f"""
    Radiances are in W m⁻² sr⁻¹ µm⁻¹. In the blue, the path radiance is
    {fraction[0]:.0%} of the median radiance the sensor measures: it is light
    scattered by the atmosphere, not reflected by the forest. In the NIR the
    fraction falls to {fraction[3]:.0%}: the path radiance drops from
    {coefficients[0].path:.1f} to {coefficients[3].path:.1f} and the measured
    radiance rises to {np.median(radiance[3]):.1f}.
    """
)
```

```python hidden
@cache
def sixs_inversion(band, median_radiance, metadata, values):
    sixs = configure_sixs(metadata, {"values": values})
    sixs.wavelength = Wavelength(*BANDS[band])
    sixs.atmos_corr = AtmosCorr.AtmosCorrLambertianFromRadiance(median_radiance)
    sixs.run()
    o = sixs.outputs
    y = o.coef_xa * median_radiance - o.coef_xb
    return y / (1 + o.coef_xc * y)


def formula(i):
    c = coefficients[i]
    L = float(np.median(radiance[i]))
    return np.pi * (L - c.path) / (c.gases * c.scattering * c.irradiance)


inversion = [
    sixs_inversion(f"B{i + 1}", float(np.median(radiance[i])), metadata, values)
    for i in range(4)
]
md(
    f"""
    At the pixel of median radiance, the formula and the 6S inversion give
    {"; ".join(f"{formula(i):.4f} and {inversion[i]:.4f} in the {n}" for i, n in enumerate(NAMES))}.
    In the NIR, the band with the highest reflectance, the formula gives
    {formula(3) / inversion[3] - 1:.0%} more than 6S.
    """
)
```

## Surface reflectance

```python hidden
table(
    ["band", "mean", "median", "maximum"],
    [
        [
            name,
            f"{np.nanmean(reflectance[i]):.3f}",
            f"{np.nanmedian(reflectance[i]):.3f}",
            f"{np.nanmax(reflectance[i]):.3f}",
        ]
        for i, name in enumerate(NAMES)
    ],
)
```

```python hidden
toa = radiance * np.array([c.a_toa for c in coefficients])[:, None, None]


def median_rgb(image):
    return ", ".join(f"{float(np.nanmedian(image[i])):.3f}" for i in (2, 1, 0))


md(
    f"""
    A before-and-after comparison needs the same quantity in both images. 6S
    gives the factor that converts radiance to top-of-atmosphere (TOA)
    reflectance. In the blue, the median reflectance is {np.median(toa[0]):.3f}
    at the TOA and {np.nanmedian(reflectance[0]):.3f} at the surface. The two
    true-colour composites use the same scale, from 0 to 0.15, and show one
    pixel in four. The red, green and blue medians are {median_rgb(toa)} at the
    TOA, where the blue the atmosphere scatters dominates, and
    {median_rgb(reflectance)} at the surface, where green dominates.
    """
)
```

```python hidden
step = 4
view_height, view_width = sensor.shape[1] // step, sensor.shape[2] // step


def composite(image, title):
    rgb = image[[2, 1, 0], ::step, ::step].astype(float)
    return P.figure(
        P.raster(
            fill=colours(rgb, 0.0, 0.15),
            width=view_width,
            height=view_height,
            x1=0,
            y1=0,
            x2=sensor.shape[2],
            y2=sensor.shape[1],
            imageRendering="pixelated",
        ),
        title=title,
        x={"axis": None},
        y={"axis": None, "domain": [sensor.shape[1], 0]},
        aspectRatio=1,
        width=420,
    )


P.grid(
    composite(toa, "Top-of-atmosphere reflectance"),
    composite(reflectance, "Surface reflectance (6S)"),
)
```

## NDVI

With corrected reflectance, the NDVI is a physical property of the surface:

```python
ndvi = (reflectance[3] - reflectance[2]) / (reflectance[3] + reflectance[2])
```

```python hidden
P.figure(
    P.raster(
        fill=ndvi[::step, ::step].ravel(),
        width=view_width,
        height=view_height,
        x1=0,
        y1=0,
        x2=sensor.shape[2],
        y2=sensor.shape[1],
        imageRendering="pixelated",
    ),
    title="NDVI of the corrected reflectance",
    color={"scheme": "BrBG", "domain": [-1, 1], "legend": True, "label": "NDVI"},
    x={"axis": None},
    y={"axis": None, "domain": [sensor.shape[1], 0]},
    aspectRatio=1,
    width=480,
    digits=2,
)
```

```python hidden
river = ndvi < 0.2
md(
    f"""
    The median NDVI is {float(np.nanmedian(ndvi)):.2f}, and
    {float(np.nanmean(ndvi > 0.6)):.0%} of the pixels exceed 0.6. Pixels with
    an NDVI below 0.2 are {float(river.mean()):.0%} of the clip. Their median
    NDVI is {round(float(np.nanmedian(ndvi[river])), 2) + 0.0:.2f}: they reflect
    almost as much in the red ({float(np.nanmedian(reflectance[2][river])):.2f})
    as in the NIR ({float(np.nanmedian(reflectance[3][river])):.2f}).
    """
)
```
