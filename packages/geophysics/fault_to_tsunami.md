```python hidden
from pathlib import Path

import contourpy
import numpy as np
from quire import md, table
from quire import plot as P
from tsunamis import mansinha, okada
from tsunamis.faults import (
    InversionFormat,
    fault_plane,
    local_xy,
    metres_per_degree,
    papazachos_scaling,
    subfaults_from_inversion,
    to_local,
)
from tsunamis.grid import read_grid
from tsunamis.kajiura import kajiura_filter

DATA = Path(__file__).resolve().parent / "data"


def field(values, x, y, step, decimals=2, **options):
    """Raster of a field (rows in increasing y), keeping one cell every `step`.

    The browser smooths the image when it scales it, so a smooth field looks
    continuous even from a coarse sample.
    """
    sample = values[::step, ::step]
    xs, ys = x[::step], y[::step]
    dx, dy = (xs[1] - xs[0]) / 2, (ys[1] - ys[0]) / 2
    return P.raster(
        fill=np.round(sample, decimals).ravel(),
        width=sample.shape[1],
        height=sample.shape[0],
        x1=xs[0] - dx,
        x2=xs[-1] + dx,
        y1=ys[0] - dy,
        y2=ys[-1] + dy,
        **options,
    )


def contours(x, y, values, level, step=3):
    """Contour lines as one polyline, broken with NaN between pieces."""
    sample = values[::step, ::step]
    pieces = contourpy.contour_generator(x[::step], y[::step], sample).lines(level)
    nan = np.full((1, 2), np.nan)
    return np.concatenate([p for piece in pieces for p in (piece, nan)])


def diverging(limit, label, scheme="RdBu"):
    return {
        "type": "linear",
        "scheme": scheme,
        "reverse": scheme == "RdBu",
        "domain": [-limit, limit],
        "legend": True,
        "label": label,
    }
```

# Initial condition of a tsunami

A subduction earthquake lifts and drops the sea floor as it ruptures. That
motion pushes the water column and sets the tsunami's initial condition. Here
the motion is treated as instantaneous, using the final static deformation. The
article computes it for the 2007 Pisco earthquake in three steps:

1. the vertical deformation of the sea floor with the Okada (1985) model,
   checked against the Mansinha and Smylie (1971) model;
2. the Pisco source as eight subfaults over the GEBCO bathymetry;
3. the Kajiura filter, which carries the sea-floor deformation to the sea
   surface.

## Okada and Mansinha–Smylie

Both models give the surface displacement of an elastic half-space when a
rectangular fault slips. An isotropic elastic medium is described by the two
Lamé constants: $\mu$, the rigidity or shear modulus, and $\lambda$, which
together with $\mu$ sets the response to a change of volume. Mansinha and Smylie
assume a Poisson solid ($\lambda = \mu$, Poisson's ratio 1/4). Okada allows any
relation between the two constants. For a Poisson solid both must give the same
field. Below, the article also measures how far they differ for another crust.

Three angles orient the fault. The strike is the azimuth of its trace, measured
from north. The dip is the inclination of the plane from the horizontal. The
rake is the direction of slip within the plane; 90° is a pure reverse fault.

```python
length, width, top = 160e3, 70e3, 5e3
strike, dip, rake, slip = 310.0, 18.0, 63.0, 3.0
test_fault = okada.Subfault(0.0, 0.0, length, width, top, strike, dip, rake, slip)
x = np.linspace(-250e3, 250e3, 251)
y = np.linspace(-150e3, 300e3, 226)
xx, yy = np.meshgrid(x, y)
uz_okada = okada.vertical_displacement(xx, yy, [test_fault])
uz_poisson = okada.vertical_displacement(xx, yy, [test_fault], ratio=0.5)
uz_ms = mansinha.vertical_displacement(xx, yy, test_fault)
```

```python hidden
md(
    f"""
    The test fault measures {length / 1e3:.0f} × {width / 1e3:.0f} km, with a
    strike of {strike:.0f}°, a dip of {dip:.0f}°, a rake of {rake:.0f}°,
    {slip:.0f} m of slip and its top edge at {top / 1e3:.0f} km depth. Okada
    uses a crust with P waves at {okada.VP / 1e3:.2f} km/s and S waves at
    {okada.VS / 1e3:.2f} km/s.
    """
)
```

```python hidden
# A profile across the strike through the centre of the fault.
az = np.radians(strike + 90.0)
cx = 0.5 * length * np.sin(np.radians(strike)) + 0.5 * width * np.cos(
    np.radians(dip)
) * np.sin(az)
cy = 0.5 * length * np.cos(np.radians(strike)) + 0.5 * width * np.cos(
    np.radians(dip)
) * np.cos(az)
s = np.linspace(-150e3, 250e3, 401)
px, py = cx + s * np.sin(az), cy + s * np.cos(az)
P.grid(
    P.figure(
        field(uz_okada, x / 1e3, y / 1e3, 3),
        P.line(
            x=(cx + s[[0, -1]] * np.sin(az)) / 1e3,
            y=(cy + s[[0, -1]] * np.cos(az)) / 1e3,
            stroke="#222",
            strokeDasharray="4,3",
            tip=False,
        ),
        title="Okada",
        color=diverging(1.3, "uz (m)"),
        x={"label": "east (km)"},
        y={"label": "north (km)"},
        aspectRatio=1,
        width=420,
        digits=3,
    ),
    P.figure(
        P.ruleY([0], stroke="currentColor", strokeOpacity=0.3),
        P.line(
            x=s / 1e3,
            y=okada.vertical_displacement(px, py, [test_fault]),
            series="Okada",
        ),
        P.line(
            x=s / 1e3,
            y=mansinha.vertical_displacement(px, py, test_fault),
            series="Mansinha–Smylie",
            strokeDasharray="5,4",
        ),
        title="Profile along the dashed line",
        x={"label": "distance from the centre, across the strike (km)"},
        y={"label": "uz (m)", "grid": True},
        width=420,
    ),
)
```

```python hidden
md(
    f"""
    The maximum deformation is {uz_okada.max():.2f} m. The two fields differ
    by at most {np.abs(uz_okada - uz_ms).max():.1e} m with that crust, and by
    {np.abs(uz_poisson - uz_ms).max():.1e} m when Okada is evaluated for the
    Poisson solid, where the two formulations must agree.
    """
)
```

## Size of the rupture

The size of an earthquake is measured by its seismic moment $M_0=\mu L W u$, the
product of the rigidity, the rupture area $L\times W$ and the mean slip $u$, in
N m. The moment magnitude is $M_w = (\log_{10} M_0 - 9.1)/1.5$: one more unit of
magnitude is about 32 times more moment. The scaling relations of Papazachos et
al. (2004) for reverse faults in subduction zones give the length and width of
the rupture from the magnitude, for 6.7 ≤ Mw ≤ 9.2: $\log L = 0.55M_w-2.19$ and
$\log W = 0.31M_w-0.63$, with $L$ and $W$ in km. The slip follows from $M_0$
with a rigidity $\mu = 4\times10^{10}$ N/m².

```python hidden
scales = [(mw, papazachos_scaling(mw)) for mw in (7.0, 7.5, 8.0, 8.5, 9.0)]
table(
    ["Mw", "L (km)", "W (km)", "slip (m)", "M0 (N m)"],
    [
        [
            f"{mw:.1f}",
            f"{e.length_km:.0f}",
            f"{e.width_km:.0f}",
            f"{e.slip_m:.2f}",
            f"{e.moment_nm:.2e}",
        ]
        for mw, e in scales
    ],
)
```

```python hidden
slip_ratio = [e.slip_m / 10 ** (0.64 * mw - 2.78 - 2) for mw, e in scales]
ratio_text = (
    f"{slip_ratio[0]:.2f} times the slip of that relation in every row"
    if np.ptp(slip_ratio) < 0.005
    else f"{min(slip_ratio):.2f} to {max(slip_ratio):.2f} times the slip of"
    " that relation"
)
md(
    f"""
    Papazachos et al. also give $\\log u = 0.64M - 2.78$, with $u$ in cm,
    which combines $M_0=\\mu S u$ with their own relation for the area $S$.
    The slip in the table is {ratio_text}.
    """
)
```

## The 2007 Pisco earthquake

Jiménez et al. (2012) obtained the source by inverting nine tide-gauge records,
with non-negative least squares over minutes 20 to 60 of each record. The
rupture area, 180 km by 90 km, is split into eight square subfaults of 45 km,
four along the strike and two along the dip, each with its own slip (their table
3).

```python
subfaults = subfaults_from_inversion(
    np.loadtxt(DATA / "pisco_2007.txt"), InversionFormat.FAULT
)
outlines = [
    fault_plane(
        f.lon,
        f.lat,
        length=f.length,
        width=f.width,
        depth=f.depth,
        strike=f.strike,
        dip=f.dip,
        rake=f.rake,
        slip=f.slip,
    ).outline
    for f in subfaults
]
```

```python hidden
area = sum(f.length * f.width for f in subfaults)
moment = 4.0e10 * sum(f.length * f.width * f.slip for f in subfaults)
mw_source = (np.log10(moment) - 9.1) / 1.5
pisco_scale = papazachos_scaling(mw_source)
first = subfaults[0]
depths = sorted({f.depth / 1e3 for f in subfaults})
table_dip = np.degrees(np.arcsin((depths[1] - depths[0]) / 45))
table(
    ["subfault", "lon (°)", "lat (°)", "depth (km)", "slip (m)"],
    [
        [k + 1, f"{f.lon:.3f}", f"{f.lat:.3f}", f"{f.depth / 1e3:.2f}", f"{f.slip:.2f}"]
        for k, f in enumerate(subfaults)
    ],
)
```

```python hidden
md(
    f"""
    All of them have a strike of {first.strike:.0f}°, a dip of {first.dip:.0f}°
    and a rake of {first.rake:.0f}°. Jiménez et al. say they take the
    mechanism from the Global CMT catalogue, which gives 321°, 28° and 63° for
    the low-angle plane, but the depths in their table belong to another dip.
    The subfaults lie at {depths[0]:.2f} and {depths[1]:.2f} km and measure
    45 km along the dip, so
    $\\delta = \\arcsin({depths[1] - depths[0]:.2f}/45) = {table_dip:.1f}°$.
    The total area is {area / 1e6:.0f} km² and, with
    $\\mu = 4 \\times 10^{{10}}$ Pa as in the paper, the moment is
    {moment:.2e} N m, or Mw {mw_source:.2f}. Jiménez et al. give
    $1.99 \\times 10^{{21}}$ N m and Mw 8.1. For that magnitude, the
    Papazachos et al. relations give a rupture of
    {pisco_scale.length_km:.0f} km by {pisco_scale.width_km:.0f} km with
    {pisco_scale.slip_m:.1f} m of mean slip. The inversion uses 180 km by
    90 km, with a mean slip of {moment / (4.0e10 * area):.1f} m. The area from
    the global relation differs from the inverted one by
    {abs(pisco_scale.length_km * pisco_scale.width_km * 1e6 / area - 1):.0%}.
    """
)
```

## Deformation of the sea floor

```python
grid = read_grid(DATA / "study_grid.npz")
lon0, lat0 = float(grid.lon.mean()), float(grid.lat.mean())
east, north = local_xy(*np.meshgrid(grid.lon, grid.lat), lon0, lat0)
uplift = okada.vertical_displacement(east, north, to_local(subfaults, lon0, lat0))
```

```python hidden
sea = grid.elevation < 0
md(
    f"""
    The study grid is a cut of GEBCO ({grid.source}) from
    {grid.lon[0]:.2f}° to {grid.lon[-1]:.2f}° of longitude and from
    {grid.lat[0]:.2f}° to {grid.lat[-1]:.2f}° of latitude, with 30″ cells
    ({len(grid.lon)} × {len(grid.lat)}). The deformation is evaluated in every
    cell. The coast is the 0 m elevation contour and the grey lines are the
    200, 2000, 4000 and 6000 m isobaths. Over the sea, the maximum uplift is
    {uplift[sea].max():.2f} m and the maximum subsidence is
    {-uplift[sea].min():.2f} m. Jiménez et al. give a maximum of 1.53 m for
    the initial vertical component.
    """
)
```

```python hidden
coast = contours(grid.lon, grid.lat, grid.elevation, 0)
isobaths = np.concatenate(
    [contours(grid.lon, grid.lat, grid.elevation, -h) for h in (200, 2000, 4000, 6000)]
)
fault_edges = np.concatenate([np.vstack([c, [[np.nan, np.nan]]]) for c in outlines])
limit = float(np.abs(uplift).max())
aspect = 1 / np.cos(np.radians(lat0))


def map_of(values, title, color, step=5, decimals=2, figure_width=640):
    return P.figure(
        field(values, grid.lon, grid.lat, step, decimals),
        P.line(
            x=isobaths[:, 0],
            y=isobaths[:, 1],
            stroke="#555",
            strokeOpacity=0.35,
            strokeWidth=0.6,
            tip=False,
        ),
        # The map background is light in both themes, so the coast is dark grey.
        P.line(x=coast[:, 0], y=coast[:, 1], stroke="#222", tip=False),
        P.line(
            x=fault_edges[:, 0],
            y=fault_edges[:, 1],
            stroke="#1b7837",
            strokeWidth=1,
            tip=False,
        ),
        title=title,
        color=color,
        x={"label": "longitude (°)", "domain": [grid.lon[0], grid.lon[-1]]},
        y={"label": "latitude (°)", "domain": [grid.lat[0], grid.lat[-1]]},
        aspectRatio=aspect,
        width=figure_width,
        digits=4,
    )


map_of(
    uplift,
    "Vertical deformation of the sea floor (Okada, 8 subfaults)",
    diverging(limit, "uz (m)"),
)
```

## From the sea floor to the surface: the Kajiura filter

The sea does not copy a sudden deformation of its floor. For an incompressible
ocean of depth $h$, the Fourier transform of the initial surface elevation is
the transform of the uplift divided by $\cosh(kh)$, where $k$ is the wavenumber.
Wavelengths long compared with the depth pass almost unchanged; short ones are
attenuated. Because $h$ varies, the filter is applied at several depth levels
and each cell takes the field interpolated at its local depth. Land is not
filtered.

This is a simpler approximation than that of Abbate et al. (2024), who write the
Kajiura filter for a floor that rises suddenly and evaluate it cell by cell with
the local depth. Here the article only interpolates between fields filtered at
constant depth.

```python
lon_m, lat_m = metres_per_degree(lat0)
step_x = lon_m * float(np.diff(grid.lon).mean())
step_y = lat_m * float(np.diff(grid.lat).mean())
initial_condition = kajiura_filter(uplift, grid.depth, step_x, step_y)
```

```python hidden
change = (initial_condition - uplift) * 100
P.grid(
    map_of(
        initial_condition,
        "Initial condition (Kajiura)",
        diverging(limit, "η (m)"),
        figure_width=420,
    ),
    map_of(
        change,
        "Kajiura − sea floor",
        diverging(float(np.abs(change).max()), "cm", "PuOr"),
        decimals=1,
        figure_width=420,
    ),
)
```

## Profile across the fault

```python hidden
azimuth = (first.strike + 90.0) % 360.0
centre_x, centre_y = local_xy(
    *np.mean([c[:4] for c in outlines], axis=(0, 1)), lon0, lat0
)
distance = np.arange(-120e3, 260e3, 500.0)
px = centre_x + distance * np.sin(np.radians(azimuth))
py = centre_y + distance * np.cos(np.radians(azimuth))
inside = (
    (px >= east[0, 0])
    & (px <= east[0, -1])
    & (py >= north[0, 0])
    & (py <= north[-1, 0])
)
distance, px, py = distance[inside], px[inside], py[inside]
# Fractional indices: the grid is regular in east and in north.
col = (px - east[0, 0]) / (east[0, 1] - east[0, 0])
row = (py - north[0, 0]) / (north[1, 0] - north[0, 0])
c0 = np.minimum(col.astype(int), east.shape[1] - 2)
r0 = np.minimum(row.astype(int), east.shape[0] - 2)
tc, tr = col - c0, row - r0


def on_profile(values):
    """Bilinear interpolation of the field at the profile points."""
    below = values[r0, c0] * (1 - tc) + values[r0, c0 + 1] * tc
    above = values[r0 + 1, c0] * (1 - tc) + values[r0 + 1, c0 + 1] * tc
    return below * (1 - tr) + above * tr


km = distance / 1e3
z = on_profile(grid.elevation)
coast_km = km[np.flatnonzero(np.diff(np.sign(z)))[0]]
domain = [km[0], km[-1]]
peak = on_profile(uplift).argmax()
md(
    f"""
    The profile crosses the centre of the source along the dip (azimuth
    strike + 90° = {azimuth:.0f}°). The dotted vertical line marks the coast,
    {coast_km:.0f} km landward of the centre. The profile's maximum uplift is
    at {km[peak]:.0f} km, where
    {f"the sea is {-z[peak]:.0f} m deep" if z[peak] < 0 else f"the land is {z[peak]:.0f} m above sea level"}.
    """
)
```

```python hidden
coast_mark = P.ruleX([coast_km], stroke="#d62728", strokeDasharray="2,3")
P.figure(
    P.areaY(
        x=km,
        y1=np.full(len(z), z.min()),
        y2=z,
        fill="currentColor",
        fillOpacity=0.12,
        tip=False,
    ),
    P.line(x=km, y=z, stroke="currentColor"),
    P.ruleY([0], stroke="currentColor", strokeOpacity=0.5),
    coast_mark,
    title="Bathymetry and topography",
    x={"label": None, "domain": domain},
    y={"label": "elevation (m)", "grid": True},
    height=200,
)
```

```python hidden
P.figure(
    P.ruleY([0], stroke="currentColor", strokeOpacity=0.3),
    P.line(x=km, y=on_profile(uplift), series="sea-floor deformation"),
    P.line(
        x=km,
        y=on_profile(initial_condition),
        series="initial condition (Kajiura)",
        strokeDasharray="5,4",
    ),
    coast_mark,
    x={"label": None, "domain": domain},
    y={"label": "m", "grid": True},
    height=240,
)
```

```python hidden
P.figure(
    P.ruleY([0], stroke="currentColor", strokeOpacity=0.3),
    P.line(x=km, y=on_profile(change), stroke="#d62728"),
    coast_mark,
    x={
        "label": f"distance from the source centre, azimuth {azimuth:.0f}° (km)",
        "domain": domain,
    },
    y={"label": "Kajiura − sea floor (cm)", "grid": True},
    height=180,
)
```

```python hidden
source_depth = grid.depth[sea & (np.abs(uplift) > 0.1)].max()
side = first.length
kh = 2 * np.pi * source_depth / side
gy, gx = np.gradient(uplift)
gradient = np.hypot(gx, gy)
worst = np.unravel_index(np.where(sea, np.abs(change), -1).argmax(), change.shape)
md(
    rf"""
    Over the sea, the filtered initial condition runs from
    {initial_condition[sea].min():.3f} m to {initial_condition[sea].max():.3f} m,
    and the sea floor from {uplift[sea].min():.3f} m to {uplift[sea].max():.3f} m.
    Where the floor moves more than 10 cm, the water is at most
    {source_depth / 1e3:.1f} km deep. A wave of {side / 1e3:.0f} km, the side
    of one subfault, has $kh={kh:.2f}$ there, and the filter multiplies it by
    $1/\cosh(kh)={1 / np.cosh(kh):.2f}$. Over the whole grid, the filter
    changes the elevation by at most {np.abs(change[sea]).max():.0f} cm. That
    maximum falls where the gradient of the uplift is steeper than in
    {(gradient[sea] < gradient[worst]).mean():.0%} of the sea cells. The filter
    matters more for small sources or deep water. This elevation is the initial
    condition a propagation model, such as the linear shallow-water equations,
    would take to follow the tsunami to the coast.
    """
)
```

## References

- Abbate, A., et al. (2024). Modelling tsunami initial conditions due to rapid
  coseismic seafloor displacement: efficient numerical integration and a tool to
  build unit source databases. _Natural Hazards and Earth System Sciences_ 24,
  2773–2791.
- Jiménez, C., Moggiano, N. and Saavedra, M. (2012). Fuente sísmica del
  terremoto de Pisco 2007 a partir de inversión de registros mareográficos.
  _Revista de Investigación de Física_ 15(2), 1–8.
- Mansinha, L. and Smylie, D. E. (1971). The displacement fields of inclined
  faults. _Bulletin of the Seismological Society of America_ 61(5), 1433–1440.
- Okada, Y. (1985). Surface deformation due to shear and tensile faults in a
  half-space. _Bulletin of the Seismological Society of America_ 75(4),
  1135–1154.
- Papazachos, B. C., et al. (2004). Global relations between seismic fault
  parameters and moment magnitude of earthquakes. _Bulletin of the Geological
  Society of Greece_ 36, 1482–1489.
