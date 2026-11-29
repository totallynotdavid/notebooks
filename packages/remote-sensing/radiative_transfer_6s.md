```python hidden
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from Py6S import AeroProfile, AtmosProfile, GroundReflectance, SixS, Wavelength
from quire import cache, md, parameter, table
from quire import plot as P

# Python 3.14 cannot import `6s-bin`, so the page locates its executable.
SIXS_PATH = (
    Path(importlib.util.find_spec("sixs_bin").submodule_search_locations[0])
    / "sixsV1.1"
)

# Py6S deletes its temporary input after each run. Using the article's
# directory keeps it out of the system temporary directory.
tempfile.tempdir = str(Path(__file__).resolve().parent)
```

# Radiative transfer with 6S

The **6S** model (Second Simulation of a Satellite Signal in the Solar Spectrum)
computes the radiance a satellite sensor measures over a surface, given the
atmosphere, the aerosols and the viewing geometry. **Py6S** is the Python
interface that writes the 6S input, runs the program and reads its results.

This article runs 6S when the page is built. The executable comes compiled in
the `6s-bin` package, so nothing needs to be installed or downloaded. The page
studies how the signal that reaches the sensor changes with three variables:

- the aerosol optical depth at 550 nm (AOD),
- the water vapour content of the atmospheric column,
- the geometry, here the solar zenith angle.

```python
SURFACE_REFLECTANCE = 0.25
OZONE_CM_ATM = 0.25
BANDS_UM = {
    "blue (0.485 µm)": 0.485,
    "red (0.675 µm)": 0.675,
    "NIR (0.865 µm)": 0.865,
    "water vapour (0.94 µm)": 0.94,
}


@cache
def run_6s(wavelength_um, aod=0.2, water=2.5, solar_z=40.0):
    s = SixS(str(SIXS_PATH))
    s.wavelength = Wavelength(wavelength_um)
    s.aero_profile = AeroProfile.PredefinedType(AeroProfile.Continental)
    s.atmos_profile = AtmosProfile.UserWaterAndOzone(water, OZONE_CM_ATM)
    s.ground_reflectance = GroundReflectance.HomogeneousLambertian(SURFACE_REFLECTANCE)
    s.aot550 = aod
    s.geometry.solar_z = solar_z
    s.geometry.solar_a = 0.0
    s.geometry.view_z = 0.0
    s.geometry.view_a = 0.0
    # A fixed date keeps the Earth-Sun distance constant.
    s.geometry.month = 7
    s.geometry.day = 14
    s.run()
    o = s.outputs
    # Py6S outputs cannot be saved to disk, so the page copies the ones it uses.
    return SimpleNamespace(
        apparent_reflectance=o.apparent_reflectance,
        apparent_radiance=o.apparent_radiance,
        direct_solar_irradiance=o.direct_solar_irradiance,
        diffuse_solar_irradiance=o.diffuse_solar_irradiance,
        total_gaseous_transmittance=o.total_gaseous_transmittance,
        transmittance_total_scattering=o.transmittance_total_scattering.total,
        transmittance_water=o.transmittance_water.total,
        spherical_albedo=o.spherical_albedo.total,
        aerosol_optical_depth=o.optical_depth_total.aerosol,
    )
```

## One run

The page uses these outputs:

- The **apparent reflectance** is $\rho^*=\pi L/(\mu_s E_s)$, where $L$ is the
  radiance at the sensor, $E_s$ the solar irradiance at the top of the
  atmosphere and $\mu_s$ the cosine of the solar zenith angle. It is the
  reflectance the surface would have if there were no atmosphere.
- The **scattering transmittance** is the fraction of light that crosses the
  atmosphere, direct or diffuse, without being scattered out of its path. The 6S
  total is the product of the downward and upward transmittances.
- The **gaseous transmittance** is the fraction the gases do not absorb: ozone,
  water vapour, oxygen and others.
- The **spherical albedo** is the fraction of the light rising from the surface
  that the atmosphere sends back down. It accounts for the bounces between
  ground and atmosphere.

The [GaoFen-1 atmospheric correction](../gaofen1-atmospheric-correction/) uses
these quantities to go from the measured radiance to the surface reflectance.

```python hidden
md(
    f"""
    The reference case has an AOD of 0.2, a water vapour column of 2.5 g/cm²,
    a solar zenith angle of 40°, ozone of {OZONE_CM_ATM} cm-atm and a surface
    reflectance of {SURFACE_REFLECTANCE}. The 6S outputs in the red band are:
    """
)
```

```python hidden
reference = run_6s(0.675)
table(
    ["output", "value"],
    [
        ["Apparent reflectance (sensor)", f"{reference.apparent_reflectance:.4f}"],
        [
            "Radiance at the sensor (W m⁻² sr⁻¹ µm⁻¹)",
            f"{reference.apparent_radiance:.3f}",
        ],
        [
            "Direct solar irradiance (W m⁻² µm⁻¹)",
            f"{reference.direct_solar_irradiance:.3f}",
        ],
        [
            "Diffuse solar irradiance (W m⁻² µm⁻¹)",
            f"{reference.diffuse_solar_irradiance:.3f}",
        ],
        [
            "Total scattering transmittance",
            f"{reference.transmittance_total_scattering:.4f}",
        ],
        [
            "Total gaseous transmittance",
            f"{reference.total_gaseous_transmittance:.4f}",
        ],
        ["Spherical albedo of the atmosphere", f"{reference.spherical_albedo:.4f}"],
    ],
)
```

## Simulation grid

The page runs 6S for every combination of AOD, water vapour, solar zenith angle
and band.

```python
AOD_VALUES = [0.05, 0.2, 0.5, 1.0]
WATER_VALUES = [0.5, 2.5, 4.5]
SOLAR_ZENITH_VALUES = [20.0, 40.0, 60.0]

grid = {
    (band, aod, water, solar_z): run_6s(BANDS_UM[band], aod, water, solar_z)
    for band in BANDS_UM
    for aod in AOD_VALUES
    for water in WATER_VALUES
    for solar_z in SOLAR_ZENITH_VALUES
}
```

```python hidden
md(
    f"""
    The grid holds **{len(grid)}** runs: {len(AOD_VALUES)} AOD values,
    {len(WATER_VALUES)} water vapour values, {len(SOLAR_ZENITH_VALUES)} solar
    zenith angles and {len(BANDS_UM)} bands.
    """
)
```

## Effect of aerosols

With 2.5 g/cm² of water vapour and a solar zenith angle of 40°, the apparent
reflectance at the sensor changes with AOD as follows:

```python hidden
aod_table = {
    band: [grid[band, aod, 2.5, 40.0].apparent_reflectance for aod in AOD_VALUES]
    for band in BANDS_UM
}
table(
    ["AOD", *BANDS_UM],
    [
        [aod, *(f"{aod_table[band][i]:.4f}" for band in BANDS_UM)]
        for i, aod in enumerate(AOD_VALUES)
    ],
)
```

The figure sweeps the AOD from 0 to 1 in steps of 0.01 across the VNIR spectrum,
with the same water vapour and angle. Spectra at lower AOD stay in grey, one
every 0.1.

```python hidden
aod_sweep = np.round(np.arange(0.0, 1.0001, 0.01), 2)
depth = parameter("AOD", aod_sweep, value=0.2, format="{:.2f}")
lam_spectrum = np.round(np.linspace(0.40, 1.00, 61), 3)
spectra = np.array(
    [
        [run_6s(float(w), aod=float(aod)).apparent_radiance for w in lam_spectrum]
        for aod in aod_sweep
    ]
)
blue_spectrum = spectra[:, np.flatnonzero(lam_spectrum == 0.48)[0]]
nir_spectrum = spectra[:, np.flatnonzero(lam_spectrum == 0.86)[0]]
md(
    rf"""
    Drag the AOD. With an AOD of {depth} the radiance at the sensor is
    {depth.each(blue_spectrum):.1f} W/(m²·sr·µm) at 0.48 µm and
    {depth.each(nir_spectrum):.1f} at 0.86 µm.
    """
)
```

```python hidden
traces = np.flatnonzero(np.isin(aod_sweep, np.round(np.arange(0.0, 1.0001, 0.1), 2)))
P.figure(
    P.line(
        x=np.tile(lam_spectrum, traces.size),
        y=spectra[traces].ravel(),
        z=np.repeat(aod_sweep[traces], lam_spectrum.size),
        since=np.repeat(traces + 1, lam_spectrum.size),
        stroke="currentColor",
        strokeOpacity=0.2,
        tip=False,
    ),
    P.line(x=lam_spectrum, y=spectra, strokeWidth=2),
    frames=depth,
    title="VNIR spectrum by aerosol optical depth",
    x={"label": "wavelength (µm)"},
    y={"label": "radiance at the sensor (W m⁻² sr⁻¹ µm⁻¹)"},
    grid=True,
)
```

```python hidden
blue = aod_table["blue (0.485 µm)"]
nir = aod_table["NIR (0.865 µm)"]
attenuates = blue[-1] < blue[0] and nir[-1] < nir[0]
tau_blue = grid["blue (0.485 µm)", AOD_VALUES[-1], 2.5, 40.0].aerosol_optical_depth
tau_nir = grid["NIR (0.865 µm)", AOD_VALUES[-1], 2.5, 40.0].aerosol_optical_depth
md(
    f"""
    AOD acts in two ways. It adds light that the atmosphere scatters towards the
    sensor without touching the surface, and it attenuates the light that comes
    from the surface. Over a surface of reflectance {SURFACE_REFLECTANCE}
    {"attenuation wins" if attenuates else "the net effect depends on the band"}:
    from AOD {AOD_VALUES[0]} to {AOD_VALUES[-1]} the apparent reflectance goes
    from {blue[0]:.4f} to {blue[-1]:.4f} in the blue and from {nir[0]:.4f} to
    {nir[-1]:.4f} in the NIR. The change in the blue is
    {abs(blue[-1] - blue[0]) / abs(nir[-1] - nir[0]):.1f} times the change in
    the NIR. AOD is set at 550 nm, and the 6S continental aerosol has a larger
    optical depth at short wavelengths: at AOD {AOD_VALUES[-1]} it is
    {tau_blue:.2f} at 0.485 µm and {tau_nir:.2f} at 0.865 µm. The dips at
    0.76 µm and 0.94 µm, present in every spectrum, are absorption by oxygen
    and water vapour.
    """
)
```

## Effect of water vapour

Water vapour absorbs in defined wavelength bands. The table gives the water
transmittance 6S computes in each band, for an AOD of 0.2 and a solar zenith
angle of 40°:

```python hidden
table(
    ["water (g/cm²)", *BANDS_UM],
    [
        [
            water,
            *(
                f"{grid[band, 0.2, water, 40.0].transmittance_water:.4f}"
                for band in BANDS_UM
            ),
        ]
        for water in WATER_VALUES
    ],
)
```

```python hidden
transmittance = {
    band: [grid[band, 0.2, w, 40.0].transmittance_water for w in WATER_VALUES]
    for band in BANDS_UM
}
water_band = "water vapour (0.94 µm)"
lowest_other = min(min(transmittance[b]) for b in BANDS_UM if b != water_band)
md(
    f"""
    With {WATER_VALUES[-1]} g/cm² of vapour, the water transmittance at 0.94 µm
    is {transmittance[water_band][-1]:.2f}. In the other three bands
    {"it is 1 across the table: 6S assigns them no water vapour absorption" if lowest_other == 1 else f"it does not fall below {lowest_other:.4f}"}.
    """
)
```

```python hidden
water_column = np.linspace(0.25, 5.0, 20)
P.figure(
    *(
        P.line(
            x=water_column,
            y=[
                run_6s(BANDS_UM[band], water=float(w)).apparent_reflectance
                for w in water_column
            ],
            series=band,
            marker="circle",
        )
        for band in ("NIR (0.865 µm)", "water vapour (0.94 µm)")
    ),
    title="Apparent reflectance by water vapour",
    x={"label": "column water vapour (g/cm²)"},
    y={"label": "apparent reflectance"},
    grid=True,
)
```

## Effect of geometry

A larger solar zenith angle reduces the irradiance that reaches the ground and
lengthens the light's path through the atmosphere. The radiance at the sensor,
for an AOD of 0.2 and 2.5 g/cm² of water vapour, is:

```python hidden
zenith = np.arange(0.0, 76.0, 5.0)
P.figure(
    *(
        P.line(
            x=zenith,
            y=[run_6s(wavelength, solar_z=float(z)).apparent_radiance for z in zenith],
            series=band,
            marker="circle",
        )
        for band, wavelength in BANDS_UM.items()
    ),
    title="Radiance by solar zenith angle",
    x={"label": "solar zenith angle (°)"},
    y={"label": "radiance at the sensor (W m⁻² sr⁻¹ µm⁻¹)"},
    grid=True,
)
```
