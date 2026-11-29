```python hidden
import numpy as np
from quire import md, parameter
from quire import plot as P
```

# Planck curve

The spectral radiance of a black body at temperature $T$ is

$$
B_\lambda(T) = \note{$2c/\lambda^4$, from the density of field modes, times the
energy $hc/\lambda$ of one photon}{\frac{2hc^2}{\lambda^5}}\,\note{the mean
occupation of one mode, from Bose–Einstein}{\frac{1}{e^{hc/(\lambda k T)} - 1}}.
$$

With $\lambda$ in metres the formula gives W/(m²·sr·m). The whole article uses
**W/(m²·sr·nm)**: the wavelength is in nm and the result is multiplied by
$10^{-9}$, so values, labels and axis limits share one unit.

The page draws the curve and checks numerically three laws that follow from it:
Wien's displacement law, the two limits that came before it and the
Stefan–Boltzmann law. The last section shows that the shape of the curve also
follows from thermodynamics alone.

```python
# Exact SI constants.
H = 6.62607015e-34  # J s
C = 299792458.0  # m/s
K = 1.380649e-23  # J/K
SIGMA = 5.670374419e-8  # W/(m^2 K^4)
TEMPERATURES = [2000, 6000, 10000, 14000]


def planck(lam_nm, T):
    """Radiance in W/(m^2 sr nm) for wavelengths in nm."""
    lam = lam_nm * 1e-9
    with np.errstate(over="ignore"):
        return 1e-9 * 2 * H * C**2 / lam**5 / np.expm1(H * C / (lam * K * T))


def rayleigh_jeans(lam_nm, T):
    lam = lam_nm * 1e-9
    return 1e-9 * 2 * C * K * T / lam**4


def wien(lam_nm, T):
    lam = lam_nm * 1e-9
    return 1e-9 * 2 * H * C**2 / lam**5 * np.exp(-H * C / (lam * K * T))
```

## Curves for four temperatures

As $\lambda \to 0$ the exponent overflows to infinity and $B_\lambda$ gives
zero, which is the correct limit. On a log scale the short-wavelength tail,
where $B_\lambda$ falls below 1 W/(m²·sr·nm), lies outside the axis.

```python hidden
lam_nm = np.linspace(1.0, 4000.0, 800)


def curves(minimum):
    marks = []
    for T in TEMPERATURES:
        b = planck(lam_nm, T)
        visible = b >= minimum
        marks.append(P.line(x=lam_nm[visible], y=b[visible], series=f"{T} K"))
    return marks


P.grid(
    P.figure(
        *curves(0),
        title="Linear scale",
        x={"label": "λ (nm)", "domain": [0, 2000]},
        y={"label": "B_λ (W m⁻² sr⁻¹ nm⁻¹)", "domain": [0, 2.5e6]},
        clip=True,
        grid=True,
    ),
    P.figure(
        *curves(1),
        title="Log scale on the vertical axis",
        x={"label": "λ (nm)", "domain": [0, 4000]},
        y={"label": None, "type": "log", "domain": [1, 1e7]},
        clip=True,
        grid=True,
    ),
)
```

## Wien's displacement law

Setting the derivative of $B_\lambda$ with respect to $\lambda$ to zero, the
maximum satisfies $x = 5(1 - e^{-x})$ with $x = hc/(\lambda_{\max} k T)$. Hence
$\lambda_{\max} T = b = hc/(k x)$. The page finds the maximum of the curve
directly, with a golden-section search on $B_\lambda$, and compares it with
$b/T$. That the maximum scales as $1/T$ does not depend on the details of the
formula. The form $B_\lambda = T^5 f(\lambda T)$ is enough, and that form is
what Wien's displacement theorem states.

```python
def argmax(f, a, b, iterations=200):
    """Abscissa of the maximum of a unimodal function on [a, b]."""
    ratio = (np.sqrt(5) - 1) / 2
    c = b - ratio * (b - a)
    d = a + ratio * (b - a)
    for _ in range(iterations):
        if f(c) > f(d):
            b = d
        else:
            a = c
        c = b - ratio * (b - a)
        d = a + ratio * (b - a)
    return (a + b) / 2


# Solves x = 5 (1 - exp(-x)) by fixed-point iteration.
x_wien = 5.0
for _ in range(100):
    x_wien = 5 * (1 - np.exp(-x_wien))
b_wien_mk = H * C / (K * x_wien)

lam_max = {
    T: argmax(lambda lam, T=T: planck(lam, T), 10.0, 20000.0) for T in TEMPERATURES
}
```

```python hidden
md(
    "\n".join(
        [
            rf"$x$ = {x_wien:.9f}, $b = hc/(kx)$ = {b_wien_mk * 1e3:.9f} × 10⁻³ m·K.",
            "",
            "| T (K) | numerical λ_max (nm) | b/T (nm) | B(λ_max) (W/(m²·sr·nm)) |",
            "| ---: | ---: | ---: | ---: |",
            *[
                f"| {T} | {lam_max[T]:.2f} | {b_wien_mk / T * 1e9:.2f}"
                f" | {planck(lam_max[T], T):.4g} |"
                for T in TEMPERATURES
            ],
        ]
    )
)
```

The figure sweeps the temperature from 2000 to 14000 K in steps of 100 K. The
dot marks the numerical maximum of the curve and the vertical line marks $b/T$.
Both move together towards the ultraviolet while the height of the maximum grows
as $T^5$. Curves at lower temperatures stay in grey, one every 1000 K.

```python hidden
T_SWEEP = np.arange(2000, 14001, 100)
temperature = parameter("T", T_SWEEP, value=6000, format="{} K")
lam_sweep = np.geomspace(100.0, 5000.0, 160)
peaks = np.array(
    [argmax(lambda lam, T=T: planck(lam, T), 10.0, 20000.0) for T in T_SWEEP]
)
sweep_curves = np.array([planck(lam_sweep, T) for T in T_SWEEP])


def scientific(value):
    """`value` with two figures, as in 1.3 × 10⁵."""
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa} × 10{str(int(exponent)).translate(SUPERSCRIPTS)}"


SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
md(
    rf"""
    Drag the temperature. At $T = {temperature}$ the maximum sits at
    {temperature.each(peaks):.0f} nm, equal to $b/T$ to the nanometre, and its
    value is {temperature.each([scientific(b) for b in planck(peaks, T_SWEEP)])}
    W/(m²·sr·nm).
    """
)
```

```python hidden
traces = np.flatnonzero(T_SWEEP % 1000 == 0)
P.figure(
    P.line(
        x=np.tile(lam_sweep, traces.size),
        y=sweep_curves[traces].ravel(),
        z=np.repeat(T_SWEEP[traces], lam_sweep.size),
        since=np.repeat(traces + 1, lam_sweep.size),
        stroke="currentColor",
        strokeOpacity=0.2,
        tip=False,
    ),
    P.ruleX(x=(b_wien_mk / T_SWEEP * 1e9)[:, None], strokeDasharray="4 3"),
    P.line(
        x=lam_sweep,
        y=sweep_curves,
        strokeWidth=2,
    ),
    P.dot(
        x=peaks[:, None], y=planck(peaks, T_SWEEP)[:, None], r=5, fill="currentColor"
    ),
    frames=temperature,
    x={"label": "λ (nm)", "type": "log"},
    y={"label": "B_λ (W m⁻² sr⁻¹ nm⁻¹)", "type": "log", "domain": [1e2, 1e7]},
    clip=True,
    grid=True,
)
```

## Rayleigh–Jeans and Wien limits

With $x = hc/(\lambda k T)$:

- $x \ll 1$ (long λ): $e^x - 1 \approx x$ and $B_\lambda \to 2ckT/\lambda^4$
  (Rayleigh–Jeans, classical equipartition).
- $x \gg 1$ (short λ): $e^x - 1 \approx e^x$ and $B_\lambda \to
  (2hc^2/\lambda^5)\,e^{-x}$ (Wien).

The ratios $B^{RJ}/B$ and $B^{W}/B$ are $(e^x-1)/x$ and $1-e^{-x}$.

```python
T_LIMITS = 6000
lam_log = np.geomspace(10.0, 1e5, 600)
b_planck = planck(lam_log, T_LIMITS)
b_rj = rayleigh_jeans(lam_log, T_LIMITS)
b_wien = wien(lam_log, T_LIMITS)
```

```python hidden
visible = b_planck > 1e-6
with np.errstate(divide="ignore", invalid="ignore"):
    ratio_rj = b_rj / b_planck
    ratio_w = b_wien / b_planck
# Rayleigh-Jeans/Planck grows without bound towards short wavelengths; a trace
# that leaves the axis by a factor of millions is not drawn.
near = ratio_rj < 3
P.grid(
    P.figure(
        P.line(
            x=lam_log[visible], y=b_planck[visible], series="Planck", strokeWidth=2.5
        ),
        P.line(x=lam_log, y=b_rj, series="Rayleigh–Jeans", strokeDasharray="6 3"),
        P.line(
            x=lam_log[visible], y=b_wien[visible], series="Wien", strokeDasharray="6 3"
        ),
        title=f"Planck and its limits at {T_LIMITS} K",
        x={"label": "λ (nm)", "type": "log"},
        y={"label": "B_λ (W m⁻² sr⁻¹ nm⁻¹)", "type": "log", "domain": [1e-6, 1e9]},
        clip=True,
        grid=True,
    ),
    P.figure(
        P.ruleY([1]),
        P.line(x=lam_log[near], y=ratio_rj[near], series="Rayleigh–Jeans / Planck"),
        P.line(x=lam_log[visible], y=ratio_w[visible], series="Wien / Planck"),
        title="Ratio to Planck",
        x={"label": "λ (nm)", "type": "log"},
        y={"label": None, "domain": [0, 2]},
        clip=True,
        grid=True,
    ),
)
```

```python hidden
# Rayleigh-Jeans overestimates by less than 5 % for lambda >= lam_rj.
# Wien underestimates by less than 5 % for lambda <= lam_w.
lam_rj = lam_log[np.abs(ratio_rj - 1) < 0.05].min()
lam_w = lam_log[np.abs(ratio_w - 1) < 0.05].max()
md(
    f"""
    At {T_LIMITS} K, Rayleigh–Jeans matches Planck within 5 % for
    λ ≥ {lam_rj:.0f} nm, and Wien does for λ ≤ {lam_w:.0f} nm. Between the two
    values neither limit is enough and the full formula is needed.
    """
)
```

### The ultraviolet catastrophe

Rayleigh–Jeans grows as $\lambda^{-4}$, and its integral diverges as $\lambda$
approaches zero. With the radiant exitance $M = \pi\int_{\lambda_{\min}}^\infty
B_\lambda\,d\lambda$, the classical limit does not converge and Planck does:

```python
def exitance(f, lam_min_nm, T, lam_max_nm=1e9):
    """Integrates pi times f, in W/m^2, over a logarithmic grid."""
    lam = np.geomspace(lam_min_nm, lam_max_nm, 20_001)
    return np.pi * np.trapezoid(f(lam, T) * lam, np.log(lam))


def exitance_rj(lam_min_nm, T):
    # The classical integral diverges as the grid extends to lambda = 0.
    lam = lam_min_nm * 1e-9
    return np.pi * 2 * C * K * T / (3 * lam**3)
```

```python hidden
md(
    "\n".join(
        [
            f"Exitance at {T_LIMITS} K, with $\\sigma T^4$ ="
            f" {SIGMA * T_LIMITS**4:.3e} W/m²:",
            "",
            "| λ_min (nm) | Rayleigh–Jeans (W/m²) | Planck (W/m²) |",
            "| ---: | ---: | ---: |",
            *[
                f"| {lam_min} | {exitance_rj(lam_min, T_LIMITS):.3e}"
                f" | {exitance(planck, lam_min, T_LIMITS):.3e} |"
                for lam_min in (1000, 100, 10, 1)
            ],
        ]
    )
)
```

## Stefan–Boltzmann law

The total exitance is $M(T) = \pi\int_0^\infty B_\lambda\,d\lambda = \sigma
T^4$. The page integrates it with the trapezoidal rule on a logarithmic grid
from 1 nm to 1 m (the integrand is $B_\lambda\,\lambda$ with respect to
$\ln\lambda$) and compares it with $\sigma T^4$, where $\sigma = 2\pi^5 k^4/(15
h^3 c^2)$.

```python
sigma_derived = 2 * np.pi**5 * K**4 / (15 * H**3 * C**2)
T_SB = np.linspace(1000, 15000, 60)
m_sb = np.array([exitance(planck, 1.0, T) for T in T_SB])
```

```python hidden
md(
    "\n".join(
        [
            rf"$\sigma$ from the constants = {sigma_derived:.9e} W/(m²·K⁴);"
            f" value used = {SIGMA:.9e}.",
            "",
            "| T (K) | π∫B dλ (W/m²) | σT⁴ (W/m²) | relative error |",
            "| ---: | ---: | ---: | ---: |",
            *[
                f"| {T} | {exitance(planck, 1.0, T):.6e} | {SIGMA * T**4:.6e}"
                f" | {exitance(planck, 1.0, T) / (SIGMA * T**4) - 1:+.2e} |"
                for T in TEMPERATURES
            ],
        ]
    )
)
```

```python hidden
P.figure(
    P.line(x=T_SB, y=SIGMA * T_SB**4, series="σT⁴"),
    P.dot(x=T_SB, y=m_sb, series="numerical integral", r=3),
    x={"label": "T (K)", "type": "log"},
    y={"label": "exitance M (W m⁻²)", "type": "log"},
    grid=True,
    height=320,
)
```

## The shape from thermodynamics

Each mode of the field is a harmonic oscillator, and Boyer derives the mean
energy of a classical oscillator from thermodynamics alone. The first two laws
give Wien's theorem, written for the oscillator: $U/\omega$ is a function of
$T/\omega$ only. If the entropy is also an analytic function of $U/\omega$ and
the third law holds, the energy is
$U=\tfrac{\hbar\omega}{2}\coth\!\left(\tfrac{\hbar\omega}{2kT}\right)$. At high
temperature it tends to the equipartition value $kT$, which gives the
Rayleigh–Jeans limit, and at low temperature to the zero-point energy
$\hbar\omega/2$. This $U$ is Planck's energy plus $\hbar\omega/2$. The formula
at the top is the thermal part, without the zero point, which is what a black
body emits above the background (Boyer, _Eur. J. Phys._ 40, 025101, 2019, doi
10.1088/1361-6404/aaf45b; read in the arXiv version, arXiv:1809.09093).
