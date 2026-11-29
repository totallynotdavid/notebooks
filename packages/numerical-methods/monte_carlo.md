```python hidden
import numpy as np
from quire import md, parameter
from quire import plot as P
```

# Monte Carlo integration

Monte Carlo integration estimates an integral by averaging the integrand at
random points. Statistical physics needs it because its observables are expected
values over a high-dimensional space of configurations $R$, $\langle A\rangle =
Z^{-1}\int e^{-\beta H(R)}A(R)\,dR$. A regular grid with $n$ nodes per direction
needs $N=n^d$ points, and a rule of order $k$ has error $\sim N^{-k/d}$, which
degrades with the dimension $d$. Monte Carlo has error $\sim N^{-1/2}$ in any
$d$.

Let $\Omega$ be a region of volume $V_\Omega$ and $X_1,\ldots,X_N$ independent
points, uniform in $\Omega$. Then

$$
\begin{aligned}
I &= \int_\Omega f(x)\,dx \approx \hat I_N,\\
\hat I_N &= V_\Omega\,\note{the sample mean of
$f$}{\frac1N\sum_{i=1}^N f(X_i)},\\
\sigma_{\hat I} &= V_\Omega\,\note{independent of the dimension of
$\Omega$}{\frac{1}{\sqrt N}}\sqrt{\operatorname{Var}f(X)},
\end{aligned}
$$

and $\operatorname{Var}f(X)$ is estimated with the sample variance $s_f^2$
(`ddof=1` in NumPy). The standard error $V_\Omega s_f/\sqrt N$ is the typical
error of $\hat I_N$.

## Three integrals with known values

1. $\pi=\displaystyle\iint_{[-1,1]^2}\mathbf 1_{x^2+y^2\le1}\,dx\,dy$, with
   $V_\Omega=4$.
2. $\pi=\displaystyle\int_0^2\sqrt{4-x^2}\,dx$ (a quarter circle of radius 2),
   with $V_\Omega=2$.
3. $1=\displaystyle\int_0^1\!\!\int_0^1 9x^2y^2\,dx\,dy$, with $V_\Omega=1$.

```python
def sample_pi(rng, n):
    points = rng.uniform(-1.0, 1.0, size=(n, 2))
    return 4.0, (np.sum(points**2, axis=1) <= 1.0).astype(float)


def sample_1d(rng, n):
    x = rng.uniform(0.0, 2.0, size=n)
    return 2.0, np.sqrt(4.0 - x**2)


def sample_2d(rng, n):
    x, y = rng.uniform(0.0, 1.0, size=(2, n))
    return 1.0, 9.0 * x**2 * y**2


problems = {
    "π (indicator)": (sample_pi, np.pi),
    "π (1D)": (sample_1d, np.pi),
    "2D integral": (sample_2d, 1.0),
}


def estimator(sample, rng, n):
    """Returns the estimate of the integral and its standard error."""
    volume, values = sample(rng, n)
    return volume * values.mean(), volume * values.std(ddof=1) / np.sqrt(n)
```

```python
N_TABLE = 10_000
rng_table = np.random.default_rng(42)
rows, ratios = [], []
for name, (sample, exact) in problems.items():
    estimate, se = estimator(sample, rng_table, N_TABLE)
    ratios.append(abs(estimate - exact) / se)
    rows.append(
        f"| {name} | {estimate:.5f} | {exact:.5f} "
        f"| {abs(estimate - exact):.5f} | {se:.5f} |"
    )
md(
    "\n".join(
        [
            f"$N={N_TABLE}$, seed 42.",
            "",
            "| integral | estimate | exact | error | standard error |",
            "|---|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

The figure follows the first integral with the first $N$ points of one run,
uniform in the square, in one colour inside the circle and another outside. On
the right, $\hat I_N = 4\cdot(\text{fraction inside})$ wanders as $N$ grows and
closes in on $\pi$ within the band $\pi\pm2\sigma_{\hat I}$, which narrows as
$N^{-1/2}$.

```python hidden
N_MAX = 5000
rng_animation = np.random.default_rng(3)
points = rng_animation.uniform(-1.0, 1.0, size=(N_MAX, 2))
inside = np.sum(points**2, axis=1) <= 1.0
pi_estimate = 4.0 * np.cumsum(inside) / np.arange(1, N_MAX + 1)
cuts = np.unique(np.round(np.geomspace(10, N_MAX, 90)).astype(int))
marks = np.unique(np.round(np.geomspace(10, N_MAX, 400)).astype(int))
p_inside = np.pi / 4
sigma_pi = 4.0 * np.sqrt(p_inside * (1 - p_inside) / marks)

# Point j appears in the first frame whose cut includes it.
point_frame = np.searchsorted(cuts, np.arange(N_MAX), side="right")
mark_frame = np.searchsorted(cuts, marks)
angle = np.linspace(0, 2 * np.pi, 200)

samples = parameter("N", cuts, value=cuts[len(cuts) // 2])
cut_estimates = pi_estimate[cuts - 1]
cut_sigma = 4.0 * np.sqrt(p_inside * (1 - p_inside) / cuts)
md(
    rf"""
    Drag $N$. With $N = {samples}$ points the estimate is
    {samples.each(cut_estimates):.4f}, which is
    {samples.each(np.abs(cut_estimates - np.pi) / cut_sigma):.1f}
    $\sigma_{{\hat I}}$ from $\pi$.
    """
)
```

```python hidden
def cloud(which, name):
    return P.dot(
        x=points[which, 0],
        y=points[which, 1],
        since=point_frame[which],
        r=1.5,
        series=name,
        tip=False,
    )


P.grid(
    P.figure(
        cloud(inside, "inside the circle"),
        cloud(~inside, "outside"),
        P.line(x=np.cos(angle), y=np.sin(angle), stroke="currentColor"),
        title="Random points in the square",
        frames=samples,
        x={"domain": [-1.05, 1.05], "label": None, "ticks": 5},
        y={"domain": [-1.05, 1.05], "label": None, "ticks": 5},
        aspectRatio=1,
        digits=3,
    ),
    P.figure(
        P.areaY(
            x=marks,
            y1=np.pi - 2 * sigma_pi,
            y2=np.pi + 2 * sigma_pi,
            fillOpacity=0.25,
            clip=True,
            series="π ± 2σ",
        ),
        P.ruleY([np.pi], strokeDasharray="4 3", strokeOpacity=0.6),
        P.line(
            x=marks,
            y=pi_estimate[marks - 1],
            since=mark_frame,
            series="estimate",
        ),
        P.dot(
            x=cuts[:, None],
            y=cut_estimates[:, None],
            r=4,
            series="estimate",
        ),
        title="4 · fraction inside",
        frames=samples,
        x={"type": "log", "domain": [10, 1.25 * N_MAX], "label": "N"},
        y={"domain": [2.2, 4.1], "label": "estimate"},
        grid=True,
    ),
)
```

```python hidden
md(
    f"""
    In the table, the error of each integral is
    {", ".join(f"{c:.2f}" for c in ratios)} times its standard error. The error
    of a single run changes from run to run. The standard error gives its
    typical size, not a bound.
    """
)
```

## Convergence: error $\sim N^{-1/2}$

The power law shows only once that run-to-run fluctuation is averaged out. Each
estimate is repeated 200 times with fresh samples, for $N$ from $10^2$ to
$10^5$, and the root mean square error (RMS) is plotted against $N$. A fit of
$\log(\mathrm{RMS})$ against $\log N$ gives the slope.

```python
SIZES = np.unique(np.logspace(2, 5, 7).astype(int))
REPEATS = 200

rng_convergence = np.random.default_rng(2024)
rms = {}
standard_error = {}
for name, (sample, exact) in problems.items():
    rms_errors, se_errors = [], []
    for n in SIZES:
        runs = np.array(
            [estimator(sample, rng_convergence, int(n)) for _ in range(REPEATS)]
        )
        rms_errors.append(np.sqrt(np.mean((runs[:, 0] - exact) ** 2)))
        se_errors.append(runs[:, 1].mean())
    rms[name] = np.array(rms_errors)
    standard_error[name] = np.array(se_errors)

slopes = {
    name: np.polyfit(np.log(SIZES), np.log(values), 1)[0]
    for name, values in rms.items()
}
```

```python hidden
PANELS = [f"{name}: slope {slopes[name]:.3f}" for name in rms]


def by_panel(series):
    """Joins one series per problem into one channel, with its panel in fx."""
    return {
        "x": np.tile(SIZES, len(PANELS)),
        "y": np.concatenate(series),
        "fx": np.repeat(PANELS, len(SIZES)),
    }


P.figure(
    P.line(
        **by_panel([rms[n] for n in rms]),
        marker="dot",
        series=f"RMS of {REPEATS} runs",
    ),
    P.line(
        **by_panel([standard_error[n] for n in rms]),
        strokeDasharray="5 3",
        series="standard error",
    ),
    P.line(
        **by_panel([rms[n][0] * (SIZES[0] / SIZES) ** 0.5 for n in rms]),
        strokeDasharray="1 3",
        series="N⁻¹ᐟ²",
    ),
    x={"type": "log", "label": "N"},
    title=f"Error against N, {REPEATS} runs per point",
    y={
        "type": "log",
        "label": "error",
        "domain": [1e-3, 0.2],
        "ticks": [1e-3, 1e-2, 1e-1],
    },
    fx={"domain": PANELS, "label": None},
    grid=True,
)
```

```python hidden
md(
    f"""
    The fitted slopes ({", ".join(f"{p:.2f}" for p in slopes.values())}) are
    close to $-1/2$ in all three problems, so the exponent depends neither on
    the dimension (2, 1 and 2 variables) nor on the integrand. The standard
    error computed from a single sample matches the measured RMS, so it can be
    reported without repeating the simulation.
    """
)
```

## Variance reduction: importance sampling

The $N^{-1/2}$ slope cannot be improved, but the factor
$\sqrt{\operatorname{Var}}$ can. Sampling from a density $p(x)$ instead of the
uniform one gives

$$
\begin{aligned}
I &= \int f(x)\,dx=\int \frac{f(x)}{p(x)}\,p(x)\,dx\\
&= \mathbb E_p\!\left[\frac{f(X)}{p(X)}\right],\\
\hat I_N &= \frac1N\sum_{i=1}^N\frac{f(X_i)}{p(X_i)},\ \ X_i\sim p.
\end{aligned}
$$

The variance vanishes when $p\propto f$, and it grows when $p$ departs from $f$
or is smaller than $f$ where $f$ is large. For $f=9x^2y^2$ on the unit square
the family $p_a(x,y)=(a+1)^2x^ay^a$ is sampled by inverting its cumulative
distribution, $x=u^{1/(a+1)}$. The case $a=0$ is uniform sampling. The weight is
$w=f/p_a=\dfrac{9}{(a+1)^2}(xy)^{2-a}$, and

$$
\operatorname{Var}_{p_a}(w)=\frac{81}{(a+1)^2(5-a)^2}-1.
$$

That variance is 2.24 for $a=0$ and vanishes at $a=2$, where $p_a\propto f$ and
the weight is constant.

```python
def importance(rng, n, a):
    """Estimate of the 2D integral from samples of p_a, and its standard error."""
    x, y = rng.uniform(size=(2, n)) ** (1.0 / (a + 1.0))
    weights = 9.0 / (a + 1.0) ** 2 * (x * y) ** (2.0 - a)
    return weights.mean(), weights.std(ddof=1) / np.sqrt(n)


def theoretical_variance(a):
    return 81.0 / ((a + 1.0) ** 2 * (5.0 - a) ** 2) - 1.0


N_IMPORTANCE = 10_000
EXPONENTS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])

rng_importance = np.random.default_rng(7)
measured_sigma = np.array(
    [
        np.std(
            [importance(rng_importance, N_IMPORTANCE, a)[0] for _ in range(200)],
            ddof=1,
        )
        for a in EXPONENTS
    ]
)
```

```python hidden
a_fine = np.linspace(0.0, 4.0, 200)
measured = measured_sigma > 0

P.figure(
    P.line(
        x=a_fine,
        y=np.sqrt(np.maximum(theoretical_variance(a_fine), 1e-12) / N_IMPORTANCE),
        series="theory",
    ),
    P.dot(
        x=EXPONENTS[measured],
        y=measured_sigma[measured],
        r=4,
        series="spread of 200 runs",
    ),
    title="Importance sampling, f = 9x²y²",
    x={"label": "exponent a of pₐ"},
    y={"type": "log", "label": f"spread of the estimator, N = {N_IMPORTANCE}"},
    grid=True,
)
```

```python hidden
index = {float(a): i for i, a in enumerate(EXPONENTS)}
uniform = measured_sigma[index[0.0]]
linear = measured_sigma[index[1.0]]
md(
    rf"""
    With uniform sampling ($a=0$) the standard deviation of the estimator is
    {uniform:.4f}. With $a=1$ (a linear density in each coordinate) it drops to
    {linear:.4f}, that is {(uniform / linear) ** 2:.1f} times less variance for
    the same $N$. At $a=2$ the weight is constant and the deviation is zero up
    to rounding. Past $a=2$ the variance rises again, because $p_a$ falls faster
    than $f$ near $x=0$. This case was chosen because $p\propto f$ is known. In
    a real problem $f$ is not known in advance, and the work goes into finding
    a $p$ that approximates it and can be sampled. Metropolis applies the same
    idea with $p$ set to the Boltzmann factor.
    """
)
```
