```python hidden
import math

import numba as nb
import numpy as np
from quire import md, parameter
from quire import plot as P
```

# Volume of the hypersphere in $n$ dimensions

The unit ball $B_n=\{x\in\mathbb{R}^n:\|x\|\le 1\}$ has a known closed-form
volume. This page estimates it with rejection
[Monte Carlo](../../numerical-methods/monte-carlo/) in the cube $[-1,1]^n$ and
compares the estimate with that formula. The method works in few dimensions and
fails as $n$ grows, for a reason that can be calculated.

## Analytical result

The Gaussian integral in one dimension is $\int_{-\infty}^{\infty}
e^{-x^2}\,dx = \sqrt{\pi}$. Since $e^{-\|x\|^2}$ is a product of one-variable
factors,

$$
\int_{\mathbb{R}^n} e^{-\|x\|^2}\,d^n x = \pi^{n/2}.
$$

In hyperspherical coordinates the volume element is $r^{n-1}dr$ times the
angular element, and the angular integral gives $S_{n-1}$, the area of the unit
sphere $\{x:\|x\|=1\}$ in $\mathbb{R}^n$ ($S_1=2\pi$, $S_2=4\pi$). The integrand
depends only on $r$, so

$$ \begin{aligned}
\int_{\mathbb{R}^n} e^{-\|x\|^2}\,d^n x
&= S_{n-1}\int_0^{\infty} e^{-r^2}r^{n-1}dr\\
&= S_{n-1}\,\frac{1}{2}\Gamma\!\left(\frac{n}{2}\right),
\end{aligned}$$
hence
$$S_{n-1}=\frac{2\pi^{n/2}}{\Gamma(n/2)}.$$

The ball of radius $R$ adds up shells of area $S_{n-1}r^{n-1}$. With
$\tfrac n2\Gamma(\tfrac n2)=\Gamma(\tfrac n2+1)$,
$$\begin{aligned}
V_n(R) &= \int_0^R S_{n-1}r^{n-1}\,dr = \frac{S_{n-1}}{n}R^n
= \frac{\pi^{n/2}}{\Gamma\!\left(\frac{n}{2}+1\right)}R^n,\\
V_n(1) &= \frac{\pi^{n/2}}{\Gamma\!\left(\frac{n}{2}+1\right)}.
\end{aligned}$$

## Rejection Monte Carlo

Draw $N$ uniform points in the cube $[-1,1]^n$, whose volume is $2^n$. If $k$
of them fall inside the ball, the estimate is $\hat V_n = 2^n k/N$. The loop
stops summing $x_i^2$ as soon as the sum passes 1, and numba compiles it.

```python
@nb.njit
def cumulative_hits(dim, checkpoints, seed):
    """Hits inside the ball on reaching each size in `checkpoints`.

    One run of samples; `checkpoints` is increasing.
    """
    np.random.seed(seed)
    out = np.empty(checkpoints.shape[0], dtype=np.int64)
    hits = 0
    done = 0
    for c in range(checkpoints.shape[0]):
        for _ in range(checkpoints[c] - done):
            r2 = 0.0
            for _d in range(dim):
                x = np.random.uniform(-1.0, 1.0)
                r2 += x * x
                if r2 > 1.0:
                    break
            if r2 <= 1.0:
                hits += 1
        done = checkpoints[c]
        out[c] = hits
    return out


def exact_volume(dim):
    return math.pi ** (dim / 2.0) / math.gamma(dim / 2.0 + 1.0)


def exact_rate(dim):
    """Fraction of the cube [-1, 1]^dim the ball fills: V_n / 2^n."""
    return exact_volume(dim) / 2.0**dim


N_SAMPLES = 1_000_000
DIMENSIONS = np.arange(1, 21)
SEED = 12345

hits = np.array(
    [
        cumulative_hits(int(n), np.array([N_SAMPLES]), SEED + int(n))[0]
        for n in DIMENSIONS
    ]
)
exact = np.array([exact_volume(int(n)) for n in DIMENSIONS])
rate = np.array([exact_rate(int(n)) for n in DIMENSIONS])
rate_mc = hits / N_SAMPLES
estimate = rate_mc * 2.0**DIMENSIONS
# Standard deviation of 2^n k / N, with k binomial(N, p).
sigma = 2.0**DIMENSIONS * np.sqrt(rate * (1.0 - rate) / N_SAMPLES)
relative_error = np.abs(estimate - exact) / exact
expected_error = sigma / exact
n_peak = int(DIMENSIONS[np.argmax(exact)])
```

```python hidden
n_fine = np.linspace(1.0, 10.0, 90001)
v_fine = np.exp(
    n_fine / 2.0 * math.log(math.pi)
    - np.array([math.lgamma(x / 2 + 1) for x in n_fine])
)
n_peak_continuous = float(n_fine[np.argmax(v_fine)])

volume_rows = [
    f"| {n} | {ex:.6f} | {est:.6f} | {int(h):,} | {p:.3e} |"
    for n, ex, est, h, p in zip(DIMENSIONS, exact, estimate, hits, rate, strict=True)
    if n in (2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
]
md(
    "\n".join(
        [
            f"$N={N_SAMPLES:,}$ points per dimension.",
            "",
            r"| $n$ | exact $V_n$ | $\hat V_n$ | hits $k$ | $V_n/2^n$ |",
            "|---:|---:|---:|---:|---:|",
            *volume_rows,
        ]
    )
)
```

```python hidden
md(
    rf"""
    The exact volume peaks at $n={n_peak}$, with
    $V_{{{n_peak}}}=8\pi^2/15\approx{exact[n_peak - 1]:.4f}$. Treating $n$ as a
    continuous variable, the maximum lies at $n\approx{n_peak_continuous:.2f}$.
    For $n>5$ the unit ball loses volume and $V_n\to 0$. The bars mark
    $\pm2\sigma$. With $N$ fixed they become visible from $n\approx10$, because
    $\sigma/V_n$ grows with $n$.
    """
)
```

```python hidden
P.figure(
    P.line(x=DIMENSIONS, y=exact, series="exact"),
    P.ruleX(
        x=DIMENSIONS,
        y1=estimate - 2 * sigma,
        y2=estimate + 2 * sigma,
        series=f"Monte Carlo, N = {N_SAMPLES:,}",
    ),
    P.dot(x=DIMENSIONS, y=estimate, r=3.5, series=f"Monte Carlo, N = {N_SAMPLES:,}"),
    P.ruleX([n_peak], strokeDasharray="4 3", strokeOpacity=0.6),
    P.text(
        x=[n_peak],
        y=[exact[n_peak - 1]],
        text=[f"peak at n = {n_peak}"],
        textAnchor="start",
        dx=8,
        dy=-10,
    ),
    title="Volume of the unit ball",
    x={"label": "dimension n", "ticks": DIMENSIONS[1::2]},
    y={"label": "Vₙ"},
    grid=True,
)
```

## Why it fails in high dimension

The acceptance rate is the fraction of the cube the ball fills,
$p_n=V_n/2^n$. With Stirling's approximation for $\Gamma(n/2+1)$,

$$

p_n \approx \frac{1}{\sqrt{\pi n}}\note{below 1 for $n\ge 5$, and decreasing in
$n$}{\left(\frac{\pi e}{2n}\right)^{n/2}},

$$

which falls faster than any exponential, because the base of the power also
decreases with $n$.

A uniform point of the cube has $\|x\|^2=\sum_i x_i^2\approx n/3$, which
exceeds 1 for $n>3$. The norm concentrates around $\sqrt{n/3}$ with a width
that does not grow with $n$: almost all of the cube's volume sits in its
corners, outside the ball. The figure shows the distribution of $\|x\|$ for
100 000 points of the cube. The part left of $\|x\|=1$ is what hits, and the
dashed line marks $\sqrt{n/3}$.

```python hidden
EDGES = np.arange(0.0, 4.55, 0.05)
rng_norms = np.random.default_rng(5)
densities = []
measured_inside = []
for n in DIMENSIONS:
    norms = np.sqrt(np.sum(rng_norms.uniform(-1, 1, size=(100_000, n)) ** 2, axis=1))
    densities.append(np.histogram(norms, bins=EDGES, density=True)[0])
    measured_inside.append(np.mean(norms <= 1.0))
densities = np.array(densities)
dimension = parameter("n", DIMENSIONS, value=3)


def percentages(fractions):
    """Each fraction in %, with two significant figures and no exponent."""
    return [
        np.format_float_positional(100 * f, precision=2, fractional=False, trim="-")
        for f in fractions
    ]


md(
    rf"""
    Drag the dimension. With $n = {dimension}$ the norm concentrates near
    $\sqrt{{n/3}} = {dimension.each(np.sqrt(DIMENSIONS / 3)):.2f}$, and
    {dimension.each(percentages(measured_inside))} % of the points fall inside
    the ball, against $p_n =$ {dimension.each(percentages(rate))} %.
    """
)
```

```python hidden
left = EDGES[:-1] < 1.0 - 1e-9


def bars(which, name):
    return P.rectY(
        x1=EDGES[:-1][which],
        x2=EDGES[1:][which],
        y=densities[:, which],
        series=name,
        inset=0,
        tip=False,
    )


P.figure(
    bars(left, "inside the ball"),
    bars(~left, "outside"),
    P.ruleX(x=np.sqrt(DIMENSIONS / 3)[:, None], strokeDasharray="4 3"),
    title="Distribution of ‖x‖ for uniform points of the cube",
    frames=dimension,
    x={"domain": [0, 4.5], "label": "norm ‖x‖"},
    y={"domain": [0, 1.9], "label": "density"},
    digits=3,
)
```

The measured rate $k/N$ follows $p_n$ until it drops below $1/N$, where the run
expects less than one hit. With no hits, $\hat V_n=0$ and the relative error is
1. The right-hand panel leaves out $n=1$, where the ball fills the segment and
there is no error.

```python hidden
visible = rate_mc > 0
P.grid(
    P.figure(
        P.line(x=DIMENSIONS, y=rate, series="exact pₙ"),
        P.dot(x=DIMENSIONS[visible], y=rate_mc[visible], r=3.5, series="measured k/N"),
        P.ruleY([1 / N_SAMPLES], strokeDasharray="4 3", strokeOpacity=0.6),
        P.text(
            x=[1.5],
            y=[1 / N_SAMPLES],
            text=["1/N"],
            textAnchor="start",
            dy=-8,
        ),
        title="Acceptance of rejection in the cube",
        x={"label": "dimension n", "ticks": DIMENSIONS[1::2]},
        y={
            "type": "log",
            "label": "acceptance rate",
            "domain": [1e-9, 1],
            "ticks": [1e-9, 1e-6, 1e-3, 1],
        },
        grid=True,
    ),
    P.figure(
        P.line(x=DIMENSIONS[1:], y=expected_error[1:], series="expected σ/Vₙ"),
        P.dot(x=DIMENSIONS[1:], y=relative_error[1:], r=3.5, series="measured"),
        title=f"Relative error with N = {N_SAMPLES:,}",
        x={"label": "dimension n", "ticks": DIMENSIONS[1::2]},
        y={
            "type": "log",
            "label": "relative error",
            "domain": [1e-6, 10],
            "ticks": [1e-6, 1e-4, 1e-2, 1],
        },
        grid=True,
    ),
)
```

```python hidden
no_hits = ", ".join(str(int(n)) for n in DIMENSIONS[hits == 0])
cost_rows = [
    f"| {n} | {p:.3e} | {(1 - p) / (p * 0.01**2):.3e} |"
    for n, p in zip(DIMENSIONS, rate, strict=True)
    if n in (2, 5, 10, 15, 20)
]
md(
    "\n".join(
        [
            r"The estimator $\hat V_n=2^nk/N$ has typical relative error",
            r"$\sqrt{(1-p_n)/(p_nN)}$. Holding that error at 1 % takes",
            r"$N\approx(1-p_n)/(p_n\,10^{-4})$ points:",
            "",
            "| $n$ | $p_n$ | $N$ for a 1 % error |",
            "|---:|---:|---:|",
            *cost_rows,
            "",
            f"With $N={N_SAMPLES:,}$ the run has no hits at all for",
            f"$n={no_hits}$. Raising $N$ does not fix the method, because the",
            r"cost grows as $1/p_n$, faster than any exponential in $n$.",
        ]
    )
)
```

The general name is the _curse of dimensionality_, but here the cause is
concrete: the cube is a poor box for the ball, and the hit rate $p_n$ falls
faster than any exponential. Monte Carlo itself does not suffer from this,
because its error is $\sigma/\sqrt N$ in any dimension; what grows here is
$\sigma/V_n$. For deterministic algorithms the curse cannot be avoided.
Hinrichs, Prochno and Ullrich (_J. Complexity_ 50, 2019) prove it for $C^1$
functions with bounded derivatives on the isotropic convex bodies that meet
their hypotheses. Those include the $\ell_p$ balls with $2\le p\le\infty$
normalised to volume 1, the cube being $p=\infty$. On them the number of
evaluations needed in the worst case grows exponentially with the dimension.
Their proof uses the fact that the volume of those bodies concentrates in a
thin shell around their typical radius, the same effect the $\|x\|$ figure
shows.

## Convergence with $N$

One run per dimension records the cumulative hits at 17 sizes between $10^2$
and $10^6$. The expected relative error is $\sqrt{(1-p_n)/(p_nN)}$.

```python
CHECKPOINTS = np.unique(np.logspace(2, 6, 17).astype(np.int64))
CONVERGENCE_DIMS = (2, 4, 8, 12)
convergence = {}
for n in CONVERGENCE_DIMS:
    k = cumulative_hits(n, CHECKPOINTS, 99 + n)
    estimate_n = 2.0**n * k / CHECKPOINTS
    convergence[n] = np.abs(estimate_n - exact_volume(n)) / exact_volume(n)
```

```python hidden
convergence_marks = []
for n in CONVERGENCE_DIMS:
    p = exact_rate(n)
    convergence_marks += [
        P.line(
            x=CHECKPOINTS,
            y=convergence[n],
            marker="dot",
            series=f"n = {n}",
        ),
        P.line(
            x=CHECKPOINTS,
            y=np.sqrt((1 - p) / (p * CHECKPOINTS)),
            strokeDasharray="5 3",
            series=f"n = {n}",
            tip=False,
        ),
    ]

P.figure(
    *convergence_marks,
    title="Relative error: measured (dots) and expected (dashes)",
    x={"type": "log", "label": "number of samples N"},
    y={
        "type": "log",
        "label": "relative error",
        "domain": [1e-5, 10],
        "ticks": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10],
    },
    grid=True,
)
```

In every dimension the error decays as $N^{-1/2}$, but the constant
$\sqrt{(1-p_n)/p_n}$ grows with $n$. The measured curve follows the expected
one, with the fluctuations of a single run.
$$
