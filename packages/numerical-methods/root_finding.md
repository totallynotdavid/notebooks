```python hidden
from decimal import Decimal, getcontext

import numpy as np
from quire import md
from quire import plot as P
```

# Solving nonlinear equations

A root of $f$ is a point $x^\ast$ with $f(x^\ast)=0$. Most equations have no
closed-form solution, so a program finds a root by iteration: it starts from a
guess or an interval and improves it until the error is small enough. This
article compares three methods, what each one needs and how fast it converges:

| method         | needs                     | convergence                  |
| -------------- | ------------------------- | ---------------------------- |
| bisection      | $f(a)f(b)<0$              | linear, ratio $\tfrac12$     |
| false position | $f(a)f(b)<0$              | linear, ratio depends on $f$ |
| Newton         | $f'$ and a starting point | quadratic at a simple root   |

Each iteration:

- **Bisection:** $c=\frac{a+b}{2}$; keep the half where $f$ changes sign.
- **False position:** $c=\dfrac{af(b)-bf(a)}{f(b)-f(a)}$, where the chord meets
  the axis, with the same sign rule.
- **Newton:** $x_{k+1}=x_k-\dfrac{f(x_k)}{f'(x_k)}$.

Convergence of order $p$ means $e_{k+1}\approx C\,e_k^{\,p}$, with
$e_k=|x_k-x^\ast|$. On a semilog plot of $e_k$ against $k$, a linear method is a
straight line and a quadratic one falls faster and faster: the number of correct
digits doubles at each step.

```python
def bisection(f, a, b, n):
    """n bisection steps. Returns the midpoints and the half-widths.

    After each step the midpoint of the remaining interval is taken. Its
    half-width bounds the error, which in practice can be much smaller.
    """
    fa = f(a)
    if fa * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    midpoints, half_widths = [], []
    for _ in range(n):
        c = (a + b) / 2
        fc = f(c)
        if fc == 0:
            midpoints.append(c)
            half_widths.append(0.0)
            break
        if np.sign(fc) == np.sign(fa):
            a, fa = c, fc
        else:
            b = c
        midpoints.append((a + b) / 2)
        half_widths.append((b - a) / 2)
    return np.array(midpoints), np.array(half_widths)


def false_position(f, a, b, n):
    """n false-position steps. Returns where each chord meets the axis and the
    interval [a, b] whose chord gave it."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    crossings, intervals = [], []
    for _ in range(n):
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        crossings.append(c)
        intervals.append((a, b))
        if fc == 0:
            break
        if np.sign(fc) == np.sign(fa):
            a, fa = c, fc
        else:
            b, fb = c, fc
    return np.array(crossings), np.array(intervals)


def newton(f, df, x0, n, multiplicity=1):
    """n Newton steps. `multiplicity` = 1 is the classic method."""
    x = x0
    iterates = []
    for _ in range(n):
        derivative = df(x)
        if derivative == 0:
            break
        x = x - multiplicity * f(x) / derivative
        iterates.append(x)
    return np.array(iterates)
```

## Bisection on $f(x)=x^3+1$

On the interval $[-3,2]$, $f(-3)=-26<0<f(2)=9$ and the root is $-1$. Each step
halves the interval, so after $n$ steps the midpoint of the remaining interval
lies within $(b-a)/2^{n+1}$ of the root. Reaching a tolerance $\tau$ takes
$n\ge\log_2\frac{b-a}{\tau}-1$ steps, whatever $f$ is.

```python
def cube_plus_one(x):
    return x**3 + 1


rows = []
for tol in (1e-2, 1e-4, 1e-6, 1e-8):
    n = int(np.ceil(np.log2(5 / tol) - 1))
    midpoints, half_widths = bisection(cube_plus_one, -3.0, 2.0, n)
    rows.append(
        f"| {tol:.0e} | {n} | {midpoints[-1]:.9f} | {abs(midpoints[-1] + 1):.1e} "
        f"| {half_widths[-1]:.1e} |"
    )
md(
    "\n".join(
        [
            "| $\\tau$ | steps $n$ | $x_n$ | actual error | half-width |",
            "|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

The actual error stays below the half-width, which is the guaranteed bound. That
is why $n$ does not depend on where the root sits inside the interval.

## The three methods on $f(x)=x^3+5x^2+2$

$f'(x)=3x^2+10x$. This function has one real root, $x^\ast\approx-5.0776$ (the
other two are complex), and it lies in $[-6,-4]$, where $f(-6)=-34<0<f(-4)=18$.
To measure the error with more digits than `float64` holds, the root is computed
to 60 digits with `decimal`, and each iterate, converted exactly, is compared
against it.

```python
getcontext().prec = 60


def f_cubic(x):
    return x**3 + 5 * x**2 + 2


def df_cubic(x):
    return 3 * x**2 + 10 * x


def high_precision_root(x0):
    x = Decimal(x0)
    for _ in range(100):
        x -= (x**3 + 5 * x**2 + 2) / (3 * x**2 + 10 * x)
    return x


ROOT = high_precision_root(-5)


def absolute_error(iterates):
    """|x_k - x*| computed with 60 digits."""
    return [abs(Decimal(float(x)) - ROOT) for x in iterates]


midpoints, bisection_widths = bisection(f_cubic, -6.0, -4.0, 50)
crossings, false_intervals = false_position(f_cubic, -6.0, -4.0, 40)
histories = {
    "bisection": midpoints,
    "false position": crossings,
    "Newton ($x_0=-6$)": newton(f_cubic, df_cubic, -6.0, 6),
}
errors = {
    name: np.array([float(e) for e in absolute_error(h)])
    for name, h in histories.items()
}
```

The animations follow each method until it is very close to the root. Each step
appears first in the window of the previous step, then the window zooms in on
the new $x_k$. Earlier steps stay faint. The corner gives $x_k$, its error and
the width of the window.

```python hidden
STEP_FRAMES, ZOOM_FRAMES = 5, 9
START = STEP_FRAMES + ZOOM_FRAMES
ROOT_F = float(ROOT)
# Points crowd towards the root so the curve stays smooth when the window is
# 10⁻⁸ wide.
_far = np.logspace(0.4, -10, 400)
CURVE_X = ROOT_F + np.concatenate([-_far, _far[::-1]])
HALO = {"stroke": "var(--plot-background)", "strokeWidth": 6, "fill": "currentColor"}
OUTLINE = {"stroke": "var(--plot-background)", "strokeWidth": 1.5}


def walk(centres, half_widths):
    """The step each frame shows and the x domain [min, max] of that frame.

    Step j first appears in the window of step j−1. Then the half-width
    shrinks geometrically to that of step j, and the centre follows it.
    """
    c = np.concatenate([[-5.0], centres])
    w = np.concatenate([[1.2], half_widths])
    ease = (1 - np.cos(np.pi * np.arange(1, ZOOM_FRAMES + 1) / ZOOM_FRAMES)) / 2
    t = np.concatenate([np.zeros(STEP_FRAMES), ease])
    steps, domains = [], []
    for j in range(len(centres)):
        width = w[j] * (w[j + 1] / w[j]) ** t
        progress = (w[j] - width) / (w[j] - w[j + 1])
        centre = c[j] + (c[j + 1] - c[j]) * progress
        steps.append(np.full(len(t), j))
        domains.append(np.column_stack([centre - width, centre + width]))
    return np.concatenate(steps), np.concatenate(domains)


def y_axis(domains):
    """The range of f in each x window, with a margin."""
    sample = f_cubic(np.linspace(domains[:, 0], domains[:, 1], 65))
    low, high = sample.min(axis=0), sample.max(axis=0)
    margin = 0.15 * (high - low)
    return np.column_stack([low - margin, high + margin])


def animation(marks, steps, domains, iterates, error, title):
    """The curve, the axis, the method's marks and each frame's caption."""
    caption = [
        f"k = {j + 1}\nxₖ = {iterates[j]:.12f}\neₖ = {error[j]:.1e}\n"
        f"window: {hi - lo:.1e}"
        for j, (lo, hi) in zip(steps, domains, strict=True)
    ]
    return P.figure(
        P.line(
            x=CURVE_X,
            y=f_cubic(CURVE_X),
            stroke="currentColor",
            strokeOpacity=0.45,
            clip=True,
        ),
        P.ruleY([0], strokeOpacity=0.6),
        *marks,
        P.text(
            text=np.array(caption)[:, None],
            # f increases through the root, so the bottom-right corner is empty.
            frameAnchor="bottom-right",
            lineAnchor="bottom",
            textAnchor="end",
            lineHeight=1.3,
            dx=-8,
            dy=-8,
            **HALO,
        ),
        title=title,
        frames=[f"k = {j + 1}" for j in steps],
        fps=12,
        digits=12,
        x={"domain": domains, "label": "x", "ticks": 3},
        y={"domain": y_axis(domains), "label": "f(x)", "ticks": 4},
        grid=True,
    )
```

**Bisection.** The bar is the remaining interval and the dot is its midpoint.
Each step cuts the interval in two.

```python hidden
N_BISECTION = 18
m, h = midpoints[:N_BISECTION], bisection_widths[:N_BISECTION]
steps, domains = walk(m, 1.5 * h)
start = np.arange(N_BISECTION) * START
parent_m = np.concatenate([[-5.0], m])[steps, None]
parent_h = np.concatenate([[1.0], h])[steps, None]
COLOUR = "var(--chart-1)"
animation(
    [
        P.link(
            x1=parent_m - parent_h,
            x2=parent_m + parent_h,
            y1=[0.0],
            y2=[0.0],
            stroke=COLOUR,
            strokeWidth=10,
            strokeOpacity=0.2,
            clip=True,
        ),
        P.dot(
            x=m,
            y=np.zeros(N_BISECTION),
            since=start,
            r=2,
            fill="currentColor",
            fillOpacity=0.5,
            clip=True,
        ),
        P.link(
            x1=(m - h)[steps, None],
            x2=(m + h)[steps, None],
            y1=[0.0],
            y2=[0.0],
            stroke=COLOUR,
            strokeWidth=10,
            strokeOpacity=0.5,
            clip=True,
        ),
        P.link(
            x1=m[steps, None],
            x2=m[steps, None],
            y1=[0.0],
            y2=f_cubic(m)[steps, None],
            stroke=COLOUR,
            strokeDasharray="2 3",
            clip=True,
        ),
        P.dot(x=m[steps, None], y=[0.0], r=4.5, fill=COLOUR, clip=True, **OUTLINE),
    ],
    steps,
    domains,
    m,
    errors["bisection"],
    "Bisection, f(x) = x³ + 5x² + 2",
)
```

```python hidden
false_ratio = errors["false position"][11] / errors["false position"][10]
md(
    rf"""**False position.** The chord joins $(a,f(a))$ and $(b,f(b))$, and the
point where it meets the axis is the new $x_k$. On $[-6,-4]$ the function is
concave ($f''=6x+10<0$), so the left end, $-6$, never moves and the error
shrinks by an almost constant factor, {false_ratio:.2f} at step 12."""
)
```

```python hidden
N_FALSE = 12
x_f = crossings[:N_FALSE]
a, b = false_intervals[:N_FALSE].T
e_f = errors["false position"]
steps, domains = walk(x_f, 4 * e_f[:N_FALSE])
start = np.arange(N_FALSE) * START
COLOUR = "var(--chart-2)"
animation(
    [
        P.link(
            x1=a,
            x2=b,
            y1=f_cubic(a),
            y2=f_cubic(b),
            since=start,
            stroke=COLOUR,
            strokeOpacity=0.2,
            clip=True,
        ),
        P.dot(
            x=x_f,
            y=np.zeros(N_FALSE),
            since=start,
            r=2.5,
            fill=COLOUR,
            fillOpacity=0.4,
            clip=True,
        ),
        P.link(
            x1=a[steps, None],
            x2=b[steps, None],
            y1=f_cubic(a)[steps, None],
            y2=f_cubic(b)[steps, None],
            stroke=COLOUR,
            strokeWidth=1.5,
            clip=True,
        ),
        P.link(
            x1=x_f[steps, None],
            x2=x_f[steps, None],
            y1=[0.0],
            y2=f_cubic(x_f)[steps, None],
            stroke=COLOUR,
            strokeDasharray="2 3",
            clip=True,
        ),
        P.dot(x=x_f[steps, None], y=[0.0], r=4.5, fill=COLOUR, clip=True, **OUTLINE),
    ],
    steps,
    domains,
    x_f,
    e_f,
    "False position, f(x) = x³ + 5x² + 2",
)
```

```python hidden
e_n = errors["Newton ($x_0=-6$)"]


def power(e):
    """The order of magnitude of e, in LaTeX."""
    return rf"10^{{{int(np.floor(np.log10(e)))}}}"


md(
    rf"""**Newton.** The tangent at $(x_{{k-1}},f(x_{{k-1}}))$ meets the axis at
$x_k$. Near the root the error is squared at each step: $e_2\sim{power(e_n[1])}$,
$e_3\sim{power(e_n[2])}$, $e_4\sim{power(e_n[3])}$. At the last step the window
stops shrinking, because $e_5$ is already at the rounding level of
`float64`."""
)
```

```python hidden
N_NEWTON = 5
path = np.concatenate([[-6.0], histories["Newton ($x_0=-6$)"]])
before, x_n = path[:N_NEWTON], path[1 : N_NEWTON + 1]
steps, domains = walk(x_n, np.maximum(3 * e_n[:N_NEWTON], 2e-9))
start = np.arange(N_NEWTON) * START
COLOUR = "var(--chart-3)"
animation(
    [
        P.link(
            x1=before,
            x2=x_n,
            y1=f_cubic(before),
            y2=np.zeros(N_NEWTON),
            since=start,
            stroke=COLOUR,
            strokeOpacity=0.2,
            clip=True,
        ),
        P.dot(
            x=x_n,
            y=np.zeros(N_NEWTON),
            since=start,
            r=2.5,
            fill=COLOUR,
            fillOpacity=0.4,
            clip=True,
        ),
        P.link(
            x1=before[steps, None],
            x2=x_n[steps, None],
            y1=f_cubic(before)[steps, None],
            y2=[0.0],
            stroke=COLOUR,
            strokeWidth=1.5,
            clip=True,
        ),
        P.dot(
            x=before[steps, None],
            y=f_cubic(before)[steps, None],
            r=3,
            fill=COLOUR,
            clip=True,
        ),
        P.dot(x=x_n[steps, None], y=[0.0], r=4.5, fill=COLOUR, clip=True, **OUTLINE),
    ],
    steps,
    domains,
    x_n,
    e_n,
    "Newton from x₀ = −6, f(x) = x³ + 5x² + 2",
)
```

```python hidden
LABELS = {
    "bisection": "bisection",
    "false position": "false position",
    "Newton ($x_0=-6$)": "Newton, x₀ = −6",
}
EPS = np.finfo(float).eps


def log_series(e, name, **options):
    """Iteration against error, without the zeros a log axis cannot show."""
    k = np.arange(1, len(e) + 1)
    return P.line(x=k[e > 0], y=e[e > 0], series=name, **options)


P.figure(
    *(log_series(e, LABELS[n], marker="dot") for n, e in errors.items()),
    log_series(bisection_widths, "bisection bound, (b−a)/2ᵏ⁺¹", strokeDasharray="1 3"),
    P.ruleY([EPS], strokeDasharray="4 3", strokeOpacity=0.6),
    P.text(x=[1], y=[EPS], text=["ε"], textAnchor="start", dx=6, dy=-8),
    title="Error of each method, f(x) = x³ + 5x² + 2",
    x={"label": "iteration k"},
    y={"type": "log", "domain": [1e-17, 10], "label": "|xₖ − x*|"},
    grid=True,
)
```

```python hidden
def first(e, tol):
    k = np.flatnonzero(e < tol)
    return str(k[0] + 1) if len(k) else "never"


tols = (1e-4, 1e-8, 1e-12)
rows = [
    f"| {LABELS[n]} | " + " | ".join(first(e, t) for t in tols) + " |"
    for n, e in errors.items()
]
rows.append(
    "| bisection, bound | "
    + " | ".join(first(bisection_widths, t) for t in tols)
    + " |"
)
md(
    "\n".join(
        [
            "First iteration whose actual error is below the tolerance:",
            "",
            "| method | $10^{-4}$ | $10^{-8}$ | $10^{-12}$ |",
            "|---|---:|---:|---:|",
            *rows,
        ]
    )
)
```

```python hidden
newton_steps = first(errors["Newton ($x_0=-6$)"], 1e-12)
md(
    f"""
    The actual error of bisection does not fall monotonically (the root can land
    near a midpoint by chance), but the bound does, and the bound is what the
    method guarantees. False position falls almost as a straight line, faster
    than bisection. Newton drops below $10^{{-12}}$ in {newton_steps} steps.
    """
)
```

## The observed order of convergence

If $e_{k+1}\approx C\,e_k^{\,p}$ then
$p\approx\dfrac{\ln(e_{k+1}/e_k)}{\ln(e_k/e_{k-1})}$. On a log-log plot of
$e_{k+1}$ against $e_k$, $p$ is the slope. Only errors above $10^{-14}$ are
used, before `float64` rounding dominates. For bisection the bound is used,
because it halves exactly.

```python
series = {
    "bisection (bound)": bisection_widths,
    "false position": errors["false position"],
    "Newton ($x_0=-6$)": errors["Newton ($x_0=-6$)"],
}
orders = {}
ratios = {}
for name, e in series.items():
    e = e[e > 1e-14]
    orders[name] = np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])
    ratios[name] = e[1:] / e[:-1]
valid_series = {n: e[e > 1e-14] for n, e in series.items()}
```

```python hidden
LABELS["bisection (bound)"] = "bisection (bound)"
P.figure(
    *(
        P.line(x=e[:-1], y=e[1:], series=LABELS[n], marker="dot")
        for n, e in valid_series.items()
    ),
    P.line(x=[1e-14, 1], y=[1e-14, 1], series="eₖ₊₁ = eₖ", strokeDasharray="1 3"),
    title="The slope is p",
    x={"type": "log", "label": "eₖ"},
    y={"type": "log", "label": "eₖ₊₁"},
    grid=True,
)
```

```python hidden
md(
    "\n".join(
        [
            "| method | $p$ (median) | last $e_{k+1}/e_k$ |",
            "|---|---:|---:|",
            *[
                f"| {LABELS[n]} | {np.median(orders[n]):.2f} | {ratios[n][-1]:.3f} |"
                for n in orders
            ],
        ]
    )
)
```

```python hidden
md(
    f"""
    Bisection and false position give $p=1$ (linear convergence) with ratios
    {ratios["bisection (bound)"][-1]:.2f} and
    {ratios["false position"][-1]:.2f}. The second depends on the function and
    the interval; the first does not. Newton gives $p=2$, and its ratios
    $e_{{k+1}}/e_k$ do not settle: they tend to zero.
    """
)
```

In false position one end stays fixed in every iteration (the function is
concave on the interval and the chord always lands on the same side), so the
interval does not shrink and the bisection test $|b-a|<\tau$ does not work.
Measure $|f|$ or the change between iterates instead.

## When Newton fails or loses its order

**Starting point.** With the same $f$ and $x_0=-1$, $f(-1)=6$ and $f'(-1)=-7$,
so $x_1=-1-6/(-7)\approx-0.143$. The first step lands near $x=0$, where $f'=0$
and the tangents are almost flat, and the next iterates jump around without
approaching the root. From $x_0=-6$ it converges, as shown above. Newton needs
no bracket, so it guarantees nothing far from the root.

**Multiple root.** If $f(x)=(x-1)^2(x+2)$, the root $x=1$ is double: $f'(1)=0$
and convergence drops to linear with ratio $\tfrac12$. For a root of
multiplicity $m$, $x_{k+1}=x_k-m\,f(x_k)/f'(x_k)$ restores order 2.

```python
bad_iterates = newton(f_cubic, df_cubic, -1.0, 40)
n_close = int(np.sum(np.abs(bad_iterates - float(ROOT)) < 1e-6))


def f_double(x):
    return (x - 1) ** 2 * (x + 2)


def df_double(x):
    return (x - 1) * (3 * x + 3)


double_root_error = {
    "classic Newton": np.abs(newton(f_double, df_double, 2.0, 14) - 1),
    "Newton with $m=2$": np.abs(newton(f_double, df_double, 2.0, 14, 2) - 1),
}
```

```python hidden
md(
    f"From $x_0=-1$, {n_close} of the 40 Newton iterates lie within "
    f"$10^{{-6}}$ of the root. First iterate: $x_1={bad_iterates[0]:.4f}$. "
    f"The iterate closest to $x=0$ is {np.min(np.abs(bad_iterates)):.3f} away."
)
```

```python hidden
P.figure(
    log_series(double_root_error["classic Newton"], "classic Newton", marker="dot"),
    log_series(
        double_root_error["Newton with $m=2$"], "Newton with m = 2", marker="dot"
    ),
    title="Double root of f(x) = (x − 1)²(x + 2), x₀ = 2",
    x={"label": "iteration k"},
    y={"type": "log", "label": "|xₖ − 1|"},
    grid=True,
)
```

```python hidden
e = double_root_error["classic Newton"]
md(
    f"""
    At the double root the error of classic Newton halves at each step (from
    {e[0]:.2e} to {e[-1]:.2e} in 14 steps, ratio {e[-1] / e[-2]:.3f}). With
    $m=2$ the error reaches zero in `float64` in
    {np.flatnonzero(double_root_error["Newton with $m=2$"] == 0)[0] + 1} steps.
    The price is knowing $m$ in advance.
    """
)
```
