```python hidden
import numpy as np
from quire import md
from quire import plot as P
```

# Heat equation in one dimension

A rod of length $L$ with diffusivity $\alpha$ evolves according to

$$
\begin{gathered}
\frac{\partial T}{\partial t}=\alpha\frac{\partial^2T}{\partial x^2},\\
T(0,t)=0,\quad T(L,t)=T_b,\\
T(x,0)=0\ \ (0\le x<L).
\end{gathered}
$$

The rod starts cold and its right end is suddenly heated to $T_b$. This page
solves the problem with two finite-difference schemes, measures their error
against the exact solution, and shows when and why one of them becomes unstable.

The problem has an analytical solution. With $T=T_b\,x/L+u$, $u$ satisfies the
equation with both ends at zero and the initial condition $u(x,0)=-T_b\,x/L$.
Its sine series gives

$$
\begin{aligned}
T(x,t) &= T_b\frac{x}{L}
+ \sum_{n=1}^{\infty} b_n \sin(k_n x)\,e^{-\alpha k_n^2 t},\\
b_n &= \frac{2T_b(-1)^n}{n\pi},\qquad k_n = \frac{n\pi}{L}.
\end{aligned}
$$

Mode $n$ decays with time constant $1/(\alpha k_n^2)$. For $t>0$ the factor
$e^{-\alpha k_n^2 t}$ makes the series converge fast, and 400 terms serve as the
reference.

```python
ALPHA, LENGTH, T_EDGE, NODES = 10.0, 10.0, 100.0, 21
x = np.linspace(0.0, LENGTH, NODES)
dx = x[1] - x[0]


def fourier(t, terms=400):
    n = np.arange(1, terms + 1)[:, None]
    coef = 2 * T_EDGE * (-1.0) ** n / (n * np.pi)
    modes = (
        coef
        * np.sin(n * np.pi * x / LENGTH)
        * np.exp(-ALPHA * (n * np.pi / LENGTH) ** 2 * t)
    )
    return T_EDGE * x / LENGTH + modes.sum(axis=0)
```

```python hidden
exponent = ALPHA * (401 * np.pi / LENGTH) ** 2 * 0.01
md(
    rf"""
    At the first instant compared, $t=0.01$, the first omitted term carries the
    factor $e^{{-{exponent:.0f}}}$, and later terms decay faster still. The
    truncation is invisible next to every error on this page.
    """
)
```

## Schemes

Write $T_i^n\approx T(i\,\Delta x,\,n\,\Delta t)$ and define the number

$$
r=\frac{\alpha\,\Delta t}{\Delta x^2}.
$$

The **explicit scheme** FTCS (forward time, centred space) is

$$
T_i^{n+1}=T_i^n+r\left(T_{i-1}^n-2T_i^n+T_{i+1}^n\right).
$$

Stability is read from a Fourier mode, $T_i^n=G^n e^{ik\,i\Delta x}$ with
wavenumber $k$. Substituting it into the scheme gives the **amplification
factor** $G$, the number each step multiplies the mode's amplitude by:
$G=1-4r\sin^2(k\Delta x/2)$. As $k\Delta x\to\pi$, $G$ tends to $1-4r$, whose
magnitude exceeds 1 when $r>1/2$. The scheme is therefore stable only for
$r\le1/2$. With $N$ grid intervals and fixed ends, the grid modes are $k_n\Delta
x = n\pi/N$ for $n=1,\dots,N-1$, and the most oscillatory one is $n=N-1$.

```python hidden
def explicit_factor(r, n):
    return 1 - 4 * r * np.sin(n * np.pi / (2 * (NODES - 1))) ** 2


md(
    rf"""
    Here $N={NODES - 1}$. At $r=1/2$ that mode is multiplied by
    {explicit_factor(0.5, NODES - 2):.4f} at each step: it changes sign and
    decays slowly. At $r=0.6$ the factor is
    {explicit_factor(0.6, NODES - 2):.3f}, and the mode grows.
    """
)
```

**Crank–Nicolson** averages the Laplacian between $n$ and $n+1$:

$$
\begin{aligned}
T_i^{n+1}-\tfrac r2\,\delta^2T_i^{n+1} &= T_i^{n}+\tfrac r2\,\delta^2T_i^{n},\\
\delta^2T_i &= T_{i-1}-2T_i+T_{i+1}.
\end{aligned}
$$

Each step solves a tridiagonal system. Its amplification factor,
$G=\dfrac{1-2r\sin^2(k\Delta x/2)}{1+2r\sin^2(k\Delta x/2)}$, has magnitude
below 1 for every $r$. Its truncation error is $O(\Delta t^2+\Delta x^2)$,
against $O(\Delta t+\Delta x^2)$ for the explicit scheme.

**Implicit Euler** evaluates the Laplacian at $n+1$ only,
$(1-r\delta^2)T^{n+1}=T^n$. Its factor is $G=1/(1+4r\sin^2(k\Delta x/2))$,
positive and below 1 for every $r$. It is as stable as Crank–Nicolson but first
order in time. It serves as a contrast at the end of the page.

```python
def initial_condition():
    T = np.zeros(NODES)
    T[-1] = T_EDGE
    return T


def explicit(r, t_final):
    dt = r * dx**2 / ALPHA
    steps = round(t_final / dt)
    T = initial_condition()
    history = [T.copy()]
    for _ in range(steps):
        T[1:-1] += r * (T[:-2] - 2 * T[1:-1] + T[2:])
        history.append(T.copy())
    return dt * np.arange(steps + 1), np.array(history)


def crank_nicolson(r, t_final):
    dt = r * dx**2 / ALPHA
    steps = round(t_final / dt)
    n = NODES - 2
    laplacian = (
        np.diag(-2.0 * np.ones(n))
        + np.diag(np.ones(n - 1), 1)
        + np.diag(np.ones(n - 1), -1)
    )
    left = np.eye(n) - 0.5 * r * laplacian
    right = np.eye(n) + 0.5 * r * laplacian
    T = initial_condition()
    history = [T.copy()]
    for _ in range(steps):
        b = right @ T[1:-1]
        b[-1] += r * T_EDGE  # Holds the right end fixed at both time levels.
        T[1:-1] = np.linalg.solve(left, b)
        history.append(T.copy())
    return dt * np.arange(steps + 1), np.array(history)
```

## Explicit scheme at $r=0.4$, $0.5$ and $0.6$

The runs fix $\alpha=10$, $L=10$, $T_b=100$ and $\Delta x=0.5$, and change
$\Delta t$ to get each $r$. All three advance to $t=1.5$.

```python
T_FINAL = 1.5
R_EXPLICIT = (0.4, 0.5, 0.6)
explicit_runs = {r: explicit(r, T_FINAL) for r in R_EXPLICIT}


def at_instant(t, T, instant):
    k = round(instant / (t[1] - t[0]))
    return t[k], T[k]
```

Each panel shows the profile at four instants. The thin line without markers is
the Fourier solution at the same instant. The vertical scale is clipped to
$[-20, 120]$; each panel's note gives the real value of $\max|T|$.

```python hidden
INSTANTS = (0.1, 0.3, 0.6, 1.5)
panels = [f"r = {r}, Δt = {r * dx**2 / ALPHA:.4f}" for r in R_EXPLICIT]
profiles = [
    at_instant(*explicit_runs[r], instant) for r in R_EXPLICIT for instant in INSTANTS
]
panel = np.repeat(panels, len(INSTANTS) * NODES)
instant = np.tile(np.repeat([f"t = {s}" for s in INSTANTS], NODES), 3)
xs = np.tile(x, len(profiles))
# Beyond the scale the exact value does not change the drawing; the note gives it.
numerical = np.clip(np.concatenate([T for _, T in profiles]), -200.0, 300.0)
exact = np.concatenate([fourier(t) for t, _ in profiles])

P.figure(
    P.line(x=xs, y=exact, z=instant, fx=panel, stroke="currentColor", strokeWidth=0.8),
    P.line(x=xs, y=numerical, stroke=instant, fx=panel, marker="dot", clip=True),
    P.text(
        text=[f"max|T| = {np.abs(explicit_runs[r][1]).max():.3g}" for r in R_EXPLICIT],
        fx=panels,
        frameAnchor="bottom-left",
        dx=6,
        dy=-6,
        stroke="var(--plot-background)",
        strokeWidth=6,
        fill="currentColor",
    ),
    x={"label": "x"},
    y={"label": "T(x, t)", "domain": [-20, 120]},
    fx={"label": None, "domain": panels},
    color={"legend": True},
    grid=True,
    width=1000,
    height=320,
)
```

```python hidden
t_unstable, T_unstable = explicit_runs[0.6]
t_leaves = t_unstable[np.argmax(np.abs(T_unstable).max(axis=1) > 120)]
steps_half = len(explicit_runs[0.5][0]) - 1
md(
    f"""
    At $r=0.4$ the profile follows the Fourier solution. At $r=0.5$ it does too,
    but the most oscillatory mode, which the initial jump at the edge excites,
    only shrinks to {abs(explicit_factor(0.5, NODES - 2)) ** steps_half:.2f} of
    its amplitude over the {steps_half} steps to $t={T_FINAL}$. At $r=0.6$ that
    mode is multiplied by {explicit_factor(0.6, NODES - 2):.3f} at each step, and
    the visible profile is only the node-to-node oscillation, many orders of
    magnitude larger than the physical temperature.

    The animation follows $r=0.4$ and $r=0.6$ every $0.03$ time units. The
    oscillation at $r=0.6$ appears next to the hot edge, where the initial jump
    is, spreads to the left and leaves the plot at $t={t_leaves:.2f}$. From
    then on the frame label tracks its growth while $r=0.4$ follows the Fourier
    solution.
    """
)
```

```python hidden
times = np.arange(0.0, T_FINAL + 1e-9, 0.03)
stable = np.array([at_instant(*explicit_runs[0.4], s)[1] for s in times])
unstable = np.array([at_instant(*explicit_runs[0.6], s)[1] for s in times])

P.figure(
    P.line(
        x=x,
        y=np.array([fourier(s) for s in times]),
        series="Fourier",
        strokeWidth=7,
        strokeOpacity=0.35,
    ),
    P.line(x=x, y=stable, series="r = 0.4", marker="dot"),
    P.line(
        x=x,
        y=np.clip(unstable, -200.0, 300.0),
        series="r = 0.6",
        marker="dot",
        clip=True,
    ),
    frames=[
        f"t = {s:.2f}, max|T| at r = 0.6: {np.abs(T).max():.3g}"
        for s, T in zip(times, unstable, strict=True)
    ],
    fps=8,
    digits=4,
    title="Stable and unstable explicit runs against the Fourier solution",
    x={"label": "x"},
    y={"label": "T(x, t)", "domain": [-20, 120]},
    grid=True,
)
```

## Crank–Nicolson and the error over time

The integration is repeated with Crank–Nicolson and the same $\Delta t$, and
$\max_i|T_i^n-T(x_i,t_n)|$ is measured at every step for both schemes.

```python
cn = {r: crank_nicolson(r, T_FINAL) for r in (0.6, 5.0, 20.0)}


def error_over_time(t, T):
    return np.array([np.abs(T[k] - fourier(t[k])).max() for k in range(len(t))])
```

```python hidden
runs = [
    *[("explicit", r, *explicit_runs[r]) for r in R_EXPLICIT],
    *[("Crank–Nicolson", r, *cn[r]) for r in cn],
]
errors = [error_over_time(t, T) for _, _, t, T in runs]
t_worst = [
    t[1:][np.argmax(e[1:])] for (_, _, t, _), e in zip(runs, errors, strict=True)
]

P.figure(
    *[
        P.line(
            x=t[1:],
            y=error[1:],
            series=f"{name}, r = {r}",
            **({"strokeDasharray": "6 4"} if name == "Crank–Nicolson" else {}),
        )
        for (name, r, t, _), error in zip(runs, errors, strict=True)
        if r != 20.0
    ],
    title="Error against the Fourier solution",
    x={"label": "t"},
    y={"label": "maxᵢ |Tᵢⁿ − T(xᵢ, tₙ)|", "type": "log"},
    color={"legend": True},
    grid=True,
)
```

```python hidden
rows = [
    f"| {name} | {r} | {r * dx**2 / ALPHA:.4f} | {len(t) - 1} "
    f"| {T.min():.3g} | {T.max():.3g} | {error[-1]:.2g} | {error[1:].max():.2g} |"
    for (name, r, t, T), error in zip(runs, errors, strict=True)
]
md(
    "\n".join(
        [
            f"Results up to $t={T_FINAL}$; the physical solution lies between 0 "
            f"and 100. The final error is the one at $t={T_FINAL}$; the maximum "
            "error is the largest over the whole run. Except for the explicit "
            "scheme at $r=0.6$, the maximum occurs no later than "
            f"$t={max(t_worst[:2] + t_worst[3:]):.2f}$. The initial condition is "
            "discontinuous at the corner $(x=L,\\,t=0)$, and no scheme represents "
            "it within a few steps.",
            "",
            r"| scheme | $r$ | $\Delta t$ | steps | $\min T$ | $\max T$ | final error | maximum error |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

```python hidden
INSTANT = 0.75
_, stable = at_instant(*explicit_runs[0.4], INSTANT)

P.figure(
    P.line(x=x, y=fourier(INSTANT), series="Fourier", strokeWidth=1.5),
    *[
        P.line(
            x=x,
            y=at_instant(*cn[r], INSTANT)[1],
            series=f"Crank–Nicolson, r = {r}",
            marker="dot",
        )
        for r in (0.6, 5.0)
    ],
    P.line(
        x=x,
        y=stable,
        series="explicit, r = 0.4",
        marker="circle-stroke",
        strokeDasharray="6 4",
    ),
    title=f"Profiles at t = {INSTANT}",
    x={"label": "x"},
    y={"label": "T(x, t)"},
    color={"legend": True},
    grid=True,
)
```

```python hidden
def implicit(r, t_final):
    """Interior maximum of implicit Euler, (I - r δ²) Tⁿ⁺¹ = Tⁿ, over the run."""
    dt = r * dx**2 / ALPHA
    steps = round(t_final / dt)
    n = NODES - 2
    left = (
        np.diag((1 + 2 * r) * np.ones(n))
        - r * np.diag(np.ones(n - 1), 1)
        - r * np.diag(np.ones(n - 1), -1)
    )
    T = initial_condition()
    maximum = 0.0
    for _ in range(steps):
        b = T[1:-1].copy()
        b[-1] += r * T_EDGE
        T[1:-1] = np.linalg.solve(left, b)
        maximum = max(maximum, T[1:-1].max())
    return maximum


def cn_factor(r, n):
    s = 2 * r * np.sin(n * np.pi / (2 * (NODES - 1))) ** 2
    return (1 - s) / (1 + s)


final_error = {r: error_over_time(*cn[r])[-1] for r in cn}
smallest = min(e[-1] for e in errors) == final_error[0.6]
implicit_max = {r: implicit(r, T_FINAL) for r in (5.0, 20.0)}
md(
    f"""
    Crank–Nicolson stays stable for every $r$. At $r=0.6$ its error at $t=1.5$
    is {final_error[0.6]:.2g}{", the smallest in the table" if smallest else ""}.
    At $r=5$ the step is {5.0 / 0.6:.1f} times larger and the error stays
    bounded. The initial condition is discontinuous at $x=L$, though, and for
    large $r$ the factor of the high-frequency modes approaches $-1$: at $r=20$
    mode $n={NODES - 2}$ is multiplied by {cn_factor(20.0, NODES - 2):.3f} at
    each step. That is why $r=5$ and $r=20$ produce values up to
    {cn[5.0][1].max():.0f} and {cn[20.0][1].max():.0f}, above $T_b$, which the
    physical solution never reaches. Implicit Euler, whose factor is positive,
    with the same steps keeps every interior node below
    {implicit_max[5.0]:.1f} at $r=5$ and {implicit_max[20.0]:.1f} at $r=20$. It
    has no oscillation, at the cost of an $O(\\Delta t)$ truncation error.
    """
)
```
