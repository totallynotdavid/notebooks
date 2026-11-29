```python hidden
from math import factorial

import numpy as np
from quire import md, parameter
from quire import plot as P
```

# Polynomial interpolation

Interpolation builds a function that passes through a set of known points, so a
program can estimate values between them. Given $n+1$ points $(x_i,y_i)$ with
distinct $x_i$, there is exactly one polynomial $p$ of degree $\le n$ with
$p(x_i)=y_i$. It can be written in several forms. In exact arithmetic they all
give the same polynomial; they differ in cost and in how they update when a new
point arrives.

| form     | expression                                                              | new point     |
| -------- | ----------------------------------------------------------------------- | ------------- |
| Lagrange | $p(x)=\sum_i y_i L_i(x)$, $L_i(x)=\prod_{j\ne i}\dfrac{x-x_j}{x_i-x_j}$ | recompute all |
| Newton   | $p(x)=\sum_k [x_0,\ldots,x_k]\prod_{j<k}(x-x_j)$                        | add one term  |

In the Newton form, $[x_0,\ldots,x_k]$ is the divided difference of order $k$:
$[x_0]=y_0$, $[x_0,x_1]=(y_1-y_0)/(x_1-x_0)$ is the slope of the secant, and the
Newton section gives the recurrence for higher orders.

```python
def lagrange(x, y, t):
    """Value at t of the Lagrange polynomial through (x, y)."""
    t = np.asarray(t, dtype=float)
    total = np.zeros_like(t)
    for i in range(len(x)):
        basis = np.ones_like(t)
        for j in range(len(x)):
            if i != j:
                basis *= (t - x[j]) / (x[i] - x[j])
        total += y[i] * basis
    return total


def divided_differences(x, y):
    """Columns of the divided difference table.

    Column j has n - j entries: [x_i, ..., x_{i+j}] for i = 0...
    """
    x = np.asarray(x, dtype=float)
    columns = [np.asarray(y, dtype=float)]
    for j in range(1, len(x)):
        previous = columns[-1]
        columns.append((previous[1:] - previous[:-1]) / (x[j:] - x[: len(x) - j]))
    return columns


def newton(x, y, t, terms=None):
    """Newton polynomial at t with `terms` coefficients (all if None)."""
    coef = [c[0] for c in divided_differences(x, y)][:terms]
    result = np.full_like(np.asarray(t, dtype=float), coef[-1])
    for k in range(len(coef) - 2, -1, -1):
        result = result * (t - x[k]) + coef[k]
    return result
```

## Lagrange with four points

The data are $x=1,2,3,4$ with $y=0.671$, $0.620$, $0.567$, $0.520$, interpolated
at $x=2.8$. Each $L_i$ is 1 at $x_i$ and 0 at the other nodes.

```python
X_L = np.array([1.0, 2.0, 3.0, 4.0])
Y_L = np.array([0.671, 0.620, 0.567, 0.520])
lagrange_value = float(lagrange(X_L, Y_L, np.array(2.8)))
weights = [float(lagrange(X_L, np.eye(4)[i], np.array(2.8))) for i in range(4)]
md(
    "\n".join(
        [
            "| $i$ | $x_i$ | $y_i$ | $L_i(2.8)$ | $y_iL_i(2.8)$ |",
            "|---:|---:|---:|---:|---:|",
            *[
                f"| {i} | {X_L[i]:.0f} | {Y_L[i]:.3f} | {weights[i]:+.4f} | {Y_L[i] * weights[i]:+.5f} |"
                for i in range(4)
            ],
        ]
    )
)
```

```python hidden
md(
    f"$p(2.8)=\\sum_i y_iL_i(2.8)={lagrange_value:.5f}$. "
    f"The $L_i(2.8)$ add up to {sum(weights):.1f}."
)
```

```python hidden
t = np.linspace(0.8, 4.2, 300)
P.grid(
    P.figure(
        *(
            P.line(x=t, y=lagrange(X_L, np.eye(4)[i], t), series=f"L{'₀₁₂₃'[i]}")
            for i in range(4)
        ),
        P.ruleY([0]),
        title="Lagrange basis polynomials",
        x={"label": "x"},
        grid=True,
    ),
    P.figure(
        P.line(x=t, y=lagrange(X_L, Y_L, t), series="p(x)"),
        P.dot(x=X_L, y=Y_L, r=4, series="data"),
        P.dot(x=[2.8], y=[lagrange_value], r=6, series="p(2.8)"),
        title="Interpolating polynomial",
        x={"label": "x"},
        grid=True,
    ),
)
```

## Newton: divided differences

$[x_i]=y_i$ and
$[x_i,\ldots,x_{i+j}]=\dfrac{[x_{i+1},\ldots,x_{i+j}]-[x_i,\ldots,x_{i+j-1}]}{x_{i+j}-x_i}$.
The polynomial uses the first row of the table. The data are $J_0(x)$, the
Bessel function of the first kind and order 0, to 5 decimals, at seven unevenly
spaced nodes. The interpolation point is $x=0.28$, and the true value comes from
the series $J_0(x)=\sum_k\frac{(-1)^k}{(k!)^2}(x/2)^{2k}$.

```python
X_N = np.array([0.1, 0.2, 0.4, 0.7, 1.0, 1.2, 1.3])
Y_N = np.array([0.99750, 0.99002, 0.96040, 0.88122, 0.76520, 0.67113, 0.62009])


def bessel_j0(x):
    return sum((-1) ** k * (x / 2) ** (2 * k) / factorial(k) ** 2 for k in range(20))


table = divided_differences(X_N, Y_N)
rows = []
for i in range(len(X_N)):
    cells = [f"{table[j][i]:.5f}" for j in range(len(X_N) - i)]
    cells += [""] * (len(X_N) - len(cells))
    rows.append(f"| {X_N[i]:.1f} | " + " | ".join(cells) + " |")
header = "| $x_i$ | " + " | ".join(f"$j={j}$" for j in range(len(X_N))) + " |"
md("\n".join([header, "|---:|" + "---:|" * len(X_N), *rows]))
```

```python
exact = bessel_j0(0.28)
partial = [float(newton(X_N, Y_N, np.array(0.28), terms=m)) for m in range(1, 8)]
md(
    "\n".join(
        [
            f"$J_0(0.28)={exact:.7f}$. Adding one Newton term at a time:",
            "",
            "| terms | degree | $p(0.28)$ | error |",
            "|---:|---:|---:|---:|",
            *[
                f"| {m + 1} | {m} | {p:.7f} | {abs(p - exact):.1e} |"
                for m, p in enumerate(partial)
            ],
        ]
    )
)
```

```python hidden
high = [abs(p - exact) for p in partial[4:]]
md(
    rf"""
    From degree 4 on, the error stays between {min(high):.1e} and
    {max(high):.1e}, the size of rounding the data to 5 decimals (up to
    $5\times10^{{-6}}$ per value), so more nodes no longer help. Each row adds a
    term without touching the earlier ones. The Lagrange form would recompute
    every $L_i$.
    """
)
```

Evaluating both forms on a grid confirms that Lagrange and Newton give the same
polynomial:

```python
t = np.linspace(0.1, 1.3, 500)
difference = np.max(np.abs(lagrange(X_N, Y_N, t) - newton(X_N, Y_N, t)))
md(
    f"Largest difference between Lagrange and Newton on $[0.1,1.3]$: "
    f"{difference:.1e}, which is `float64` rounding."
)
```

## Equally spaced nodes: finite differences

With a constant step $h$, $[x_i,\ldots,x_{i+j}]=\Delta^jf_i/(j!\,h^j)$ and the
polynomial can be written with finite differences. With $s=(x-x_0)/h$, the
forward form is

$$
\begin{aligned}
p(x) &= \sum_{k=0}^n\binom sk\Delta^kf_0,\\
\binom sk &= \frac{s(s-1)\cdots(s-k+1)}{k!},
\end{aligned}
$$

and with $s=(x-x_n)/h$ the backward form (with $\nabla f_i=f_i-f_{i-1}$) is

$$
p(x)=\sum_{k=0}^n\binom{s+k-1}{k}\nabla^kf_n .
$$

Two tables have a constant step. The first, $x=150,160,\ldots,210$ with
$y=35.5$, $37.8$, $43.6$, $45.7$, $47.3$, $50.1$, $51.2$, is interpolated at
$x=162$ with the forward formula. The second, $x=500,700,\ldots,1900$ with
$y=365$, $361.6$, $370.74$, $379.68$, $384.46$, $395.5$, $395.95$, $397$, is
interpolated at $x=1000$ with the backward formula. Both are compared with
divided differences.

```python
def generalised_binomial(s, k):
    """s (s - 1) ... (s - k + 1) / k!"""
    result = 1.0
    for i in range(k):
        result *= (s - i) / (i + 1)
    return result


def difference_table(y):
    columns = [np.asarray(y, dtype=float)]
    while len(columns[-1]) > 1:
        columns.append(np.diff(columns[-1]))
    return columns


def newton_forward(x0, h, y, xi):
    s = (xi - x0) / h
    table = difference_table(y)
    return sum(generalised_binomial(s, k) * table[k][0] for k in range(len(table)))


def newton_backward(xn, h, y, xi):
    s = (xi - xn) / h
    table = difference_table(y)
    return sum(
        generalised_binomial(s + k - 1, k) * table[k][-1] for k in range(len(table))
    )


x_a = 150.0 + 10.0 * np.arange(7)
y_a = np.array([35.5, 37.8, 43.6, 45.7, 47.3, 50.1, 51.2])
x_b = 500.0 + 200.0 * np.arange(8)
y_b = np.array([365.0, 361.6, 370.74, 379.68, 384.46, 395.5, 395.95, 397.0])
forward = newton_forward(x_a[0], 10.0, y_a, 162.0)
backward = newton_backward(x_b[-1], 200.0, y_b, 1000.0)
dd_a = float(newton(x_a, y_a, np.array(162.0)))
dd_b = float(newton(x_b, y_b, np.array(1000.0)))
```

The forward difference table of the first series:

```python hidden
differences = difference_table(y_a)
n = len(y_a)
rows = [
    f"| {i} | "
    + " | ".join(f"{differences[j][i]:.2f}" if i < n - j else "" for j in range(n))
    + " |"
    for i in range(n)
]
md(
    "\n".join(
        [
            "| $i$ | " + " | ".join(f"$\\Delta^{j}$" for j in range(n)) + " |",
            "|---:|" + "---:|" * n,
            *rows,
        ]
    )
)
```

```python hidden
md(
    "\n".join(
        [
            "| series | formula | $x$ | $p(x)$ | divided differences |",
            "|---|---|---:|---:|---:|",
            f"| 1 | forward | 162 | {forward:.6f} | {dd_a:.6f} |",
            f"| 2 | backward | 1000 | {backward:.6f} | {dd_b:.6f} |",
        ]
    )
)
```

The two forms agree to rounding. The forward form builds the polynomial from the
first node and the backward form from the last, so each suits interpolation near
its end of the table. In the difference table of the first series, $\Delta^k$
does not shrink with $k$ (2.3, 3.5, $-7.2$, 10.4, $-11.9$, 8.8). The data are
noisy, and the degree-6 polynomial through all of them follows the noise.
Truncating the series at a low order usually gives a more sensible value than
using every node.

## Runge's phenomenon

More nodes do not always give a better approximation. The interpolation error is

$$
f(x)-p(x)=\frac{f^{(n+1)}(\xi)}{(n+1)!}\prod_{i=0}^n(x-x_i),
$$

and the product depends only on the nodes. For equally spaced nodes it is small
in the middle and large near the ends. With $f(x)=\dfrac1{1+25x^2}$ on $[-1,1]$
the derivatives grow so fast (there are poles at $x=\pm i/5$) that the error
grows with the degree. Chebyshev nodes, $x_i=\cos\frac{(2i+1)\pi}{2(n+1)}$,
crowd towards the ends and keep the product small.

```python
def runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)


def equispaced_nodes(n):
    return np.linspace(-1.0, 1.0, n + 1)


def chebyshev_nodes(n):
    return np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * (n + 1)))


GRID = np.linspace(-1.0, 1.0, 4001)
DEGREES = np.arange(2, 41, 2)


def max_error(nodes, n, grid):
    x = nodes(n)
    return np.max(np.abs(lagrange(x, runge(x), grid) - runge(grid)))


runge_errors = {
    "equispaced": np.array([max_error(equispaced_nodes, n, GRID) for n in DEGREES]),
    "Chebyshev": np.array([max_error(chebyshev_nodes, n, GRID) for n in DEGREES]),
}
middle = GRID[np.abs(GRID) <= 0.5]
middle_errors = np.array([max_error(equispaced_nodes, n, middle) for n in DEGREES])
```

```python hidden
degrees = DEGREES[DEGREES <= 20]
degree = parameter("n", degrees, value=14, format="{}")
in_degrees = np.isin(DEGREES, degrees)
md(
    rf"""
    Drag the degree. At $n = {degree}$ the largest error is
    {degree.each(runge_errors["equispaced"][in_degrees]):.2g} with equally
    spaced nodes and {degree.each(runge_errors["Chebyshev"][in_degrees]):.2g}
    with Chebyshev nodes. The first oscillates more and more near the ends; the
    second closes in on the function.
    """
)
```

```python hidden
RHO = (1 + np.sqrt(26)) / 5
grid = GRID[::10]


def padded_nodes(n):
    """The equally spaced nodes of degree n, padded with NaN to the top degree."""
    x = np.full(degrees[-1] + 1, np.nan)
    x[: n + 1] = equispaced_nodes(n)
    return x


P.grid(
    P.figure(
        P.line(x=grid, y=runge(grid), series="1/(1+25x²)", strokeWidth=2.5),
        *(
            P.line(
                x=grid,
                y=np.array(
                    [lagrange(nodes(n), runge(nodes(n)), grid) for n in degrees]
                ),
                series=name,
                clip=True,
            )
            for name, nodes in (
                ("equispaced", equispaced_nodes),
                ("Chebyshev", chebyshev_nodes),
            )
        ),
        P.dot(
            x=np.array([padded_nodes(n) for n in degrees]),
            y=np.array([runge(padded_nodes(n)) for n in degrees]),
            r=3,
            series="equispaced nodes",
        ),
        frames=degree,
        title="Interpolating polynomial",
        x={"label": "x"},
        y={"domain": [-0.6, 1.4]},
        grid=True,
    ),
    P.figure(
        *(
            P.line(x=DEGREES, y=e, series=name, marker="dot")
            for name, e in runge_errors.items()
        ),
        P.line(
            x=DEGREES,
            y=runge_errors["Chebyshev"][-1] * RHO ** (DEGREES[-1] - DEGREES),
            series="ρ⁻ⁿ, ρ = (1+√26)/5",
            strokeDasharray="1 3",
        ),
        P.ruleX(x=degrees[:, None], strokeOpacity=0.3),
        frames=degree,
        title="Largest error on [−1, 1]",
        x={"label": "degree n"},
        y={"type": "log"},
        grid=True,
    ),
)
```

The largest error on a grid of 4001 points, with equally spaced nodes on
$[-1,1]$ and on the middle $[-0.5,0.5]$, and with Chebyshev nodes on $[-1,1]$:

```python hidden
index = {int(n): k for k, n in enumerate(DEGREES)}
md(
    "\n".join(
        [
            "| degree $n$ | equispaced | middle | Chebyshev |",
            "|---:|---:|---:|---:|",
            *[
                f"| {n} | {runge_errors['equispaced'][index[n]]:.1e} "
                f"| {middle_errors[index[n]]:.1e} "
                f"| {runge_errors['Chebyshev'][index[n]]:.1e} |"
                for n in (6, 10, 20, 30, 40)
            ],
        ]
    )
)
```

With equally spaced nodes the error on $[-1,1]$ grows with $n$ (the oscillations
near $x=\pm1$ in the left plot), but in the middle, $|x|\le0.5$, it keeps
falling. With Chebyshev nodes the error falls geometrically, as $\rho^{-n}$. The
distance from the poles of $f$ to the interval sets the ratio: $\rho$ is the sum
of the semi-axes of the ellipse with foci $\pm1$ that passes through the poles,
$\rho=|z+\sqrt{z^2-1}|$ with $z=i/5$. Trefethen (_Approximation Theory and
Approximation Practice_, 2013, theorem 8.2) proves it for Chebyshev points of
the second kind. The points here are of the first kind, and the measurement
below shows the same ratio.

```python hidden
fast = DEGREES >= 10
ratio = np.exp(
    -np.polyfit(DEGREES[fast], np.log(runge_errors["Chebyshev"][fast]), 1)[0]
)
md(
    rf"""
    For $z=i/5$, $\rho=(1+\sqrt{{26}})/5={RHO:.4f}$. A line fitted to the
    logarithm of the Chebyshev error between $n=10$ and $n={DEGREES[-1]}$ gives
    a ratio of {ratio:.4f} per degree. The divergence comes from the nodes, not
    from the function or the arithmetic: high-degree interpolation on equally
    spaced nodes fails even without rounding error.
    """
)
```
