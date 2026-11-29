```python hidden
import numpy as np
from quire import md
from quire import plot as P
```

# Numerical differentiation

A numerical derivative estimates $f'(x)$ from values of $f$ at nearby points. It
is how a program differentiates a function it can only evaluate, such as a
simulation's output or a table of measurements. Every formula comes from the
Taylor expansion
$f(x+h)=f(x)+hf'(x)+\tfrac{h^2}{2}f''(x)+\tfrac{h^3}{6}f'''(x)+\cdots$

| formula          | expression                           | truncation error                 |
| ---------------- | ------------------------------------ | -------------------------------- |
| forward          | $\dfrac{f(x+h)-f(x)}{h}$             | $+\tfrac h2 f''(x)+O(h^2)$       |
| backward         | $\dfrac{f(x)-f(x-h)}{h}$             | $-\tfrac h2 f''(x)+O(h^2)$       |
| central          | $\dfrac{f(x+h)-f(x-h)}{2h}$          | $+\tfrac{h^2}{6} f'''(x)+O(h^4)$ |
| 3-point forward  | $\dfrac{-3f(x)+4f(x+h)-f(x+2h)}{2h}$ | $-\tfrac{h^2}{3} f'''(x)+O(h^3)$ |
| 3-point backward | $\dfrac{3f(x)-4f(x-h)+f(x-2h)}{2h}$  | $-\tfrac{h^2}{3} f'''(x)+O(h^3)$ |

The error is $D-f'$, and the table shows its leading term. The example is
$f(x)=\tan x$ at $x=1$, where $f'(x)=\sec^2 x$. Every computation runs in double
precision (`float64`).

```python
X0 = 1.0
f = np.tan


def exact_derivative(x):
    return 1.0 / np.cos(x) ** 2


def forward(f, x, h):
    return (f(x + h) - f(x)) / h


def backward(f, x, h):
    return (f(x) - f(x - h)) / h


def central(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def forward_3(f, x, h):
    return (-3 * f(x) + 4 * f(x + h) - f(x + 2 * h)) / (2 * h)


def backward_3(f, x, h):
    return (3 * f(x) - 4 * f(x - h) + f(x - 2 * h)) / (2 * h)


formulas = {
    "backward": backward,
    "forward": forward,
    "central": central,
    "3-point backward": backward_3,
    "3-point forward": forward_3,
}
exact = exact_derivative(X0)
```

## Values for $h=0.1,\ 0.05,\ 0.02$

```python hidden
md(f"$f'(1)=\\sec^2 1={exact:.6f}$. The error is $100\\,(f'-D)/f'$.")
```

```python
rows = []
for h in (0.1, 0.05, 0.02):
    for name, formula in formulas.items():
        d = formula(f, X0, h)
        rows.append(f"| {h} | {name} | {d:.6f} | {100 * (exact - d) / exact:.4f} |")
md("\n".join(["| $h$ | formula | $D$ | error (%) |", "|---|---|---:|---:|", *rows]))
```

```python hidden
def ratio(name):
    formula = formulas[name]
    return (formula(f, X0, 0.1) - exact) / (formula(f, X0, 0.05) - exact)


order_1 = [ratio(n) for n in ("backward", "forward")]
order_2 = [ratio(n) for n in ("central", "3-point backward", "3-point forward")]
md(
    rf"""
    Going from $h=0.1$ to $0.05$ divides the error of the first-order formulas
    by {min(order_1):.2f} to {max(order_1):.2f}, and the error of the
    second-order ones by {min(order_2):.2f} to {max(order_2):.2f}. An order $p$
    predicts $2^p$, that is 2 and 4, when $e(h)\approx C\,h^p$. At $h=0.1$ the
    next terms of the expansion still weigh in, above all for the 3-point
    formulas, whose next term is $O(h^3)$. The plot below measures the slopes
    at smaller $h$.
    """
)
```

## Error against $h$: the order and the rounding floor

Shrinking $h$ does not improve the derivative forever. The numerator
$f(x+h)-f(x)$ subtracts two nearly equal numbers and loses digits. Each value of
$f$ carries a relative error of up to $\varepsilon/2$, where
$\varepsilon=2^{-52}$ is the machine epsilon of `float64` (see
[floating-point error](../floating-point/)). The numerator then has an absolute
error of order $\varepsilon\,|f|$, and dividing by $h$ gives

$$
e(h)\;\approx\;\underbrace{C\,h^p}_{\text{truncation}}
\;+\;\underbrace{\frac{\varepsilon\,|f(x)|}{h}}_{\text{rounding}} .
$$

Truncation falls with $h$ and rounding rises. The minimum lies at
$h\sim\varepsilon^{1/(p+1)}$: $\approx10^{-8}$ for $p=1$ and $\approx10^{-5}$
for $p=2$.

```python
H = np.logspace(-1, -16, 151)
errors = {
    "forward": np.abs(forward(f, X0, H) - exact),
    "central": np.abs(central(f, X0, H) - exact),
    "3-point forward": np.abs(forward_3(f, X0, H) - exact),
}


def slope(name, h_max, h_min):
    """Slope of log e against log h over h_min <= h <= h_max."""
    band = (h_max >= H) & (h_min <= H)
    return np.polyfit(np.log10(H[band]), np.log10(errors[name][band]), 1)[0]


slopes = {
    "forward": slope("forward", 1e-3, 1e-6),
    "central": slope("central", 1e-2, 1e-4),
    "3-point forward": slope("3-point forward", 1e-2, 1e-4),
}
best_h = {name: H[e.argmin()] for name, e in errors.items()}
min_error = {name: e.min() for name, e in errors.items()}

# Model e(h) = C h^p + eps |f| / h with the derivatives of tan at x = 1:
# f'' = 2t(1+t^2), f''' = 2(1+t^2)(1+3t^2), t = tan x.
t = np.tan(X0)
EPS = np.finfo(float).eps
c1 = abs(2 * t * (1 + t**2)) / 2
c2 = abs(2 * (1 + t**2) * (1 + 3 * t**2)) / 6
model_h = {
    "forward": np.sqrt(EPS * abs(t) / c1),
    "central": (EPS * abs(t) / (2 * c2)) ** (1 / 3),
}
model_error = {
    "forward": c1 * model_h["forward"] + EPS * abs(t) / model_h["forward"],
    "central": c2 * model_h["central"] ** 2 + EPS * abs(t) / model_h["central"],
}
```

```python hidden
P.figure(
    *(
        P.line(x=H[e > 0], y=e[e > 0], series=name, marker="dot", clip=True)
        for name, e in errors.items()
    ),
    P.line(
        x=H, y=EPS * abs(f(X0)) / H, series="ε|f|/h", strokeDasharray="1 3", clip=True
    ),
    P.line(x=H, y=2 * H, series="∝ h", strokeDasharray="6 3", clip=True),
    P.line(x=H, y=5 * H**2, series="∝ h²", strokeDasharray="6 3 1 3", clip=True),
    title="Error of the derivative of tan x at x = 1",
    x={"label": "h", "type": "log"},
    y={"label": "|D − f′(1)|", "type": "log", "domain": [1e-13, 10]},
    grid=True,
)
```

The slope is fitted where truncation dominates. The model is
$e(h)=C\,h^p+\varepsilon|f|/h$ with $C$ taken from the derivatives of $\tan$ at
$x=1$. The measured columns give the $h$ and the error at each curve's minimum;
the model columns give the minimum of $e(h)$.

```python hidden
rows = [
    f"| {n} | {slopes[n]:.2f} | {best_h[n]:.1e} | {min_error[n]:.1e} "
    + (f"| {model_h[n]:.1e} | {model_error[n]:.1e} |" if n in model_h else "| | |")
    for n in slopes
]
md(
    "\n".join(
        [
            "| formula | slope | measured $h$ | measured error | model $h$ | model error |",
            "|---|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

The measured minimum is a single sample of a noisy curve. It can fall below or
above the model's, because rounding errors sometimes cancel, but the model gets
the order of magnitude. Left of the minimum the error grows as $1/h$ (slope
$-1$) and turns irregular: that is rounding noise. The second-order formulas
reach a much smaller error than the first-order one, and at a larger $h$, where
rounding is still small.

## Richardson extrapolation

Suppose the error of a formula $D(h)$ has the form
$D(h)=f'+a_1h^{p_1}+a_2h^{p_2}+\cdots$. Two evaluations with steps $h$ and $h/2$
combine to cancel the first term:

$$
D_1(h)=D(h/2)+\frac{D(h/2)-D(h)}{2^{p_1}-1}
$$

has error $O(h^{p_2})$. Repeating with $D_1$ cancels the next term. For the
central formula the exponents are $2,4,6,\ldots$ (even powers only); for the
forward formula they are $1,2,3,\ldots$. With $D_{k,0}=D(h/2^k)$ and exponents
$p_1<p_2<\cdots$,

$$
D_{k,m}=D_{k,m-1}+\frac{D_{k,m-1}-D_{k-1,m-1}}{2^{p_m}-1}.
$$

The method never differentiates $f$ more than once. It only evaluates $f$ at
more points.

```python
def richardson(formula, f, x, h, levels, exponents):
    """Richardson table: row k uses the steps h, h/2, ..., h/2**k.

    Column m has error O(h**exponents[m]). Entries right of the diagonal
    stay NaN.
    """
    d = np.full((levels + 1, levels + 1), np.nan)
    for k in range(levels + 1):
        d[k, 0] = formula(f, x, h / 2**k)
    for m in range(1, levels + 1):
        for k in range(m, levels + 1):
            d[k, m] = d[k, m - 1] + (d[k, m - 1] - d[k - 1, m - 1]) / (
                2 ** exponents[m - 1] - 1
            )
    return d


CENTRAL_EXPONENTS = [2, 4, 6, 8, 10]
FORWARD_EXPONENTS = [1, 2, 3, 4, 5]
```

With $h=0.2$ and 4 levels the smallest step is $h/16=0.0125$. The tables give
the absolute error $|D_{k,m}-f'(1)|$:

```python
H0 = 0.2
tables = {
    "central": richardson(central, f, X0, H0, 4, CENTRAL_EXPONENTS),
    "forward": richardson(forward, f, X0, H0, 4, FORWARD_EXPONENTS),
}
text = []
for name, d in tables.items():
    text += [
        f"**{name}**",
        "",
        "| $k$ | $D_{k,0}$ | $D_{k,1}$ | $D_{k,2}$ | $D_{k,3}$ | $D_{k,4}$ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in range(d.shape[0]):
        cells = ["" if np.isnan(v) else f"{abs(v - exact):.2e}" for v in d[k]]
        text.append(f"| {k} | " + " | ".join(cells) + " |")
    text.append("")
md("\n".join(text))
```

```python hidden
d = tables["central"]
md(
    f"""
    For the central formula, with the same smallest step $h/16$, the error falls
    from {abs(d[4, 0] - exact):.1e} in $D_{{4,0}}$ to
    {abs(d[4, 4] - exact):.1e} in $D_{{4,4}}$. For the forward formula the first
    columns gain one order each, but the last ones improve less and less. At
    $h=0.2$ the step is still large for $\\tan$, whose singularity at $\\pi/2$
    lies {np.pi / 2 - X0:.2f} from $x=1$, and the high-order error terms weigh
    in.
    """
)
```

Here is the error against $h$ of the central formula with one and two levels of
Richardson:

```python
richardson_h = H[H > 1e-9]
rows = [richardson(central, f, X0, h, 2, CENTRAL_EXPONENTS) for h in richardson_h]
richardson_error = {
    "central": np.array([abs(d[0, 0] - exact) for d in rows]),
    "1 level (order 4)": np.array([abs(d[1, 1] - exact) for d in rows]),
    "2 levels (order 6)": np.array([abs(d[2, 2] - exact) for d in rows]),
}
band = (richardson_h <= 0.2) & (richardson_h >= 0.02)
richardson_slopes = {
    name: np.polyfit(np.log10(richardson_h[band]), np.log10(e[band]), 1)[0]
    for name, e in richardson_error.items()
}
```

```python hidden
P.figure(
    *(
        P.line(x=richardson_h[e > 0], y=e[e > 0], series=name, marker="dot", clip=True)
        for name, e in richardson_error.items()
    ),
    title="Richardson on the central difference",
    x={"label": "h (largest step)", "type": "log"},
    y={"label": "|D − f′(1)|", "type": "log", "domain": [1e-16, 10]},
    grid=True,
)
```

```python hidden
i = np.argmin(np.abs(richardson_h - 1e-2))
rows = [
    f"| {n} | {richardson_slopes[n]:.2f} | {richardson_error[n][i]:.1e} | {richardson_error[n].min():.1e} |"
    for n in richardson_error
]
md(
    "\n".join(
        [
            "| method | slope | error at $h=10^{-2}$ | minimum error |",
            "|---|---:|---:|---:|",
            *rows,
        ]
    )
)
```

```python hidden
md(
    rf"""
    The slopes, fitted over $0.02\le h\le0.2$, are
    {", ".join(f"{p:.2f}" for p in richardson_slopes.values())}, close to the
    orders 2, 4 and 6. Richardson leaves the rounding term $\varepsilon|f|/h$
    unchanged but shrinks truncation, so the minimum moves to a larger $h$,
    where rounding is smaller. That is why the minimum error falls.
    """
)
```

## The derivative from a difference table

When $f$ is tabulated with a constant step $h$, build the difference table
$\Delta^i f_j$ ($\Delta f_j=f_{j+1}-f_j$,
$\Delta^{i}f_j=\Delta^{i-1}f_{j+1}-\Delta^{i-1}f_j$). Let $E$ be the shift
operator, $Ef(x)=f(x+h)$, so that $\Delta=E-1$. By Taylor, $Ef=\sum_k
\frac{h^k}{k!}f^{(k)}=e^{h\,d/dx}f$, so $h\,\frac{d}{dx}=\ln E=\ln(1+\Delta)$.
Expanding the logarithm gives the derivative at $x_j$ as the series

$$
f'(x_j)\approx\frac1h\sum_{i=1}^{t}\frac{(-1)^{i+1}}{i}\,\Delta^i f_j ,
$$

truncated at order $t$. With backward differences ($\nabla f_j=f_j-f_{j-1}$) the
signs disappear: $f'(x_j)\approx\frac1h\sum_{i=1}^{t}\frac1i\nabla^i f_j$.

With $t=1$ the series is the forward (or backward) difference; with $t=2$ it is
the 3-point formula. Each order adds one point to the formula and one power of
$h$ to the error. Here $f=\tan x$ is tabulated with $h=0.02$ and with $h=0.1$.
The forward derivative at $x=1$ uses the points $1,1+h,\ldots$ and the backward
derivative the points $\ldots,1-h,1$.

```python
def difference_table(y):
    """Columns i = 0..n-1 of the finite differences of y (length n - i)."""
    columns = [np.asarray(y, dtype=float)]
    while len(columns[-1]) > 1:
        columns.append(np.diff(columns[-1]))
    return columns


def forward_series_derivative(y, h, t):
    """f' at the first point of y from the forward difference series."""
    table = difference_table(y)
    return sum((-1) ** (i + 1) * table[i][0] / i for i in range(1, t + 1)) / h


def backward_series_derivative(y, h, t):
    """f' at the last point of y from the backward difference series."""
    table = difference_table(y)
    return sum(table[i][-1] / i for i in range(1, t + 1)) / h
```

The table gives the error $D-f'(1)$ for each truncation order $t$:

```python
MAX_ORDER = 6
columns = {}
for h in (0.02, 0.1):
    y_forward = f(X0 + h * np.arange(MAX_ORDER + 1))
    y_backward = f(X0 - h * np.arange(MAX_ORDER, -1, -1))
    columns[h] = [
        (
            forward_series_derivative(y_forward, h, order) - exact,
            backward_series_derivative(y_backward, h, order) - exact,
        )
        for order in range(1, MAX_ORDER + 1)
    ]
rows = [
    f"| {order} | {columns[0.02][order - 1][0]:+.2e} | {columns[0.02][order - 1][1]:+.2e} "
    f"| {columns[0.1][order - 1][0]:+.2e} | {columns[0.1][order - 1][1]:+.2e} |"
    for order in range(1, MAX_ORDER + 1)
]
md(
    "\n".join(
        [
            "| $t$ | forward, $h=0.02$ | backward, $h=0.02$ | forward, $h=0.1$ | backward, $h=0.1$ |",
            "|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

With $h=0.02$ the error falls with each term, more slowly each time, and the
forward differences alternate in sign. With $h=0.1$ the forward series drifts
away from the derivative. Its points reach $x=1.6$, past the singularity of
$\tan$ at $\pi/2\approx1.571$, and the series works only when $h$ is small next
to the scale on which $f$ changes. The backward series, which uses points with
$x\le1$, does converge, but more slowly than with $h=0.02$. Adding terms does
not replace a smaller $h$.
