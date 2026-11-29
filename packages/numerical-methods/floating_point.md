```python hidden
import struct
from decimal import Decimal
from fractions import Fraction

import numpy as np
from quire import md
from quire import plot as P
```

# Floating-point error

A computer stores a real number in a fixed number of bits, so it can hold only
finitely many of them. Every other real is rounded to the nearest one it can
hold, and every computation rounds its result again. This article measures that
rounding: how large it is, when it accumulates, and when it wipes out a result.

The IEEE 754 standard stores a number as $(-1)^s\,(1.m)_2\times2^{e}$: a sign
bit, an exponent and a mantissa of fixed length. The leading 1 is not stored,
and a number of that form is called **normal**. At the smallest exponent the
form becomes $(0.m)_2$. These **subnormal** numbers reach closer to zero at the
cost of digits. When a real falls exactly halfway between two stored numbers,
IEEE 754 picks the one whose last mantissa bit is 0. That rule is **round half
to even**.

| type   | NumPy     | sign | exponent | bias | mantissa |
| ------ | --------- | ---: | -------: | ---: | -------: |
| single | `float32` |    1 |        8 |  127 |       23 |
| double | `float64` |    1 |       11 | 1023 |       52 |

Python's `float` is a `float64`.

## Binary representation

An integer converts to base 2 by dividing by 2 and collecting the remainders,
last to first. The inverse conversion sums $r_i2^i$.

```python
def to_binary(n):
    if n == 0:
        return "0"
    remainders = []
    while n:
        remainders.append(str(n % 2))
        n //= 2
    return "".join(reversed(remainders))


def from_binary(digits):
    return sum(int(r) * 2**i for i, r in enumerate(reversed(digits)))


assert all(to_binary(n) == bin(n)[2:] for n in range(2000))
assert all(from_binary(to_binary(n)) == n for n in range(2000))

rows = [
    f"| {n} | `{to_binary(n)}` | `{bin(n)[2:]}` | {from_binary(to_binary(n))} |"
    for n in [0, 1, 5, 10, 255, 1000, 2**20 + 1]
]
md(
    "\n".join(
        [
            "| $n$ | division by 2 | `bin(n)` | back to decimal |",
            "|---:|---|---|---:|",
            *rows,
        ]
    )
)
```

Both algorithms agree with `bin` and `int(·, 2)` for the integers 0 to 1999.

Fractions are harder. $\tfrac1{10}$ has no finite binary expansion
($0.0\overline{0011}_2$), just as $\tfrac13$ has no finite decimal one.
`float.hex` prints the number actually stored, exactly, as a hexadecimal
mantissa and a power of 2. `Decimal(x)` prints its exact decimal value.

```python
def fields64(x):
    """Sign, exponent and mantissa of a float64 as bit strings."""
    (bits,) = struct.unpack(">Q", struct.pack(">d", x))
    text = f"{bits:064b}"
    return text[0], text[1:12], text[12:]


def fields32(x):
    (bits,) = struct.unpack(">I", struct.pack(">f", x))
    text = f"{bits:032b}"
    return text[0], text[1:9], text[9:]


values = [
    ("1", 1.0),
    ("0.5", 0.5),
    ("0.1", 0.1),
    ("0.1+0.2", 0.1 + 0.2),
    ("0.3", 0.3),
]
for name, value in values:
    print(f"{name:>7}  {float.hex(value)}\n         {Decimal(value)}")
```

Here are their `float64` bits split into sign, exponent and mantissa, and the
bits of $0.1$ in `float32`:

```python
for name, value in values:
    print(f"{name:>7} {' '.join(fields64(value))}")
s, e, m = fields32(0.1)
print(f"\nfloat32 {s} {e} {m}")
print(f"        = {Decimal(struct.unpack('>f', struct.pack('>f', 0.1))[0])}")
```

`0.1 + 0.2` and `0.3` differ in the last hexadecimal digit (`...34` and
`...33`). They are neighbouring `float64` numbers, so `0.1 + 0.2 == 0.3` is
false. Floating-point results are compared with a tolerance, not with `==`.

## Machine epsilon

Machine epsilon $\varepsilon$ is the distance from $1$ to the next representable
number: $2^{-23}$ in `float32` and $2^{-52}$ in `float64`. A number stored with
round-to-nearest has a relative error of at most $\varepsilon/2$, the _unit
roundoff_.

The textbook algorithm halves $e$ while $1+e>1$. Here is its result next to
`numpy.finfo`:

```python
def epsilon_by_halving(dtype):
    """Halve e while 1 + e > 1. Return the last e and the one before it."""
    one = dtype(1)
    e = dtype(1)
    previous = e
    while one + e > one:
        previous = e
        e = e / dtype(2)
    return e, previous


rows = []
for dtype in (np.float32, np.float64):
    last, previous = epsilon_by_halving(dtype)
    info = np.finfo(dtype)
    rows.append(
        f"| `{dtype.__name__}` | {float(last):.4e} | {float(previous):.4e} "
        f"| {float(info.eps):.4e} "
        f"| {float(info.tiny):.3e} | {float(info.max):.3e} | {info.precision} |"
    )
md(
    "\n".join(
        [
            "| type | last $e$ of the loop | previous $e$ | `finfo.eps` | `tiny` | `max` | digits |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

The loop stops at the first $e$ with $1+e=1$, which is $\varepsilon/2$. The sum
$1+\varepsilon/2$ lies halfway between two numbers, and round half to even sends
it back to $1$. The previous value is $\varepsilon$. A program that prints the
loop's last $e$ reports half the machine epsilon.

`numpy.finfo` gives $\varepsilon$ directly. `tiny` is the smallest positive
normal number, `max` the largest finite number, and `digits` the approximate
number of decimal digits the type holds (`finfo.precision`).

Epsilon is the gap between numbers only near $1$. The gap grows with $|x|$, as
`numpy.spacing(x)` shows, so the _relative_ error stays fixed and the _absolute_
error does not:

```python
rows = []
for value in [1.0, 1e3, 1e8, 2.0**24, 2.0**53]:
    s32 = float(np.spacing(np.float32(value)))
    s64 = float(np.spacing(np.float64(value)))
    rows.append(
        f"| {value:.6g} | {s32:.3e} | {s32 / value:.2e} | {s64:.3e} | {s64 / value:.2e} |"
    )
md(
    "\n".join(
        [
            "| $x$ | `spacing`, `float32` | relative | `spacing`, `float64` | relative |",
            "|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

In `float32`, $2^{24}=16\,777\,216$ is the first integer whose successor is not
representable: $2^{24}+1$ rounds to $2^{24}$. In `float64` this happens at
$2^{53}$.

## Accumulated rounding: adding 0.00001 many times

Add $10^{-5}$ to $1$ ten thousand times. The exact decimal sum
$1+10^4\cdot10^{-5}$ is $1.1$. Four variants:

1. a `float64` accumulator and a `float64` addend;
2. a `float64` accumulator and a `float32` addend ($10^{-5}$ rounded to single,
   like an unsuffixed `0.00001` constant in a double-precision Fortran program);
3. everything in `float32`;
4. everything in `float32`, adding 100 blocks of 100 addends first and then the
   blocks (blocked summation).

```python
def naive_sum(value, accumulator, n):
    total = accumulator
    for _ in range(n):
        total = total + value
    return total


def blocked_sum(value, accumulator, blocks, size):
    total = accumulator
    for _ in range(blocks):
        partial = type(value)(0)
        for _ in range(size):
            partial = partial + value
        total = total + partial
    return total


sum_results = {
    "1. `float64` + `float64`": float(
        naive_sum(np.float64(1e-5), np.float64(1.0), 10_000)
    ),
    "2. `float64` + `float32`": float(
        naive_sum(np.float64(np.float32(1e-5)), np.float64(1.0), 10_000)
    ),
    "3. all `float32`": float(naive_sum(np.float32(1e-5), np.float32(1.0), 10_000)),
    "4. `float32` in blocks": float(
        blocked_sum(np.float32(1e-5), np.float32(1.0), 100, 100)
    ),
}
md(
    "\n".join(
        [
            "| variant | result | $\\lvert\\mathrm{result}-1.1\\rvert$ |",
            "|---|---:|---:|",
            *[f"| {n} | {v!r} | {abs(v - 1.1):.1e} |" for n, v in sum_results.items()],
        ]
    )
)
```

```python hidden
unit = float(np.float32(1e-5))
md(
    f"""
    $10^{{-5}}$ in `float32` is {unit!r}, a relative difference of
    {abs(unit - 1e-5) / 1e-5:.1e} from $10^{{-5}}$. That difference repeats ten
    thousand times and gives the error of variant 2. It is an error of
    _representation_, not of accumulation, of order $\\varepsilon_{{32}}/2$ per
    addend. In variant 3 the error grows much faster because every addition
    rounds the running total to 24 bits.
    """
)
```

To see the growth, add $10^{-5}$ in `float32` up to $N=2\times10^5$ times in
three ways and compare with the exact sum of the same addends: a serial
`float32` accumulator, NumPy's pairwise summation (`numpy.sum`), and a serial
`float64` accumulator.

```python
N_MAX = 200_000
unit32 = np.float32(1e-5)
step = np.full(N_MAX, unit32)


def exact_error(total, n):
    exact = 1 + n * Fraction(float(unit32))
    return float(abs(Fraction(float(total)) - exact))


sum_ns = np.unique(np.logspace(1, np.log10(N_MAX), 40).astype(int))
serial32 = np.cumsum(np.concatenate([[np.float32(1.0)], step]), dtype=np.float32)
serial64 = np.cumsum(np.concatenate([[1.0], step.astype(np.float64)]), dtype=np.float64)
sum_error = {
    "serial, float32": np.array([exact_error(serial32[n], n) for n in sum_ns]),
    "serial, float64": np.array([exact_error(serial64[n], n) for n in sum_ns]),
    "pairwise, float32": np.array(
        [
            exact_error(np.sum(np.concatenate([[np.float32(1.0)], step[:n]])), n)
            for n in sum_ns
        ]
    ),
}
```

```python hidden
P.figure(
    *(
        P.line(x=sum_ns[e > 0], y=e[e > 0], series=name, marker="dot")
        for name, e in sum_error.items()
        if e.any()
    ),
    P.line(
        x=sum_ns,
        y=np.finfo(np.float32).eps / 2 * sum_ns,
        series="N ε₃₂/2",
        strokeDasharray="2 3",
    ),
    title="Error of 1 + N·10⁻⁵ (float32 addends)",
    x={"label": "N addends of 10⁻⁵", "type": "log"},
    y={"label": "absolute error of the sum", "type": "log"},
    grid=True,
)
```

```python hidden
i = len(sum_ns) - 1
md(
    f"""
    At $N={sum_ns[i]}$ the serial `float32` sum is off by
    {sum_error["serial, float32"][i]:.1e}, the pairwise sum by
    {sum_error["pairwise, float32"][i]:.1e} and the `float64` sum by
    {sum_error["serial, float64"][i]:.1e}. Each serial addition rounds a result
    of size $\\approx1$, so each addend of $10^{{-5}}$ loses digits. That is
    _absorption_. Pairwise summation adds numbers of similar size first, and its
    error stays at the rounding of the final result ($\\sim\\varepsilon_{{32}}$).
    In `float64` the sum is exact: each addend has 24 significant bits and
    $N\\le2^{{18}}$ addends need at most 42 bits, fewer than the 53 of the
    mantissa, so its error is zero and does not appear on the log plot.
    """
)
```

## Absorption: a small term that vanishes

Evaluate $d(\theta)=\cos 1-\tfrac12\theta\sin 1$ for
$\theta=10^{-1},10^{-2},\ldots,10^{-12}$. This is the first-order Taylor
expansion of $\cos(1+\theta/2)$ in $\theta$. Once $\tfrac12\theta\sin 1$ is
smaller than half the gap between numbers near $\cos1\approx0.54$, subtracting
it changes nothing: $d(\theta)=\cos 1$.

```python
rows = []
first32 = first64 = None
theta32, theta64 = np.float32(0.1), 0.1
cos32, sin32 = np.cos(np.float32(1)), np.sin(np.float32(1))
for k in range(1, 13):
    effect32 = float(cos32 - (cos32 - np.float32(0.5) * theta32 * sin32))
    effect64 = float(np.cos(1.0) - (np.cos(1.0) - 0.5 * theta64 * np.sin(1.0)))
    term = 0.5 * float(theta32) * float(np.sin(1.0))
    if first32 is None and effect32 == 0:
        first32 = k
    if first64 is None and effect64 == 0:
        first64 = k
    rows.append(
        f"| $10^{{-{k}}}$ | {term:.3e} | {effect32:.3e} "
        f"| {abs(effect32 - term) / term:.1e} | {effect64:.3e} |"
    )
    theta32 = theta32 / np.float32(10)
    theta64 = theta64 / 10
md(
    "\n".join(
        [
            "| $\\theta$ | $\\tfrac12\\theta\\sin1$ | $\\cos1-d$, `float32` | relative error | $\\cos1-d$, `float64` |",
            "|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

```python hidden
md(
    f"In `float32` the term is lost entirely from $\\theta=10^{{-{first32}}}$ on. "
    + (
        "In `float64` it is not lost in this range ($10^{-12}\\gg\\varepsilon_{64}$)."
        if first64 is None
        else f"In `float64` it is lost from $\\theta=10^{{-{first64}}}$ on."
    )
)
```

Before it vanishes, the term already comes out wrong in `float32`. The relative
error of the effect of $\theta$ grows as $\theta$ falls, because the amount
subtracted is the size of the gap between numbers near $\cos1$.

## Cancellation: subtracting nearly equal numbers

Subtracting two close numbers is exact, but it exposes the error they already
carried. For small $x$, $1-\cos x\approx x^2/2$ comes from subtracting two
numbers close to $1$, so $\cos x$ keeps only a few digits of the part that
matters. The identity $1-\cos x=2\sin^2(x/2)$ avoids the subtraction. The ratio
$(1-\cos x)/x^2$ should tend to $\tfrac12$.

```python
rows = []
for k in range(1, 11):
    x = 10.0**-k
    direct = (1 - np.cos(x)) / x**2
    stable = 2 * np.sin(x / 2) ** 2 / x**2
    x32 = np.float32(x)
    direct32 = (np.float32(1) - np.cos(x32)) / x32**2
    rows.append(f"| $10^{{-{k}}}$ | {direct32:.6f} | {direct:.12f} | {stable:.12f} |")
md(
    "\n".join(
        [
            "| $x$ | direct, `float32` | direct, `float64` | $2\\sin^2(x/2)/x^2$ |",
            "|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

```python hidden
threshold = {t: np.sqrt(np.finfo(t).eps / 2) for t in (np.float32, np.float64)}
md(
    rf"""
    The direct formula loses digits as $x$ shrinks and reaches $0$ once
    $\cos x$ rounds to $1$. Just below $1$ the numbers are $\varepsilon/2$
    apart, so $\cos x\approx1-x^2/2$ rounds to $1$ when $x^2/2<\varepsilon/4$,
    that is when $x<\sqrt{{\varepsilon/2}}$: {threshold[np.float32]:.1e} in
    `float32` and {threshold[np.float64]:.1e} in `float64`. The $\sin^2$ form
    gives $0.5$ to every digit. The same cause sets the rounding floor of
    [numerical differentiation](../numerical-differentiation/): subtracting
    nearly equal values and dividing by a small number.
    """
)
```
