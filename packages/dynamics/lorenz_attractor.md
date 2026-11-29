```python hidden
import numpy as np
from quire import md, parameter
from quire import plot as P
```

# Lorenz attractor

Lorenz (_J. Atmos. Sci._ 20, 130, 1963) reduced convection in a fluid layer
heated from below to three variables. $x$ is proportional to the intensity of
the convection, $y$ to the temperature difference between the rising and the
falling currents, and $z$ to how far the vertical temperature profile departs
from a straight line.

$$
\begin{aligned}
\dot x &= \sigma (y - x),\\
\dot y &= x(\rho - z) - y,\\
\dot z &= xy - \beta z.
\end{aligned}
$$

$\sigma$ is the Prandtl number, $\rho$ is the Rayleigh number divided by its
value at the onset of convection, and $\beta = 4/(1 + a^2)$ depends on the
aspect ratio $a$ of the convection cells. This page uses Lorenz's values:
$\sigma = 10$, $\beta = 8/3$ and $\rho = 28$. That $\rho$ lies a little above
$\rho_H = 470/19 \approx 24.74$, where steady convection stops being stable; the
last section derives that value. The integrator is RK4, defined in the
[simple pendulum](../simple-pendulum/), with Lorenz's dimensionless step $\Delta
t = 0.01$.

The page builds the attractor, checks the order of the integrator, measures how
fast two neighbouring trajectories separate, reduces the flow to a map of one
variable and follows how the motion changes with $\rho$.

```python
SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
PARAMETERS = (SIGMA, RHO, BETA)
DT = 0.01


def lorenz(s, sigma, rho, beta):
    """The vector field at one or several states (the columns of s)."""
    x, y, z = s
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])


def rk4(s, dt, p):
    k1 = lorenz(s, *p)
    k2 = lorenz(s + dt / 2 * k1, *p)
    k3 = lorenz(s + dt / 2 * k2, *p)
    k4 = lorenz(s + dt * k3, *p)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(s0, dt, steps, p):
    """Every state, the initial one included."""
    s = np.asarray(s0, dtype=np.float64)
    history = np.empty((steps + 1, *s.shape))
    history[0] = s
    for i in range(steps):
        s = rk4(s, dt, p)
        history[i + 1] = s
    return history
```

## The attractor

The divergence of the field is $-(\sigma + \beta + 1) = -41/3$ at every point.
Any volume of phase space therefore shrinks as $e^{-41t/3}$, and the
trajectories end on a set of zero volume, the attractor. For $\rho > 1$ the
origin, which is the fluid at rest, is unstable, and two fixed points appear,
one for each direction of rotation of the convection:

$$
C_\pm = \left(\pm\sqrt{\beta(\rho-1)},\ \pm\sqrt{\beta(\rho-1)},\ \rho-1\right)
= (\pm 6\sqrt{2},\ \pm 6\sqrt{2},\ 27).
$$

For $\rho > \rho_H$ they are unstable too. The trajectory that starts at $(0.1,
0, 0)$ spirals away from one of them and crosses over to the other. The colour
marks time.

```python hidden
INITIAL_STATE = (0.1, 0.0, 0.0)
points = integrate(INITIAL_STATE, DT, 5000, PARAMETERS)
t_points = DT * np.arange(len(points))
x, y, z = points.T


def projection(h, v, label_h, label_v, title):
    return P.figure(
        # z=None keeps one line; by default Plot splits a line by its stroke.
        P.line(x=h, y=v, stroke=t_points, z=None, strokeWidth=0.7, tip=False),
        title=title,
        x={"label": label_h},
        y={"label": label_v},
        color={"scheme": "viridis", "label": "t", "legend": True},
        aspectRatio=1,
        grid=True,
    )


P.grid(
    projection(x, z, "x", "z", "x–z plane: the two wings"),
    projection(x, y, "x", "y", "x–y plane"),
)
```

```python hidden
# A loop ends at a maximum of z; the sign of x says which fixed point it
# went around.
peaks = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:])) + 1
sides = np.sign(x[peaks])
switches = np.flatnonzero(np.diff(sides)) + 1
loops = np.diff(np.concatenate([[0], switches, [sides.size]]))[1:-1]
loop_list = ", ".join(str(v) for v in loops[1:13])
z_peaks = z[peaks][:-1]
switched = sides[1:] != sides[:-1]
# The first run is the spiral away from C₊; the threshold is measured after it.
after = peaks[:-1] > peaks[switches[0]]
switch_min = z_peaks[switched & after].min()
stay_max = z_peaks[~switched & after].max()
md(f"""
Each loop ends at a maximum of $z$, and the sign of $x$ at that maximum says
which fixed point the loop went around. The first run of loops, the spiral away
from $C_+$, lasts {loops[0]} loops; the following runs last {loop_list}. Lorenz
noticed that the trajectory changes side right after a maximum of $z$ above a
threshold, near 38.5 in these units. Here every change of side follows a
maximum of at least {switch_min:.2f}, and every maximum without a change stays
below {stay_max:.2f}.
""")
```

## Order of the integrator

RK4 has global error $O(\Delta t^4)$: in the asymptotic regime, halving the step
divides the error at $t = 4$ by $2^4 = 16$. The reference solution uses a step
of $0.0005$.

```python
def final_state(dt, t=4.0):
    return integrate(INITIAL_STATE, dt, round(t / dt), PARAMETERS)[-1]


reference = final_state(0.0005)
order_steps = [0.02, 0.01, 0.005, 0.0025]
errors = [np.linalg.norm(final_state(dt) - reference) for dt in order_steps]
ratios = [""] + [f"{a / b:.1f}" for a, b in zip(errors, errors[1:])]
rows = "\n".join(
    f"| {dt} | {e:.3e} | {c} |" for dt, e, c in zip(order_steps, errors, ratios)
)
md(f"""
| Δt | error at t = 4 | ratio to the previous step |
| ---: | ---: | ---: |
{rows}
""")
```

```python hidden
md(f"""
The first ratios, {ratios[1]} and {ratios[2]}, show that with large steps the
error is not yet in the asymptotic regime. The last, {ratios[3]}, is already
close to 16.
""")
```

## Largest Lyapunov exponent

The method is the one from the [double pendulum](../double-pendulum/). Two
trajectories that start a distance $d_0$ apart separate as $d(t) \approx
d_0\,e^{\lambda_1 t}$ while $d$ is small. On the attractor $d$ saturates at the
attractor's size, so after every interval $\tau$ the separation $d_k$ is
measured and the second trajectory is moved back to distance $d_0$ from the
first, along the same direction. With $N$ intervals,

$$
\lambda_1 \approx \frac{1}{N\tau}\sum_{k=1}^{N} \ln\frac{d_k}{d_0}.
$$

The estimate starts from 32 points on the attractor: each initial condition
first evolves for 30 time units to reach it. It uses $d_0 = 10^{-8}$, $\tau =
0.5$ and $N = 400$, which is 200 time units.

```python
D0 = 1e-8
TAU = 0.5
BLOCKS = 400

rng = np.random.default_rng(0)
seeds = rng.uniform([-15.0, -20.0, 5.0], [15.0, 20.0, 40.0], size=(32, 3)).T
on_attractor = integrate(seeds, DT, 3000, PARAMETERS)[-1]


def lyapunov(a, p, dt=DT):
    """The running exponent of each pair after each block."""
    direction = rng.normal(size=a.shape)
    b = a + D0 * direction / np.linalg.norm(direction, axis=0)
    total = np.zeros(a.shape[1])
    running = np.empty((BLOCKS, a.shape[1]))
    for k in range(BLOCKS):
        for _ in range(round(TAU / dt)):
            a = rk4(a, dt, p)
            b = rk4(b, dt, p)
        difference = b - a
        d = np.linalg.norm(difference, axis=0)
        total += np.log(d / D0)
        b = a + difference * (D0 / d)
        running[k] = total / ((k + 1) * TAU)
    return running


running = lyapunov(on_attractor, PARAMETERS)
lambdas = running[-1]
lambda_1 = lambdas.mean()
```

```python hidden
t_blocks = TAU * np.arange(1, BLOCKS + 1)
pair_ids = np.tile(np.arange(running.shape[1]), BLOCKS)
P.figure(
    P.line(
        x=np.repeat(t_blocks, running.shape[1]),
        y=running.ravel(),
        z=pair_ids,
        stroke="currentColor",
        strokeOpacity=0.12,
        strokeWidth=0.7,
        clip=True,
        tip=False,
    ),
    P.ruleY([0]),
    P.line(x=t_blocks, y=running.mean(axis=1), series="mean", strokeWidth=2),
    title="Largest Lyapunov exponent (32 pairs of trajectories)",
    x={"label": "t"},
    y={"label": "running λ₁", "domain": [-0.5, 2.5]},
    grid=True,
)
```

```python hidden
error = lambdas.std(ddof=1) / np.sqrt(lambdas.size)
md(f"""
$\\lambda_1 = {lambda_1:.3f} \\pm {error:.3f}$, the standard error over the 32
pairs; the spread between pairs is {lambdas.std(ddof=1):.3f}. A positive value
means sensitive dependence on initial conditions: a difference grows by a
factor $e$ every {1 / lambda_1:.1f} time units.
""")
```

### Separation without renormalisation

A pair of trajectories left alone shows two phases: exponential growth, then
saturation at the size of the attractor. The dashed line is $d_0 e^{\lambda_1
t}$ with the $\lambda_1$ above. The figure repeats the pair with initial
distances $d_0$ from $10^{-2}$ to $10^{-12}$ along $x$.

```python hidden
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
exponents = np.arange(2, 13)
a0 = on_attractor[:, 0]
# Column 0 is the reference trajectory; the others start d₀ away along x.
starts = np.tile(a0[:, None], (1, exponents.size + 1))
starts[0, 1:] += 10.0**-exponents
pairs = integrate(starts, DT, 4000, PARAMETERS)
separations = np.linalg.norm(pairs[:, :, 1:] - pairs[:, :, :1], axis=1).T
t_pair = DT * np.arange(pairs.shape[0])
t_10 = t_pair[np.argmax(separations > 10, axis=1)]
pair = pairs[:, :, [0, np.flatnonzero(exponents == 8)[0] + 1]]
distance = separations[exponents == 8][0]

d0 = parameter(
    "d₀",
    ["10" + str(-k).translate(SUPERSCRIPT) for k in exponents],
    value="10⁻⁸",
)
md(f"""
Drag the initial distance. With $d_0 =$ {d0} the distance passes 10 at
$t \\approx$ {d0.each(t_10):.1f}, and $\\ln(10/d_0)/\\lambda_1$ predicts
{d0.each(np.log(10 / 10.0**-exponents) / lambda_1):.1f}. Each factor of 10 in
$d_0$ adds {np.log(10) / lambda_1:.1f} time units on average. The measured
times jump around that line, because $d(t)$ grows faster in some parts of the
attractor than in others.
""")
```

```python hidden
sample = slice(None, None, 5)
line_t = np.array([0.0, 40.0])
P.figure(
    P.line(
        x=np.tile(t_pair[sample], exponents.size),
        y=separations[:, sample].ravel(),
        z=np.repeat(exponents, t_pair[sample].size),
        stroke="currentColor",
        strokeOpacity=0.2,
        tip=False,
    ),
    P.line(x=t_pair[sample], y=separations[:, sample], series="d(t)"),
    P.line(
        x=line_t,
        y=10.0 ** -exponents[:, None] * np.exp(lambda_1 * line_t),
        series="d₀ e^(λ₁ t)",
        strokeDasharray="6 4",
        clip=True,
    ),
    frames=d0,
    title="Separation of two trajectories by initial distance d₀",
    x={"label": "t"},
    y={"label": "d(t)", "type": "log", "domain": [1e-13, 1e3]},
    grid=True,
)
```

```python hidden
t_visible = t_pair[np.argmax(distance > 10)]
md(f"""
The animation follows the pair with $d_0 = 10^{{-8}}$ over the stretch where
the separation becomes visible: both trajectories in the $x$–$z$ plane, over
the attractor in grey. They overlap while $d$ is small compared with the
attractor. At $t \\approx {t_visible:.1f}$ the distance passes 10 and each
follows its own path.
""")
```

```python
START, END, EVERY = 14.0, 24.0, 4
frames = np.arange(round(START / DT), round(END / DT) + 1, EVERY)
# The trail covers the last 0.6 time units, one point every 2 steps.
trail = frames[:, None] + 2 * np.arange(-30, 1)
background = pair[:2001, :, 0]
names = ["trajectory 1", "trajectory 2"]

P.figure(
    P.line(
        x=background[:, 0],
        y=background[:, 2],
        stroke="currentColor",
        strokeOpacity=0.15,
        tip=False,
    ),
    *[
        P.line(
            x=pair[trail, 0, j],
            y=pair[trail, 2, j],
            series=names[j],
            strokeWidth=2,
            tip=False,
        )
        for j in range(2)
    ],
    P.dot(
        x=pair[frames][:, 0, :],
        y=pair[frames][:, 2, :],
        fill=np.tile(names, (frames.size, 1)),
        r=5,
        tip=False,
    ),
    frames=[f"t = {t_pair[k]:.1f}, d = {distance[k]:.1e}" for k in frames],
    fps=16,
    x={"label": "x", "domain": [-20, 20]},
    y={"label": "z", "domain": [3, 50]},
    aspectRatio=1,
    width=560,
    digits=3,
)
```

## Lorenz map

Let $z_n$ be the $n$-th local maximum of $z(t)$. The points $(z_n, z_{n+1})$
fall almost on a curve with a single peak (Lorenz 1963, fig. 4). Each maximum
determines the next, so for this sequence the three-dimensional flow reduces to
a function of one variable. Lorenz idealised it as the tent map: $M_{n+1} =
2M_n$ if $M_n < 1/2$ and $M_{n+1} = 2 - 2M_n$ if $M_n > 1/2$. Both branches have
slope of absolute value 2, so a difference between two sequences doubles at each
maximum. Each maximum here is refined with the parabola through the three
samples around it.

```python
z_history = integrate(on_attractor, DT, 10_000, PARAMETERS)[:, 2, :]
z0, z1, z2 = z_history[:-2], z_history[1:-1], z_history[2:]
is_max = (z1 > z0) & (z1 >= z2)
vertex = z1 + (z2 - z0) ** 2 / (8 * (2 * z1 - z0 - z2))

zn, zn1 = [], []
for j in range(z_history.shape[1]):
    maxima = vertex[is_max[:, j], j]
    zn.append(maxima[:-1])
    zn1.append(maxima[1:])
zn = np.concatenate(zn)
zn1 = np.concatenate(zn1)
```

```python hidden
extent = [zn.min(), zn.max()]
P.figure(
    P.dot(x=zn, y=zn1, r=1.2, series="pairs of maxima"),
    P.line(x=extent, y=extent, series="zₙ₊₁ = zₙ", strokeDasharray="6 4", tip=False),
    title="Lorenz map",
    x={"label": "zₙ"},
    y={"label": "zₙ₊₁"},
    aspectRatio=1,
    width=560,
    grid=True,
)
```

```python hidden
# The fixed point of the right branch is interpolated where z_{n+1} - z_n
# changes sign; the slope is fitted to the points within 0.5 of it.
critical = zn[np.argmax(zn1)]
right = zn > critical
order = np.argsort(zn[right])
xs, ys = zn[right][order], zn1[right][order]
i = np.nonzero(np.diff(np.sign(ys - xs)))[0][0]
fixed = xs[i] - (ys[i] - xs[i]) * (xs[i + 1] - xs[i]) / (
    (ys[i + 1] - xs[i + 1]) - (ys[i] - xs[i])
)
near = np.abs(xs - fixed) < 0.5
slope = np.polyfit(xs[near], ys[near], 1)[0]
md(f"""
There are {zn.size} pairs of maxima from the 32 starting points. The curve has
a sharp peak at $z_n \\approx {critical:.1f}$, the side-change threshold from
the first section, and crosses the diagonal at $z^* \\approx {fixed:.1f}$,
where its fitted slope is {slope:.2f}, close to the $-2$ of the tent map's
right branch. Because $|f'(z^*)| > 1$, that fixed point of the map is unstable:
two sequences of maxima that start near $z^*$ move apart at every step.
""")
```

## Bifurcation diagram in $\rho$

For each $\rho$ the system starts near the fixed point $(\sqrt{\beta(\rho-1)},
\sqrt{\beta(\rho-1)}, \rho - 1)$, runs for 30 time units, and records the maxima
of $z$ over the next 60. A stable fixed point shows as a single point, a
periodic orbit as a few points, and chaos as a cloud. The fixed points $C_\pm$
lose stability when two roots of their characteristic equation cross the
imaginary axis (Lorenz 1963, eq. 34). That is a Hopf bifurcation, at

$$
\rho_H = \frac{\sigma(\sigma + \beta + 3)}{\sigma - \beta - 1}.
$$

If $\sigma < \beta + 1$, no positive $\rho$ satisfies the condition and $C_\pm$
are stable for every $\rho > 1$.

```python
rhos = np.linspace(20.0, 230.0, 700)
seed = np.sqrt(BETA * (rhos - 1))
s = np.array([seed, seed, rhos - 1]) + 0.1
p = (SIGMA, rhos, BETA)

for _ in range(3000):
    s = rk4(s, DT, p)
z_bif = np.empty((6000, rhos.size))
for k in range(6000):
    s = rk4(s, DT, p)
    z_bif[k] = s[2]

is_max = (z_bif[1:-1] > z_bif[:-2]) & (z_bif[1:-1] >= z_bif[2:])
# The last 40 maxima of each ρ are enough to draw the cloud.
last = np.cumsum(is_max[::-1], axis=0)[::-1] <= 40
k, j = np.nonzero(is_max & last)
rho_maxima = rhos[j]
z_maxima = z_bif[1:-1][k, j]
rho_hopf = SIGMA * (SIGMA + BETA + 3) / (SIGMA - BETA - 1)
```

```python hidden
P.figure(
    P.dot(x=rho_maxima, y=z_maxima, r=0.6, fill="currentColor", tip=False),
    P.ruleX([RHO], series="ρ = 28"),
    P.ruleX([rho_hopf], series=f"Hopf, ρ_H = {rho_hopf:.2f}"),
    title="Bifurcation diagram of the Lorenz system",
    x={"label": "ρ"},
    y={"label": "maxima of z"},
    digits=3,
)
```
