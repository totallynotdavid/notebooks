```python hidden
import numpy as np
from quire import md, parameter
from quire import plot as P
```

# Double pendulum

Two masses $m_1, m_2$ hang from rigid rods of length $\ell_1, \ell_2$. The
angles $(\theta_1,\theta_2)$ measured from the vertical and their velocities
$(\omega_1,\omega_2)$ form the state $y=(\theta_1,\omega_1,\theta_2,\omega_2)$.
With $\delta=\theta_1-\theta_2$, Lagrange's equations give

$$
\dot\omega_1 = \frac{N_1}{\ell_1 D},
\qquad
\dot\omega_2 = \frac{N_2}{\ell_2 D},
$$

with

$$
\begin{aligned}
D &= 2m_1+m_2-m_2\cos 2\delta,\\
N_1 &= -g(2m_1+m_2)\sin\theta_1\\
&{}- m_2 g\sin(\theta_1-2\theta_2)\\
&{}- 2m_2\sin\delta\,\bigl(\omega_2^2\ell_2+\omega_1^2\ell_1\cos\delta\bigr),\\
N_2 &= 2\sin\delta\,\bigl(\omega_1^2\ell_1(m_1+m_2)\\
&{}+ g(m_1+m_2)\cos\theta_1+\omega_2^2\ell_2 m_2\cos\delta\bigr).
\end{aligned}
$$

There is no dissipation, so the energy

$$
\begin{aligned}
E ={}& \tfrac12(m_1+m_2)\ell_1^2\omega_1^2 + \tfrac12 m_2\ell_2^2\omega_2^2\\
&+ m_2\ell_1\ell_2\,\omega_1\omega_2\cos\delta\\
&- (m_1+m_2)g\ell_1\cos\theta_1\\
&- m_2 g\ell_2\cos\theta_2
\end{aligned}
$$

is constant. This page uses that constant to compare two integrators. With the
better one it then measures a property the
[simple pendulum](../simple-pendulum/) lacks: two motions that start almost
equal separate exponentially fast. That sensitivity is called chaos.

```python
M1, M2, L1, L2, G = 1.0, 2.0, 1.0, 1.0, 9.81
Y0 = np.array([1.2, 0.0, 0.8, 0.0])  # theta1, omega1, theta2, omega2


def rhs(y):
    theta1, omega1, theta2, omega2 = y
    delta = theta1 - theta2
    den = 2 * M1 + M2 - M2 * np.cos(2 * delta)
    domega1 = (
        -G * (2 * M1 + M2) * np.sin(theta1)
        - M2 * G * np.sin(theta1 - 2 * theta2)
        - 2 * np.sin(delta) * M2 * (omega2**2 * L2 + omega1**2 * L1 * np.cos(delta))
    ) / (L1 * den)
    domega2 = (
        2
        * np.sin(delta)
        * (
            omega1**2 * L1 * (M1 + M2)
            + G * (M1 + M2) * np.cos(theta1)
            + omega2**2 * L2 * M2 * np.cos(delta)
        )
    ) / (L2 * den)
    return np.array([omega1, domega1, omega2, domega2])


def energy(y):
    theta1, omega1, theta2, omega2 = np.asarray(y).T
    kinetic = (
        0.5 * (M1 + M2) * L1**2 * omega1**2
        + 0.5 * M2 * L2**2 * omega2**2
        + M2 * L1 * L2 * omega1 * omega2 * np.cos(theta1 - theta2)
    )
    potential = -(M1 + M2) * G * L1 * np.cos(theta1) - M2 * G * L2 * np.cos(theta2)
    return kinetic + potential
```

## Two integrators

Explicit Euler advances with the slope at the start of the step:

$$
y_{n+1} = y_n + \Delta t\,f(y_n).
$$

RK4, defined in the [simple pendulum](../simple-pendulum/), evaluates the slope
four times within the step and averages them. The global error of Euler is
$O(\Delta t)$ and that of RK4 is $O(\Delta t^4)$.

```python
def step_euler(y, dt):
    return y + dt * rhs(y)


def step_rk4(y, dt):
    k1 = rhs(y)
    k2 = rhs(y + 0.5 * dt * k1)
    k3 = rhs(y + 0.5 * dt * k2)
    k4 = rhs(y + dt * k3)
    return y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(step, y0, dt, nsteps):
    """The state at the instants 0, dt, ..., nsteps*dt."""
    y = np.empty((nsteps + 1, 4))
    y[0] = y0
    for i in range(nsteps):
        y[i + 1] = step(y[i], dt)
    return y


def positions(y):
    """Positions (x1, y1, x2, y2) of the two masses."""
    x1, y1 = L1 * np.sin(y[..., 0]), -L1 * np.cos(y[..., 0])
    return x1, y1, x1 + L2 * np.sin(y[..., 2]), y1 - L2 * np.cos(y[..., 2])
```

## Trajectory with RK4

With $\Delta t=0.01$ s over 2500 steps (25 s), RK4 follows the motion.

```python
dt_fine, steps_fine = 0.01, 2500
rk4_path = integrate(step_rk4, Y0, dt_fine, steps_fine)
t_fine = np.arange(steps_fine + 1) * dt_fine
x1, y1, x2, y2 = positions(rk4_path)

P.grid(
    P.figure(
        P.line(x=x2, y=y2, series="mass 2", strokeWidth=0.8),
        P.link(
            x1=[0, x1[-1]],
            y1=[0, y1[-1]],
            x2=[x1[-1], x2[-1]],
            y2=[y1[-1], y2[-1]],
            stroke="currentColor",
            strokeWidth=2,
        ),
        P.dot(x=[0, x1[-1], x2[-1]], y=[0, y1[-1], y2[-1]], r=4, fill="currentColor"),
        title="Path of mass 2 and final configuration",
        x={"label": "x [m]", "domain": [-2, 2]},
        y={"label": "y [m]", "domain": [-2, 1]},
        aspectRatio=1,
        grid=True,
    ),
    P.figure(
        P.line(x=t_fine, y=rk4_path[:, 0], series="θ₁(t)"),
        P.line(x=t_fine, y=rk4_path[:, 2], series="θ₂(t)"),
        title="Angles over time (RK4)",
        x={"label": "t [s]"},
        y={"label": "angle [rad]"},
        color={"legend": True},
        grid=True,
    ),
)
```

## Energy drift

The same initial conditions are integrated in three set-ups, and $|E(t)-E(0)|$
is measured:

- RK4 with $\Delta t=0.01$ s and 2500 steps.
- RK4 with $\Delta t=0.05$ s and 10 000 steps (500 s).
- Euler with $\Delta t=0.01$ s and 2500 steps.

```python
dt_coarse, steps_coarse = 0.05, 10_000
rk4_coarse_path = integrate(step_rk4, Y0, dt_coarse, steps_coarse)
euler_path = integrate(step_euler, Y0, dt_fine, steps_fine)
t_coarse = np.arange(steps_coarse + 1) * dt_coarse

rk4_drift = np.abs(energy(rk4_path) - energy(Y0))
rk4_coarse_drift = np.abs(energy(rk4_coarse_path) - energy(Y0))
euler_drift = np.abs(energy(euler_path) - energy(Y0))

md(
    rf"""
    | integrator | $\Delta t$ [s] | steps | $\max\,\lvert E-E_0\rvert$ [J] |
    |---|---:|---:|---:|
    | RK4 | {dt_fine} | {steps_fine} | {rk4_drift.max():.1e} |
    | RK4 | {dt_coarse} | {steps_coarse} | {rk4_coarse_drift.max():.1f} |
    | Euler | {dt_fine} | {steps_fine} | {euler_drift.max():.0f} |
    """
)
```

```python
P.figure(
    P.line(x=t_fine[1:], y=euler_drift[1:], series="Euler, Δt = 0.01"),
    P.line(x=t_coarse[1:], y=rk4_coarse_drift[1:], series="RK4, Δt = 0.05"),
    P.line(x=t_fine[1:], y=rk4_drift[1:], series="RK4, Δt = 0.01"),
    title="Drift of the total energy",
    x={"label": "t [s]"},
    y={"label": "|E(t) − E(0)| [J]", "type": "log"},
    color={"legend": True},
    grid=True,
)
```

```python hidden
E0 = energy(Y0)
euler_1s = euler_drift[np.searchsorted(t_fine, 1.0)]
coarse_100s = rk4_coarse_drift[np.searchsorted(t_coarse, 100.0)]
md(
    rf"""
    The initial energy is $E_0 = {E0:.1f}$ J. Euler adds energy from the first
    step: the drift is {euler_1s:.1f} J after one second and reaches
    {euler_drift.max() / abs(E0):.0f} times $\lvert E_0\rvert$ at 25 s, so its
    trajectory no longer represents the pendulum. RK4 with the fine step
    conserves $E$ to {rk4_drift.max():.1e} J. With a step five times larger the
    drift is {coarse_100s:.1f} J at 100 s and {rk4_coarse_drift.max():.1f} J at
    500 s. RK4 is not symplectic and its energy error grows with time, so the
    step is chosen by how long the simulation must run.
    """
)
```

## Largest Lyapunov exponent

The phase space is the space of states $y=(\theta_1,\omega_1,\theta_2,
\omega_2)$, and the distance between two states is the Euclidean distance
between those four numbers. A reference trajectory $y(t)$ and a second one that
starts $d_0=10^{-6}$ away from it, displaced in $\theta_1$, evolve side by side.
When the separation $d(t)$ grows as $d_0e^{\lambda t}$, $\lambda>0$ is the
largest Lyapunov exponent. To keep $d$ from saturating at the size of the phase
space, every 10 steps (0.1 s) the second trajectory is pulled back towards the
first, along the same direction, to the distance $d_0$. Skokos (2010, sec. 5)
describes this two-orbit procedure as the original way of computing the largest
exponent. It was later replaced by evolving a deviation vector with the
variational equations, which allows larger steps and needs no choice of $d_0$.
The estimator is

$$
\lambda(T) = \frac{1}{T}\sum_k \ln\frac{d_k}{d_0},
$$

where $d_k$ is the separation just before each renormalisation. Three initial
conditions at rest are compared.

```python
D0 = 1e-6


def lyapunov(y0, dt=0.01, duration=100.0, every=10):
    """Benettin estimator of lambda_max and its running value over time."""
    a = np.array(y0, dtype=float)
    b = a + np.array([D0, 0.0, 0.0, 0.0])
    total = 0.0
    t_est, lam = [], []
    for i in range(1, round(duration / dt) + 1):
        a = step_rk4(a, dt)
        b = step_rk4(b, dt)
        if i % every == 0:
            d = np.linalg.norm(b - a)
            total += np.log(d / D0)
            b = a + (b - a) * (D0 / d)
            t_est.append(i * dt)
            lam.append(total / (i * dt))
    return np.array(t_est), np.array(lam)


def separation(y0, dt=0.01, duration=15.0):
    """Distance between two trajectories without renormalisation."""
    a = np.array(y0, dtype=float)
    b = a + np.array([D0, 0.0, 0.0, 0.0])
    t_sep, dist = [0.0], [D0]
    for i in range(1, round(duration / dt) + 1):
        a = step_rk4(a, dt)
        b = step_rk4(b, dt)
        t_sep.append(i * dt)
        dist.append(np.linalg.norm(b - a))
    return np.array(t_sep), np.array(dist)


cases = {
    "small angles (0.1, 0.1)": np.array([0.1, 0.0, 0.1, 0.0]),
    "moderate (1.2, 0.8)": Y0,
    "large (2.5, 2.0)": np.array([2.5, 0.0, 2.0, 0.0]),
}
lambdas = {name: lyapunov(y0) for name, y0 in cases.items()}

md(
    "\n".join(
        [
            r"| $(\theta_1(0),\theta_2(0))$ [rad] | $\lambda_{\max}$ [1/s], $T=100$ s |",
            "|---|---:|",
            *[f"| {name} | {lam[-1]:.2f} |" for name, (_, lam) in lambdas.items()],
        ]
    )
)
```

```python
t_sep, d_sep = separation(cases["large (2.5, 2.0)"])
lam_large = lambdas["large (2.5, 2.0)"][1][-1]

P.grid(
    P.figure(
        P.ruleY([0]),
        *[
            P.line(x=t, y=lam, series=name, clip=True)
            for name, (t, lam) in lambdas.items()
        ],
        title="Convergence of the Benettin estimator",
        x={"label": "T [s]"},
        y={"label": "λ(T) [1/s]", "domain": [-0.5, 3]},
        color={"legend": True},
        grid=True,
    ),
    P.figure(
        P.line(x=t_sep, y=d_sep, series="d(t) without renormalisation"),
        P.line(
            x=t_sep,
            y=D0 * np.exp(lam_large * t_sep),
            series=f"d₀ e^(λt), λ = {lam_large:.2f}",
            strokeDasharray="6 4",
            clip=True,
        ),
        title="Separation of two trajectories 10⁻⁶ apart",
        x={"label": "t [s]"},
        y={"label": "distance in phase space", "type": "log"},
        color={"legend": True},
        grid=True,
    ),
)
```

```python hidden
t_one = t_sep[np.argmax(d_sep >= 1.0)]
md(
    rf"""
    For large angles $\lambda \approx {lam_large:.2f}$ 1/s: a difference of
    $10^{{-6}}$ in the initial condition reaches a distance of 1 in phase space
    at {t_one:.1f} s. The exponential with that $\lambda$ gives
    $\ln(10^6)/\lambda = {np.log(1 / D0) / lam_large:.1f}$ s. $\lambda$ is an
    average over 100 s, and in the first seconds of this trajectory the
    separation grows faster than that average. Even so, the time over which the
    trajectory can be predicted grows only as $\ln(1/d_0)/\lambda$: making $d_0$
    a thousand times smaller extends it by {np.log(1000) / lam_large:.1f} s. The
    right-hand plot compares the separation without renormalisation with that
    exponential.
    """
)
```

For small angles the motion is almost linear and the estimator falls towards
zero as $T$ grows. In the moderate case it also decreases with $T$, which is
consistent with $\lambda=0$ (regular motion), but a finite-time estimator does
not prove it.

## Two nearly equal pendulums

```python hidden
OFFSET = 1e-3
DT_ANIM, EVERY, DURATION_ANIM = 0.002, 20, 10.0
y0 = cases["large (2.5, 2.0)"]
steps = round(DURATION_ANIM / DT_ANIM)
pos_a, pos_b = (
    positions(integrate(step_rk4, start, DT_ANIM, steps)[::EVERY])
    for start in (y0, y0 + np.array([OFFSET, 0.0, 0.0, 0.0]))
)
t_anim = np.arange(len(pos_a[0])) * DT_ANIM * EVERY
distance = np.hypot(pos_a[2] - pos_b[2], pos_a[3] - pos_b[3])
t_diverge = t_anim[np.argmax(distance > 0.1)]

md(
    rf"""
    The animation releases two pendulums from $(2.5,\ 2.0)$ rad. The second
    starts with $\theta_1$ larger by {OFFSET:g} rad. For the first few seconds
    they move as one. At {t_diverge:.1f} s the second mass of one is already
    more than 10 cm from that of the other, and soon after their motions look
    nothing alike. Each pendulum leaves the trail of its second mass over the
    last 0.6 s.
    """
)
```

```python
names = ["θ₁(0) = 2.5 rad", "θ₁(0) = 2.5 rad + 10⁻³"]
frames = len(t_anim)
# The trail is the last 16 positions; at the start it repeats the first.
back = np.arange(-16, 1)
indices = np.clip(np.arange(frames)[:, None] + back, 0, None)
trail_x = np.hstack([p[2][indices] for p in (pos_a, pos_b)])
trail_y = np.hstack([p[3][indices] for p in (pos_a, pos_b)])
zero = np.zeros((frames, 1))
# Rods: pivot to mass 1 and mass 1 to mass 2, for each pendulum.
x1a, y1a, x2a, y2a = (c[:, None] for c in pos_a)
x1b, y1b, x2b, y2b = (c[:, None] for c in pos_b)

P.figure(
    P.line(
        x=trail_x,
        y=trail_y,
        z=np.repeat(names, len(back)),
        stroke=np.repeat(names, len(back)),
        strokeOpacity=0.5,
        tip=False,
    ),
    P.link(
        x1=np.hstack([zero, x1a, zero, x1b]),
        y1=np.hstack([zero, y1a, zero, y1b]),
        x2=np.hstack([x1a, x2a, x1b, x2b]),
        y2=np.hstack([y1a, y2a, y1b, y2b]),
        stroke=np.repeat(names, 2),
        strokeWidth=2,
    ),
    P.dot(
        x=np.hstack([x1a, x2a, x1b, x2b]),
        y=np.hstack([y1a, y2a, y1b, y2b]),
        fill=np.repeat(names, 2),
        r=6,
    ),
    P.dot(x=[0], y=[0], r=3, fill="currentColor"),
    frames=[f"t = {s:.1f} s" for s in t_anim],
    fps=1 / (DT_ANIM * EVERY),
    title="Two double pendulums that start 10⁻³ rad apart",
    x={"domain": [-2.2, 2.2], "axis": None},
    y={"domain": [-2.2, 2.2], "axis": None},
    color={"legend": True},
    aspectRatio=1,
    width=560,
)
```

## How long the likeness lasts

If the separation grows as $\delta\,e^{\lambda t}$, the initial difference
$\delta$ reaches 10 cm after $t \approx \ln(0.1/\delta)/\lambda$: dividing
$\delta$ by 10 delays the divergence by only $\ln 10/\lambda$. The figure
repeats the previous experiment with differences from $10^{-2}$ to $10^{-12}$
rad, integrating all the pairs at once.

```python hidden
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
DT_SEP, DURATION_SEP, EVERY_SEP = 0.01, 16.0, 5
exponents = np.arange(2, 13)
offsets = 10.0**-exponents
# rhs and step_rk4 work on the first dimension, so one column per pendulum
# integrates them all at once: the reference and one per difference.
y = np.tile(y0[:, None], (1, len(offsets) + 1))
y[0, 1:] += offsets
states = [y]
for _ in range(round(DURATION_SEP / DT_SEP)):
    y = step_rk4(y, DT_SEP)
    states.append(y)
_, _, x2, y2 = positions(np.moveaxis(np.array(states), 1, -1))
t_pair = np.arange(len(states)) * DT_SEP
d_pair = np.hypot(x2[:, 1:] - x2[:, :1], y2[:, 1:] - y2[:, :1]).T
t_10cm = t_pair[np.argmax(d_pair > 0.1, axis=1)]
slope = -np.polyfit(np.log10(offsets), t_10cm, 1)[0]

offset = parameter(
    "δ",
    ["10" + str(-k).translate(SUPERSCRIPT) for k in exponents],
    value="10⁻³",
)
md(
    rf"""
    Drag the difference. With $\delta =$ {offset} rad the second masses are
    more than 10 cm apart at {offset.each(t_10cm):.1f} s. On average each factor
    of 10 in $\delta$ adds {slope:.2f} s, close to the
    {np.log(10) / lam_large:.2f} s that $\ln 10/\lambda$ gives with
    $\lambda =$ {lam_large:.2f} 1/s.
    At $10^{{-10}}$ rad the second mass starts displaced by the size of an atom,
    and it is still 10 cm away at {t_10cm[exponents == 10][0]:.1f} s.
    """
)
```

```python hidden
sample = slice(None, None, EVERY_SEP)
P.figure(
    P.line(
        x=np.tile(t_pair[sample], len(offsets)),
        y=d_pair[:, sample].ravel(),
        z=np.repeat(exponents, t_pair[sample].size),
        stroke="currentColor",
        strokeOpacity=0.2,
        tip=False,
    ),
    P.ruleY([0.1], strokeDasharray="6 4"),
    P.line(x=t_pair[sample], y=d_pair[:, sample], strokeWidth=2),
    frames=offset,
    title="Distance between the second masses by initial difference",
    x={"label": "t [s]"},
    y={"label": "distance [m]", "type": "log"},
    grid=True,
)
```

## Reference

Ch. Skokos, "The Lyapunov characteristic exponents and their computation"
(2010), doi:10.1007/978-3-642-04458-8_2.
