```python hidden
import numpy as np
from quire import md, parameter
from quire import plot as P
```

# Simple pendulum

A mass at the end of a rigid rod of length $\ell$ obeys

$$
\ddot\theta + \omega_0^2\sin\theta = 0,\qquad \omega_0^2=\frac{g}{\ell}.
$$

For small angles $\sin\theta\approx\theta$, the equation is linear and the
period is $T_0=2\pi/\omega_0$, independent of the amplitude. This page measures
how far that approximation fails as the amplitude grows, and compares two
numerical methods for integrating the nonlinear equation over long times.

The pendulum loses no energy. Divided by $m\ell^2$, its energy is

$$
E = \tfrac12\dot\theta^2 + \omega_0^2\,(1-\cos\theta),
$$

and it stays constant in the exact motion. That constant serves twice: it gives
the exact period, and it measures how far a numerical method strays from the
real motion.

## Two integrators

An integrator advances the state $y=(\theta,\dot\theta)$ one step $\Delta t$ at
a time. This page compares two.

**RK4** (fourth-order Runge–Kutta) evaluates the derivative $f(y)=(\dot\theta,
-\omega_0^2\sin\theta)$ four times within the step and averages them:

$$
\begin{aligned}
k_1&=f(y_n),\quad k_2=f\!\left(y_n+\tfrac{\Delta t}{2}k_1\right),\\
k_3&=f\!\left(y_n+\tfrac{\Delta t}{2}k_2\right),\quad
k_4=f(y_n+\Delta t\,k_3),\\
y_{n+1}&=y_n+\tfrac{\Delta t}{6}\left(k_1+2k_2+2k_3+k_4\right).
\end{aligned}
$$

Its global error after a fixed time is $O(\Delta t^4)$: halving the step divides
the error by 16.

**Velocity Verlet** uses the fact that the acceleration
$a(\theta)=-\omega_0^2\sin\theta$ depends on the position alone. It takes half a
step in velocity, a full step in position and another half step in velocity:

$$
\begin{aligned}
\dot\theta_{n+1/2}&=\dot\theta_n+\tfrac{\Delta t}{2}\,a(\theta_n),\\
\theta_{n+1}&=\theta_n+\Delta t\,\dot\theta_{n+1/2},\\
\dot\theta_{n+1}&=\dot\theta_{n+1/2}+\tfrac{\Delta t}{2}\,a(\theta_{n+1}).
\end{aligned}
$$

It is second order and evaluates the force once per step. Each of the three
lines changes one coordinate by an amount that depends only on the other, and
such a change preserves the area of a region of the $(\theta,\dot\theta)$ plane.
The full step preserves area, as the exact motion does. An integrator with that
property is called **symplectic**. RK4 is not, and the difference shows in the
energy further down.

RK4 returns in [the springs](../three-springs/), the
[double pendulum](../double-pendulum/) and [Lorenz](../lorenz-attractor/), and
Verlet in [liquid argon](../../statistical-physics/argon-and-potassium/).

## Exact period

Integrating $E$ between the largest angle $\theta_0$ and $0$ gives the period as
a complete elliptic integral of the first kind:

$$
\begin{aligned}
T &= \note{$T_0$ divided by $\pi/2$}{\frac{4}{\omega_0}}\,
\note{equals $\pi/2$ at $m=0$ and grows with the amplitude}{K\!\left(m\right)},\\
K(m) &= \int_0^{\pi/2}\frac{d\phi}{\sqrt{1-m\sin^2\phi}},\\
m &= \note{runs from 0 at rest to 1 for the inverted pendulum}{\sin^2\frac{\theta_0}{2}}.
\end{aligned}
$$

For $\theta_0\to0$, $K(0)=\pi/2$ and $T_0$ is recovered. The first correction
term comes from $K(m)=\tfrac\pi2\left(1+\tfrac m4+\cdots\right)$ and
$m\approx\theta_0^2/4$: $T\approx T_0\left(1+\theta_0^2/16\right)$. $K$ is
computed with the arithmetic-geometric mean,
$K(m)=\pi/\left[2\,\mathrm{AGM}(1,\sqrt{1-m})\right]$, which converges in a few
iterations. As an independent check, RK4 integrates the nonlinear equation
($\Delta t=10^{-3}$ s) and the period is measured as four times the time to the
first crossing of $\theta=0$.

```python
G, LENGTH = 9.81, 1.0
OMEGA0 = np.sqrt(G / LENGTH)
T0 = 2 * np.pi / OMEGA0


def agm(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    for _ in range(40):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return a


def elliptic_k(m):
    return np.pi / (2 * agm(1.0, np.sqrt(1.0 - m)))


def exact_period(theta0):
    return 4 / OMEGA0 * elliptic_k(np.sin(theta0 / 2) ** 2)


def series_period(theta0):
    """First two terms of the series in the amplitude."""
    return T0 * (1 + theta0**2 / 16)


def rhs(y):
    return np.array([y[1], -(OMEGA0**2) * np.sin(y[0])])


def rk4_step(y, dt):
    k1 = rhs(y)
    k2 = rhs(y + 0.5 * dt * k1)
    k3 = rhs(y + 0.5 * dt * k2)
    k4 = rhs(y + dt * k3)
    return y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def verlet_step(y, dt):
    """Velocity Verlet: the acceleration depends on the position alone."""
    theta, omega = y
    a = -(OMEGA0**2) * np.sin(theta)
    theta_new = theta + omega * dt + 0.5 * a * dt**2
    a_new = -(OMEGA0**2) * np.sin(theta_new)
    return np.array([theta_new, omega + 0.5 * (a + a_new) * dt])


def numerical_period(theta0, dt=1e-3):
    y, t = np.array([theta0, 0.0]), 0.0
    while True:
        y_new = rk4_step(y, dt)
        if y_new[0] <= 0.0:
            # Linear interpolation of the crossing within the last step.
            return 4 * (t + dt * y[0] / (y[0] - y_new[0]))
        y, t = y_new, t + dt


def energy(y):
    return 0.5 * y[..., 1] ** 2 + OMEGA0**2 * (1 - np.cos(y[..., 0]))
```

```python hidden
amplitudes_deg = np.array([5, 10, 30, 60, 90, 120, 150, 170])
theta0 = np.radians(amplitudes_deg)
exact = exact_period(theta0)
numerical = np.array([numerical_period(a) for a in theta0])
series = series_period(theta0)
rows = [
    f"| {d} | {e:.5f} | {n:.5f} | {100 * abs(T0 - e) / e:.2f} | {100 * abs(s - e) / e:.3f} |"
    for d, e, n, s in zip(amplitudes_deg, exact, numerical, series, strict=True)
]
md(
    "\n".join(
        [
            rf"$T_0={T0:.5f}$ s for $\ell=1$ m, $g=9.81$ m/s².",
            "",
            r"| $\theta_0$ [°] | exact $T$ [s] | RK4 $T$ [s] | error of $T_0$ [%] | error of $T_0(1+\theta_0^2/16)$ [%] |",
            "|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )
)
```

```python
degrees = np.linspace(1, 175, 300)
exact = exact_period(np.radians(degrees))
series = series_period(np.radians(degrees))

amplitude = parameter("θ₀", np.arange(5, 176, 5), value=60, format="{}°")
# One column per frame: the mark follows the chosen amplitude.
chosen = amplitude.values[:, None]
t_chosen = exact_period(np.radians(chosen))
s_chosen = series_period(np.radians(chosen))

P.grid(
    P.figure(
        P.ruleY([1], series="small oscillations", strokeDasharray="2 3"),
        P.line(x=degrees, y=exact / T0, series="exact, K(m)"),
        P.line(x=degrees, y=series / T0, series="1 + θ₀²/16", strokeDasharray="6 4"),
        P.ruleX(x=chosen, strokeOpacity=0.3),
        P.dot(x=chosen, y=t_chosen / T0, r=4, fill="currentColor"),
        frames=amplitude,
        title="Period against amplitude",
        x={"label": "θ₀ [°]"},
        y={"label": "T/T₀", "domain": [0.95, 3.0]},
        color={"legend": True},
        grid=True,
    ),
    P.figure(
        P.line(x=degrees, y=np.abs(T0 - exact) / exact, series="T₀"),
        P.line(
            x=degrees,
            y=np.abs(series - exact) / exact,
            series="T₀(1 + θ₀²/16)",
            strokeDasharray="6 4",
        ),
        P.ruleX(x=chosen, strokeOpacity=0.3),
        P.dot(x=chosen, y=np.abs(T0 - t_chosen) / t_chosen, r=4, fill="currentColor"),
        P.dot(
            x=chosen,
            y=np.abs(s_chosen - t_chosen) / t_chosen,
            r=4,
            fill="currentColor",
        ),
        frames=amplitude,
        title="Error of the approximations",
        x={"label": "θ₀ [°]"},
        y={"label": "relative error of the period", "type": "log"},
        color={"legend": True},
        grid=True,
    ),
)
```

```python hidden
period = amplitude.each(lambda d: exact_period(np.radians(d)))
linear = [100 * abs(T0 - e) / e for e in period.results]
corrected = [
    100 * abs(series_period(np.radians(d)) - e) / e
    for d, e in zip(amplitude.values, period.results, strict=True)
]
md(
    rf"""
    Drag the amplitude. At $\theta_0 = {amplitude}$ the exact period is
    {period:.3f} s, {amplitude.each([e / T0 for e in period.results]):.2f} times
    $T_0$. The linear approximation is off by {amplitude.each(linear):.2f} % and
    the correction $1+\theta_0^2/16$ by {amplitude.each(corrected):.2f} %.
    """
)
```

```python hidden
def linear_error(degrees):
    e = exact_period(np.radians(degrees))
    return 100 * abs(T0 - e) / e


def series_error(degrees):
    e = exact_period(np.radians(degrees))
    return 100 * abs(series_period(np.radians(degrees)) - e) / e


rk4_difference = np.abs(numerical - exact_period(theta0)).max()
md(
    rf"""
    For small amplitudes the error of $T_0$ is close to $\theta_0^2/16$:
    {linear_error(10):.2f} % at 10°, {linear_error(60):.1f} % at 60° and
    {linear_error(150):.0f} % at 150°, where the period is
    {exact_period(np.radians(150)) / T0:.2f} times $T_0$. The period measured with
    RK4 differs from the exact one by at most {rk4_difference:.1e} s across the
    table. The correction $1+\theta_0^2/16$ brings the error down to
    {series_error(60):.1f} % at 60°, but at 150° it is still off by
    {series_error(150):.0f} %. Near 180° no polynomial in $\theta_0$ works: with
    $k' = \cos(\theta_0/2)$, $K \approx \ln(4/k')$ as $k' \to 0$ (DLMF 19.12.1),
    so the period diverges like a logarithm as the pendulum nears the inverted
    position.
    """
)
```

The animation releases three pendulums at once from 30°, 90° and 150°,
integrated with RK4. In the linear approximation they would swing together. The
one with the largest amplitude falls behind from the first swing.

```python
amplitudes = np.radians([30, 90, 150])
dt, every = 1e-3, 50  # one frame every 0.05 s
frames = round(2 * exact_period(amplitudes[-1]) / (dt * every))
# rhs works by columns, so RK4 advances the three pendulums at once.
y = np.array([amplitudes, np.zeros(3)])
angles = [y[0].copy()]
for _ in range(frames):
    for _ in range(every):
        y = rk4_step(y, dt)
    angles.append(y[0].copy())
angles = np.array(angles)  # one row per frame, one column per pendulum
names = [
    f"θ₀ = {round(np.degrees(a))}°, T = {exact_period(a):.2f} s" for a in amplitudes
]
x, y = np.sin(angles), -np.cos(angles)

P.figure(
    P.dot(x=[0], y=[0], r=3, fill="currentColor"),
    P.link(x1=np.zeros(3), y1=np.zeros(3), x2=x, y2=y, stroke=names, strokeWidth=2),
    P.dot(x=x, y=y, r=8, fill=names),
    frames=[f"t = {t:.2f} s" for t in dt * every * np.arange(len(angles))],
    title=f"Three amplitudes; in the linear approximation T₀ = {T0:.2f} s",
    x={"domain": [-1.2, 1.2], "axis": None},
    y={"domain": [-1.2, 1.2], "axis": None},
    color={"legend": True},
    aspectRatio=1,
    width=560,
)
```

## Energy drift: velocity Verlet and RK4

$E$ is constant in the exact motion, so its change measures the error of each
integrator. Both start from $\theta_0=2$ rad, $\dot\theta_0=0$, with $\Delta
t=0.1$ s, for 2000 s (about 700 swings).

For a symplectic integrator such as Verlet, theory gives a bound. The method
almost exactly conserves a modified energy, a function of the state that differs
from $E$ by $O(\Delta t^2)$. Its error in $E$ therefore stays below $C\,\Delta
t^2$ for times that grow faster than any power of $1/\Delta t$ (Hairer, Lubich
and Wanner, _Acta Numerica_ 12, 2003, theorem 5.1). RK4 is not symplectic and
has no such guarantee, although it is more accurate over a few periods.

```python
DURATION = 2000.0
DT = 0.1
STEPS = round(DURATION / DT)
THETA_START = 2.0


def energy_error(step, dt):
    steps = round(DURATION / dt)
    y = np.empty((steps + 1, 2))
    y[0] = (THETA_START, 0.0)
    for i in range(steps):
        y[i + 1] = step(y[i], dt)
    e0 = energy(y[0])
    return (energy(y) - e0) / e0


t_energy = np.arange(STEPS + 1) * DT
rk4_error = energy_error(rk4_step, DT)
verlet_error = energy_error(verlet_step, DT)
```

The Verlet error oscillates faster than the page can show point by point, so the
figure draws it as the band between its minimum and maximum in each 2 s window.
On the log scale, drag $\Delta t$ to see how each error scales.

```python
WINDOWS = 1000  # 2 s windows
time_steps = [0.025, 0.05, 0.1, 0.2]
step = parameter("Δt", time_steps, value=DT, format="{} s")
t_end = np.arange(1, WINDOWS + 1) * DURATION / WINDOWS
t_mid = t_end - DURATION / WINDOWS / 2


def windows(error):
    """Error without the initial instant, one row per 2 s window."""
    return error[1:].reshape(WINDOWS, -1)


verlet = [windows(energy_error(verlet_step, dt)) for dt in time_steps]
rk4 = [windows(energy_error(rk4_step, dt)) for dt in time_steps]

P.grid(
    P.figure(
        P.areaY(
            x=t_mid,
            y1=windows(verlet_error).min(axis=1),
            y2=windows(verlet_error).max(axis=1),
            series="velocity Verlet",
            fillOpacity=0.6,
        ),
        P.line(x=t_end, y=windows(rk4_error)[:, -1], series="RK4"),
        title=f"Relative energy error, Δt = {DT} s",
        x={"label": "t [s]"},
        y={"label": "(E − E₀)/E₀"},
        color={"legend": True},
        grid=True,
    ),
    P.figure(
        P.line(
            x=t_mid,
            y=np.array([np.abs(t).max(axis=1) for t in verlet]),
            series="velocity Verlet",
        ),
        P.line(x=t_end, y=np.array([np.abs(t[:, -1]) for t in rk4]), series="RK4"),
        frames=step,
        title="Log scale: largest |E − E₀|/E₀ in each window",
        x={"label": "t [s]", "type": "log"},
        y={"label": "|E − E₀|/E₀", "type": "log"},
        color={"legend": True},
        grid=True,
    ),
)
```

```python hidden
def largest(errors, dt):
    return np.abs(errors[time_steps.index(dt)]).max()


md(
    rf"""
    With $\Delta t = {step}$, the Verlet error stays below
    {step.each([np.abs(t).max() for t in verlet]):.1e} and the RK4 error reaches
    {step.each([np.abs(t).max() for t in rk4]):.1e} at 2000 s. Going from
    $\Delta t = 0.1$ s to $0.05$ s, the largest Verlet error drops
    {largest(verlet, 0.1) / largest(verlet, 0.05):.1f} times, close to the 4 that
    $\Delta t^2$ predicts, and the RK4 error
    {largest(rk4, 0.1) / largest(rk4, 0.05):.0f} times.
    """
)
```

```python hidden
start = t_energy <= 50.0
md(
    "\n".join(
        [
            rf"$\Delta t={DT}$ s, {STEPS} steps.",
            "",
            r"| integrator | $\max\lvert E-E_0\rvert/E_0$ up to 50 s | $\max\lvert E-E_0\rvert/E_0$ up to 2000 s |",
            "|---|---:|---:|",
            f"| RK4 | {np.abs(rk4_error[start]).max():.1e} | {np.abs(rk4_error).max():.1e} |",
            f"| velocity Verlet | {np.abs(verlet_error[start]).max():.1e} | {np.abs(verlet_error).max():.1e} |",
        ]
    )
)
```

```python hidden
crossing = t_energy[np.argmax(np.abs(rk4_error) > np.abs(verlet_error).max())]
md(
    rf"""
    The Verlet error oscillates and never exceeds {np.abs(verlet_error).max():.1%}.
    The RK4 error is much smaller at first, but it grows in one direction (RK4
    dissipates energy in this problem) and passes the Verlet bound at
    {crossing:.0f} s. A symplectic integrator suits many periods with a coarse
    step; RK4 suits a short, accurate interval. RK4 costs four force evaluations
    per step and Verlet one.
    """
)
```
