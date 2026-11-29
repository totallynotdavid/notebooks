```python hidden
import numpy as np
from quire import md
from quire import plot as P
```

# Two masses and three springs

Two masses $m_1, m_2$ move along a line between two walls. A spring $k_1$ joins
the left wall to $m_1$, a spring $k$ joins the masses and a spring $k_2$ joins
$m_2$ to the right wall. With $x_1,x_2$ the displacements from equilibrium,

$$
\begin{aligned}
m_1\ddot x_1 &= -k_1x_1 + k\,(x_2-x_1),\\
m_2\ddot x_2 &= -k_2x_2 - k\,(x_2-x_1),
\end{aligned}
$$

or in matrix form $M\ddot{\mathbf x} = -K\mathbf x$ with

$$
\begin{aligned}
M &= \begin{pmatrix} m_1 & 0\\ 0 & m_2\end{pmatrix},\\[0.5em]
K &= \begin{pmatrix} k_1+k & -k\\ -k & k_2+k\end{pmatrix}.
\end{aligned}
$$

The middle spring couples the two equations. This page finds the normal modes,
the motions in which both masses oscillate at a single frequency, and checks
with a numerical integration that any motion is a sum of them.

## Normal modes

Solutions of the form $\mathbf x(t)=\mathbf v\cos(\omega t)$ lead to the
generalised eigenvalue problem $K\mathbf v=\omega^2M\mathbf v$. With the
symmetric matrix $A=M^{-1/2}KM^{-1/2}$, it reduces to $A\mathbf
u=\omega^2\mathbf u$, and `numpy.linalg.eigh` returns real eigenvalues and
orthonormal vectors. The modes are $\mathbf v_i=M^{-1/2}\mathbf u_i$ and satisfy
$\mathbf v_i^{T}M\mathbf v_j=\delta_{ij}$.

The modal coordinates $q_i=\mathbf v_i^{T}M\,\mathbf x$ decouple the system:
$\ddot q_i=-\omega_i^2q_i$. Each mode oscillates at a single frequency, and any
motion is a superposition of modes.

```python
M1, M2 = 1.0, 2.0
K1 = K2 = KC = 250.0

masses = np.diag([M1, M2])
stiffness = np.array([[K1 + KC, -KC], [-KC, K2 + KC]])

m_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(masses)))
eigenvalues, u = np.linalg.eigh(m_inv_sqrt @ stiffness @ m_inv_sqrt)
omega = np.sqrt(eigenvalues)  # rad/s, lowest first
modes = m_inv_sqrt @ u  # columns v_i with v_i^T M v_j = delta_ij
# Shape of each mode with largest amplitude 1 and x_1 >= 0.
shapes = modes / abs(modes).max(axis=0) * np.sign(modes[0])
```

```python hidden
md(
    "\n".join(
        [
            rf"$m_1={M1}$ kg, $m_2={M2}$ kg, $k_1=k_2=k=250$ N/m.",
            "",
            r"| mode | $\omega$ [rad/s] | $f$ [Hz] | $x_1$ | $x_2$ |",
            "|---:|---:|---:|---:|---:|",
            *[
                f"| {i + 1} | {omega[i]:.3f} | {omega[i] / (2 * np.pi):.3f} "
                f"| {shapes[0, i]:+.3f} | {shapes[1, i]:+.3f} |"
                for i in range(2)
            ],
        ]
    )
)
```

```python hidden
md(
    rf"""
    In the lower mode the masses move in phase, and the heavier mass moves
    further. In the higher mode they move in opposition, stretching and
    compressing the middle spring, which is why its frequency is higher. The two
    vectors are orthogonal with respect to $M$:

    $$
    \begin{{aligned}}
    &{M1}\cdot{shapes[0, 0]:.3f}\cdot{shapes[0, 1]:.3f}\\
    &+ {M2}\cdot{shapes[1, 0]:.3f}\cdot({shapes[1, 1]:.3f}) = 0.
    \end{{aligned}}
    $$
    """
)
```

## Time integration with RK4

The system of four first-order equations $\dot{\mathbf x}=\mathbf v,\
\dot{\mathbf v}=-M^{-1}K\mathbf x$ is integrated with RK4, defined in the
[simple pendulum](../simple-pendulum/), with step $h=0.01$ s, starting from rest
under three initial conditions:

1. $\mathbf x(0)$ equal to mode 1.
2. $\mathbf x(0)$ equal to mode 2.
3. $x_1(0)=1$ m, $x_2(0)=0$: a mix of both modes.

The analytical solution from rest is $\mathbf x(t)=\sum_i q_i(0)\,\mathbf
v_i\cos\omega_it$, and it measures the error of RK4.

```python
H = 0.01
STEPS = 2000  # 20 s
acceleration = -np.linalg.solve(masses, stiffness)


def f(y):
    return np.concatenate([y[2:], acceleration @ y[:2]])


def rk4(x0, h=H, steps=STEPS):
    y = np.empty((steps + 1, 4))
    y[0] = np.concatenate([x0, [0.0, 0.0]])
    for i in range(steps):
        k1 = f(y[i])
        k2 = f(y[i] + 0.5 * h * k1)
        k3 = f(y[i] + 0.5 * h * k2)
        k4 = f(y[i] + h * k3)
        y[i + 1] = y[i] + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def analytical(x0, t):
    q0 = modes.T @ masses @ x0
    return (modes * q0) @ np.cos(np.outer(omega, t))


t = np.arange(STEPS + 1) * H
cases = {
    "mode 1": shapes[:, 0],
    "mode 2": shapes[:, 1],
    "x₁(0) = 1, x₂(0) = 0": np.array([1.0, 0.0]),
}
trajectories = {name: rk4(x0) for name, x0 in cases.items()}
errors = {
    name: abs(trajectories[name][:, :2].T - analytical(x0, t)).max()
    for name, x0 in cases.items()
}
```

```python
start = t <= 3

case = np.repeat(list(trajectories), start.sum())
time = np.tile(t[start], len(trajectories))
x1, x2 = np.concatenate([y[start, :2] for y in trajectories.values()]).T

P.figure(
    P.line(x=time, y=x1, fx=case, series="x₁(t)"),
    P.line(x=time, y=x2, fx=case, series="x₂(t)"),
    x={"label": "t [s]"},
    y={"label": "displacement [m]", "domain": [-1, 1]},
    fx={"label": None, "domain": list(trajectories)},
    color={"legend": True},
    grid=True,
    width=1000,
    height=300,
)
```

When the motion starts in a mode, both masses oscillate at the same frequency
with a fixed amplitude ratio. In the mix, each mass shows both frequencies at
once.

```python hidden
md(
    "\n".join(
        [
            "| initial condition | largest RK4 error against the analytical solution [m] |",
            "|---|---:|",
            *[f"| {n} | {e:.1e} |" for n, e in errors.items()],
        ]
    )
)
```

```python hidden
# One RK4 step on q'' = -w^2 q multiplies the complex amplitude by
# R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24 with z = i w h; the exact factor is e^z.
z = 1j * omega * H
factor = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
phase_lag = STEPS * (omega * H - np.angle(factor))
loss = 1 - np.abs(factor) ** STEPS
md(
    f"""
On a mode, which oscillates as $q(t)=q_0\\cos\\omega t$, one RK4 step
multiplies the complex amplitude $q-i\\dot q/\\omega$ by
$R=1+z+z^2/2+z^3/6+z^4/24$ with $z=i\\omega h$, and the exact step by
$e^{{z}}$. Over the 20 s, $R$ delays the phase of mode 1 by
{phase_lag[0]:.1e} rad and that of mode 2 by {phase_lag[1]:.1e} rad, and removes
a fraction {loss[0]:.0e} and {loss[1]:.1e} of their amplitude. The error is
almost entirely a phase lag, of the size shown in the table, and it grows as
$(\\omega h)^5$: mode 2 has {omega[1] / omega[0]:.2f} times the frequency of
mode 1 and a phase lag {phase_lag[1] / phase_lag[0]:.0f} times larger.
"""
)
```

The animation shows the same three cases for 3 s, at a third of real speed. The
displacements are drawn at 0.3 of their scale so the masses do not cross.

```python
SCALE, EVERY, DURATION = 0.3, 2, 3.0
rows = np.array([2.0, 1.0, 0.0])
frames = np.arange(0, np.searchsorted(t, DURATION) + 1, EVERY)

# A zigzag spring: straight segments at the ends and six turns in the middle.
TURNS = 6
u = np.concatenate([[0.0, 0.15], np.linspace(0.2, 0.8, 2 * TURNS), [0.85, 1.0]])
zigzag = np.concatenate([[0, 0], 0.12 * (-1.0) ** np.arange(2 * TURNS), [0, 0]])

# Wall, m₁, m₂ and wall in each row: (frames, 3 rows, 4 points).
centres = np.stack(
    [1.0 + SCALE * y[frames, 0:2] + [0, 1] for y in trajectories.values()], axis=1
)
ends = np.concatenate(
    [np.zeros((*centres.shape[:2], 1)), centres, np.full((*centres.shape[:2], 1), 3.0)],
    axis=2,
)
# Each spring joins two neighbouring points: (frames, 3 rows, 3 springs, vertices).
left, right = ends[..., :-1, None], ends[..., 1:, None]
springs_x = (left + u * (right - left)).reshape(len(frames), -1)
springs_y = (np.repeat(rows, 3)[:, None] + zigzag).ravel()
spring = np.repeat(np.arange(9), len(u))
centres = centres.reshape(len(frames), -1)

P.figure(
    P.link(
        x1=[0, 3] * 3,
        x2=[0, 3] * 3,
        y1=np.repeat(rows, 2) - 0.3,
        y2=np.repeat(rows, 2) + 0.3,
        stroke="currentColor",
        strokeWidth=4,
    ),
    P.line(
        x=springs_x,
        y=springs_y,
        z=spring,
        stroke="currentColor",
        strokeOpacity=0.5,
        tip=False,
    ),
    *[
        P.dot(
            x=centres[:, i::2],
            y=rows,
            r=9 * np.sqrt(m),
            symbol="square",
            series=f"m{'₁₂'[i]} = {m:g} kg",
        )
        for i, m in enumerate((M1, M2))
    ],
    P.text(
        x=[-0.08] * 3,
        y=rows,
        text=list(trajectories),
        textAnchor="end",
        fontSize=12,
    ),
    frames=[f"t = {s:.2f} s" for s in t[frames]],
    fps=1 / (3 * EVERY * H),
    title="The three cases at a third of real speed",
    x={"domain": [-1.3, 3.1], "axis": None},
    y={"domain": [-0.5, 2.5], "axis": None},
    color={"legend": True},
    width=640,
    height=360,
)
```

## The modes in the time series

Projecting the numerical series of the mix onto the modes, $q_i(t)=\mathbf
v_i^{T}M\,\mathbf x(t)$, recovers two pure cosines. The spectrum of $x_1(t)$ has
two peaks, at the mode frequencies. Their width is set by the length of the
series, 20 s, and not by the system, which has no damping.

```python
mix = trajectories["x₁(0) = 1, x₂(0) = 0"]
q = modes.T @ masses @ mix[:, :2].T

window = np.hanning(len(t))
spectrum = np.abs(np.fft.rfft(mix[:, 0] * window))
spectrum /= spectrum.max()
frequency = np.fft.rfftfreq(len(t), d=H)
visible = frequency <= 8

P.grid(
    P.figure(
        P.line(x=t[start], y=q[0, start], series="q₁(t)"),
        P.line(x=t[start], y=q[1, start], series="q₂(t)"),
        title="Modal coordinates of the mix",
        x={"label": "t [s]"},
        y={"label": "modal coordinate [m·√kg]"},
        color={"legend": True},
        grid=True,
    ),
    P.figure(
        P.ruleX(omega / (2 * np.pi), strokeDasharray="4 3", strokeOpacity=0.6),
        P.text(
            x=omega / (2 * np.pi),
            y=[2, 2],
            text=[
                f"f{'₁₂'[i]} = {w / (2 * np.pi):.2f} Hz" for i, w in enumerate(omega)
            ],
            textAnchor="start",
            dx=4,
            dy=8,
        ),
        P.line(
            x=frequency[visible], y=spectrum[visible], series="|FFT| of x₁", clip=True
        ),
        title="Spectrum of x₁(t)",
        x={"label": "f [Hz]", "domain": [0, 8]},
        y={"label": "normalised |FFT|", "type": "log", "domain": [1e-4, 2]},
        grid=True,
    ),
)
```
