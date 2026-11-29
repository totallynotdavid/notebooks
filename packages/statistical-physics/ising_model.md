```python hidden
from itertools import pairwise

import numpy as np
from numba import njit
from quire import md, parameter
from quire import plot as P
```

# Ising model in three dimensions

Each site of a cubic lattice holds a spin $s_i=\pm1$. Each pair of neighbours
$\langle i,j\rangle$ adds $-J$ to the energy when their spins agree and $+J$
when they differ:

$$
H(\sigma) = -J\sum_{\langle i,j \rangle} s_i s_j,
\qquad s_i \in \{-1,+1\}.
$$

We set $J=1$, $k_B=1$ and no external field. At low temperature almost all spins
point the same way; at high temperature the sign of each one is close to random.
On the infinite lattice the change happens at a critical temperature $T_c$ that
has no closed form. This page estimates it from finite lattices and compares the
estimate with the reference value.

## Metropolis sampling

In equilibrium at temperature $T=1/\beta$, a configuration $\sigma$ appears with
probability $\pi(\sigma)\propto e^{-\beta H(\sigma)}$. With $N$ spins there are
$2^N$ configurations, so averages cannot be summed term by term. They are
estimated from configurations drawn according to $\pi$. This is the importance
sampling at the end of [Monte Carlo](../../numerical-methods/monte-carlo/), with
$p$ equal to the Boltzmann factor. Metropolis produces the configurations as a
chain: it proposes flipping one spin, which changes the energy by $\Delta E$,
and accepts the flip with

$$
P_{\text{accept}} = \min\left(1, e^{-\beta \Delta E}\right).
$$

If $\sigma'$ has more energy than $\sigma$, the step $\sigma\to\sigma'$ is
accepted with probability $e^{-\beta\Delta E}$ and the reverse step always, so
$\pi(\sigma)P(\sigma\to\sigma')=\pi(\sigma')P(\sigma'\to\sigma)$. With this
equality, called detailed balance, one step of the chain leaves $\pi$ unchanged.
The chain can reach any configuration, so it converges to $\pi$.

## Observables

For each size $L$ we simulate a lattice of $N=L^3$ spins with periodic boundary
conditions, at many temperatures. With the magnetisation per spin $m=\sum_i
s_i/N$ and the energy per spin $e=E/N$ we estimate

$$
\begin{gathered}
\langle |m| \rangle,\qquad \langle e \rangle,\\
\chi = \beta N\note{the variance of $|m|$}{\left(\langle m^2\rangle -
\langle |m|\rangle^2\right)},\\
C = \beta^2 N\note{the variance of $e$}{\left(\langle e^2\rangle -
\langle e\rangle^2\right)}.
\end{gathered}
$$

On a finite lattice with no field both signs of $m$ are equally likely and
$\langle m\rangle=0$, so we average $|m|$. The susceptibility $\chi$ measures
how much $m$ changes under a small field, and the specific heat $C$ how much $e$
changes with $T$. Both are variances because differentiating a Boltzmann average
with respect to the field or to $\beta$ brings down a factor $m$ or $e$ from the
exponent. Both peak near $T_c$, and the peak grows with $L$.

The **Binder cumulant**

$$
U_4 = 1 - \frac{\langle m^4\rangle}{3\langle m^2\rangle^2}
$$

compares the distribution of $m$ with a Gaussian. Above $T_c$, $m$ sums many
independent regions, its distribution tends to a Gaussian centred at zero,
$\langle m^4\rangle=3\langle m^2\rangle^2$ and $U_4\to0$. Below $T_c$, $m$
concentrates at $\pm m_0$ and $U_4\to2/3$. At $T_c$ it tends to an intermediate
value that does not depend on $L$, which locates $T_c$ with small lattices.

## Sequential Metropolis

A sweep visits the $N$ sites once, in order. Flipping a spin whose neighbours
sum to $h$ changes the energy by $\Delta E=2s\,h$, which takes only the values
$0,\pm4,\pm8,\pm12$, so the Boltzmann factors are computed once.

```python
@njit
def simulate(spins, beta, sweeps):
    """Metropolis on the lattice `spins`, which changes in place.

    Returns e = E/N and m = M/N after each sweep.
    """
    L = spins.shape[0]
    n_sites = L * L * L
    # Periodic neighbours, with no modulo inside the loop.
    up = (np.arange(L) + 1) % L
    down = (np.arange(L) - 1) % L
    boltzmann = np.exp(-beta * np.array([0.0, 4.0, 8.0, 12.0]))

    energy = 0
    magnetisation = 0
    for i in range(L):
        for j in range(L):
            for k in range(L):
                s = spins[i, j, k]
                energy -= s * (
                    spins[up[i], j, k] + spins[i, up[j], k] + spins[i, j, up[k]]
                )
                magnetisation += s
    e = np.empty(sweeps, dtype=np.float64)
    m = np.empty(sweeps, dtype=np.float64)

    for t in range(sweeps):
        for i in range(L):
            for j in range(L):
                for k in range(L):
                    s = spins[i, j, k]
                    neighbours = (
                        spins[up[i], j, k]
                        + spins[down[i], j, k]
                        + spins[i, up[j], k]
                        + spins[i, down[j], k]
                        + spins[i, j, up[k]]
                        + spins[i, j, down[k]]
                    )
                    dE = 2 * s * neighbours
                    if dE <= 0 or np.random.random() < boltzmann[dE // 4]:
                        spins[i, j, k] = -s
                        energy += dE
                        magnetisation -= 2 * s
        e[t] = energy / n_sites
        m[t] = magnetisation / n_sites

    return e, m


@njit
def sweep_temperatures(L, temperatures, replicas, sweeps, seed):
    n_t = temperatures.shape[0]
    e = np.empty((n_t, replicas, sweeps), dtype=np.float64)
    m = np.empty((n_t, replicas, sweeps), dtype=np.float64)
    for a in range(n_t):
        for r in range(replicas):
            np.random.seed(seed + 1000 * a + r)
            lattice = np.ones((L, L, L), dtype=np.int8)
            e[a, r], m[a, r] = simulate(lattice, 1.0 / temperatures[a], sweeps)
    return e, m
```

## $T_c$ from the crossings of $U_4$

The temperature grid is fine around the critical temperature of the infinite
cubic lattice, $T_c\approx4.5115$ (Hasenbusch 2010). Each replica starts from
the ordered lattice and discards the first sweeps as thermalisation. The error
bars are the standard deviation of the mean across replicas.

```python
SIZES = (4, 6, 8, 10, 12)
REPLICAS = 6
SWEEPS = 4000
DISCARD = 800
SEED = 7
TEMPERATURES = np.round(
    np.concatenate([[3.0, 3.4, 3.8], np.arange(4.1, 4.95, 0.1), [5.3, 5.8]]), 2
)
# Hasenbusch, Phys. Rev. B 82, 174433 (2010).
BETA_HASENBUSCH = 0.22165463
U4_HASENBUSCH = 1.0 - 1.60357 / 3.0


def moments_per_replica(L):
    """Observables (n_T, replicas) for size L, without the thermalisation."""
    e, m = sweep_temperatures(L, TEMPERATURES, REPLICAS, SWEEPS, SEED)
    e = e[:, :, DISCARD:]
    m = m[:, :, DISCARD:]
    n = L**3
    beta = (1.0 / TEMPERATURES)[:, None]
    m_abs = np.abs(m).mean(axis=2)
    m2 = (m**2).mean(axis=2)
    m4 = (m**4).mean(axis=2)
    return {
        "|m|": m_abs,
        "e": e.mean(axis=2),
        "chi": beta * n * (m2 - m_abs**2),
        "C": beta**2 * n * e.var(axis=2),
        "U4": 1.0 - m4 / (3.0 * m2**2),
    }


observables = {L: moments_per_replica(L) for L in SIZES}
```

For $T>T_c$ the cumulant $U_4$ decreases with $L$ and for $T<T_c$ it increases,
so the curves of two sizes cross near $T_c$. Each crossing is the zero of a line
fitted to $U_4(L_2)-U_4(L_1)$ over $4.2\le T\le 4.8$. The uncertainty is a
bootstrap over the replicas.

```python
FIT = (4.2, 4.8)


def crossing(u_small, u_large):
    """Zero of the line fitted to U4(large L) - U4(small L) near Tc."""
    window = (FIT[0] <= TEMPERATURES) & (FIT[1] >= TEMPERATURES)
    slope, intercept = np.polyfit(TEMPERATURES[window], (u_large - u_small)[window], 1)
    return float(-intercept / slope)


rng_bootstrap = np.random.default_rng(0)
crossings = {}
for small, large in pairwise(SIZES):
    u_small = observables[small]["U4"]
    u_large = observables[large]["U4"]
    resamples = [
        crossing(
            u_small[:, rng_bootstrap.integers(0, REPLICAS, REPLICAS)].mean(axis=1),
            u_large[:, rng_bootstrap.integers(0, REPLICAS, REPLICAS)].mean(axis=1),
        )
        for _ in range(400)
    ]
    crossings[(small, large)] = (
        crossing(u_small.mean(axis=1), u_large.mean(axis=1)),
        float(np.std(resamples)),
    )
```

```python hidden
md(
    "\n".join(
        [
            r"| sizes | $T_\times$ | $\beta_\times = 1/T_\times$ |",
            "|---|---:|---:|",
            *[
                f"| {a} and {b} | {t:.3f} ± {err:.3f} | {1 / t:.4f} ± {err / t**2:.4f} |"
                for (a, b), (t, err) in crossings.items()
            ],
            "",
            rf"Hasenbusch gives $\beta_c = {BETA_HASENBUSCH}(8)$, that is"
            rf" $T_c = {1 / BETA_HASENBUSCH:.4f}$.",
        ]
    )
)
```

```python hidden
T_C = 1 / BETA_HASENBUSCH


def panel(key, title, window=None, reference=None):
    """One curve per size, with bars for the deviation of the mean."""
    which = np.ones(len(TEMPERATURES), bool) if window is None else window
    marks = [P.ruleX([T_C], strokeDasharray="4 3", strokeOpacity=0.6)]
    if reference is not None:
        marks.append(P.ruleY([reference], strokeOpacity=0.6))
    for L in SIZES:
        data = observables[L][key][which]
        mean = data.mean(axis=1)
        error = data.std(axis=1, ddof=1) / np.sqrt(REPLICAS)
        marks += [
            P.ruleX(
                x=TEMPERATURES[which],
                y1=mean - error,
                y2=mean + error,
                series=f"L = {L}",
            ),
            P.line(x=TEMPERATURES[which], y=mean, marker="dot", series=f"L = {L}"),
        ]
    return P.figure(
        *marks,
        title=title,
        x={"label": "T (J/k_B)"},
        y={"label": None},
        grid=True,
    )


crossing_window = (TEMPERATURES >= 4.0) & (TEMPERATURES <= 5.0)
P.grid(
    panel("|m|", "magnetisation ⟨|m|⟩"),
    panel("e", "energy ⟨e⟩ = ⟨E/N⟩"),
    panel("chi", "susceptibility χ"),
    panel("C", "specific heat C"),
    panel("U4", "Binder cumulant U₄", reference=U4_HASENBUSCH),
    panel(
        "U4",
        "U₄ between T = 4 and 5",
        window=crossing_window,
        reference=U4_HASENBUSCH,
    ),
)
```

```python hidden
t_min = min(t for t, _ in crossings.values())
t_max = max(t for t, _ in crossings.values())
md(
    rf"""
    The vertical line is Hasenbusch's $T_c=1/\beta_c$. The horizontal line in
    the $U_4$ panels is $U_4^*=1-1.60357/3 = {U4_HASENBUSCH:.4f}$, the universal
    value of the cumulant at $T_c$. It comes from $U_4^*=1.60357(1)$ in
    Hasenbusch's form $\langle m^4\rangle/\langle m^2\rangle^2$.

    - $\langle |m| \rangle$ goes from $\approx 1$ to $\approx 0$. The
      transition sharpens as $L$ grows.
    - $\chi$ and $C$ have a maximum near $T_c$ that grows with $L$. Neither
      diverges in a finite volume.
    - The $U_4$ crossings fall between ${t_min:.2f}$ and ${t_max:.2f}$, which
      is ${T_C - t_max:.2f}$ to ${T_C - t_min:.2f}$ below $T_c$, and $U_4$ at
      $T_c$ stays above $U_4^*$ for every simulated $L$. This is the effect of
      corrections to finite-size scaling: near $T_c$, $U_4$ differs from
      $U_4^*$ by a term $\propto L^{{-\omega}}$. Hasenbusch finds
      $\omega=0.832(6)$ and, for the spin-1/2 Ising model, a negative
      amplitude for the moment ratio, which means $U_4$ lies above $U_4^*$.
      With $L\le 12$ and {REPLICAS} replicas, the crossings of the larger
      sizes carry a larger statistical uncertainty.
    """
)
```

## Equilibrium configurations

The figure heats an $L=32$ lattice from the ordered state at $T=3$, in steps of
$0.05$. Each value shows the plane $z=0$ after 300 sweeps at that temperature,
starting from the lattice of the previous value. Below $T_c$ a single sign
dominates. Near $T_c$ domains of both signs appear at many sizes, up to the size
of the lattice. Above $T_c$ the correlation length shrinks as $T$ rises, and the
domains shrink with it.

```python
@njit
def heat(L, temperatures, sweeps, seed):
    """Heat an ordered lattice and keep the plane z = 0 at each temperature."""
    np.random.seed(seed)
    lattice = np.ones((L, L, L), dtype=np.int8)
    planes = np.empty((temperatures.shape[0], L * L), dtype=np.int8)
    m_final = np.empty(temperatures.shape[0])
    for a in range(temperatures.shape[0]):
        _, m = simulate(lattice, 1.0 / temperatures[a], sweeps)
        planes[a] = lattice[:, :, 0].copy().ravel()
        m_final[a] = m[-1]
    return planes, m_final


L_VIEW = 32
VIEW_TEMPERATURES = np.round(np.arange(3.0, 7.001, 0.05), 2)
planes, m_view = heat(L_VIEW, VIEW_TEMPERATURES, 300, 11)
```

```python hidden
temperature = parameter("T", VIEW_TEMPERATURES, value=4.5, format="{:.2f}")
md(
    rf"""
    Drag the temperature. At $T = {temperature}$, or
    $T - T_c = {temperature.each(VIEW_TEMPERATURES - T_C):+.2f}$, the lattice
    ends with $m = {temperature.each(m_view):+.2f}$.
    """
)
```

```python hidden
x_grid, y_grid = np.indices((L_VIEW, L_VIEW)).reshape(2, -1)
P.figure(
    P.cell(
        x=x_grid,
        y=y_grid,
        fill=np.where(planes > 0, "+1", "−1"),
        inset=0,
        tip=False,
    ),
    title=f"Plane z = 0 of a {L_VIEW}³ spin lattice",
    frames=temperature,
    x={"axis": None, "padding": 0},
    y={"axis": None, "padding": 0},
    width=480,
    color={"domain": ["+1", "−1"], "legend": True},
    aspectRatio=1,
)
```

## Reference

M. Hasenbusch, "Finite size scaling study of lattice models in the
three-dimensional Ising universality class", Phys. Rev. B **82**, 174433 (2010),
doi:10.1103/PhysRevB.82.174433.
