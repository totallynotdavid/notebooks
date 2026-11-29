```python hidden
import numpy as np
from molecular_dynamics import analysis, lennard_jones, tight_binding
from quire import md
from quire import plot as P
```

# Liquid argon and potassium clusters

Molecular dynamics integrates Newton's equations for many atoms and reads the
properties of the liquid from their trajectories. This page repeats one point of
Verlet's (1967) simulation of liquid argon, checks that the energy is conserved,
and measures the temperature, the structure of the liquid and its diffusion
coefficient. The last section uses the same integrator with another potential
for small potassium clusters.

The atoms move with velocity Verlet, defined in the
[simple pendulum](../../dynamics/simple-pendulum/), inside a cubic box of side
$L$ repeated periodically in all three directions. An atom that leaves through
one face enters through the opposite one, and there are no walls. Each atom then
has infinitely many copies shifted by multiples of $L$. The **minimum-image**
convention takes only the nearest copy of each pair: every component of the
separation is brought into $[-L/2, L/2]$. The rule holds for any position, so
the code never wraps the atoms back into the box, and the unwrapped positions
give the displacement that diffusion measures directly.

The pair potential is

$$
V(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12}
- \left(\frac{\sigma}{r}\right)^{6}\right],
$$

truncated at $r_c = 2.5\,\sigma$ and shifted so that both $V$ and the force
vanish at $r_c$. The page works in reduced units ($\sigma = \varepsilon = m =
1$). For argon, $\sigma = 3.405$ Å and $\varepsilon/k_B = 119.8$ K.

Everything is computed when the page is built, with no external data.

```python
# Point of Verlet's table I: density 0.85 and T ~ 0.78.
DENSITY = 0.85
T_TARGET = 0.78
DT = 0.004
EQUILIBRATION_STEPS = 1500
PRODUCTION_STEPS = 4000
EVERY = 10

pos0, BOX = lennard_jones.fcc_lattice(4, DENSITY)
N = pos0.shape[0]
vel0 = lennard_jones.maxwell_velocities(N, T_TARGET, np.random.default_rng(1))

equilibration = lennard_jones.integrate(
    pos0,
    vel0,
    BOX,
    DT,
    EQUILIBRATION_STEPS,
    t_target=T_TARGET,
    every=EQUILIBRATION_STEPS,
)
run = lennard_jones.integrate(
    equilibration.final_pos,
    equilibration.final_vel,
    BOX,
    DT,
    PRODUCTION_STEPS,
    every=EVERY,
)
```

```python hidden
md(
    rf"""
    ## Simulated system

    | | |
    |---|---|
    | Particles | {N} (fcc lattice of 4³ cells, melted) |
    | Density $\rho^*$ | {DENSITY} |
    | Box side | {BOX:.3f} $\sigma$ |
    | Step $\Delta t$ | {DT} |
    | Equilibration (with $T$ rescaling) | {EQUILIBRATION_STEPS} steps |
    | Production (constant energy) | {PRODUCTION_STEPS} steps |
    """
)
```

## Energy conservation

Velocity Verlet is symplectic. For a smooth Hamiltonian, its error in the total
energy $E = K + U$ stays bounded by $C\,\Delta t^2$ over very long times, with
no systematic drift (Hairer, Lubich and Wanner 2003, theorem 5.1). The truncated
potential has a continuous force but no continuous derivatives at $r_c$, so the
theorem does not apply as stated, and the run checks it. Production has no
thermostat, so $E(t)$ tests that the forces and the integrator agree. Shifting
the force removes the energy jumps when a pair crosses $r_c$.

```python hidden
every_5 = slice(None, None, 5)
t_energy = run.time[every_5]
deviation = (run.total_energy - run.total_energy[0]) / abs(run.total_energy[0])
P.grid(
    P.figure(
        P.line(x=t_energy, y=(run.kinetic_energy / N)[every_5], series="K/N"),
        P.line(x=t_energy, y=(run.potential_energy / N)[every_5], series="U/N"),
        P.line(x=t_energy, y=(run.total_energy / N)[every_5], series="E/N"),
        title="Energy per particle (ε)",
        x={"label": "time t"},
        y={"label": None},
        grid=True,
    ),
    P.figure(
        P.ruleY([0], strokeOpacity=0.4),
        P.line(x=t_energy, y=deviation[every_5], strokeWidth=1),
        title="Relative drift (E(t) − E(0)) / |E(0)|",
        x={"label": "time t"},
        y={"label": None, "tickFormat": ".0e"},
        grid=True,
    ),
)
```

```python hidden
max_deviation = np.max(np.abs(deviation))
md(
    rf"""
    The largest relative deviation from the initial energy is
    **{max_deviation:.1e}** over {len(run.total_energy) - 1} steps. The test
    `tests/test_lennard_jones.py` sets a bound of $5\times10^{{-4}}$ for a
    short run.
    """
)
```

## Temperature

$T = 2K / [3(N-1)]$, with $3(N-1)$ degrees of freedom because the total momentum
is zero. In a microcanonical run $T$ fluctuates around its mean instead of
staying fixed.

```python hidden
P.figure(
    P.ruleY([run.temperature.mean()], strokeDasharray="4 3"),
    P.line(x=t_energy, y=run.temperature[every_5], strokeWidth=1),
    x={"label": "time t"},
    y={"label": "T*"},
    grid=True,
    height=260,
)
```

```python hidden
u_truncated = (
    np.mean(
        [
            lennard_jones.truncated_energy(p, BOX, lennard_jones.CUTOFF)
            for p in run.positions
        ]
    )
    / N
)
tail = lennard_jones.tail_correction(DENSITY)
md(
    rf"""
    Mean temperature: $\langle T^*\rangle$ = **{run.temperature.mean():.3f}**,
    with standard deviation {run.temperature.std():.3f}.

    Verlet (1967, table I) gives a potential energy of $-6.04$ per particle at
    $\rho^* = 0.85$ and $T^* = 0.782$. With the configurations of this run, the
    potential truncated at $r_c = 2.5$ without the shift gives
    $U/N$ = {u_truncated:.3f}. Adding the long-range tail correction ($g = 1$
    beyond $r_c$), {tail:.3f}, gives **{u_truncated + tail:.3f}**.
    """
)
```

## Radial distribution function

$g(r)$ is the local density at distance $r$ from a particle, relative to that of
an ideal gas. It is averaged over the production snapshots and computed up to
$L/2$, where the minimum image stops being unique. The peak near $r \approx
\sigma$ and the following peaks, which damp out towards $g \to 1$, are the shell
structure of a liquid.

```python
r, g = analysis.g_of_r(run.positions[len(run.positions) // 4 :], BOX)
```

```python hidden
P.figure(
    P.ruleY([1], strokeDasharray="1 3"),
    P.line(x=r, y=g),
    x={"label": "r / σ"},
    y={"label": "g(r)"},
    grid=True,
    height=280,
)
```

## Diffusion

The mean squared displacement (MSD) uses the positions unwrapped from the box,
averaged over the particles and over every time origin of the run. At long times
it follows the Einstein relation

$$
\langle |\mathbf r(t) - \mathbf r(0)|^2 \rangle = 6\,D\,t + b,
$$

so $D$ is one sixth of the slope of the linear part. At short times the motion
is ballistic ($\propto t^2$), and the fit leaves that part out.

```python
msd = analysis.mean_squared_displacement(run.positions)
msd_time = run.frame_time[: msd.size]
WINDOW = (1.0, float(msd_time[-1]))
D, intercept = analysis.diffusion_coefficient(msd_time, msd, *WINDOW)
```

```python hidden
P.figure(
    P.rectY(x1=[WINDOW[0]], x2=[WINDOW[1]], y=[msd.max()], fillOpacity=0.08),
    P.line(x=msd_time, y=msd, series="MSD"),
    P.line(
        x=msd_time,
        y=6 * D * msd_time + intercept,
        series=f"fit: D* = {D:.3f}",
        strokeDasharray="6 3",
    ),
    x={"label": "time t"},
    y={"label": "MSD (σ²)"},
    grid=True,
    height=280,
)
```

```python hidden
# The unit of D is sigma * sqrt(epsilon / m), in m^2/s for argon.
SIGMA_ARGON = 3.405e-10
v0 = np.sqrt(119.8 * 1.380649e-23 / (39.948 * 1.66053907e-27))
md(
    rf"""
    Fitting the shaded region
    ($t \in [{WINDOW[0]:.0f}, {WINDOW[1]:.0f}]$) gives $D^*$ = **{D:.3f}** in
    reduced units. For argon ($\sigma$ = 3.405 Å, $\varepsilon/k_B$ = 119.8 K,
    $m$ = 39.948 u) the unit of $D$ is $\sigma\sqrt{{\varepsilon/m}}$ =
    {SIGMA_ARGON * v0:.2e} m²/s, so $D$ = **{D * SIGMA_ARGON * v0:.2e} m²/s**.

    This is one value from one run of {N} particles. Its statistical
    uncertainty is not estimated.
    """
)
```

## Trajectories

The particles that start in the layer $z < L/4$ are projected onto the $xy$
plane, with the positions wrapped into the box. Each keeps the colour of its
initial $x$ coordinate, so the mixing of colours is the diffusion that the MSD
measures.

```python hidden
frames = run.positions[::4] % BOX
layer = frames[0, :, 2] < BOX / 4
P.figure(
    P.rect(x1=[0], x2=[BOX], y1=[0], y2=[BOX], fill="none", stroke="currentColor"),
    P.dot(
        x=frames[:, layer, 0],
        y=frames[:, layer, 1],
        fill=frames[0, layer, 0],
        r=4,
        tip=False,
    ),
    frames=[f"t = {t:.1f}" for t in run.frame_time[::4]],
    fps=20,
    digits=2,
    x={"domain": [0, BOX], "label": "x / σ"},
    y={"domain": [0, BOX], "label": "y / σ"},
    color={"scheme": "viridis"},
    width=420,
    aspectRatio=1,
)
```

## Potassium clusters: second-moment tight binding

A pair potential does not describe metals such as potassium. The bonding energy
of an atom is not the sum of its pairs: it saturates with the number of
neighbours. The second-moment approximation of the tight-binding band captures
this with a square root:

$$
\begin{aligned}
E = \sum_i \Big[\, & A \sum_{j\neq i} e^{-p\,(r_{ij}/r_0 - 1)}\\
& - \sqrt{\textstyle\sum_{j\neq i} \xi^2\, e^{-2q\,(r_{ij}/r_0 - 1)}}\;\Big].
\end{aligned}
$$

The first term is a pair repulsion and the second the band energy. For K the
page uses the parameters of Li, Blaisten-Barojas and Papaconstantopoulos (1998,
table II), fitted to LDA energies of bcc and fcc lattices: $A=1.51$ mRy,
$\xi=19.3$ mRy, $r_0=8.253\,a_0$, $p=10.58$ and $q=1.34$. The regular clusters
of 2, 3 and 4 atoms (dimer, triangle and tetrahedron) give each atom 1, 2 and 3
neighbours, which shows how the energy depends on coordination.

```python
distances = np.linspace(3.3, 6.0, 300)
CLUSTERS = {2: "dimer", 3: "triangle", 4: "tetrahedron"}
cluster_energy = {
    n: np.array(
        [
            tight_binding.energy_per_atom(tight_binding.regular_simplex(n, d))
            for d in distances
        ]
    )
    for n in CLUSTERS
}
```

```python hidden
P.figure(
    P.ruleY([0], strokeDasharray="1 3"),
    *[
        P.line(
            x=distances,
            y=cluster_energy[n],
            series=f"{name} (N = {n}): min {cluster_energy[n].min():.3f} eV",
        )
        for n, name in CLUSTERS.items()
    ],
    x={"label": "neighbour distance (Å)"},
    y={"label": "energy per atom (eV)"},
    grid=True,
    height=300,
)
```

The same velocity Verlet scheme, with analytical forces from the potential,
moves a perturbed K tetrahedron. As with Lennard-Jones, the total energy is the
check: kinetic and potential energy trade places and their sum stays almost
constant. Units are eV, Å and atomic mass. The step is 0.5 in units of 10.18 fs.

```python
rng = np.random.default_rng(4)
pos_k = tight_binding.regular_simplex(4, 4.3) + rng.normal(scale=0.1, size=(4, 3))
vel_k = rng.normal(scale=0.01, size=(4, 3))
vel_k -= vel_k.mean(axis=0)
STEP_K = 0.5
kinetic_k, potential_k = tight_binding.integrate(
    pos_k,
    vel_k,
    dt=STEP_K,
    n_steps=2000,
)
```

```python hidden
t_k = (STEP_K * tight_binding.TIME * np.arange(kinetic_k.size) / 1000)[every_5]
total_k = kinetic_k + potential_k
P.figure(
    P.line(x=t_k, y=kinetic_k[every_5], series="kinetic"),
    P.line(
        x=t_k,
        y=(potential_k - potential_k.mean())[every_5],
        series="potential (minus its mean)",
    ),
    P.line(
        x=t_k, y=(total_k - total_k.mean())[every_5], series="total (minus its mean)"
    ),
    x={"label": "time (ps)"},
    y={"label": "energy (eV)"},
    grid=True,
    height=300,
)
```

```python hidden
md(
    f"""
    Over the 2000 steps the total energy varies by {np.ptp(total_k):.1e} eV
    peak to peak, {np.ptp(total_k) / np.ptp(kinetic_k):.1e} times the variation
    of the kinetic energy.
    """
)
```

## References

- L. Verlet, _Computer "Experiments" on Classical Fluids. I. Thermodynamical
  Properties of Lennard-Jones Molecules_, Phys. Rev. **159**, 98 (1967).
  doi:10.1103/PhysRev.159.98
- Y. Li, E. Blaisten-Barojas and D. A. Papaconstantopoulos, _Structure and
  dynamics of alkali-metal clusters and fission of highly charged clusters_,
  Phys. Rev. B **57**, 15519 (1998). doi:10.1103/PhysRevB.57.15519
- E. Hairer, Ch. Lubich and G. Wanner, _Geometric numerical integration
  illustrated by the Störmer–Verlet method_, Acta Numerica **12**, 399 (2003).
  doi:10.1017/S0962492902000144
