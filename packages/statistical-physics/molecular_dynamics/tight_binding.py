"""Second-moment tight-binding potential for potassium clusters.

The cohesive energy of a cluster of isolated atoms is

    E = sum_i [ A sum_{j != i} exp(-p (r_ij / r0 - 1))
                - sqrt( sum_{j != i} xi^2 exp(-2 q (r_ij / r0 - 1)) ) ]

The first term is a Born-Mayer pair repulsion. The second is the band energy in
the second-moment approximation: the square root makes the bonding of each atom
depend on its coordination, which a pair potential such as Lennard-Jones cannot
describe.

Units: eV, angstrom and atomic mass. The resulting time unit is `TIME`
femtoseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

RYDBERG = 27.21138386 / 2.0  # eV
BOHR = 0.52917721  # angstrom
MASS_K = 39.0983  # u
# sqrt(u * angstrom^2 / eV) in femtoseconds.
TIME = 10.1805


@dataclass(frozen=True)
class TBParameters:
    a: float  # eV, repulsion amplitude
    xi: float  # eV, effective hopping integral
    r0: float  # angstrom, reference distance
    p: float
    q: float


POTASSIUM = TBParameters(
    a=1.51e-3 * RYDBERG,
    xi=19.3e-3 * RYDBERG,
    r0=8.253 * BOHR,
    p=10.58,
    q=1.34,
)


@numba.njit
def energy_and_forces(pos, a, xi, r0, p, q):
    """Total cohesive energy (eV) and forces (eV/angstrom) of a cluster."""
    n = pos.shape[0]
    rho = np.zeros(n)
    repulsion = 0.0
    for i in range(n - 1):
        for j in range(i + 1, n):
            r = np.sqrt(np.sum((pos[i] - pos[j]) ** 2))
            x = r / r0 - 1.0
            repulsion += 2.0 * a * np.exp(-p * x)
            b = xi * xi * np.exp(-2.0 * q * x)
            rho[i] += b
            rho[j] += b
    energy = repulsion - np.sum(np.sqrt(rho))

    f = np.zeros_like(pos)
    for i in range(n - 1):
        for j in range(i + 1, n):
            d = pos[i] - pos[j]
            r = np.sqrt(np.sum(d**2))
            x = r / r0 - 1.0
            d_rep = -2.0 * a * p / r0 * np.exp(-p * x)
            d_band = (
                (0.5 / np.sqrt(rho[i]) + 0.5 / np.sqrt(rho[j]))
                * 2.0
                * q
                / r0
                * xi
                * xi
                * np.exp(-2.0 * q * x)
            )
            force = -(d_rep + d_band) * d / r
            f[i] += force
            f[j] -= force
    return energy, f


def energy_per_atom(pos: np.ndarray, par: TBParameters = POTASSIUM) -> float:
    energy, _ = energy_and_forces(
        np.ascontiguousarray(pos, dtype=np.float64), par.a, par.xi, par.r0, par.p, par.q
    )
    return energy / pos.shape[0]


def regular_simplex(n_atoms: int, distance: float) -> np.ndarray:
    """Dimer, triangle or tetrahedron with side `distance` (n_atoms = 2, 3, 4)."""
    if n_atoms not in (2, 3, 4):
        raise ValueError("only the dimer, the triangle and the tetrahedron are regular")
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, np.sqrt(3) / 2, 0.0],
            [0.5, np.sqrt(3) / 6, np.sqrt(2.0 / 3.0)],
        ]
    )
    return basis[:n_atoms] * distance


def integrate(
    pos: np.ndarray,
    vel: np.ndarray,
    dt: float,
    n_steps: int,
    par: TBParameters = POTASSIUM,
    mass: float = MASS_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Velocity Verlet for a cluster. `dt` is in units of `TIME` fs.

    Returns the kinetic and potential energies (eV) at each step, with step 0
    as the initial state.
    """
    pos = np.array(pos, dtype=np.float64)
    vel = np.array(vel, dtype=np.float64)
    ke = np.empty(n_steps + 1)
    pe = np.empty(n_steps + 1)
    args = (par.a, par.xi, par.r0, par.p, par.q)
    pe[0], f = energy_and_forces(pos, *args)
    ke[0] = 0.5 * mass * np.sum(vel**2)
    for step in range(1, n_steps + 1):
        vel += 0.5 * dt * f / mass
        pos += dt * vel
        pe[step], f = energy_and_forces(pos, *args)
        vel += 0.5 * dt * f / mass
        ke[step] = 0.5 * mass * np.sum(vel**2)
    return ke, pe
