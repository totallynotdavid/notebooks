"""Molecular dynamics of a Lennard-Jones fluid (argon) in reduced units.

Lengths are in units of sigma, energies in epsilon, masses in the atomic mass
and temperature in epsilon / k_B. For argon (Verlet 1967): sigma = 3.405 A,
epsilon / k_B = 119.8 K.

The box is cubic and periodic. Positions are never wrapped into the box: the
minimum-image convention in `forces` accepts any coordinate, and unwrapped
positions give the mean squared displacement directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

CUTOFF = 2.5


@dataclass(frozen=True)
class Trajectory:
    """Result of `integrate`.

    `kinetic_energy` and `potential_energy` are totals (not per particle) and
    hold `n_steps + 1` values: step 0 is the initial state. `positions` keeps a
    snapshot every `every` steps, not wrapped into the box.
    """

    kinetic_energy: np.ndarray
    potential_energy: np.ndarray
    positions: np.ndarray
    final_pos: np.ndarray
    final_vel: np.ndarray
    dt: float
    every: int

    @property
    def total_energy(self) -> np.ndarray:
        return self.kinetic_energy + self.potential_energy

    @property
    def time(self) -> np.ndarray:
        return self.dt * np.arange(self.kinetic_energy.size)

    @property
    def frame_time(self) -> np.ndarray:
        return self.dt * self.every * np.arange(self.positions.shape[0])

    @property
    def temperature(self) -> np.ndarray:
        return temperature(self.kinetic_energy, self.final_pos.shape[0])


def temperature(kinetic_energy, n_particles: int):
    """Instantaneous temperature with 3(N-1) degrees of freedom (zero momentum)."""
    return 2.0 * kinetic_energy / (3.0 * (n_particles - 1))


def fcc_lattice(n_cells: int, density: float) -> tuple[np.ndarray, float]:
    """Face-centred cubic lattice of 4 n_cells^3 atoms.

    Returns the positions and the box side that gives the requested `density`.
    """
    n = 4 * n_cells**3
    box = (n / density) ** (1.0 / 3.0)
    a = box / n_cells
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.stack(np.meshgrid(*[np.arange(n_cells)] * 3, indexing="ij"), -1)
    cells = cells.reshape(-1, 1, 3)
    return ((cells + basis) * a).reshape(-1, 3), box


def maxwell_velocities(
    n_particles: int, target_temperature: float, rng: np.random.Generator
) -> np.ndarray:
    """Gaussian velocities with zero total momentum and the exact temperature."""
    vel = rng.normal(size=(n_particles, 3))
    vel -= vel.mean(axis=0)
    energy = 0.5 * np.sum(vel**2)
    target = 1.5 * (n_particles - 1) * target_temperature
    return vel * np.sqrt(target / energy)


@numba.njit
def forces(pos, box, cutoff):
    """Forces and total potential energy, with the minimum image.

    Uses the truncated and shifted potential so that force and energy vanish at
    `cutoff`; the total energy is then conserved with no jumps at the cutoff.
    """
    n = pos.shape[0]
    f = np.zeros_like(pos)
    inv6_c = 1.0 / cutoff**6
    force_c = 24.0 * inv6_c * (2.0 * inv6_c - 1.0) / cutoff
    pot_c = 4.0 * inv6_c * (inv6_c - 1.0)
    pe = 0.0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            dz = pos[i, 2] - pos[j, 2]
            dx -= box * np.round(dx / box)
            dy -= box * np.round(dy / box)
            dz -= box * np.round(dz / box)
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < cutoff * cutoff:
                r = np.sqrt(r2)
                inv6 = 1.0 / r2**3
                force = 24.0 * inv6 * (2.0 * inv6 - 1.0) / r - force_c
                pe += 4.0 * inv6 * (inv6 - 1.0) - pot_c + (r - cutoff) * force_c
                fx = force * dx / r
                fy = force * dy / r
                fz = force * dz / r
                f[i, 0] += fx
                f[i, 1] += fy
                f[i, 2] += fz
                f[j, 0] -= fx
                f[j, 1] -= fy
                f[j, 2] -= fz
    return f, pe


@numba.njit
def truncated_energy(pos, box, cutoff):
    """Lennard-Jones energy truncated at `cutoff`, not shifted.

    This is the form Verlet (1967) used. It serves to compare with his results,
    not to integrate: it jumps when a pair crosses the cutoff.
    """
    n = pos.shape[0]
    pe = 0.0
    for i in range(n - 1):
        for j in range(i + 1, n):
            r2 = 0.0
            for k in range(3):
                d = pos[i, k] - pos[j, k]
                d -= box * np.round(d / box)
                r2 += d * d
            if r2 < cutoff * cutoff:
                inv6 = 1.0 / r2**3
                pe += 4.0 * inv6 * (inv6 - 1.0)
    return pe


def tail_correction(density: float, cutoff: float = CUTOFF) -> float:
    """Energy per particle of the interactions beyond `cutoff`, with g = 1."""
    return 8.0 * np.pi * density / 3.0 * (1.0 / (3.0 * cutoff**9) - 1.0 / cutoff**3)


@numba.njit
def _integrate(pos, vel, box, dt, n_steps, cutoff, every, t_target, rescale_every):
    n = pos.shape[0]
    pos = pos.copy()
    vel = vel.copy()
    ke = np.empty(n_steps + 1)
    pe = np.empty(n_steps + 1)
    frames = np.empty((n_steps // every + 1, n, 3))
    f, pe[0] = forces(pos, box, cutoff)
    ke[0] = 0.5 * np.sum(vel * vel)
    frames[0] = pos
    for step in range(1, n_steps + 1):
        vel += 0.5 * dt * f
        pos += dt * vel
        f, pe[step] = forces(pos, box, cutoff)
        vel += 0.5 * dt * f
        if t_target > 0.0 and step % rescale_every == 0:
            t_now = 2.0 * 0.5 * np.sum(vel * vel) / (3.0 * (n - 1))
            vel *= np.sqrt(t_target / t_now)
        ke[step] = 0.5 * np.sum(vel * vel)
        if step % every == 0:
            frames[step // every] = pos
    return ke, pe, frames, pos, vel


def integrate(
    pos: np.ndarray,
    vel: np.ndarray,
    box: float,
    dt: float,
    n_steps: int,
    *,
    cutoff: float = CUTOFF,
    every: int = 1,
    t_target: float = 0.0,
    rescale_every: int = 50,
) -> Trajectory:
    """Integrate with velocity Verlet. Does not modify `pos` or `vel`.

    With `t_target > 0` the velocities are rescaled every `rescale_every` steps
    (equilibration). With `t_target = 0` the system is microcanonical and the
    total energy must be conserved.
    """
    if cutoff > box / 2:
        raise ValueError("the cutoff must be less than half the box")
    ke, pe, frames, pos_f, vel_f = _integrate(
        np.ascontiguousarray(pos, dtype=np.float64),
        np.ascontiguousarray(vel, dtype=np.float64),
        float(box),
        float(dt),
        int(n_steps),
        float(cutoff),
        int(every),
        float(t_target),
        int(rescale_every),
    )
    return Trajectory(ke, pe, frames, pos_f, vel_f, dt, every)
