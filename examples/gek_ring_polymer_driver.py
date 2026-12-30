from typing import List

import numpy as np
import math

from examples import gek_utils
from scipy.linalg import solve_triangular
from qcelemental.models.v2 import Molecule
import psi4.driver.constants as const

from mrtunneling import TaskDriver

t         = 400.0           # K
hbar      = 1.0
kb        = 3.166811563e-6  # Eh/K (Hartree per Kelvin)
beta      = (kb*t)**-1.0    # 1/Eh
au_to_amu = const.get("electron mass in u")

class GekRunner:

    def __init__(self, runner: TaskDriver, rvo=1e-5, min_sample=10):
        super().__init__()
        self.runner = runner
        self.sigma_rvo = rvo
        self.min_sample = min_sample
        self.c_length = 1
        self.sigma_f = 1
        self.mu = 0
        self.Q = []
        self.U = []
        self.G = []

        self.L = None
        self.alpha = None

    def energy(self, rp: List[Molecule]):
        geometries = np.asarray([(bead.geometry - bead.geometry[0])[1:] for bead in rp])
        q = geometries.flatten()

        if len(self.Q) < self.min_sample:
            u = self.ring_polymer_potential(rp)
            g = self.ring_polymer_gradient(rp)
            self._add_observation(q, u, g)
            if len(self.Q) == self.min_sample:
                self._fit_gek()
            return u

        Q = np.asarray(self.Q, dtype=float)

        s2 = gek_utils.predictive_variance(q, Q, self.c_length, self.L, self.sigma_f)

        if 1.96 * math.sqrt(s2) < self.sigma_rvo:
            u_pred = gek_utils.predict_energy(q, Q, self.c_length, self.sigma_f, self.alpha)
            return u_pred

        u = self.ring_polymer_potential(rp)
        g = self.ring_polymer_gradient(rp)
        self._add_observation(q, u, g)
        self._fit_gek()

        return u

    def ring_polymer_potential(self, ring_polymer: List[Molecule], ref_p=0.0) -> float:
        # Half ring polymer potential
        out = 0.0
        for b, bead in enumerate(ring_polymer): # Sum from 1 to N
            # Bead energy from task driver
            out += self.runner.energy(bead) - ref_p
            if b == 0: # Only count each "spring energy" once between each bead
                continue

            # Spring force terms
            out += np.sum(bead_masses(bead) * (bead.geometry.flatten() - ring_polymer[b-1].geometry.flatten())**2) / 2*(beta_n(ring_polymer)**2)*(hbar**2)

        return out

    def gradient(self, rp: List[Molecule]):
        geometries = np.asarray([(bead.geometry - bead.geometry[0])[1:] for bead in rp])
        q = geometries.flatten()

        if len(self.Q) < self.min_sample:
            u = self.ring_polymer_potential(rp)
            g = self.ring_polymer_gradient(rp)
            self._add_observation(q, u, g)
            if len(self.Q) == self.min_sample:
                self._fit_gek()
            return g

        Q = np.asarray(self.Q, dtype=float)

        s2 = gek_utils.predictive_variance(q, Q, self.c_length, self.L, self.sigma_f)

        if 1.96 * math.sqrt(s2) < self.sigma_rvo:
            g_pred = gek_utils.predict_gradient(q, Q, self.c_length, self.sigma_f, self.alpha)
            return g_pred

        u = self.ring_polymer_potential(rp)
        g = self.ring_polymer_gradient(rp)
        self._add_observation(q, u, g)
        self._fit_gek()

        return g

    def ring_polymer_gradient(self, ring_polymer: List[Molecule]):
        positions = np.array([bead.geometry.flatten() for bead in ring_polymer])

        masses = np.array([bead_masses(bead) for bead in ring_polymer])

        prefactor = 1.0 / (beta_n(ring_polymer) ** 2 * hbar ** 2)  # ~ N^2

        gradients = np.array([
            self.runner.gradient(bead).flatten()
            for bead in ring_polymer
        ])

        spring_grad = np.zeros_like(positions)

        spring_grad[0] = positions[0] - positions[1]
        spring_grad[-1] = positions[-1] - positions[-2]

        spring_grad[1:-1] = (
                2 * positions[1:-1]
                - positions[:-2]
                - positions[2:]
        )

        return (gradients + prefactor * masses * spring_grad).flatten()

    def hessian(self, rp: List[Molecule]):
        geometries = np.asarray([(bead.geometry - bead.geometry[0])[1:] for bead in rp])
        q = geometries.flatten()

        if len(self.Q) < self.min_sample:
            h = self.ring_polymer_hessian(rp)
            return h

        Q = np.asarray(self.Q, dtype=float)

        s2 = gek_utils.predictive_variance(q, Q, self.c_length, self.L, self.sigma_f)

        if 1.96 * math.sqrt(s2) < self.sigma_rvo:
            h_pred = gek_utils.predict_hessian(q, Q, self.c_length, self.sigma_f, self.alpha)
            return h_pred

        raise Exception("shouldn't be possible...")

    def spring_subhess(self, ring_polymer: List[Molecule]) -> np.ndarray:
        d = 3 * len(ring_polymer[0].symbols)
        return np.eye(d) * bead_masses(ring_polymer[0]) / (beta_n(ring_polymer) ** 2 * hbar ** 2)

    def ring_polymer_hessian(self, ring_polymer):
        d = 3 * len(ring_polymer[0].symbols)
        n = len(ring_polymer)

        H = np.zeros((n * d, n * d))
        I = self.spring_subhess(ring_polymer)

        for i, bead in enumerate(ring_polymer):
            s = slice(i * d, (i + 1) * d)

            H[s, s] = self.runner.hessian(bead)

            if i > 0:
                H[s, s] += I

            if i < n - 1:
                H[s, s] += I

                t = slice((i + 1) * d, (i + 2) * d)

                H[s, t] = -I
                H[t, s] = -I

        return H


    def _add_observation(self, q, u, g):
        self.Q.append(np.asarray(q, dtype=float).copy())
        self.U.append(float(u))
        self.G.append(np.asarray(g, dtype=float).flatten().copy())
        self.mu = np.asarray(self.U).mean()

    def _fit_gek(self):
        Q = np.asarray(self.Q, dtype=float)
        n, D = Q.shape

        energies = np.asarray(self.U, dtype=float)
        gradients = np.asarray(self.G, dtype=float).reshape(n, D)

        y = np.concatenate([
            energies,
            gradients.ravel()
        ])

        self.mu = float(np.mean(energies))

        m = np.concatenate([
            np.full(n, self.mu),
            np.zeros(n * D)
        ])

        residual = y - m

        C = gek_utils.gek_covariance_matrix(Q, self.c_length, self.sigma_f)
        self.L = np.linalg.cholesky(C)

        z = solve_triangular(self.L, residual, lower=True)
        self.alpha = solve_triangular(self.L.T, z, lower=False)


def beta_n(ring_polymer: List[Molecule]):
    return beta / len(ring_polymer)

def bead_masses(bead: Molecule):
    return np.repeat(bead.masses, 3) / au_to_amu

def bead_mass_matrix(bead: Molecule):
    return np.diag(np.sqrt(bead_masses(bead)))

def mass_weighting_matrix(ring_polymer: List[Molecule]):
    return np.diag(np.concatenate([np.diag(bead_mass_matrix(bead)) for bead in ring_polymer]))