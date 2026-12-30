import numpy as np
import math

from examples import gek_utils
from scipy.linalg import solve_triangular
from qcelemental.models.v2 import Molecule

from mrtunneling import TaskDriver

class GekRunner(TaskDriver):

    def __init__(self, runner: TaskDriver, rvo=1e-5, min_sample=1):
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

    def energy(self, mol: Molecule):
        geometry = np.asarray(mol.geometry, dtype=float)
        q = geometry.flatten()

        if len(self.Q) < self.min_sample:
            u, g = self.runner.energy_and_gradient(mol)
            self._add_observation(q, u, g)
            if len(self.Q) == self.min_sample:
                self._fit_gek()
            return u

        Q = np.asarray(self.Q, dtype=float)

        s2 = gek_utils.predictive_variance(q, Q, self.c_length, self.L, self.sigma_f)

        if 1.96 * math.sqrt(s2) < self.sigma_rvo:
            u_pred = gek_utils.predict_energy(q, Q, self.c_length, self.sigma_f, self.mu, self.alpha)
            return float(u_pred)

        u, g = self.runner.energy_and_gradient(mol)
        self._add_observation(q, u, g)
        self._fit_gek()

        return u


    def gradient(self, mol):
        geometry = np.asarray(mol.geometry, dtype=float)
        q = geometry.flatten()

        if len(self.Q) < self.min_sample:
            u, g = self.runner.energy_and_gradient(mol)
            self._add_observation(q, u, g)
            if len(self.Q) == self.min_sample:
                self._fit_gek()
            return g

        Q = np.asarray(self.Q, dtype=float)

        s2 = gek_utils.predictive_variance(q, Q, self.c_length, self.L, self.sigma_f)

        if 1.96 * math.sqrt(s2) < self.sigma_rvo:
            g_pred = gek_utils.predict_gradient(q, Q, self.c_length, self.sigma_f, self.alpha)
            return g_pred.reshape(geometry.shape)

        u, g = self.runner.energy_and_gradient(mol)
        self._add_observation(q, u, g)
        self._fit_gek()

        return g

    def hessian(self, mol):
        geometry = np.asarray(mol.geometry, dtype=float)
        q = geometry.flatten()

        if len(self.Q) < self.min_sample:
            h = self.runner.hessian(mol)
            return h

        Q = np.asarray(self.Q, dtype=float)

        s2 = gek_utils.predictive_variance(q, Q, self.c_length, self.L, self.sigma_f)

        if 1.96 * math.sqrt(s2) < self.sigma_rvo:
            h_pred = gek_utils.predict_hessian(q, Q, self.c_length, self.sigma_f, self.alpha)
            return h_pred

        raise Exception("shouldn't be possible...")

    def energy_and_gradient(self, mol):
        geometry = np.asarray(mol.geometry, dtype=float)
        q = geometry.flatten()

        if len(self.Q) < self.min_sample:
            u, g = self.runner.energy_and_gradient(mol)
            self._add_observation(q, u, g)
            if len(self.Q) == self.min_sample:
                self._fit_gek()
            return u, g

        Q = np.asarray(self.Q, dtype=float)

        s2 = gek_utils.predictive_variance(q, Q, self.c_length, self.L, self.sigma_f)

        if 1.96 * math.sqrt(s2) < self.sigma_rvo:
            u_pred = gek_utils.predict_energy(q, Q, self.c_length, self.sigma_f, self.mu, self.alpha)

            g_pred = gek_utils.predict_gradient(q, Q, self.c_length, self.sigma_f, self.alpha)

            return float(u_pred), g_pred.reshape(geometry.shape)

        u, g = self.runner.energy_and_gradient(mol)
        self._add_observation(q, u, g)
        self._fit_gek()

        return u, g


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