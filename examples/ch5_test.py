from typing import List

import matplotlib.pyplot as plt
from qcelemental.models.v2 import Molecule
import psi4.driver.constants as const
import scipy
from mrtunneling import proc_Hess
from pfxns import PsiRunner
import mrtunneling
import examples.gek_utils as gu
import numpy as np

T         = 400             # K
hbar      = 1.0
kb        = 3.166811563e-6  # Eh/K (Hartree per Kelvin)
beta      = (kb*T)**-1.0    # 1/Eh
au_to_amu = const.get("electron mass in u")
freq_to_hartree = np.sqrt((5.48579909065 * (10 ** (-4)))) # WTF is this number

def beta_n(ring_polymer: List[Molecule]):
    return beta / (2 * len(ring_polymer))

def bead_masses(bead: Molecule):
    return np.repeat(bead.masses, 3) / au_to_amu

def bead_mass_matrix(bead: Molecule):
    return np.diag(np.sqrt(bead_masses(bead)))

def mass_weighting_matrix(ring_polymer: List[Molecule]):
    return np.diag(np.concatenate([np.diag(bead_mass_matrix(bead)) for bead in ring_polymer]))


def ring_polymer_gradient(ring_polymer: List[Molecule]):
    positions = np.array([bead.geometry.flatten() for bead in ring_polymer])

    masses = np.array([bead_masses(bead) for bead in ring_polymer])

    prefactor = 1.0 / (beta_n(ring_polymer) ** 2 * hbar ** 2)  # ~ N^2

    gradients = np.array([
        runner.gradient(bead).flatten()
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

def spring_subhess(ring_polymer: List[Molecule]) -> np.ndarray:
    d = 3 * len(ring_polymer[0].symbols)
    return np.eye(d) * bead_masses(ring_polymer[0]) / (beta_n(ring_polymer)**2 * hbar**2)

def ring_polymer_hessian(ring_polymer):
    d = 3 * len(ring_polymer[0].symbols)
    n = len(ring_polymer)

    H = np.zeros((n * d, n * d))
    I = spring_subhess(ring_polymer)

    for i, bead in enumerate(ring_polymer):
        s = slice(i * d, (i + 1) * d)

        H[s, s] = runner.hessian(bead)

        if i > 0:
            H[s, s] += I

        if i < n - 1:
            H[s, s] += I

            t = slice((i + 1) * d, (i + 2) * d)

            H[s, t] = -I
            H[t, s] = -I

    return H

def fit_gek(Q, U, G, c_length, sigma_f):
    Q = np.asarray(Q, dtype=float)
    n, D = Q.shape

    energies = np.asarray(U, dtype=float)
    gradients = np.asarray(G, dtype=float).reshape(n, D)

    y = np.concatenate([
        energies,
        gradients.ravel()
    ])

    mu = float(np.mean(energies))

    m = np.concatenate([
        np.full(n, mu),
        np.zeros(n * D)
    ])

    residual = y - m

    C = gu.gek_covariance_matrix(Q, c_length, sigma_f)
    L = np.linalg.cholesky(C)

    z = scipy.linalg.solve_triangular(L, residual, lower=True)
    alpha = scipy.linalg.solve_triangular(L.T, z, lower=False)

    return alpha, L, mu

def predict_hessian(q, Q, c_length, sigma_f, alpha):
    Q = np.asarray(Q)
    q = np.asarray(q).flatten()
    alpha = np.asarray(alpha).flatten()

    n, D = Q.shape

    H = np.zeros((D, D, n * (D + 1)))

    for i in range(n):
        H[:, :, i] = -gu.dd_corr(q, Q[i], c_length)

        H[:, :, n + i*D : n + (i+1)*D] = gu.ddd_corr(
            q, Q[i], c_length
        )

    return sigma_f**2 * H @ alpha

def select_sample_points(Q, U, G, K):
    S = [1, 2, 4, 8, 4, 2, 1]
    q = []
    u = []
    g = []
    for i in range(len(S)):
        T = (K + 3 - i) % len(Q)

        q.extend(Q[T][-S[i]:])
        u.extend(U[T][-S[i]:])
        g.extend(G[T][-S[i]:])

        q.append(Q[T][0])
        u.append(U[T][0])
        g.append(G[T][0])

    return q, u, g


n_beads = 16
delta = 0.1
max_iter = 30
step_limit = 0.01

runner = PsiRunner()

molstr = """
0 2

  C            0.103078193976    -0.009035771321    -0.113423145025 
  H            0.608251306929    -0.959486718791     0.006807658474 
  H            0.775003550476     0.831178743166     0.011418788290 
  H           -0.771449723528     0.069805506653     0.848391957082 
  H           -0.453362774775     0.045146679726    -1.041040456325 
  H           -1.385776755607     0.120943170367     1.524932008844 
"""

ts_mol = Molecule.from_data(molstr)
H = runner.hessian(ts_mol)

# Get frequencies of Hessian (in Hartree)
freqs, nmodes = mrtunneling.proc_Hess(ts_mol, H)

initial_ring_polymer = []
h = runner.hessian(ts_mol)

evals, evecs = proc_Hess(ts_mol, h)
qi = evecs[:,0]

for i in range(n_beads):
    pf = delta * np.cos(np.pi*i/(n_beads-1))
    new_geom = ts_mol.geometry + pf * qi.reshape(*ts_mol.geometry.shape)
    mol_i = ts_mol.model_copy(update={"geometry": new_geom})
    initial_ring_polymer.append(mol_i)

print(initial_ring_polymer)

rms = []

ring_polymers = [[initial_ring_polymer]]
ring_polymer = ring_polymers[-1][-1]

Q = [[] for _ in ring_polymer]
U = [[] for _ in ring_polymer]
G = [[] for _ in ring_polymer]

for o in range(max_iter):

    print(f"iteration: {o}")

    masses = np.array([bead_masses(bead) for bead in ring_polymer])

    prefactor = 1.0 / (beta_n(ring_polymer)**2 * hbar**2) # ~ N^2

    new_pos = []
    new_pots = []
    new_grads = []

    for k in range(len(ring_polymer)):
        q = ring_polymer[k].geometry.flatten()
        u, g = runner.energy_and_gradient(ring_polymer[k])
        Q[k].append(q)
        U[k].append(u)
        G[k].append(g)
        new_grads.append(g.flatten())
        new_pos.append(q)

    gradients = np.array(new_grads)

    positions = np.array(new_pos)

    spring_grad = np.zeros_like(positions)

    spring_grad[0] = positions[0] - positions[1]
    spring_grad[-1] = positions[-1] - positions[-2]

    spring_grad[1:-1] = (
        2 * positions[1:-1]
        - positions[:-2]
        - positions[2:]
    )

    rp_gradient = (gradients + prefactor * masses * spring_grad).flatten()

    rp_n = ring_polymer[0].atom_labels.size * len(ring_polymer)
    grad_norm = np.linalg.norm(rp_gradient) / np.sqrt(rp_n)
    rms.append(grad_norm)

    if grad_norm < 1e-6:
        break

    d = 3 * len(ring_polymer[0].symbols)
    n = len(ring_polymer)

    h = np.zeros((n * d, n * d))
    I = spring_subhess(ring_polymer)

    for k, bead in enumerate(ring_polymer):
        s = slice(k * d, (k + 1) * d)

        #Q_k, U_k, G_k = select_sample_points(Q, U, G, k)

        #alpha, L, mu = fit_gek(Q_k, U_k, G_k, 1, 1)

        #h[s, s] = predict_hessian(bead.geometry.flatten(), Q_k, 1, 1, alpha)

        h[s, s] = runner.hessian(bead)

        if k > 0:
            h[s, s] += I

        if k < n - 1:
            h[s, s] += I

            t = slice((k + 1) * d, (k + 2) * d)

            h[s, t] = -I
            h[t, s] = -I

    evals, evecs = np.linalg.eigh(h)

    F = rp_gradient @ evecs
    if (evals[0]/2.0) < evals[1]:
        alpha = 1.0
        labda = (evals[0] + 2 * evals[1]) / 4.0
    else:
        alpha = (evals[0] - evals[1]) / evals[1]
        labda = (evals[0] + 3 * evals[1]) / 4.0
    print(f"\tlambda = {labda:5.2e}, h_1 = {evals[0]:5.2e}, h_2 = {evals[1]:5.2e}")
    xi = alpha * F / (labda - evals)
    step = xi @ evecs.T

    if np.max(np.abs(step)) > step_limit:
        print("truncating step")
        step *= step_limit / np.max(np.abs(step))

    new_ring_polymer = []

    new_bead_geometries = step.reshape((-1, ring_polymer[0].symbols.size, 3))

    for i in range(len(ring_polymer)):
        new_geometry = ring_polymer[i].geometry + new_bead_geometries[i]
        new_ring_polymer.append(ts_mol.model_copy(
            update={"geometry": new_geometry}
        ))

    print(f"\tRMS Step size       {np.linalg.norm(step) / np.sqrt(rp_n):10.7e}")
    print(f"\tMax Step size       {np.max(np.abs(step)):10.7e}")
    print(f"\tRMS Grad norm       {np.linalg.norm(rp_gradient) / np.sqrt(rp_n): 10.7e}")
    print(f"\tMax Grad Element    {np.max(np.abs(rp_gradient)):10.7e}")

    ring_polymers[-1].append(new_ring_polymer)
    ring_polymer = new_ring_polymer

    print(rms)

plt.plot(rms)
plt.show()