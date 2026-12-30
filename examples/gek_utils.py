import numpy as np
from scipy.linalg import solve_triangular
import math

def d(qi: np.ndarray, qj: np.ndarray, c_length: float):
    return math.sqrt(np.square((qi.flatten() - qj.flatten()) / c_length).sum())

def corr(qi: np.ndarray, qj: np.ndarray, c_length: float):
    dij = d(qi, qj, c_length)
    s5 = math.sqrt(5)
    return ((5/3) * dij**2 + s5 * dij + 1) * math.exp(-s5 * dij)

def d_corr(qi: np.ndarray, qj: np.ndarray, c_length: float):
    dij = d(qi, qj, c_length)
    s5 = math.sqrt(5)
    return -(5 / (3 * c_length**2)) * (qi.flatten() - qj.flatten()) * (1 + s5 * dij) * math.exp(-s5 * dij)

def dd_corr(qi: np.ndarray, qj: np.ndarray, c_length: float):
    diff = qi.flatten() - qj.flatten()
    dij = d(qi, qj, c_length)

    s5 = math.sqrt(5)
    D = len(diff)

    return (
        (5 / (3 * c_length**2))
        * math.exp(-s5 * dij)
        * (
            (1 + s5*dij) * np.eye(D)
            - (5 / c_length**2) * np.outer(diff, diff)
        )
    )

def ddd_corr(qi: np.ndarray, qj: np.ndarray, c_length: float):
    diff = qi.flatten() - qj.flatten()
    dij = d(qi, qj, c_length)

    s5 = math.sqrt(5)
    D = len(diff)
    I = np.eye(D)

    if dij == 0:
        return np.zeros((D, D, D))

    term1 = (
        np.einsum("i,jk->ijk", diff, I)
        + np.einsum("j,ik->ijk", diff, I)
        + np.einsum("k,ij->ijk", diff, I)
    )

    term2 = (
        s5 / (c_length**2 * dij)
        * np.einsum("i,j,k->ijk", diff, diff, diff)
    )

    return (
        -25 / (3 * c_length**4)
        * math.exp(-s5 * dij)
        * (term1 - term2)
    )

def gek_covariance_matrix(Q: np.ndarray, c_length: float, sigma_f: float):
    q = np.asarray(Q)
    n, D = q.shape

    if q.ndim != 2:
        raise ValueError("Q must have shape (n, D)")

    if c_length <= 0:
        raise ValueError("c_length must be positive")

    k_ff = np.zeros((n, n))
    k_fg = np.zeros((n, n * D))
    k_gg = np.zeros((n * D, n * D))

    for i in range(n):
        for j in range(n):
            k_ff[i, j] = corr(q[i], q[j], c_length)
            k_fg[i, j*D:(j+1)*D] = -d_corr(q[i], q[j], c_length)
            k_gg[i*D:(i+1)*D, j*D:(j+1)*D] = dd_corr(q[i], q[j], c_length)

    k_gf = k_fg.T

    return sigma_f**2 * np.block([
            [k_ff, k_fg],
            [k_gf, k_gg]
    ]) + np.eye(n*(D+1)) * 1e-12

def gpr_covariance_matrix(Q: np.ndarray, c_length: float, sigma_f: float):
    q = np.asarray(Q)
    n, D = q.shape

    if q.ndim != 2:
        raise ValueError("Q must have shape (n, D)")

    if c_length <= 0:
        raise ValueError("c_length must be positive")

    k_ff = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            k_ff[i, j] = corr(q[i], q[j], c_length)

    return sigma_f**2 * k_ff

def gek_prediction_vector(q, Q, c_length, sigma_f):
    Q = np.asarray(Q)
    q = np.asarray(q)

    n, D = Q.shape

    v = np.zeros(n * (D + 1))

    for i in range(n):
        v[i] = corr(q, Q[i], c_length)
        v[n + i*D : n + (i+1)*D] = -d_corr(q, Q[i], c_length)

    return sigma_f**2 * v

def gpr_prediction_vector(q, Q, c_length, sigma_f):
    Q = np.asarray(Q)
    q = np.asarray(q)

    n, D = Q.shape

    v = np.zeros(n)

    for i in range(n):
        v[i] = corr(q, Q[i], c_length)

    return sigma_f**2 * v

def predictive_variance(q, Q, c_length, L, sigma_f):
    k = gek_prediction_vector(q, Q, c_length=c_length, sigma_f=sigma_f)

    # C = L @ L.T
    v = solve_triangular(L, k, lower=True)

    variance = sigma_f * (1.0 - v @ v)

    return max(0.0, float(variance))

def predict_energy(q, Q, c_length, sigma_f, mu, alpha):
    k = gek_prediction_vector(q, Q, c_length=c_length, sigma_f=sigma_f)
    return mu + k @ alpha

def predict_gradient(q, Q, c_length, sigma_f, alpha):
    Q = np.asarray(Q)
    q = np.asarray(q).flatten()

    n, D = Q.shape

    J = np.zeros((D, n * (D + 1)))

    for i in range(n):
        J[:, i] = d_corr(q, Q[i], c_length)

        J[:, n + i*D : n + (i+1)*D] = dd_corr(
            q, Q[i], c_length
        )

    return sigma_f**2 * J @ alpha

def predict_hessian(q, Q, c_length, sigma_f, alpha):
    Q = np.asarray(Q)
    q = np.asarray(q).flatten()
    alpha = np.asarray(alpha).flatten()

    n, D = Q.shape

    H = np.zeros((D, D, n * (D + 1)))

    for i in range(n):
        H[:, :, i] = -dd_corr(q, Q[i], c_length)

        H[:, :, n + i*D : n + (i+1)*D] = ddd_corr(
            q, Q[i], c_length
        )

    return sigma_f**2 * H @ alpha