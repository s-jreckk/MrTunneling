import matplotlib.pyplot as plt
import numpy as np
import psi4

from examples import gek_utils
from examples.gek_driver import GekRunner
from qcelemental.models.v2.molecule import Molecule
from examples.mueller_brown_driver import MuellerBrownRunner

runner = MuellerBrownRunner()
gek_runner = GekRunner(runner)

def e(x) -> float:
    mol = Molecule.from_data(f"H {float(x * psi4.constants.bohr2angstroms)} 0.5 0")
    return runner.energy(mol)

def g(x) -> float:
    mol = Molecule.from_data(f"H {float(x * psi4.constants.bohr2angstroms)} 0.5 0")
    return runner.gradient(mol).reshape(-1)[0]

def f(x: np.ndarray) -> np.ndarray:
    return np.vectorize(e)(x)

def df(x: np.ndarray) -> np.ndarray:
    return np.vectorize(g)(x)

sigma = 1
N = 10
d = 1

sample_x  = np.linspace(-2,1,N).reshape(N, d)
sample_f  = f(sample_x)
sample_df = df(sample_x)
sample_y  = np.concatenate([sample_f, sample_df])


h = np.concatenate([
    np.ones(N),
    np.zeros(N * d)
]).reshape(N*(d+1),1)

c = np.mean(sample_f)
m = c * h

cov_matrix = gek_utils.gek_covariance_matrix(sample_x, c_length=1, sigma_f=sigma)
residual = sample_y - m.reshape(N*(d+1),1)
alpha = np.linalg.solve(cov_matrix, residual)

prediction_x = np.linspace(-2, 1, 100)
prediction_f_array = []
prediction_v_array = []

for i in range(100):
    k_star = gek_utils.gek_prediction_vector(prediction_x[i], sample_x, c_length=1, sigma_f=sigma)
    prediction_f_array.append(c + k_star @ alpha) # Posterior mean

    beta = np.linalg.solve(cov_matrix, k_star)

    variance = sigma ** 2 - k_star @ beta

    prediction_v_array.append(max(0.0, variance))

prediction_f = np.asarray(prediction_f_array)
prediction_v = np.asarray(prediction_v_array)

# Evaluate the original function
x = np.linspace(-2, 1, 1000)
y = f(x)

plt.figure(figsize=(10, 6))

# Original function
plt.plot(x, y, color="black", label="Original function")

# GEK prediction
plt.plot(prediction_x.ravel(), prediction_f.ravel(),
         color="blue", linestyle="--", label="GEK prediction")
std = np.sqrt(prediction_v.ravel())
mean = prediction_f.ravel()

plt.fill_between(
    prediction_x,
    mean - 2 * std,
    mean + 2 * std,
    color="blue",
    alpha=0.15,
    label="GEK ± 2σ"
)

# Sample points
plt.scatter(sample_x.ravel(), sample_f.ravel(),
            color="red", label="Sample points", zorder=5)

plt.xlim(-2, 1)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Gradient-enhanced Kriging")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

numerical_grads = []
analytical_grads = []