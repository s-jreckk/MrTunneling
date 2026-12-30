import psi4
from qcelemental.models.v2 import Molecule

from examples.gek_driver import GekRunner
from examples.mueller_brown_driver import MuellerBrownRunner

import numpy as np

runner = MuellerBrownRunner()
gek_runner = GekRunner(runner)

def e_gek(x) -> float:
    mol = Molecule.from_data(f"H {float(x * psi4.constants.bohr2angstroms)} 0.5 0")
    return gek_runner.energy_and_gradient(mol)

def e_analytic(x) -> float:
    mol = Molecule.from_data(f"H {float(x * psi4.constants.bohr2angstroms)} 0.5 0")
    return runner.energy_and_gradient(mol)

N = 5

X = np.linspace(-1, 1, N)
Y_gek = []
Y_analytic = []

for i in range(N):
    Y_gek.append(e_gek(X[i])[1])
    Y_analytic.append(e_analytic(X[i])[1])


Y_gek = np.asarray(Y_gek)
Y_analytic = np.asarray(Y_analytic)

print(Y_analytic)
print(Y_gek)

print(Y_gek - Y_analytic)