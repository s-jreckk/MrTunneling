import psi4

from examples.mueller_brown_driver import MuellerBrownRunner
from qcelemental.models.v2 import Molecule
import mrtunneling

# Define task driver
pRun = MuellerBrownRunner()

r_x = -0.558
r_y =  1.442
r_z =  0

r_mbstring = "H " + str(r_x*psi4.constants.bohr2angstroms) + " " + str(r_y*psi4.constants.bohr2angstroms) + " " + str(r_z*psi4.constants.bohr2angstroms)


r_qcmol = Molecule.from_data(r_mbstring)
r_E = pRun.energy(r_qcmol)
r_G = pRun.gradient(r_qcmol)
r_H = pRun.hessian(r_qcmol)
# Manually set the necessary values of the bead, I probably need a better way to do this
r_bead = mrtunneling.bead.Bead(r_qcmol)
r_bead._V = r_E
r_bead.grad = r_G
r_bead.has_hess = True
r_bead.exact_hess = True
r_bead._hess = r_H

# Transition state optimized geometry, get energy, gradient, and Hessian for rate computation and instanton initialization

x = -0.82200374
y =  0.62431201
z =  0

mbstring = "H " + str(x*psi4.constants.bohr2angstroms) + " " + str(y*psi4.constants.bohr2angstroms) + " " + str(z*psi4.constants.bohr2angstroms)

qcmol = Molecule.from_data(mbstring)
E = pRun.energy(qcmol)
G = pRun.gradient(qcmol)
H = pRun.hessian(qcmol)
# Manually set the necessary values of the bead, I probably need a better way to do this
ts_bead = mrtunneling.bead.Bead(qcmol)
ts_bead._V = E
ts_bead.grad = G
ts_bead.has_hess = True
ts_bead.exact_hess = True
ts_bead._hess = H

# Get frequencies of Hessian (in Hartree)
freqs, nmodes = mrtunneling.proc_Hess(qcmol, H)

# Define plan for optimizing instanton
opt_plan = {
        "step_limit": 0.05,
        "max_iter": 50,
        "grad_rms_convergence": 1e-6,
        "grad_max_convergence": 1e-6,
        "step_rms_convergence": 1e-6,
        "step_max_convergence": 1e-6,
        "hess_every": 0,
        "opt_method": "evf"
        }

# Initiate instanton from transition state geometry
I = mrtunneling.Instanton.initiate_from_TS(400.0, qcmol, H, 16, pRun, delta=0.1)
# Or restart from directory "step_39"
#I = mrtunneling.Instanton.restart("step_39", pRun, temp=400.0)

I.optimize(opt_plan)

# For final iteration, evaluate exact Hessians
I.evaluate_all_beads(der_lvl=2)
# Save for future use
I.save_state("step_39_exact_hess")
# Or read in if you already have it
#I = mrtunneling.Instanton.read_state("step_39_exact_hess")

# Set up "fake" ring polymers for rate (r) and tunneling correction (k) computations
rRP = mrtunneling.fake_ring_polymer.FakeRingPolymer(I, r_bead)
tsRP = mrtunneling.fake_ring_polymer.FakeRingPolymer(I, ts_bead)

# will not run because zero modes do not match
r = mrtunneling.partition_functions.rate(I, rRP)
k = mrtunneling.partition_functions.kappa(I, tsRP)
print(r, k)

