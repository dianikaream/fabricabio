from openmm import LangevinMiddleIntegrator, Platform
from openmm.app import Simulation
from openmm.unit import kelvin, picosecond, femtosecond
from openmmtools import testsystems

ts = testsystems.AlanineDipeptideExplicit()
integrator = LangevinMiddleIntegrator(300 * kelvin, 1 / picosecond, 2 * femtosecond)
platform = Platform.getPlatformByName("CUDA")
sim = Simulation(ts.topology, ts.system, integrator, platform)
sim.context.setPositions(ts.positions)
sim.minimizeEnergy()
sim.step(10000)
print("OK:", sim.context.getState(getEnergy=True).getPotentialEnergy())
