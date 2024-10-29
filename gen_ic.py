import rebound
import numpy as np
import sys
import pickle

from omegaconf import OmegaConf
# import hydra

def setup_ic(udef, mstar, outer):
    print(mstar)
    Mbh = udef["Mbh"]
    sim = rebound.Simulation()
    sim.add(m=1.0)
    sim.add(m=10.0 / Mbh, x=udef["ra"], vy=udef["va"])
    per_s2 = sim.particles[-1].calculate_orbit(primary=sim.particles[0]).P
    sim2 = rebound.Simulation()
    sim2.add(m=1.0)
    sim2.add(m=10.0 / Mbh, x=udef["ra"], vy=udef["va"])
    NN = int(10 * 1000 / mstar)
    rps = np.zeros(NN)
    closest_approaches = np.zeros(NN)
    for ii in range(NN):
        samp_sma = np.random.uniform(0, outer * udef["ra"])
        samp_ecc = np.random.uniform(0, 1) ** .5
        samp_M = np.random.uniform(0, 2. * np.pi)

        sim.add(m=mstar / Mbh, a=samp_sma, e=samp_ecc, inc=np.arccos(np.random.uniform(-1, 1)),
                omega=np.random.uniform(0, 2. * np.pi), Omega=np.random.uniform(0, 2. * np.pi), M=samp_M,
                primary=sim.particles[0])
        part_orb = sim.particles[-1].calculate_orbit(primary=sim.particles[0])
        sim2.add(m=mstar / Mbh, a=samp_sma, e=samp_ecc, M=samp_M + (1.1 * per_s2 / part_orb.P) * 2. * np.pi,
                 primary=sim.particles[0])
        rps[ii] = samp_sma * (1. - samp_ecc)
        closest_approaches[ii] = min(np.linalg.norm(sim.particles[-1].xyz), np.linalg.norm(sim2.particles[-1].xyz))

        if samp_M + (1.1 * per_s2 / part_orb.P) * 2. * np.pi > 2. * np.pi:
            closest_approaches[ii] = rps[ii]

    to_del = np.where(closest_approaches > (2 * 0.94))[0]
    for ii in to_del[::-1]:
        sim.remove(int(ii) + 2)

    return sim

# @hydra.main(config_dir=".", config_name="config")
def main(config):
    with open("units.p", "rb") as ff:
        udef = pickle.load(ff)
    # mstar = float(config.mstar)

    sim = setup_ic(udef, config.ic.mstar, config.ic.outer)
    sim.move_to_com()
    np.savez("ic_{0}.npz".format(config.ic.idx), [[pp.x, pp.y, pp.z, pp.vx, pp.vy, pp.vz, pp.m] for pp in sim.particles])
    np.savetxt("ic_{0}.tsv".format(config.ic.idx),
               [[pp.x, pp.y, pp.z, pp.vx, pp.vy, pp.vz, pp.m] for pp in sim.particles])

if __name__=="__main__":
    config = OmegaConf.load("./params.yaml")
    main(config)