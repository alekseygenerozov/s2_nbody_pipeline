import rebound
import numpy as np
import sys
import pickle

def setup_ic(udef, mstar, outer, ecc_flag):
    Mbh = udef["Mbh"]
    sim = rebound.Simulation()
    sim.add(m=1.0)
    sim.add(m=10.0 / Mbh, x=udef["ra"], vy=udef["va"])
    per_s2 = sim.particles[-1].calculate_orbit(primary=sim.particles[0]).P
    sim2 = rebound.Simulation()
    sim2.add(m=1.0)
    sim2.add(m=10.0 / Mbh, x=udef["ra"], vy=udef["va"])
    NN = int(outer * 1000 / mstar)
    rps = np.zeros(NN)

    closest_approaches = np.zeros(NN)
    ii = 0
    while ii < NN:
        samp_sma = np.random.uniform(20. * udef["rg"], outer * udef["ra"])
        samp_ecc = np.random.uniform(0, 1) ** .5
        if (ecc_flag >= 0) & (ecc_flag < 1):
            samp_ecc = ecc_flag
        elif (ecc_flag >= 1):
            samp_ecc = np.random.uniform(0, 1)
        samp_M = np.random.uniform(0, 2. * np.pi)
        if samp_sma * (1. - samp_ecc) <= 20. * udef["rg"]:
            continue
        breakpoint()

        sim.add(m=mstar / Mbh, a=samp_sma, e=samp_ecc, inc=np.arccos(np.random.uniform(-1, 1)),
                omega=np.random.uniform(0, 2. * np.pi), Omega=np.random.uniform(0, 2. * np.pi), M=samp_M,
                primary=sim.particles[0])
        part_orb = sim.particles[-1].calculate_orbit(primary=sim.particles[0])
        sim2.add(m=mstar / Mbh, a=samp_sma, e=samp_ecc, M=samp_M + (1.1 * per_s2 / part_orb.P) * 2. * np.pi,
                 primary=sim.particles[0])
        # tgws[ii] = gw.gw_inspiral_time(samp_sma * 0.01 * cgs.pc, samp_ecc, mstar * cgs.M_sun, Mbh * cgs.M_sun) / cgs.year
        closest_approaches[ii] = min(np.linalg.norm(sim.particles[-1].xyz), np.linalg.norm(sim2.particles[-1].xyz))
        if samp_M + (1.1 * per_s2 / part_orb.P) * 2. * np.pi > 2. * np.pi:
            closest_approaches[ii] = rps[ii]
        ii += 1

    to_del = np.where(closest_approaches > (2 * udef["ra"]))[0]
    for ii in to_del[::-1]:
        sim.remove(int(ii) + 2)

    return sim

# @hydra.main(config_dir=".", config_name="params")
def main():
    with open("units.p", "rb") as ff:
        udef = pickle.load(ff)
    # mstar = float(config.mstar)

    idx = int(sys.argv[4])
    sim = setup_ic(udef, float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
    sim.move_to_com()
    np.savez("ic_{0}.npz".format(idx), [[pp.m, pp.x, pp.y, pp.z, pp.vx, pp.vy, pp.vz] for pp in sim.particles])
    np.savetxt("ic_{0}.tsv".format(idx),
               [[pp.m, pp.x, pp.y, pp.z, pp.vx, pp.vy, pp.vz] for pp in sim.particles])

if __name__=="__main__":
    # config = OmegaConf.load("./params.yaml")
    main()