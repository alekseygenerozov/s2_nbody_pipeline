import pickle
import shlex
import sys
import time
import glob

import numpy as np
import pandas as pd
import rebound
import reboundx
from bash_command import bash_command as bc


rad_to_arcmin = 180. / np.pi * 60
DEF_TIME = 1.1
DEF_CADENCE = 0.005

class SimOutputOrganizer(object):
    def __init__(self, ndat, npart, output_cadence=DEF_CADENCE):
        self.time = np.zeros((ndat))
        self.pos_all = np.zeros((ndat, npart, 8))
        self.orbs_s2 = np.zeros((ndat, 6))
        self.j_vec_s2_com = np.zeros((ndat, 3))
        self.j_vec_s2_smbh = np.zeros((ndat, 3))
        self.j_mags_smbh = np.zeros(ndat)
        self.e_vec_s2_com = np.zeros((ndat, 3))
        self.e_vec_s2_smbh = np.zeros((ndat, 3))
        self.en = np.zeros(ndat)
        self.en2body = np.zeros(ndat)
        self.a_r = np.zeros(ndat)
        self.e_r = np.zeros(ndat)
        self.e_t = np.zeros(ndat)
        self.we_arcmin_com = np.zeros(ndat)
        self.we_arcmin_smbh = np.zeros(ndat)
        self.incs_corr_arcmin_com = np.zeros(ndat)
        self.incs_corr_arcmin_smbh = np.zeros(ndat)
        self.incs_corr_arcmin_smbh_b = np.zeros(ndat)
        self.output_cadence = output_cadence

def fill_missing_data(file_path, fill_value=np.inf):
    """
    Reads a data file with ragged rows and fills in the missing data.

    Parameters:
    file_path (str): The path to the data file.
    fill_value (str): The value to fill in for missing data (default is an empty string).

    Returns:
    list of list: The processed data with filled-in values.
    """
    data = []

    # Read the file and determine the maximum row length
    with open(file_path, "r") as file:
        for line in file:
            row = shlex.split(line)
            data.append(row)

    # Find the maximum row length
    max_length = max(len(row) for row in data)

    # Fill in missing values
    for row in data:
        row.extend([fill_value] * (max_length - len(row)))

    return data

def get_inc_arcmin_from_js(jc, j0):
    """
    :param jc: Current angular momentum
    :param j0: Initial angular momentum
    :return: Inclinction in arcmin
    """
    tmp = np.dot(jc, j0) / np.linalg.norm(j0) / np.linalg.norm(jc)
    tmp = min(tmp, 1)
    tmp = max(tmp, -1)

    return np.arccos(tmp) * rad_to_arcmin

def get_rel_en_j(sim, out, ii, c):
    """

    :param sim: Rebound simulation
    :return: 1PN energy, j, eccentricity(ies), and sma of particle 1 in the simulation
    The central SMBH is assumed to be particle 0.
    """
    idx = 1
    ps2, vs2 = np.array(sim.particles[idx].xyz), np.array(sim.particles[idx].vxyz)
    psmbh, vsmbh = np.array(sim.particles[0].xyz), np.array(sim.particles[0].vxyz)
    m1 = sim.particles[idx].m
    m2 = sim.particles[0].m
    mbin = m1 + m2
    nu = m1 * m2 / mbin**2.0
    rr = np.linalg.norm(ps2 - psmbh)
    nhat = (ps2 - psmbh) / rr
    vrel = vs2 - vsmbh
    vrel_norm = np.linalg.norm(vrel)

    rel_corr_j = (
        1.0
        + 0.5 * (1.0 - 3.0 * nu) * vrel_norm**2.0 / c**2.0
        + (3.0 + nu) * sim.G * mbin / c**2.0 / rr
    )

    ##Inconsistency with the use of relative velocity
    j1 = np.cross(ps2, vs2) * rel_corr_j
    j1_smbh = np.cross(ps2 - psmbh, vs2 - vsmbh) * rel_corr_j

    ##Include particle mass in energy -- again need to decide whether to use relative velocity in relativistic correction
    en2body = (
        0.5 * vrel_norm**2.0
        - sim.G * mbin / rr
        + (3.0 / 8.0) * (1.0 - 3.0 * nu) * vrel_norm**4.0 / c**2.0
        + sim.G
        * mbin
        / (2.0 * c**2.0 * rr)
        * (
            (3.0 + nu) * vrel_norm**2.0
            + nu * (np.dot(nhat, vrel)) ** 2.0
            + sim.G * mbin / rr
        )
    )

    en_tot = en2body
    if len(sim.particles) > 2:
        diff_stars = np.array([pp.xyz for pp in sim.particles[2:]]) - ps2
        m_stars = np.array([pp.m for pp in sim.particles[2:]])
        diff_stars = np.sum(diff_stars * diff_stars, axis=1) ** 0.5
        en_tot += np.sum(-sim.G * m_stars / diff_stars)

    a_r = (
        -sim.G * mbin / (2.0 * en2body) * (1.0 - 0.5 * (nu - 7.0) * en2body / c**2.0)
    )
    e_r = (
        1.0
        + 2.0
        * en2body
        / (sim.G**2.0 * mbin**2.0)
        * (1.0 + 2.5 * (nu - 3.0) * en2body / c**2.0)
        * (np.linalg.norm(j1_smbh) ** 2.0 + (nu - 6) * sim.G**2.0 * mbin**2.0 / c**2.0)
    ) ** 0.5
    e_t = (
        1.0
        + 2.0
        * en2body
        / (sim.G**2.0 * mbin**2.0)
        * (1.0 + 0.5 * (-7.0 * nu - 17.0) * en2body / c**2.0)
        * (
            np.linalg.norm(j1_smbh) ** 2.0
            + 2.0 * (1.0 - nu) * sim.G**2.0 * mbin**2.0 / c**2.0
        )
    ) ** 0.5

    out.j_vec_s2_com[ii] = j1
    out.j_vec_s2_smbh[ii] = j1_smbh
    out.j_mags_smbh[ii] = np.linalg.norm(j1_smbh)
    out.en2body[ii] = en2body
    out.en[ii] = en_tot
    out.a_r[ii] = a_r
    out.e_r[ii] = e_r
    out.e_t[ii] = e_t
    ##Precession
    out.e_vec_s2_com[ii] = e_vec(ps2, vs2)
    ee = out.e_vec_s2_com[ii]
    out.we_arcmin_com[ii] = np.fmod(np.arctan2(ee[1], ee[0]) + 2. * np.pi, 2. * np.pi) * rad_to_arcmin
    ##More precession
    out.e_vec_s2_smbh[ii] = e_vec(ps2 - psmbh, vs2 - vsmbh)
    ee = out.e_vec_s2_smbh[ii]
    out.we_arcmin_smbh[ii] = np.fmod(np.arctan2(ee[1], ee[0]) + 2. * np.pi, 2. * np.pi) * rad_to_arcmin
    ##Inclination -- angle between j vector and the initial one -- both are measured with respect to
    ##the central black hole.
    j0 = out.j_vec_s2_com[0]
    out.incs_corr_arcmin_com[ii] = get_inc_arcmin_from_js(out.j_vec_s2_com[ii], j0)
    ##Inclination -- angle between j vector and the initial one -- both are measured with respect to
    ##the central black hole.
    j0 = out.j_vec_s2_smbh[0]
    out.incs_corr_arcmin_smbh[ii] = get_inc_arcmin_from_js(out.j_vec_s2_smbh[ii], j0)
    ##Alternate inclination -- j0 use *initial* S2 position and velocity relative to the current SMBH
    ##position and velocity...
    delta_from_curr_smbh = out.pos_all[0, 1] - out.pos_all[ii, 0]
    ##Don't include PN correction here--but should be ok since we just care about direction?
    j0 = np.cross(delta_from_curr_smbh[1:4], delta_from_curr_smbh[4:7])
    out.incs_corr_arcmin_smbh_b[ii] = get_inc_arcmin_from_js(out.j_vec_s2_smbh[ii], j0)

    return j1, j1_smbh, en2body, en_tot, a_r, e_r, e_t


def e_vec(r, v, mu=1):
    j = np.cross(r, v)
    rhat = r / np.linalg.norm(r)

    return np.cross(v, j) / mu - rhat

def extract_diag(sim, out, ii, c):
    tmp = np.array(
        [[sim.t, pp.x, pp.y, pp.z, pp.vx, pp.vy, pp.vz, pp.m] for pp in sim.particles]
    )
    tmp_orbs = sim.calculate_orbits(primary=sim.particles[0])

    out.time[ii] = sim.t
    out.pos_all[ii] = tmp
    out.orbs_s2[ii] = (
        tmp_orbs[0].a,
        tmp_orbs[0].e,
        tmp_orbs[0].inc,
        tmp_orbs[0].omega,
        tmp_orbs[0].Omega,
        tmp_orbs[0].M,
    )

    get_rel_en_j(sim, out, ii, c)

def run_sim_rebound(idx, fixed=False):
    with open("units.p", "rb") as ff:
        udef = pickle.load(ff)
    per1 = udef["per"]
    ##Setting up rebound simulation...
    sim = rebound.Simulation()
    if fixed:
        rebx = reboundx.Extras(sim)
        fixed = rebx.add("fixed_bh")
        fixed.params["Mbh"] = 1.0

    ##Moving to the SMBH frame, and then removing the SMBH
    dat = np.genfromtxt("ic_{0}.tsv".format(idx))
    dat[:, 1:] = dat[:, 1:] - dat[0, 1:]
    for ii, row in enumerate(dat):
        sim.add(
            m=row[0], x=row[1], y=row[2], z=row[3], vx=row[4], vy=row[5], vz=row[6]
        )
    if fixed:
        sim.remove(0)
    else:
        sim.move_to_com()

    ##Iterate over single orbit...
    nper = DEF_TIME
    output_cadence = DEF_CADENCE
    nsteps = int(nper / output_cadence)
    nout_d2 = len(dat)
    out = SimOutputOrganizer(nsteps + 1, nout_d2, output_cadence=output_cadence)
    for ii in range(nsteps + 1):
        sim2 = rebound.Simulation()
        sim2.t = sim.t
        if fixed:
            sim2.add(m=1.0)
        for pp in sim.particles:
            sim2.add(m=pp.m, x=pp.x, y=pp.y, z=pp.z, vx=pp.vx, vy=pp.vy, vz=pp.vz)
        extract_diag(sim2, out, ii, np.inf)
        if ii < nsteps:
            sim.integrate(sim.t + output_cadence * per1, exact_finish_time=True)

    return out

def clean_archain(idx):
    ar_dir = f"pn/ar_out_{idx}"
    arwv_dat_files = glob.glob(ar_dir + "/1*dat")
    arwv_dat_files = np.sort(arwv_dat_files)
    dat_archain_all = np.array([np.genfromtxt(row, skip_footer=1) for row in arwv_dat_files])

    dat_archain_times = np.ones(len(arwv_dat_files)) * np.inf
    for ii, row in enumerate(arwv_dat_files):
        with open(row, "r") as ff:
            dat_archain_times[ii] = float(ff.readlines()[-1].split("=")[-1].strip())

    dat_archain_pos = dat_archain_all[:, :, 1:4]
    dat_archain_vel = dat_archain_all[:, :, 4:]

    return dat_archain_times, dat_archain_pos, dat_archain_vel

def run_sim_archain(idx):
    with open("units.p", "rb") as ff:
        udef = pickle.load(ff)
    per = udef["per"]
    c = udef["c"]
    nper = DEF_TIME
    output_cadence = DEF_CADENCE
    ##IC
    ic = np.genfromtxt(f"ic_{idx}.tsv")
    # print(f"Running archain {time.time()}")
    bc.bash_command(f"./run_archain {idx} {nper * per} {output_cadence * nper * per} {c}")
    ##Parsing archain output
    dat_archain_times, dat_archain_pos, dat_archain_vel = clean_archain(idx)
    ndat = len(dat_archain_pos)
    out = SimOutputOrganizer(ndat, dat_archain_pos.shape[1], output_cadence=output_cadence)
    # print(f"Finished archain {time.time()}")
    for ii in range(0, len(dat_archain_pos)):
        sim = rebound.Simulation()
        sim.t = dat_archain_times[ii]
        for pidx in range(len(ic)):
            # if not np.isinf(dat_archain_pos[ii, pidx, 0]):
            sim.add(
                m=ic[pidx, 0],
                x=dat_archain_pos[ii, pidx, 0],
                y=dat_archain_pos[ii, pidx, 1],
                z=dat_archain_pos[ii, pidx, 2],
                vx=dat_archain_vel[ii, pidx, 0],
                vy=dat_archain_vel[ii, pidx, 1],
                vz=dat_archain_vel[ii, pidx, 2],
            )
        extract_diag(sim, out, ii, c)

    return out

def main():
    idx = int(sys.argv[2])
    sim_flag = int(sys.argv[1])
    if  sim_flag > 0:
        print("Archain!")
        out_dir =  f"pn/ar_out_{idx}"
        out = run_sim_archain(idx)
    elif sim_flag == 0:
        out_dir = f"out_{idx}"
        out = run_sim_rebound(idx, fixed=True)
    else:
        out_dir = f"out_live_{idx}"
        out = run_sim_rebound(idx, fixed=False)

    bc.bash_command(f"mkdir -p {out_dir}")
    np.savez(out_dir + "/dump_{0}.npz".format(sys.argv[2]), j_vec_s2_com=out.j_vec_s2_com, j_vec_s2_smbh=out.j_vec_s2_smbh,\
             e_vec_s2_com=out.e_vec_s2_com, e_vec_s2_smbh=out.e_vec_s2_smbh, pos_all=out.pos_all,\
             orbs_s2=out.orbs_s2, en2body=out.en2body, en=out.en,\
             e_t=out.e_t, e_r=out.e_r, a_r=out.a_r, output_cadence=out.output_cadence)
    ##Naming convention is a bit of a mess-
    cols = ["time", "en2body", "en", "a_r", "e_r", "e_t", "incs_corr_arcmin_com",
            "incs_corr_arcmin_smbh", "incs_corr_arcmin_smbh_b", "we_arcmin_com", "we_arcmin_smbh", "j_mags_smbh"]
    outPD = {cc: getattr(out, cc) for cc in cols}
    outPD = pd.DataFrame(outPD, columns=cols)
    outPD["j_vec_s2_smbh"] = [row for row in out.j_vec_s2_smbh]
    outPD.to_parquet(out_dir + "/post.pq")


if __name__:
    main()