import numpy as np
import rebound
import reboundx
import shlex

from bash_command import bash_command as bc

##TO DO: MAKE DATACLASS
class SimOutputOrganizer(object):
    def __init__(self, nsteps, sim):
        self.pos_all = np.zeros((nsteps + 1, len(sim.particles), 8))
        self.orbs_s2 = np.zeros((nsteps + 1, 6))
        self.j_vec_s2 = np.zeros((nsteps + 1, 3))
        self.j_vec_s2_b = np.zeros((nsteps + 1, 3))
        self.e_vec_s2 = np.zeros((nsteps + 1, 3))
        self.e_vec_s2_b = np.zeros((nsteps + 1, 3))
        self.ens = np.zeros((nsteps + 1, 3))
        self.ens_2body = np.zeros((nsteps + 1, 3))
        self.a_r = np.zeros((nsteps + 1, 3))
        self.ecc_r = np.zeros((nsteps + 1, 3))
        self.ecc_t = np.zeros((nsteps + 1, 3))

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
    with open(file_path, 'r') as file:
        for line in file:
            row = shlex.split(line)
            data.append(row)

    # Find the maximum row length
    max_length = max(len(row) for row in data)

    # Fill in missing values
    for row in data:
        row.extend([fill_value] * (max_length - len(row)))

    return data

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
    nu = m1 * m2 / mbin**2.
    rr = np.linalg.norm(ps2 - psmbh)
    nhat = (ps2 - psmbh) / rr
    vrel = vs2 - vsmbh
    vrel_norm = np.linalg.norm(vrel)

    ##Should I use relative velocity here or not??
    rel_corr_j = (1. + 0.5 * (1. - 3. * nu) * vrel_norm**2. / c**2. + (3. + nu) * sim.G * mbin / c**2. / rr)

    ##Inconsistency with the use of relative velocity
    j1 = np.cross(ps2, vs2) * rel_corr_j
    j1_smbh = np.cross(ps2 - psmbh, vs2 - vsmbh) * rel_corr_j

    ##Include particle mass in energy -- again need to decide whether to use relative velocity in relativistic correction
    en_2body = 0.5 * vrel_norm**2. - sim.G * mbin / rr + (3. / 8.) * (1. - 3. * nu) * vrel_norm**4. / c**2. + \
        sim.G * mbin / (2. * c**2. * rr) * ((3. + nu) * vrel_norm**2. + nu * (np.dot(nhat, vrel))**2. + sim.G * mbin / rr)

    en_tot = en_2body
    if len(sim.particles) > 2:
        diff_stars = (np.array([pp.xyz for pp in sim.particles[2:]]) - ps2)
        m_stars = np.array([pp.m for pp in sim.particles[2:]])
        diff_stars = np.sum(diff_stars * diff_stars, axis=1)**.5
        en_tot += np.sum(-sim.G * m_stars / diff_stars)

    a_r = -sim.G * mbin / (2. * en_2body) * (1. - 0.5 * (nu - 7.0) * en_2body / c**2.)
    ecc_r = (1. + 2. * en_2body / (sim.G**2. * mbin**2.) * (1. + 2.5 * (nu - 3.0) * en_2body / c**2.) * (np.linalg.norm(j1_smbh)**2. + (nu - 6) * sim.G**2. * mbin**2. / c**2.))**.5
    ecc_t = (1. + 2. * en_2body / (sim.G**2. * mbin**2.) * (1. + 0.5 * (-7. * nu - 17.0) * en_2body / c**2.) * (np.linalg.norm(j1_smbh)**2. + 2. * (1.0 - nu) * sim.G**2. * mbin**2. / c**2.))**.5

    out.j_vec_s2[ii] = j1
    out.j_vec_s2_b[ii] = j1_smbh
    out.ens_2body[ii] = en_2body
    out.a_r[ii] = a_r
    out.ecc_r[ii] = ecc_r
    out.ecc_t[ii] = ecc_t

    return j1, j1_smbh, en_2body, en_tot, a_r, ecc_r, ecc_t

def e_vec(r, v, mu=1):
    j = np.cross(r, v)
    rhat = r / np.linalg.norm(r)

    return np.cross(v, j) / mu - rhat

##TO DO: Combine this with the next function by moving sim2 within
##run_sim_fixed_smbh. Then just have to use non-relativistic
def extract_diag_fixed_smbh(sim, out, ii):
    sim2 = rebound.Simulation()
    sim2.add(m=1.0)

    s2idx = 0
    tmp = np.array([[sim.t, pp.x, pp.y, pp.z, pp.vx, pp.vy, pp.vz, pp.m] for pp in sim.particles])
    ##Trick to get orbits wo SMBH particle.
    tmp_orbs = sim.calculate_orbits(primary=sim2.particles[0])
    ps2, vs2 = np.array(sim.particles[s2idx].xyz), np.array(sim.particles[s2idx].vxyz)

    out.pos_all[ii] = tmp
    out.orbs_s2[ii] = tmp_orbs[0].a, tmp_orbs[0].e, tmp_orbs[0].inc, tmp_orbs[0].omega, tmp_orbs[0].Omega, tmp_orbs[0].M
    out.e_vec_s2[ii] = e_vec(ps2, vs2, mu=sim.G * sim2.particles[0].m)
    out.e_vec_s2_b[ii] = e_vec(ps2, vs2, mu=sim.G * sim2.particles[0].m)
    out.j_vec_s2[ii] = np.cross(ps2, vs2)
    out.j_vec_s2_b[ii] = np.cross(ps2, vs2)

def extract_diag(sim, out, ii, c):
    s2idx = 1
    tmp = np.array([[sim.t, pp.x, pp.y, pp.z, pp.vx, pp.vy, pp.vz, pp.m] for pp in sim.particles])
    ##Trick to get orbits wo SMBH particle.
    tmp_orbs = sim.calculate_orbits(primary=sim.particles[0])
    ps2, vs2 = np.array(sim.particles[s2idx].xyz), np.array(sim.particles[s2idx].vxyz)
    psmbh, vsmbh = np.array(sim.particles[0].xyz), np.array(sim.particles[0].vxyz)

    out.pos_all[ii] = tmp
    out.orbs_s2[ii] = tmp_orbs[0].a, tmp_orbs[0].e, tmp_orbs[0].inc, tmp_orbs[0].omega, tmp_orbs[0].Omega, tmp_orbs[
        0].M
    out.e_vec_s2[ii] = e_vec(ps2, vs2, mu=sim.G * sim.particles[0].m)
    out.e_vec_s2_b[ii] = e_vec(ps2 - psmbh, vs2 - vsmbh, mu=sim.G * sim.particles[0].m)
    get_rel_en_j(sim, out, ii, c)

def run_sim_fixed_smbh(idx):
    sim = rebound.Simulation()
    rebx = reboundx.Extras(sim)
    fixed = rebx.add("fixed_bh")
    fixed.params["Mbh"] = 1.0

    ##Moving to the SMBH frame, and then removing the SMBH
    dat = np.genfromtxt("ic_{0}.tsv".format(idx))
    dat[:, :-1] = dat[:, :-1] - dat[0, :-1]
    for ii, row in enumerate(dat):
        sim.add(m=row[-1], x=row[0], y=row[1], z=row[2], vx=row[3], vy=row[4], vz=row[5])
    orbs = sim.calculate_orbits(primary=sim.particles[0])
    per1 = orbs[0].P
    sim.remove(0)

    ##Iterate over single orbit...
    output_cadence = 0.005
    nper = 1.1
    nsteps = int(nper / output_cadence)
    out = SimOutputOrganizer(nsteps, sim)

    for ii in range(nsteps + 1):
        if ii < nsteps:
            sim.integrate(sim.t + output_cadence * per1, exact_finish_time=True)
            extract_diag_fixed_smbh(sim, out, ii)

    return out

##TO DO WRITE: GET C FROM UNIT DEFINITION AND PASS IT TO ARCHAIN
def run_sim_archain(idx):
    bc.bash_command(f"./run_archain {idx}")
    ic = np.genfromtxt(f"ic_{idx}.tsv")

    ##TO DO: PUT THIS IN IT OWN FUNCTION...
    ar_dir = f"pn/ar_out_{idx}"
    dat_archain = np.array(fill_missing_data(f"{ar_dir}/xcm.dat")).astype(float)
    dat_archain_pos = dat_archain[:, 1:]
    dat_archain_pos.shape = (len(dat_archain_pos), -1, 3)
    dat_archain_b = np.array(fill_missing_data(f"{ar_dir}/vcm.dat")).astype(float)
    dat_archain_vel = dat_archain_b[:, 1:]
    dat_archain_vel.shape = (len(dat_archain_vel), -1, 3)

    nsteps = len(dat_archain)
    sim = rebound.Simulation()
    out = SimOutputOrganizer(nsteps, sim)
    for ii in range(0, len(dat_archain)):
        for pidx in range(len(ic)):
            if not np.isinf(dat_archain_pos[ii, pidx, 0]):
                sim.add(m=ic[pidx, 0], x=dat_archain_pos[ii, pidx, 0], y=dat_archain_pos[ii, pidx, 1],
                        z=dat_archain_pos[ii, pidx, 2],
                        vx=dat_archain_vel[ii, pidx, 0], vy=dat_archain_vel[ii, pidx, 1], vz=dat_archain_vel[ii, pidx, 2])
        extract_diag(sim, out, ii, c)

    return out

