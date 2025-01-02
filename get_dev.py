import pickle
import sys

import numpy as np
import pandas as pd
from astropy.table import Table

from dev_aux import get_dev, get_sdev

devs_comp = {"s_dev": [], "mean_dev": [], "p90_dev": [], "prec_first_period": []}

##Choosing a particular realization
for ii in range(100):
    try:
        dat = pd.read_parquet(f"{sys.argv[1]}_{ii}/post.pq")
    except FileNotFoundError:
        print("File not found")
        continue

    ##Adding units
    with open("units.p", "rb") as ff:
        udef = pickle.load(ff)
    torb = udef["per"]
    j_vec_s2_smbh = dat["j_vec_s2_smbh"]
    j_vec_s2_smbh = np.vstack(j_vec_s2_smbh)
    ts = dat["time"]
    ts = ts / torb
    ens = dat["en"]
    col = "r"
    l = "--"
    FIRST_ORB_END = np.where(ts >= 1)[0][0]

    series = (dat["incs_corr_arcmin_smbh"], np.sum(j_vec_s2_smbh * j_vec_s2_smbh, axis=1)**.5, dat["e_r"],
                 dat["en"], dat["incs_corr_arcmin_smbh_b"], dat["incs_corr_arcmin_com"])
    tmp_dev = get_dev(series, end_first_orb=FIRST_ORB_END, frac_norm=[False, True, True, True, False, False])
    tmp_sdev = get_sdev(series, end_first_orb=FIRST_ORB_END, frac_norm=[False, True, True, True, False, False])

    devs_comp["prec_first_period"].append((dat["we_arcmin_smbh"][FIRST_ORB_END] - dat["we_arcmin_smbh"][0],
                                           2. * (np.mean(dat["we_arcmin_smbh"][:FIRST_ORB_END + 1]) - dat["we_arcmin_smbh"][0])))

    devs_comp["s_dev"].append(tmp_sdev)
    devs_comp["mean_dev"].append(tmp_dev[0])
    devs_comp["p90_dev"].append(tmp_dev[1])

Table(np.array(devs_comp["mean_dev"]), names=["i", "j", "ecc", "en", "i2", "icom"]).write(sys.argv[1] + "avg.tsv", format="ascii", overwrite=True)
Table(np.array(devs_comp["s_dev"]), names=["i", "j", "ecc", "en", "i2", "icom"]).write(sys.argv[1] + "sdev.tsv", format="ascii", overwrite=True)
Table(np.array(devs_comp["prec_first_period"]), names=["precession 1", "precession 2"]).write(sys.argv[1] + "prec.tsv", format="ascii", overwrite=True)