import pickle

import numpy as np
from astropy import constants as const
from astropy import units as u

# Mass and distance from paper
Mbh = 4.297e6 * u.M_sun  # Mass of Sgr A* in solar masses (Msun)
R0 = 8277 * u.pc  # Distance of Sgr A* in parsecs (pc)

# Gravitational constant and speed of light from astropy
G = const.G  # Gravitational constant (m^3 / (kg * s^2))
c = const.c  # Speed of light (m/s)

# Choose unit of length in parsecs
ul_pc = 0.01 * u.pc  # Unit of length in code units (10 milli-pc)

# Unit conversions
ul_m = ul_pc.to(u.m)  # Unit of length in meters
Mbh_kg = Mbh.to(u.kg)  # Mass of Sgr A* in kg

# Calculate unit of time in seconds using Kepler's law T^2 ~ R^3/(GM)
# ut_s = sqrt(ul_m^3 / (G * Mbh_kg))
ut_s = np.sqrt(ul_m**3 / (G * Mbh_kg)).to(u.s)  # Unit of time in seconds
ut_y = ut_s.to(u.year)  # Unit of time in years

# Calculate unit of velocity in km/s
uv_kms = (ul_m / ut_s).to(u.km / u.s)  # Unit of velocity in km/s

# Speed of light in these units (convert c to km/s)
cl = (c.to(u.km / u.s) / uv_kms).value  # Speed of light in code units

# Orbital parameters for S2 star
a_arcsec = 0.12495  # Semi-major axis in arcseconds
e = 0.88441  # Eccentricity

# Convert semi-major axis from arcseconds to parsecs
a_rad = a_arcsec /3600/180*np.pi
a_pc = a_rad * R0  # Semi-major axis in pc

# Convert semi-major axis to code units
a_ul = a_pc / ul_pc  # Semi-major axis in code units

# Calculate pericenter and apocenter distances in code units
rp = a_ul * (1 - e)  # Pericenter distance
ra = a_ul * (1 + e)  # Apocenter distance
per_code = ((2. * np.pi * (a_pc)**1.5 / (G * Mbh)**.5).to(u.s) / ut_s).value
print(per_code)

# Calculate velocity at pericenter and apocenter in code units
# v = sqrt(GM(2/r - 1/a)) in code units with G=M=1
vp = np.sqrt(2 / rp - 1 / a_ul)  # Velocity at pericenter
va = np.sqrt(2 / ra - 1 / a_ul)  # Velocity at apocenter

udef = {"ra": ra, "va": -va, "Mbh": Mbh.value, "c": cl, "per": per_code, "rg": ((G * Mbh / c**2.).to(u.pc) / ul_pc).value}
with open("units.p", "wb") as uu:
    pickle.dump(udef, uu)