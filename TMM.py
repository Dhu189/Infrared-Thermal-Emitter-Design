import numpy as np
from scipy.interpolate import interp1d

lambda_range = np.concatenate([np.arange(3, 5, 0.01),
                               np.arange(5, 8, 0.01),
                               np.arange(8, 14, 0.01),
                               np.arange(14, 25, 0.01)])
h, c, k_B = 6.626e-34, 3e8, 1.38e-23
def I_BB(lambda_um, T=300):
    lambda_m = lambda_um * 1e-6
    exp_term = (h * c) / (lambda_m * k_B * T)
    return 2 * h * c**2 / lambda_m**5 / (np.exp(exp_term) - 1)
materials_data = {
    ' material 1': {'n':[...], 'k':[...], 'lambda':[...]},
    ' material 2': {'n':[...], 'k':[...], 'lambda':[...]}
}
def get_nk(material, wavelength):
    n = interp1d(materials_data[material]['lambda'], materials_data[material]['n'])(wavelength)
    k = interp1d(materials_data[material]['lambda'], materials_data[material]['k'])(wavelength)
    return n + 1j*k
def calc_RT_TMM(materials_list, thickness_nm, wavelengths=lambda_range):
    n_air = 1.0
    R_list, T_list = [], []
    for λ in wavelengths:
        n_list = [n_air] + [get_nk(m, λ) for m in materials_list] + [n_air]
        d_list = [0] + [t*1e-9 for t in thickness_nm] + [0]
        M = np.eye(2, dtype=complex)
        for i in range(len(n_list)-1):
            n_i, n_ip1 = n_list[i], n_list[i+1]
            d_i = d_list[i+1]
            k0 = 2*np.pi/(λ*1e-6)
            delta = k0*n_ip1*d_i
            P = np.array([[np.exp(-1j*delta),0],[0,np.exp(1j*delta)]],dtype=complex)
            r, t = (n_i-n_ip1)/(n_i+n_ip1), 2*n_i/(n_i+n_ip1)
            I_mat = (1/t) * np.array([[1,r],[r,1]], dtype=complex)
            M = M @ I_mat @ P
        r_tot, t_tot = M[1,0]/M[0,0], 1/M[0,0]
        R_list.append(abs(r_tot)**2)
        T_list.append(abs(t_tot)**2 * (n_list[-1].real/n_list[0].real))
    R, T = np.array(R_list), np.array(T_list)
    A = 1 - R - T
    return R, T, A
def weighted_band_avg(A, lambda_range=lambda_range, bands=[(3,5),(5,8),(8,14),(14,25)]):
    band_avg = []
    for start,end in bands:
        mask = (lambda_range>=start) & (lambda_range<=end)
        avg = np.trapz(A[mask]*I_BB(lambda_range[mask]), lambda_range[mask]) / \
              np.trapz(I_BB(lambda_range[mask]), lambda_range[mask])
        band_avg.append(avg)
    return band_avg
