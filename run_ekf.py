import numpy as np
import matplotlib.pyplot as plt
from ekf_soc import soc_to_ocv,ocv_to_soc,compute_H,compensate_voltage,R0

import scipy.io as sio

data = sio.loadmat('data/B0005.mat')
battery = data['B0005']
cycle = battery['cycle'][0,0]

discharge_index = None
for i in range(cycle.shape[1]):
    if cycle['type'][0,i][0] == 'discharge':
        discharge_index = i
        break

discharge_data = cycle['data'][0,discharge_index]
voltage = discharge_data['Voltage_measured'][0,0].flatten()
current = discharge_data['Current_measured'][0,0].flatten()
time = discharge_data['Time'][0,0].flatten()
capacity = discharge_data['Capacity'][0,0].flatten()[0]

active_mask = np.abs(current) > 0.05
time_active = time[active_mask]
current_active = current[active_mask]
voltage_active = voltage[active_mask]

dt_array = np.diff(time_active, prepend = time_active[0])
discharge_Ah = np.cumsum(np.abs(current_active) * dt_array / 3600.0)
soc_reference = (1 - discharge_Ah / capacity) * 100

soc_est = 100.0
P = 1.0
Q = 0.001
R_noise = 0.0001

soc_ekf_history = []

n_points = len(time_active)
for k in range(n_points):
    dt = dt_array[k]
    I = current_active[k]

    soc_pred = soc_est + (I * dt / 3600.0 / capacity) * 100
    P_pred = P + Q

    v_measured = voltage_active[k]
    ocv_compensated = compensate_voltage(v_measured,I)

    H = compute_H(soc_pred)
    ocv_predicted = soc_to_ocv(soc_pred)

    innovation = ocv_compensated - ocv_predicted

    S = H * P_pred * H + R_noise
    K = P_pred * H / S
    soc_est = soc_pred + K * innovation
    P = (1 - K * H) * P_pred

    soc_ekf_history.append(soc_est)


soc_ekf_history = np.array(soc_ekf_history)

rmse = np.sqrt(np.mean((soc_ekf_history - soc_reference) ** 2))
print(f"EKF估计 vs 参考SOC 的 RSME = {rmse:.3f}%")

plt.figure(figsize=(10,5))
plt.plot(time_active, soc_reference, label='Reference SOC (Coulomb Counting)',linewidth=2)
plt.plot(time_active, soc_ekf_history, label='EKF Estimated SOC',linestyle='--')
plt.xlabel('Time (s)')
plt.ylabel('SOC (%)')
plt.title(f'B0005 - EKF vs Reference SOC (RMSE={rmse:.3f}%)')
plt.legend()
plt.tight_layout()
plt.savefig('ekf_vs_reference.png',dpi=150)
plt.show()
