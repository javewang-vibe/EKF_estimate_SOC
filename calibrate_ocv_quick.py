import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from ekf_soc import soc_to_ocv, ocv_to_soc, compute_H, compensate_voltage

# ----------------------------
# 1. 读取数据（同run_ekf.py）
# ----------------------------
mat = sio.loadmat('data/B0005.mat')
cycles = mat['B0005'][0, 0]['cycle'][0]

discharge_idx = None
for i, c in enumerate(cycles):
    if c['type'][0] == 'discharge':
        discharge_idx = i
        break

d = cycles[discharge_idx]['data'][0, 0]
voltage = d['Voltage_measured'][0]
current = d['Current_measured'][0]
time = d['Time'][0]
capacity = float(d['Capacity'][0, 0])

active_mask = np.abs(current) > 0.05
t_active = time[active_mask]
i_active = current[active_mask]
v_active = voltage[active_mask]

dt_active = np.diff(t_active, prepend=t_active[0])
discharged_Ah = np.cumsum(np.abs(i_active) * dt_active / 3600)
soc_reference = (1 - discharged_Ah / capacity) * 100

# ----------------------------
# 2. 用首尾两点算线性校正 (scale, offset)
# ----------------------------
# 起点：第0个点，真实(补偿后)电压 vs 表里soc=soc_reference[0]时的预测电压
ocv_true_start = compensate_voltage(v_active[0], i_active[0])
ocv_table_start = soc_to_ocv(soc_reference[0])

# 终点：最后一个点
ocv_true_end = compensate_voltage(v_active[-1], i_active[-1])
ocv_table_end = soc_to_ocv(soc_reference[-1])

# 解线性方程: ocv_true = scale * ocv_table + offset
scale = (ocv_true_start - ocv_true_end) / (ocv_table_start - ocv_table_end)
offset = ocv_true_start - scale * ocv_table_start

print(f"首点: 真实OCV={ocv_true_start:.4f}V, 表预测OCV={ocv_table_start:.4f}V (SOC={soc_reference[0]:.1f}%)")
print(f"末点: 真实OCV={ocv_true_end:.4f}V, 表预测OCV={ocv_table_end:.4f}V (SOC={soc_reference[-1]:.1f}%)")
print(f"校正参数: scale={scale:.4f}, offset={offset:.4f}")


def soc_to_ocv_corrected(soc):
    return scale * soc_to_ocv(soc) + offset


def compute_H_corrected(soc_percent, delta=0.01):
    ocv_plus = soc_to_ocv_corrected(soc_percent + delta)
    ocv_minus = soc_to_ocv_corrected(soc_percent - delta)
    return (ocv_plus - ocv_minus) / (2 * delta)


# ----------------------------
# 3. 用校正后的OCV表重新跑EKF
# ----------------------------
n = len(t_active)
soc_est = 100.0
P = 1.0
Q = 0.001
R_noise = 0.0001

soc_est_list = np.zeros(n)
soc_est_list[0] = soc_est

for k in range(1, n):
    dt = t_active[k] - t_active[k - 1]
    I = i_active[k]

    soc_pred = soc_est + (I * dt / 3600 / capacity) * 100
    soc_pred = np.clip(soc_pred, 0, 100)
    P_pred = P + Q

    ocv_compensated = compensate_voltage(v_active[k], I)
    ocv_predicted = soc_to_ocv_corrected(soc_pred)  # 用校正后的表
    H = compute_H_corrected(soc_pred)  # H也要用校正后的表算

    innovation = ocv_compensated - ocv_predicted

    S = H * P_pred * H + R_noise
    K = P_pred * H / S
    soc_est = soc_pred + K * innovation
    soc_est = np.clip(soc_est, 0, 100)
    P = (1 - K * H) * P_pred

    soc_est_list[k] = soc_est

# ----------------------------
# 4. 对比RMSE
# ----------------------------
rmse_corrected = np.sqrt(np.mean((soc_est_list - soc_reference) ** 2))
print(f"\n校正前 RMSE = 9.140 % (之前跑出来的结果)")
print(f"校正后 RMSE = {rmse_corrected:.3f} %")

plt.figure(figsize=(10, 5))
plt.plot(t_active, soc_reference, label='Reference SOC (Coulomb counting)', linewidth=2)
plt.plot(t_active, soc_est_list, label='EKF SOC (OCV table linearly corrected)', linestyle='--')
plt.xlabel('Time (s)')
plt.ylabel('SOC (%)')
plt.title(f'EKF vs Reference SOC (after quick OCV correction) — RMSE={rmse_corrected:.3f}%')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('ekf_result_corrected.png', dpi=150)
plt.show()
