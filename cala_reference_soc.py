import numpy as np
import scipy.io as sio


data = sio.loadmat('data/B0005.mat')
battery = data['B0005']
cycle = battery['cycle'][0, 0]

discharge_index = None
for i in range(cycle.shape[1]):
    if cycle['type'][0, i][0] == 'discharge':
        discharge_index = i
        break

discharge_data = cycle['data'][0, discharge_index]

# 提取各字段，展平成一维数组方便画图
voltage = discharge_data['Voltage_measured'][0, 0].flatten()
current = discharge_data['Current_measured'][0, 0].flatten()
temperature = discharge_data['Temperature_measured'][0, 0].flatten()
time = discharge_data['Time'][0, 0].flatten()
capacity = discharge_data['Capacity'][0, 0].flatten()
active_mask = np.abs(current) > 0.05
time_active = time[active_mask]
current_active = current[active_mask]
voltage_active = voltage[active_mask]
temperature_active = temperature[active_mask]

dt = np.diff(time_active, prepend=time_active[0])
discharged_Ah = np.cumsum(np.abs(current_active)*dt/3600.0)

soc_reference = 1 - discharged_Ah / capacity[0]

print(f"SOC范围:{soc_reference.min()*100:.2f}% ~ {soc_reference.max()*100:.2f}%")

import matplotlib.pyplot as plt
plt.figure(figsize = (8,4))
plt.plot(time_active, soc_reference * 100)
plt.xlabel('Time (s)')
plt.ylabel('Reference SOC (%)')
plt.title('B0005 - Reference SOC (Coulomb Counting)')
plt.tight_layout()
plt.savefig('refernce_soc_check.png',dpi=150)
plt.show()
