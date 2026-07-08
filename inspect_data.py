import scipy.io as sio
import matplotlib.pyplot as plt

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

print(f"这次放电循环的总容量 Capacity: {capacity[0]:.4f} Ah")
print(f"放电时长: {time[-1]:.1f} 秒")
print(f"电压范围: {voltage.min():.3f}V ~ {voltage.max():.3f}V")
print(f"电流范围: {current.min():.3f}A ~ {current.max():.3f}A")

# 画图，三个子图：电压、电流、温度
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

axes[0].plot(time, voltage, color='tab:blue')
axes[0].set_ylabel('Voltage (V)')
axes[0].set_title('B0005 - First Discharge Cycle')

axes[1].plot(time, current, color='tab:orange')
axes[1].set_ylabel('Current (A)')

axes[2].plot(time, temperature, color='tab:red')
axes[2].set_ylabel('Temperature (°C)')
axes[2].set_xlabel('Time (s)')

plt.tight_layout()
plt.savefig('first_discharge_check.png', dpi=150)
plt.show()