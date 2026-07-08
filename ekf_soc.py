import numpy as np

soc_table = np.array([0,10,20,30,40,50,60,70,80,90,100])
ocv_table = np.array([2.80,3.40,3.55,3.62,3.68,3.72,3.77,3.82,3.90,4.02,4.20])

R0 = 0.05
R1 = 0.02
C1 = 2000
tau = R1 * C1

def soc_to_ocv(soc_percent):
    return np.interp(soc_percent,soc_table,ocv_table)

def ocv_to_soc(ocv_voltage):
    return np.interp(ocv_voltage,ocv_table,soc_table)

def compute_H(soc_percent, delta=0.01):
    ocv_plus = soc_to_ocv(soc_percent +delta)
    ocv_minus = soc_to_ocv(soc_percent - delta)
    H = (ocv_plus - ocv_minus) / (2*delta)
    return H

def compensate_voltage(v_measured,current):
    I_discharge = -current
    ocv_compensated = v_measured + I_discharge * R0
    return ocv_compensated


if __name__ == '__main__':
    test_soc = 50
    ocv = soc_to_ocv(test_soc)
    print(f"SOC={test_soc}% 对应 OCV={ocv:.3f}V")

    back_soc = ocv_to_soc(ocv)
    print(f"反查回去: OCV={ocv:.3f}V 对应 SOC={back_soc:.3f}%")

    H = compute_H(test_soc)
    print(f"SOC={test_soc}% 处的 H (dOCV/dSOC)={H:.5f}")


    test_v = 3.65
    test_i = -2.0
    ocv_comp = compensate_voltage(test_v,test_i)
    print(f"测得电压={test_v}V,电流={test_i}A,补偿后OCV≈{ocv_comp:.3f}V")



