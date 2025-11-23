import math
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Folder Output
outdir = "hasil_analisis_numerik"
os.makedirs(outdir, exist_ok=True)

# --- 1. DEFINISI METODE NUMERIK ---
def left_riemann(f, a, b, n):
    """Menghitung Left Riemann Sum"""
    h = (b - a) / n
    x = a + h * np.arange(0, n)
    return h * np.sum(f(x))

def trapezoidal(f, a, b, n):
    """Menghitung Trapezoidal Rule"""
    h = (b - a) / n
    x = a + h * np.arange(0, n+1)
    y = f(x)
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])

# --- 2. KONFIGURASI DUA KASUS UJI ---
tests = [
    {
        "name": "Kasus 1: sin(x)",
        "f": np.sin,
        "a": 0.0,
        "b": math.pi,
        "I_true": 2.0
    },
    {
        "name": "Kasus 2: sqrt(x)",
        "f": np.sqrt,
        "a": 0.0,
        "b": 1.0,
        "I_true": 2.0/3.0
    }
]

n_list = [8, 16, 32, 64, 128, 256, 512]
results = []

# --- 3. EKSEKUSI SIMULASI ---
for test in tests:
    f = test["f"]; a = test["a"]; b = test["b"]; I_true = test["I_true"]
    name = test["name"]
    
    for n in n_list:
        row = {"function": name, "n": n}
        
        # Hitung Riemann
        val_riemann = left_riemann(f, a, b, n)
        err_riemann = abs(I_true - val_riemann)
        
        # Hitung Trapezoid
        val_trap = trapezoidal(f, a, b, n)
        err_trap = abs(I_true - val_trap)
        
        row.update({
            "Riemann_AbsErr": err_riemann,
            "Trap_AbsErr": err_trap
        })
        results.append(row)

df = pd.DataFrame(results)

# --- 4. HITUNG ORDE KONVERGENSI (p) ---
orders = []
for name, group in df.groupby("function"):
    group = group.sort_values("n").reset_index(drop=True)
    
    # Ambil array error
    err_riemann = group["Riemann_AbsErr"].values
    err_trap = group["Trap_AbsErr"].values
    ns = group["n"].values
    
    # Siapkan list p
    p_riemann = [np.nan] # N=8 tidak ada p
    p_trap = [np.nan]    # N=8 tidak ada p
    
    for i in range(1, len(ns)):
        # Rumus: p = log2(Error_lama / Error_baru)
        if err_riemann[i] > 0:
            pr = math.log(err_riemann[i-1] / err_riemann[i], 2)
        else: pr = np.nan
            
        if err_trap[i] > 0:
            pt = math.log(err_trap[i-1] / err_trap[i], 2)
        else: pt = np.nan
            
        p_riemann.append(pr)
        p_trap.append(pt)
        
    group["p_Riemann"] = p_riemann
    group["p_Trap"] = p_trap
    orders.append(group)

final_df = pd.concat(orders)

# --- 5. CETAK HASIL KE TERMINAL (UNTUK DISALIN KE LAPORAN) ---
print("="*80)
print("DATA UNTUK TABEL LAPORAN (Salin angka ini)")
print("="*80)
for name, group in final_df.groupby("function"):
    print(f"\n--- {name} ---")
    print(f"{'N':<5} | {'Err Riemann':<15} | {'p Riem':<8} | {'Err Trap':<15} | {'p Trap':<8}")
    print("-" * 65)
    for _, row in group.iterrows():
        n_val = int(row['n'])
        er_r = f"{row['Riemann_AbsErr']:.2e}"
        p_r = f"{row['p_Riemann']:.2f}" if not np.isnan(row['p_Riemann']) else "-"
        er_t = f"{row['Trap_AbsErr']:.2e}"
        p_t = f"{row['p_Trap']:.2f}" if not np.isnan(row['p_Trap']) else "-"
        
        print(f"{n_val:<5} | {er_r:<15} | {p_r:<8} | {er_t:<15} | {p_t:<8}")