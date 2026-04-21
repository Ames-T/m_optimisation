import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt

pi = math.pi

# Belotti + Wong
C1 = 0.10076
C2 = 0.24460
C3 = 8.08292

def zero_sum_bound(T):
    if T <= 2:
        return 0  # safety guard

    main = (T / (2 * math.pi)) * math.log(T / (2 * math.pi * math.e))
    lower = C1 * math.log(T)
    loglog = C2 * math.log(math.log(T))
    constant = C3

    return main + lower + loglog + constant

def h_func(x, m):
    return m * x**(1 - 1/m)

def G_func(x, h):
    return (x + h)*math.log(x + h)*math.log(math.log(x + h)) + \
           x*math.log(x)*math.log(math.log(x))

def optimal_T_range(x, m):
    T0 = x**(0.25 + 1/(2*m))
    T0 = max(T0, 10)
    return np.logspace(math.log10(T0/5), math.log10(T0*5), 25)

# Cully-Hugill
def K_CH(x):
    lx = math.log(x)
    if lx < 100:
        return 3.5
    elif lx < 1e4:
        return 3.0
    else:
        return 2.6


# Method 1
def method1(x, m):
    h = h_func(x, m)
    best = -1e100

    for logT in np.linspace(2, 20, 60):
        T = math.exp(logT)

        NT = (T/(2*pi))*math.log(T/(2*pi))
        zero_term = (h / math.sqrt(x)) * NT

        G = G_func(x, h)
        trunc = K_CH(x) * G / T

        theta_err = 0.006 * ((x+h)/math.log(x+h) + x/math.log(x))

        val = h - zero_term - trunc - theta_err
        best = max(best, val)

    return best


# Method 2 (RH direct bound)
def method2(x, m):
    h = h_func(x, m)
    C = (1/(8*pi))*(1+math.sqrt(2))
    return h - C * math.sqrt(x) * (math.log(x)**2)


# Method 3
def method3(x, m):
    h = h_func(x, m)
    best = -1e100

    for T in optimal_T_range(x, m):

        zero_term = (h / math.sqrt(x)) * zero_sum_bound(T)
        trunc = K_CH(x) * G_func(x, h) / T
        pp = math.sqrt(x + h) + math.sqrt(x)

        val = (3/4)*h - zero_term - trunc - pp
        best = max(best, val)

    return best


# Method 4
def method4(x, m):
    h = h_func(x, m)
    best = -1e100

    for k in np.linspace(0.5, 3.0, 20):
        Iw = 1/(k+1)
        Vw = k

        for T in optimal_T_range(x, m):

            zero_term = Vw * (h / math.sqrt(x)) * zero_sum_bound(T)
            trunc = Vw * K_CH(x) * G_func(x, h) / T
            pp = math.sqrt(x + h) + math.sqrt(x)

            val = Iw*h - zero_term - trunc - pp
            best = max(best, val)

    return best

stop = 10.0
# M minimising
def find_m(func, x):
    for m in np.linspace(2.01, stop, 500):
        val = func(x, m)
        if np.isfinite(val) and val > 0:
            return m
    return None

# Main
x_vals = np.logspace(5, 30, 25)

results = []

for x in x_vals:
    m1 = find_m(method1, x)
    m2 = find_m(method2, x)
    m3 = find_m(method3, x)
    m4 = find_m(method4, x)

    results.append([x, m1, m2, m3, m4])

df = pd.DataFrame(results, columns=["X", "M1", "M2", "M3", "M4"])

# Outputs
# LaTeX formatting
def fmt_x(x):
    return f"{x:.2e}"

def fmt_m(m):
    if m is None or (isinstance(m, float) and (math.isnan(m) or not math.isfinite(m))):
        return "$ \geq 10$"
    return f"{m:.3f}"

# LaTeX out
print("\\begin{tabular}{rrrrr}")
print("\\toprule")
print("X & M1 & M2 & M3 & M4 \\\\")
print("\\midrule")

for row in results:
    x, m1, m2, m3, m4 = row
    print(f"{fmt_x(x)} & {fmt_m(m1)} & {fmt_m(m2)} & {fmt_m(m3)} & {fmt_m(m4)} \\\\")

print("\\bottomrule")
print("\\end{tabular}")


# Plot
plt.figure()

plt.plot(df["X"], df["M1"], label="Method 1")
plt.plot(df["X"], df["M2"], label="Method 2")
plt.plot(df["X"], df["M3"], label="Method 3")
plt.plot(df["X"], df["M4"], label="Method 4")

plt.xscale("log")
plt.xlabel("x")
plt.ylabel("m(x)")
plt.title("Optimised comparison of Methods 1–4")
plt.legend()

plt.show()