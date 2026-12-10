"""MAE 3270 Last HW - torque wrench hand calculations.

Handle modeled as a cantilever of length L, rectangular section
(b = thickness, h = width in the bending direction), tip load F = M/L.
"""
import math

A_CRACK = 0.04          # assumed crack depth (in)
Y_GEOM = 1.12           # edge-crack geometry factor
X_O, X_K, X_S = 2.0, 2.0, 1.5   # required safety factors
DEFL_MIN = 1.0          # required deflection (in)


def analyze(d):
    M, L, h, b, E = d["M"], d["L"], d["h"], d["b"], d["E"]
    I = b * h**3 / 12
    F = M / L
    defl = F * L**3 / (3 * E * I)
    sigma = M * (h / 2) / I
    K = Y_GEOM * sigma * math.sqrt(math.pi * A_CRACK)
    weight = d["rho"] * L * b * h
    return {
        "F": F, "I": I, "defl": defl, "sigma": sigma, "K": K,
        "X_strength": d["su"] / sigma,
        "X_crack": d["KIC"] / K,
        "X_fatigue": d["sfatigue"] / sigma,
        "weight": weight, "cost": weight * d["cost"],
    }


def report(d):
    r = analyze(d)

    def flag(ok):
        return "" if ok else "  (FAILS)"

    print(f"--- {d['name']}: L={d['L']} in, h={d['h']} in, b={d['b']} in ---")
    print(f"load F                 = {r['F']:.2f} lbf")
    print(f"load point deflection  = {r['defl']:.3f} in{flag(r['defl'] >= DEFL_MIN)}")
    print(f"max normal stress      = {r['sigma']/1e3:.2f} ksi")
    print(f"SF strength            = {r['X_strength']:.2f}{flag(r['X_strength'] >= X_O)}")
    print(f"SF crack growth        = {r['X_crack']:.2f}{flag(r['X_crack'] >= X_K)}")
    print(f"SF fatigue             = {r['X_fatigue']:.2f}{flag(r['X_fatigue'] >= X_S)}")
    print(f"weight                 = {r['weight']:.2f} lb")
    print(f"material cost          = ${r['cost']:.2f}\n")
    return r


baseline = dict(name="M42 Steel (baseline)", M=600, L=16, h=0.45, b=0.5,
                E=32e6, su=370e3, KIC=15e3, sfatigue=150e3, rho=0.29, cost=6)

# Property values below are typical handbook numbers for AISI 4340
# quenched & tempered at ~425 C.  REPLACE WITH YOUR GRANTA VALUES.
improved = dict(name="AISI 4340, Q&T 425C", M=600, L=16, h=0.3125, b=0.5625,
                E=29.7e6, su=198e3,      # yield strength (ductile)
                KIC=79.5e3,              # psi sqrt(in)
                sfatigue=100e3,          # 1e5 cycles, R=-1 (conservative)
                rho=0.284, cost=1.0)

if __name__ == "__main__":
    report(baseline)
    report(improved)
