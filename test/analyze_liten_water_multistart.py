"""Compare matched explicit-water NVE runs across the saved 20 ns starting structures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIELDS = ("time_fs", "potential_kj_mol", "kinetic_kj_mol", "total_delta_kj_mol", "full_charmm_kj_mol",
          "removed_solute_charmm_kj_mol", "liten_kj_mol", "glycosidic_bond_A", "water_constraint_max_error_nm",
          "phi_deg", "asn_chi1_deg", "asn_chi2_deg")
MODELS = {"charmm": ("CHARMM", "#0072b2"), "hybrid": ("CHARMM + LiTEN-FF", "#c85012")}


def read(path):
    with path.open() as f:
        return {name: np.array(values) for name, values in _columns(csv.DictReader(f)).items()}


def _columns(rows):
    data = {name: [] for name in FIELDS}
    for row in rows:
        for name in FIELDS:
            data[name].append(float(row[name]))
    return data


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unwrap(values):
    return np.rad2deg(np.unwrap(np.deg2rad(values)))


def summarize(name, model, cat, duration):
    time = cat["time_fs"]
    energy = cat["total_delta_kj_mol"]
    bond = cat["glycosidic_bond_A"]
    block = min(250., duration / 2.)
    return {"replica": name, "model": model, "duration_ps": duration/1000,
            "final_delta_kj_mol": energy[-1], "energy_span_kj_mol": np.ptp(energy),
            "slope_kj_mol_ps": np.polyfit(time/1000, energy, 1)[0],
            "last_minus_first_block_mean_kj_mol": energy[time > duration-block].mean()-energy[time <= block].mean(),
            "bond_min_A": bond.min(), "bond_max_A": bond.max(),
            "water_constraint_max_error_nm": cat["water_constraint_max_error_nm"].max(),
            **{f"initial_{k}": cat[k][0] for k in ("phi_deg", "asn_chi1_deg", "asn_chi2_deg")}}


def plot(path, replicas):
    fig, axes = plt.subplots(len(replicas), 3, figsize=(12., 2.8*len(replicas)), layout="constrained", squeeze=False)
    fig.suptitle("Matched 2 ps explicit-water NVE at PME tolerance 10⁻⁶", fontweight="bold")
    for i, (name, models) in enumerate(replicas.items()):
        for model, cat in models.items():
            time = cat["time_fs"] / 1000
            label, color = MODELS[model]
            stride = max(1, (len(time)-1)//2000)
            for j, (field, axis_label) in enumerate((("total_delta_kj_mol", "Total ΔH (kJ/mol)"),
                                                      ("glycosidic_bond_A", "Asn–GlcNAc bond (Å)"),
                                                      ("asn_chi1_deg", "Asn χ₁ (°)"))):
                values = unwrap(cat[field]) if field == "asn_chi1_deg" else cat[field]
                axes[i,j].plot(time[::stride], values[::stride], color=color, label=label, lw=.85)
                axes[i,j].set(title=f"{name.replace('_', ' ')}", xlabel="Time (ps)", ylabel=axis_label)
        axes[i,0].legend(frameon=False, fontsize=7.5)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.run / "jobs.json").read_text())
    dt = meta["dt_fs"]
    steps = meta["steps_per_model"]
    expected = np.arange(steps+1) * dt
    rows, replicas = [], {}
    for job in meta["jobs"]:
        name = job["name"]
        case = args.run / name
        cfg = json.loads((case / "settings.json").read_text())
        if ((cfg["state"], cfg["source_sha256"], cfg["pme_tolerance"], cfg["dt_fs"], cfg["steps"])
                != (job["source"], job["source_sha256"], meta["pme_tolerance"], dt, steps)):
            raise ValueError(f"{name} used different input coordinates, integrator settings or PME tolerance")
        if (cfg["solute_atoms"], cfg["waters"], cfg["solute_constraints"], cfg["water_constraints"],
                cfg["bias_taper_width_A"]) != (77, 600, 0, 1800, .2):
            raise ValueError(f"{name} has unexpected model or constraints")
        audit = json.loads((case / "audit.json").read_text())
        if audit["max_water_force_change_kj_mol_nm"] > 1e-7:
            raise ValueError(f"{name} changed the water interaction at fixed geometry")
        models = {m: read(case / f"{m}_trace.csv") for m in MODELS}
        for model, cat in models.items():
            if not np.allclose(cat["time_fs"], expected, atol=1e-10, rtol=0) or not all(np.isfinite(a).all() for a in cat.values()):
                raise ValueError(f"Incomplete or invalid trace for {name} {model}")
            ep = cat["potential_kj_mol"]
            full, sub, ml, kin = (cat[k] for k in ("full_charmm_kj_mol", "removed_solute_charmm_kj_mol", "liten_kj_mol", "kinetic_kj_mol"))
            if (not np.allclose(ep, full-sub+ml, atol=1e-8, rtol=0)
                    or not np.allclose(ep+kin-ep[0]-kin[0], cat["total_delta_kj_mol"], atol=1e-8, rtol=0)):
                raise ValueError(f"Inconsistent energies for {name} {model}")
            rows.append(summarize(name, model, cat, expected[-1]))
        for key in ("kinetic_kj_mol", "phi_deg", "asn_chi1_deg", "asn_chi2_deg", "glycosidic_bond_A"):
            if models["charmm"][key][0] != models["hybrid"][key][0]:
                raise ValueError(f"{name} models start with different {key}")
        replicas[name] = models
    out = args.run / "analysis"
    out.mkdir(exist_ok=False)
    save(out / "summary.csv", rows)
    plot(out / "multistart_2ps.png", replicas)
    print(f"Validated {len(rows)} trajectories and wrote the matched explicit-water results to {out}", flush=True)


if __name__ == "__main__":
    main()
