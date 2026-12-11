"""Compare torsion and site-resolved hydration observations across two starts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from openmm.app import PDBFile

from analyze_liten_water_nvt import read_run


TOPOLOGY = Path(__file__).resolve().parent / "glycopeptide_baseline" / "system" / "solvated.pdb"


def angle_quantiles(values):
    center = np.rad2deg(np.angle(np.exp(1j*np.deg2rad(values)).mean()))
    return np.quantile(center+(values-center+180) % 360-180, (.05,.5,.95))


def hydration(path, midpoint, oxygens, sites):
    counts = []
    for d in sorted(path.glob("block_*")):
        if ".partial" in d.name:
            continue
        with np.load(d/"positions.npz",allow_pickle=False) as data:
            times = data["time_ps"]
            if times[-1] <= midpoint:
                continue
            x = data["coordinates_nm"][times > midpoint]
            box = data["box_nm"]
            delta = x[:, oxygens, None, :] - x[:, None, sites, :]
            delta -= box*np.rint(delta/box)
            counts.append(np.count_nonzero(np.linalg.norm(delta,axis=-1)<=.35,axis=1))
    return np.concatenate(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trans",type=Path,required=True)
    parser.add_argument("--gauche",type=Path,required=True)
    args = parser.parse_args()
    runs = {"trans":args.trans,"gauche_minus":args.gauche}
    settings = {k:json.loads((p/"settings.json").read_text()) for k,p in runs.items()}
    matching = ("checkpoint","system","bias_taper_width_A","steps","checkpoint_steps","frame_stride_steps",
                "dt_ps","pme_tolerance","temperature_K","thermostat","thermostat_tau_ps")
    if any(settings["trans"][k]!=settings["gauche_minus"][k] for k in matching):
        raise ValueError("The two starting states do not use matching simulation settings")
    topology = PDBFile(str(TOPOLOGY)).topology
    atoms = list(topology.atoms())
    oxygen = [a.index for a in atoms[77:] if a.element.symbol=="O"]
    site_map = {n:next(a.index for a in atoms[:77] if a.name==n and a.residue.name==r)
                for n,r in (("OD1","ASN"),("ND2","ASN"),("O5","NAG"))}
    rows=[]
    for name,root in runs.items():
        cfg = settings[name]
        for model in ("hybrid","charmm"):
            path = root/model
            trace = read_run(path,cfg)
            midpoint = trace["time_ps"][-1]/2
            keep = trace["time_ps"]>midpoint
            res = {"start":name,"model":model,"sample_start_exclusive_ps":midpoint,"sample_end_ps":trace["time_ps"][-1],
                   "sample_frames":sum(keep),"initial_chi1_deg":trace["asn_chi1_deg"][0]}
            for field in ("phi_deg","asn_chi1_deg","asn_chi2_deg"):
                for q,v in zip(("q05","median","q95"),angle_quantiles(trace[field][keep])):
                    res[f"{field}_{q}"]=v
            chi1 = trace["asn_chi1_deg"][keep]
            res["trans_frame_fraction"]=np.mean(np.abs(chi1)>=150)
            res["gauche_minus_frame_fraction"]=np.mean((chi1>=-90)&(chi1<=-35))
            counts=hydration(path,midpoint,oxygen,list(site_map.values()))
            if len(counts)!=keep.sum():
                raise ValueError(f"Hydration observations and snapshots differ in {path}")
            for i,site in enumerate(site_map):
                res[f"{site}_mean_water_O_within_3_5_A"]=counts[:,i].mean()
            rows.append(res)
    target=args.gauche/"analysis"/"starting_states.csv"
    with target.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote trans and gauche− comparison to {target}",flush=True)


if __name__ == "__main__":
    main()
