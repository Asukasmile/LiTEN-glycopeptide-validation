"""Quantify numerical changes from moving remaining full-graph evaluation to CUDA."""

import numpy as np
import torch

from evaluate import ROOT, inputs, prediction, prior


def check():
    torch.set_num_threads(1)
    batch=[inputs(domain)[:3] for domain in ("glyco","qcell","spice_peptide")]
    results=[]
    for name,checkpoint in (("pretrained",prior.CHECKPOINTS["pretrained"]),("fdelta",ROOT/"training/epoch_05.pt")):
        model,_=prior.load_checkpoint(checkpoint)
        for domain,records in zip(("glyco","qcell","spice_peptide"),batch):
            model.cpu()
            ec,fc,ac=prediction(model,records,"A",torch.device("cpu"),audit=True)
            model.cuda()
            eg,fg,ag=prediction(model,records,"A",torch.device("cuda"),audit=True)
            de=float(abs(ec-eg).max())
            df=float(abs(np.concatenate(fc)-np.concatenate(fg)).max())
            if not np.array_equal(ac,ag) or de>.02 or df>.02:
                raise ValueError(f"Unexpected CPU–GPU change for {name}/{domain}: {de}, {df}")
            results.append(dict(model=name,domain=domain,max_energy_difference_kcal_mol=de,
                                max_force_difference_kcal_mol_A=df,edges_equal=True))
    prior.save_csv(results,ROOT/"device_parity.csv")


if __name__ == "__main__":
    check()
