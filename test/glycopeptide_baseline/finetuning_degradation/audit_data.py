"""Audit chemical identities, coordinate duplicates, and reference energies."""

from collections import defaultdict
import hashlib
import json
from itertools import combinations

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdDetermineBonds, rdMolAlign
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from infer import CHECKPOINTS, OUT, QCELL, TEST, UNIT, save_csv, save_json
from qcell_liten_adapter import EV_PER_HARTREE, read_record, scalar


def summary(dataset, metric, values):
    x=np.asarray(values)
    return dict(dataset=dataset,metric=metric,n=x.size,mean=float(x.mean()),
                rms=float(np.sqrt(np.mean(x*x))),**{f"p{p}":float(np.percentile(x,p)) for p in (50,90,95,99)})


def shape_molecule(z, xyz):
    table=Chem.GetPeriodicTable()
    lines=[f"{table.GetElementSymbol(int(k))} {a:.12f} {b:.12f} {c:.12f}" for k,(a,b,c) in zip(z,xyz)]
    return Chem.MolFromXYZBlock(f"{len(lines)}\nQCell\n"+"\n".join(lines)+"\n")


def identities(mol):
    rdDetermineBonds.DetermineBonds(mol,charge=0,embedChiral=True)
    if len(Chem.GetMolFrags(mol))!=1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("Multiple components or nonzero radical count")
    heavy=Chem.RemoveHs(mol)
    if any(label=="?" for _,label in Chem.FindMolChiralCenters(heavy,includeUnassigned=True)):
        raise ValueError("Unassigned stereocentre")
    return heavy,Chem.MolToSmiles(heavy,isomericSmiles=True),Chem.MolToSmiles(heavy,isomericSmiles=False)


def raw_shape_hash(z, xyz):
    return hashlib.sha256(z.astype("<i2").tobytes()+np.rint(xyz*1e7).astype("<i8").tobytes()).hexdigest()


def digest_geometry(z, xyz):
    # Hash distances sorted by element pair. Check rigid alignment separately.
    i,j=np.triu_indices(len(z),1)
    pair=z[i]*128+z[j]
    rev=z[j]*128+z[i]
    ordered=np.minimum(pair,rev)
    d=np.linalg.norm(xyz[i]-xyz[j],axis=1)
    order=np.lexsort((np.rint(d*1e5),ordered))
    q=np.stack((ordered[order],np.rint(d[order]*1e5)),axis=1).astype("<i8")
    return hashlib.sha256(np.sort(z).astype("<i2").tobytes()+q.tobytes()).hexdigest()


def qcell_audit():
    a=json.loads((TEST/"qcell_pair_control/split.json").read_text())
    b=json.loads((TEST/"qcell_pair_relative/split.json").read_text())
    if a!=b:
        raise ValueError("Training split metadata disagree")
    archived_groups=json.loads((TEST/"qcell_molecule_groups.json").read_text())
    keys=[k for part in ("train","val","test") for k in a[part]]
    assert len(keys)==len(set(keys))==13_500
    labels={k:part for part in ("train","val","test") for k in a[part]}
    upstream=TEST.parent.parent/"LiTEN/util/spice_energy.npy"
    # The initial LiTEN source publishes a trusted dictionary of element/charge references.
    source_refs=np.load(upstream,allow_pickle=True).item()
    refs,identity_rows,geometry_groups=[],[],defaultdict(list)
    trans_metrics=[]
    with h5py.File(QCELL,"r") as h5, h5py.File(TEST/"qcell_pair_relative/reference_metadata.h5","r") as frozen:
        qref_raw=h5["metadata/free_atom_energy"][()]
        if qref_raw!=frozen["metadata/free_atom_energy"][()]:
            raise ValueError("QCell metadata changed since training")
        qref={int(k):v for k,v in json.loads(qref_raw).items()}
        for z in (1,6,7,8):
            refs.append(dict(atomic_number=z,qcell_free_atom_eV=qref[z],qcell_free_atom_hartree=qref[z]/EV_PER_HARTREE,
                             spice_neutral_hartree=source_refs[z][0],
                             spice_minus_qcell_neutral_hartree=source_refs[z][0]-qref[z]/EV_PER_HARTREE))
        for part in ("train","val","test"):
            dist, components = [], []
            for index,key in enumerate(a[part]):
                group=h5[key]
                raw=read_record(group)
                z,xyz,force=raw["z"],raw["pos"],raw["dy"]*UNIT
                dist.append(np.linalg.norm(force,axis=1))
                components.append(np.abs(force).ravel())
                arch=a["molecule_id_by_record"][key]
                total=scalar(group,"total_energy")
                formation=scalar(group,"formation_energy")
                qsum=sum(qref[int(v)] for v in z)
                ssum=sum(source_refs[int(v)][0] for v in z)
                row=dict(record_id=key,part=part,n_atoms=len(z),formula_counts=" ".join(
                    f"{i}:{np.count_nonzero(z==i)}" for i in sorted(set(z))),archive_smiles=arch,
                    archive_group_consistent=key in archived_groups[arch],input_charge=raw["charge"],source=raw["source"],
                    total_eV=total,formation_eV=formation,formation_residual_eV=total-qsum-formation,
                    spice_minus_qcell_reference_kcal_mol=(ssum-qsum/EV_PER_HARTREE)*UNIT,
                    raw_xyz_hash=raw_shape_hash(z,xyz),rigid_distance_hash=digest_geometry(z,xyz))
                try:
                    heavy,iso,conn=identities(shape_molecule(z,xyz))
                    row.update(isomeric_smiles=iso,connectivity_smiles=conn,identity_error="",
                               identity_equals_archive=iso==arch)
                    xyz_heavy=heavy.GetConformer().GetPositions()
                    geometry_groups[conn].append((key,part,heavy,np.sort(pdist(xyz_heavy))))
                except (ValueError,RuntimeError) as exc:
                    row.update(isomeric_smiles="",connectivity_smiles="",identity_error=str(exc),identity_equals_archive=False)
                identity_rows.append(row)
                if index%1000==0:
                    print(f"Raw QCell graph audit {part}: {index}/{len(a[part])}",flush=True)
            trans_metrics.extend((summary(f"QCell_{part}","atom_vector_magnitude",np.concatenate(dist)),
                                  summary(f"QCell_{part}","absolute_force_component",np.concatenate(components))))
    frame=pd.DataFrame(identity_rows)
    save_csv(frame,OUT/"qcell_identity_audit.csv")
    save_csv(trans_metrics,OUT/"qcell_reference_force_distribution.csv")
    save_csv(refs,OUT/"data_atomic_reference_energies.csv")
    sample=pd.read_csv(TEST/"asn_bglcna_followup/parallel_conformer_screen/qcell_300_angles_and_predictions.csv")
    joined=sample.merge(frame,on="record_id",validate="one_to_one")
    offsets=[]
    for model in ("pretrained","pair_control","pair_relative"):
        gap=(joined[f"{model}_hartree"]-joined["qcell_hartree"])*UNIT
        rel=joined["spice_minus_qcell_reference_kcal_mol"]
        offsets.append(dict(model=model,n=len(joined),mean_model_minus_qcell_kcal_mol=gap.mean(),
                            centered_mae_kcal_mol=(gap-gap.mean()).abs().mean(),
                            mean_neutral_atomic_table_difference_kcal_mol=rel.mean(),
                            mean_residual_after_naive_table_change_kcal_mol=(gap+rel).mean()))
    save_csv(offsets,OUT/"qcell_reference_offset_diagnostic.csv")
    cross=[]
    for x,y in combinations(("train","val","test"),2):
        left=frame.loc[frame.part==x]
        right=frame.loc[frame.part==y]
        row=dict(left=x,right=y)
        for name in ("isomeric_smiles","connectivity_smiles","raw_xyz_hash","rigid_distance_hash"):
            common=(set(left[name]) & set(right[name]))-{""}
            row.update({f"shared_{name}":len(common),f"right_records_with_shared_{name}":int(right[name].isin(common).sum())})
        cross.append(row)
    save_csv(cross,OUT/"qcell_cross_split_overlap.csv")
    save_json(dict(n_records=len(frame),rdkit_version=rdBase.rdkitVersion,
                   recomputed_graphs=int(frame.identity_error.eq("").sum()),
                   agrees_with_archived_labels=int(frame.identity_equals_archive.sum()),
                   max_abs_formation_relation_eV=float(frame.formation_residual_eV.abs().max()),
                   qcell_archive_source=str(QCELL),spice_reference_source=str(upstream),
                   check="formation = total - sum(QCell isolated atom energies)"),OUT/"qcell_audit_status.json")
    return geometry_groups


def near_duplicates(geometry_groups,threshold=.05):
    # Sorted pair distance difference <= N * RMSD for a rigid proper-rotation
    # match of N heavy atoms. This filters candidates without assuming atom order.
    output=[]
    candidate_count=0
    for count,(conn,items) in enumerate(sorted(geometry_groups.items())):
        if len(items)<2:
            continue
        descriptors=np.stack([r[3] for r in items])
        n=items[0][2].GetNumAtoms()
        pairs=cKDTree(descriptors).query_pairs(n*threshold+1.e-10,output_type="ndarray")
        candidate_count+=len(pairs)
        # The default atom match ignores stereochemistry. A proper rotation
        # still distinguishes the actual 3D geometries of stereoisomers.
        def ordered_graph(mol):
            labels=tuple((a.GetAtomicNum(),a.GetFormalCharge()) for a in mol.GetAtoms())
            bonds=tuple(sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),
                                max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),str(b.GetBondType()))
                               for b in mol.GetBonds()))
            return labels,bonds
        signatures=[ordered_graph(r[2]) for r in items]
        match_cache={}
        for i,j in pairs:
            aid,ap,am,_=items[i]
            bid,bp,bm,_=items[j]
            ar,br=signatures[i],signatures[j]
            automorphisms=match_cache.get((ar,br))
            if automorphisms is None:
                automorphisms=[list(enumerate(m)) for m in bm.GetSubstructMatches(am,uniquify=False,maxMatches=4096)]
                if not automorphisms or len(automorphisms)==4096:
                    raise ValueError(f"Could not enumerate atom mappings for {conn}")
                match_cache[ar,br]=automorphisms
            rmsd=rdMolAlign.GetBestRMS(Chem.Mol(am),bm,map=automorphisms,maxMatches=4096,numThreads=1)
            if rmsd<=threshold:
                output.append(dict(record_a=aid,record_b=bid,split_a=ap,split_b=bp,
                                   cross_split=ap!=bp,heavy_atom_rmsd_A=rmsd,connectivity=conn))
        if count%5==0:
            print(f"Near-duplicate audit: scaffold {count+1}/{len(geometry_groups)}; {len(output)} hits",flush=True)
    cols=["record_a","record_b","split_a","split_b","cross_split","heavy_atom_rmsd_A","connectivity"]
    frame=pd.DataFrame(output,columns=cols)
    save_csv(frame,OUT/"qcell_near_duplicate_pairs.csv")
    save_json(dict(heavy_rmsd_threshold_A=threshold,candidates=candidate_count,n_matches=len(output),
                   n_cross_split=int(frame.cross_split.sum()),n_within_split=int(len(frame)-frame.cross_split.sum()),
                   method="Sorted pair-distance lower bound, exact connectivity match, symmetry-aware heavy RMSD"),
              OUT/"qcell_near_duplicate_status.json")


if __name__=="__main__":
    near_duplicates(qcell_audit())
