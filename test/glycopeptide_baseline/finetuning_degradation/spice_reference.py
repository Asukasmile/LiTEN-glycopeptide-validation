"""Select neutral C/H/N/O SPICE reference conformers without a full download."""

import argparse
from collections import OrderedDict
import io
from itertools import product
from pathlib import Path
import time

import h5py
import numpy as np
import requests
from rdkit import Chem

from infer import OUT, UNIT, save_csv, save_json, sha


URL = "https://zenodo.org/records/8222043/files/SPICE-1.1.4.hdf5?download=1"
SIZE = 16_058_156_944
BOHR = 0.529177210903
KJ_PER_KCAL = 4.184
SMALL = OUT / "spice_1_dataset_v1.1_ntc_1000.hdf5"
SMALL2 = OUT / "spice_2_dataset_v1.1_ntc_1000.hdf5"
AMIDE = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")


class HttpHDF(io.RawIOBase):
    """Bounded range reader for the published HDF5 file."""

    page = 1024**2

    def __init__(self):
        self.server = requests.Session()
        self.position = 0
        self.cache = OrderedDict()
        self.network_requests = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, position, origin=0):
        self.position = position + (self.position if origin == 1 else SIZE if origin == 2 else 0)
        return self.position

    def read(self, size=-1):
        size = min(size if size >= 0 else SIZE, SIZE-self.position)
        output = bytearray(size)
        self.readinto(output)
        return bytes(output)

    def readinto(self, output):
        length = min(len(output), SIZE-self.position)
        done = 0
        while done < length:
            start = self.position//self.page*self.page
            offset = self.position-start
            amount = min(length-done,self.page-offset)
            block = self.get(start)
            output[done:done+amount] = block[offset:offset+amount]
            done += amount
            self.position += amount
        return done

    def get(self, start):
        if start in self.cache:
            self.cache.move_to_end(start)
            return self.cache[start]
        if self.network_requests >= 115:
            raise OSError("Reached the bounded HTTP request budget")
        end = min(start+self.page,SIZE)-1
        for retry in range(3):
            self.network_requests += 1
            with self.server.get(URL+f"&offset={start}",
                                 headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                                 timeout=(12,35),stream=True) as response:
                if response.status_code in {429,500,502,503,504} and retry<2:
                    time.sleep(min(35,int(response.headers.get("Retry-After","3"))))
                    continue
                expected = f"bytes {start}-{end}/{SIZE}"
                if response.status_code != 206 or response.headers.get("content-range") != expected:
                    raise OSError(f"Unexpected response for SPICE byte range: {response.status_code} "
                                  f"{response.headers.get('content-range')}")
                block=response.content
            if len(block)!=end-start+1:
                raise OSError("Short ranged SPICE response")
            self.cache[start]=block
            if len(self.cache)>48:
                self.cache.popitem(last=False)
            return block
        raise OSError("SPICE range retries exhausted")


def chemistry(smiles, allow_complexes=False):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0:
        return None
    if not allow_complexes and len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(a.GetAtomicNum() not in (1,6,7,8) for a in mol.GetAtoms()):
        return None
    return len(mol.GetSubstructMatches(AMIDE))


def reference_families(rng):
    # The deposited keys use lowercase residue names. Prioritize neutral
    # neighbors and side chains represented in the glycopeptide.
    priority=("asn-thr","asn-ala","ala-thr","thr-asn","thr-ala","ala-asn","gly-gly","ala-ala")
    residues=("ala","asn","gln","gly","ser","thr","val","leu","ile","pro","tyr","phe","trp")
    candidates=[f"{a}-{b}" for a,b in product(residues,repeat=2) if f"{a}-{b}" not in priority]
    return (*priority,*rng.permutation(candidates))


def collect_remote(limit, rng):
    data, error, requests_made = [], None, 0
    http = HttpHDF()
    try:
        with h5py.File(http,"r") as h5:
            entries=reference_families(rng)
            print(f"Official SPICE peptide names to look up: {len(entries)}",flush=True)
            for name in entries:
                try:
                    g=h5[name]
                except KeyError:
                    continue
                subset=g["subset"].asstr()[0]
                if "dipeptide" not in subset.lower():
                    continue
                smiles=g["smiles"].asstr()[0]
                n_amides=chemistry(smiles)
                if n_amides is None or n_amides<2:
                    continue
                z=g["atomic_numbers"][:].reshape(-1)
                selected=np.sort(rng.choice(len(g["conformations"]),size=min(10,len(g["conformations"]),limit-len(data)),replace=False))
                x=g["conformations"][selected]*BOHR
                f=g["dft_total_gradient"][selected]*(-UNIT/BOHR)
                e=g["formation_energy"][selected].reshape(-1)*UNIT
                for i, xi, fi, ei in zip(selected,x,f,e):
                    if np.isfinite(xi).all() and np.isfinite(fi).all() and np.isfinite(ei):
                        data.append((f"peptide:{name}:{i}",name,"official_dipeptides",n_amides,z,xi,fi,ei,smiles))
                print(f"Official neutral CHNO dipeptides: {len(data)} ({name}, {http.network_requests} HTTP ranges)",flush=True)
                if len(data)>=limit:
                    break
    except (OSError, requests.RequestException, ValueError) as exc:
        error=str(exc)
        print(f"Official ranges ended with {len(data)} records: {error}",flush=True)
    finally:
        requests_made=http.network_requests
        http.server.close()
    return data,error,requests_made


def collect_small(limit, rng, path, source, allow_complexes=False, excluded=()):
    priority, other = [], []
    with h5py.File(path,"r") as h5:
        for name in rng.permutation(list(h5)):
            if name in excluded:
                continue
            g=h5[name]
            smiles=g["smiles"].asstr()[()]
            n_amides=chemistry(smiles,allow_complexes)
            if n_amides is None or not np.allclose(g["total_charge"][:],0):
                continue
            if (g["positions"].attrs["u"],g["dft_total_force"].attrs["u"],g["formation_energy"].attrs["u"]) != (
                    "nanometer","kilojoule_per_mole / nanometer","kilojoule_per_mole"):
                raise ValueError("Unexpected curated SPICE force units")
            batch=priority if n_amides else other
            z=g["atomic_numbers"][:].reshape(-1)
            x=g["positions"][:]*10
            f=g["dft_total_force"][:]/(10*KJ_PER_KCAL)
            e=g["formation_energy"][:].reshape(-1)/KJ_PER_KCAL
            for i,(xi,fi,ei) in enumerate(zip(x,f,e)):
                if np.isfinite(xi).all() and np.isfinite(fi).all() and np.isfinite(ei):
                    batch.append((f"{source}:{name}:{i}",name,source,n_amides,z,xi,fi,ei,smiles))
    return (priority+other)[:limit],len(priority),len(other)


def prepare(target, remote, peptide_only, supplement):
    rng=np.random.default_rng(20261214)
    prefix="spice_peptide" if peptide_only else "spice_supplement" if supplement else "spice"
    manifest=OUT/f"{prefix}_selection.json"
    if manifest.is_file():
        raise FileExistsError(manifest)
    data,error,requests_made=collect_remote(target,rng) if remote or peptide_only else ([],None,0)
    amide_n,other_n=None,None
    if supplement:
        import pandas as pd
        known=set(pd.read_csv(OUT/"spice_selection.csv").molecule.astype(str))
        clipped,amide_n,other_n=collect_small(target,rng,SMALL2,"curated_spice2",True,known)
        data.extend(clipped)
    elif not peptide_only:
        clipped,amide_n,other_n=collect_small(max(0,target-len(data)),rng,SMALL,"curated_1000")
        data.extend(clipped)
    frames, zs, xs, fs = [], [], [], []
    offset=0
    for name,molecule,source,amides,z,x,f,e,smiles in data:
        if len(z)!=len(x) or x.shape!=f.shape or not np.isin(z,[1,6,7,8]).all():
            raise ValueError(f"Mismatched SPICE atom data {name}")
        frames.append(dict(record_id=name,molecule=molecule,source=source,amide_count=amides,smiles=smiles,
                           n_atoms=len(z),offset=offset,reference_energy_kcal_mol=e))
        zs.append(z)
        xs.append(x)
        fs.append(f)
        offset+=len(z)
    if not frames:
        raise ValueError("No eligible SPICE samples")
    save_csv(frames,OUT/f"{prefix}_selection.csv")
    with (OUT/f"{prefix}_selection.pending").open("wb") as f:
        np.savez(f,z=np.concatenate(zs),pos=np.concatenate(xs),force=np.concatenate(fs))
    (OUT/f"{prefix}_selection.pending").replace(OUT/f"{prefix}_selection.npz")
    save_json(dict(seed=20261214,target=target,n_records=len(frames),
                   n_official_dipeptides=sum(r["source"]=="official_dipeptides" for r in frames),
                   n_curated=sum(r["source"].startswith("curated") for r in frames),n_amide_available_curated=amide_n,
                   n_non_amide_available_curated=other_n,official_dataset=URL,
                   curated_dataset="https://zenodo.org/records/15421048" if supplement else "https://zenodo.org/records/15461060",
                   official_range_error=error,official_http_requests=requests_made,
                   pretraining_overlap="unknown",label="SPICE retention benchmark",
                   sample_SHA256=sha(OUT/f"{prefix}_selection.npz")),manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",type=int,default=800)
    parser.add_argument("--official-range",action="store_true")
    parser.add_argument("--peptide-only",action="store_true")
    parser.add_argument("--supplement",action="store_true")
    args=parser.parse_args()
    prepare(args.target,args.official_range,args.peptide_only,args.supplement)
