"""Build Ac-Asn(βGlcNAc)-Ala-Thr-NHMe in CHARMM TIP3P using native CHARMM files."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from openmm import NonbondedForce, XmlSerializer, unit
from openmm.app import CharmmParameterSet, CharmmPsfFile, HBonds, Modeller, NoCutoff, PDBFile, PME
from openmm.app.internal.charmm._charmmfile import CharmmStreamFile
from psfgen import PsfGen
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms, rdMolDescriptors


SMILES = ("CC(=O)N[C@@H](CC(=O)N[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1NC(C)=O)"
          "C(=O)N[C@@H](C)C(=O)N[C@@H]([C@H](O)C)C(=O)NC")
PARAMETERS = ("top_all36_prot.rtf", "par_all36m_prot.prm", "top_all36_carb.rtf", "par_all36_carb.prm",
              "stream/carb/toppar_all36_carb_glycopeptide.str", "toppar_water_ions.str")


def extract_rtf(source, output):
    stream = CharmmStreamFile(str(source))
    title, lines = stream.next_section()
    while title is not None:
        if title.lower().split()[1] == "rtf":
            output.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
            return
        title, lines = stream.next_section()
    raise ValueError(f"No topology section in {source}")


def psfgen_rtf(source, output):
    lines = source.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        fields = line.split("!", 1)[0].split()
        if fields and fields[0].upper().startswith("AUTO") and "PATCH" in [f.upper() for f in fields]:
            lines[i] = " ".join(f for f in fields if f.upper() != "PATCH")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def atom_indices(topology):
    residues = list(topology.residues())
    if [r.name for r in residues[:4]] != ["ASN", "ALA", "THR", "BGLCNA"]:
        raise ValueError(f"Unexpected solute residues: {[r.name for r in residues[:4]]}")
    asn = {atom.name: atom.index for atom in residues[0].atoms()}
    glcnac = {atom.name: atom.index for atom in residues[3].atoms()}
    phi = [glcnac["O5"], glcnac["C1"], asn["ND2"], asn["CG"]]
    psi = [glcnac["C1"], asn["ND2"], asn["CG"], asn["CB"]]
    bonds = {frozenset((a.index, b.index)) for a, b in topology.bonds()}
    for torsion in (phi, psi):
        if any(frozenset(pair) not in bonds for pair in zip(torsion, torsion[1:])):
            raise ValueError("Asn–GlcNAc linkage or torsion atom order is inconsistent")
    ring = [glcnac[name] for name in ("O5", "C1", "C2", "C3", "C4", "C5")]
    return phi, psi, ring


def seed_coordinates(topology, phi, psi, seed):
    molecular_graph = Chem.RWMol()
    for atom in topology.atoms():
        molecular_graph.AddAtom(Chem.Atom(atom.element.atomic_number))
    for a, b in topology.bonds():
        molecular_graph.AddBond(a.index, b.index, Chem.BondType.SINGLE)
    graph = molecular_graph.GetMol()
    graph.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(graph)
    molecule = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    query_settings = Chem.AdjustQueryParameters()
    query_settings.makeBondsGeneric = True
    query = Chem.AdjustQueryProperties(molecule, query_settings)
    mapping = graph.GetSubstructMatch(query)
    if len(mapping) != graph.GetNumAtoms() or len(mapping) != molecule.GetNumAtoms():
        raise ValueError("The chemically defined glycopeptide and the patched CHARMM topology differ")
    mapped_bonds = {frozenset((mapping[b.GetBeginAtomIdx()], mapping[b.GetEndAtomIdx()]))
                    for b in molecule.GetBonds()}
    native_bonds = {frozenset((a.index, b.index)) for a, b in topology.bonds()}
    if mapped_bonds != native_bonds:
        raise ValueError("The atom mapping did not preserve every solute bond")
    inverse = np.argsort(mapping)
    phi_rdkit = [int(inverse[i]) for i in phi]
    psi_rdkit = [int(inverse[i]) for i in psi]
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 2
    conformers = list(AllChem.EmbedMultipleConfs(molecule, numConfs=16, params=params))
    if not conformers:
        raise RuntimeError("RDKit did not generate a glycopeptide conformer")
    mmff = AllChem.MMFFGetMoleculeProperties(molecule)
    if mmff is None:
        raise RuntimeError("MMFF parameters are missing for the starting structure")
    candidates = []
    for cid in conformers:
        conf = molecule.GetConformer(cid)
        rdMolTransforms.SetDihedralDeg(conf, *phi_rdkit, -95.0)
        rdMolTransforms.SetDihedralDeg(conf, *psi_rdkit, 0.0)
        force_field = AllChem.MMFFGetMoleculeForceField(molecule, mmff, confId=cid)
        force_field.MMFFAddTorsionConstraint(*phi_rdkit, False, -115.0, -75.0, 100.0)
        force_field.MMFFAddTorsionConstraint(*psi_rdkit, False, -20.0, 20.0, 100.0)
        force_field.Initialize()
        status = force_field.Minimize(maxIts=1000)
        energy = force_field.CalcEnergy()
        angle_phi = rdMolTransforms.GetDihedralDeg(conf, *phi_rdkit)
        angle_psi = rdMolTransforms.GetDihedralDeg(conf, *psi_rdkit)
        if status == 0 and math.isfinite(energy) and -125 <= angle_phi <= -65 and abs(angle_psi) <= 30:
            candidates.append((energy, cid, angle_phi, angle_psi))
    if not candidates:
        raise RuntimeError("No RDKit seed conformer converged")
    _, cid, angle_phi, angle_psi = min(candidates)
    xyz = molecule.GetConformer(cid).GetPositions()[inverse]
    return xyz * unit.angstrom, {"seed_phi_deg": angle_phi, "seed_psi_deg": angle_psi,
                                "formula": rdMolDescriptors.CalcMolFormula(molecule)}


class PackingParameters:
    """Use the native PSF parameters for OpenMM's solute and water packing calls."""

    def __init__(self, gen, solute, parameters, solvated_psf, empty_pdb):
        self.gen = gen
        self.solute = solute
        self.parameters = parameters
        self.solvated_psf = solvated_psf
        self.empty_pdb = empty_pdb
        self.water_count = 0

    def createSystem(self, topology, residueTemplates=None):
        if topology.getNumAtoms() == self.solute.topology.getNumAtoms():
            return self.solute.createSystem(self.parameters, nonbondedMethod=NoCutoff)
        waters = list(topology.residues())[4:]
        if not waters or any(r.name != "HOH" or len(list(r.atoms())) != 3 for r in waters):
            raise ValueError("Packing expected only three-site water after the solute")
        if len(waters) != self.water_count:
            self.gen.add_segment("WAT", first="NONE", last="NONE", pdbfile=self.empty_pdb, auto_angles=False,
                                 auto_dihedrals=False, residues=[(str(i + 1), "TIP3", "W") for i in range(len(waters))])
            self.gen.write_psf(str(self.solvated_psf))
            self.water_count = len(waters)
        packed = CharmmPsfFile(str(self.solvated_psf))
        return packed.createSystem(self.parameters, nonbondedMethod=NoCutoff, rigidWater=True)


def write_pdb(path, topology, coordinates):
    cap_methyl = next(a for a in topology.atoms() if a.residue.name == "THR" and a.name == "CAT")
    cap_hydrogens = []
    for a, b in topology.bonds():
        if a == cap_methyl and b.element.symbol == "H":
            cap_hydrogens.append(b)
        if b == cap_methyl and a.element.symbol == "H":
            cap_hydrogens.append(a)
    if len(cap_hydrogens) != 3:
        raise ValueError("The CT3 methyl group should have three hydrogens")
    for i, atom in enumerate(sorted(cap_hydrogens, key=lambda a: a.index), 1):
        # OpenMM standardizes both HN and the CT3 HT1 to H in a THR residue.
        atom.name = f"HM{i}"
    for residue in topology.residues():
        if residue.name == "BGLCNA":
            residue.name = "NAG"
    with path.open("x", encoding="utf-8") as handle:
        PDBFile.writeFile(topology, coordinates, handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toppar", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Release or distribution of the supplied parameter files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    paths = [args.toppar / file for file in PARAMETERS]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing CHARMM file: {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    solute_psf = args.output / "solute.psf"
    solvated_psf = args.output / "solvated.psf"
    parameters = CharmmParameterSet(*map(str, paths))
    with tempfile.TemporaryDirectory(prefix="glycopeptide-psf-") as scratch:
        glyco_rtf, water_rtf = [Path(scratch) / name for name in ("glyco.rtf", "water.rtf")]
        extract_rtf(paths[4], glyco_rtf)
        extract_rtf(paths[5], water_rtf)
        protein_rtf, sugar_rtf = [Path(scratch) / name for name in ("protein.rtf", "sugar.rtf")]
        empty_pdb = Path(scratch) / "empty.pdb"
        empty_pdb.write_text("END\n", encoding="utf-8")
        psfgen_rtf(paths[0], protein_rtf)
        psfgen_rtf(paths[2], sugar_rtf)
        gen = PsfGen()
        for path in (protein_rtf, sugar_rtf, glyco_rtf, water_rtf):
            gen.read_topology(str(path))
        gen.add_segment("PEP", first="ACE", last="CT3", pdbfile=str(empty_pdb),
                        residues=[("1", "ASN", "A"), ("2", "ALA", "A"), ("3", "THR", "A")])
        gen.add_segment("GLYC", first="NONE", last="NONE", pdbfile=str(empty_pdb),
                        residues=[("4", "BGLCNA", "B")])
        gen.patch("NGLB", [("PEP", "1"), ("GLYC", "4")])
        gen.regenerate_angles()
        gen.regenerate_dihedrals()
        gen.write_psf(str(solute_psf))

        dry = CharmmPsfFile(str(solute_psf))
        phi, psi, ring = atom_indices(dry.topology)
        coordinates, seed_info = seed_coordinates(dry.topology, phi, psi, args.seed)
        write_pdb(args.output / "solute.pdb", dry.topology, coordinates)

        modeller = Modeller(dry.topology, coordinates)
        pack = PackingParameters(gen, dry, parameters, solvated_psf, str(empty_pdb))
        modeller.addSolvent(pack, model="tip3p", padding=1.25 * unit.nanometer,
                           neutralize=False, ionicStrength=0 * unit.molar)
        full = CharmmPsfFile(str(solvated_psf))
        expected_atoms = list(modeller.topology.atoms())
        native_atoms = list(full.topology.atoms())
        if [a.element for a in expected_atoms] != [a.element for a in native_atoms]:
            raise ValueError("The solvated coordinates and CHARMM PSF differ in atom ordering")
        if atom_indices(full.topology) != (phi, psi, ring):
            raise ValueError("The solvated PSF changed the solute atom order")
        box = modeller.topology.getPeriodicBoxVectors()
        full.setBox(*(box[i][i] for i in range(3)))
        system = full.createSystem(parameters, nonbondedMethod=PME, nonbondedCutoff=1.2 * unit.nanometer,
                                   switchDistance=1.0 * unit.nanometer, constraints=HBonds,
                                   rigidWater=True, ewaldErrorTolerance=5e-4)
        charge_force = next(force for force in system.getForces() if isinstance(force, NonbondedForce))
        charge = sum(charge_force.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                     for i in range(system.getNumParticles()))
        if abs(charge) > 1e-6 or box[0][0] < 2.4 * unit.nanometer:
            raise ValueError(f"Unexpected system charge or box length: {charge}, {box[0][0]}")
        write_pdb(args.output / "solvated.pdb", full.topology, modeller.positions)
        (args.output / "system.xml").write_text(XmlSerializer.serialize(system), encoding="utf-8")

    manifest = {"solute": "Ac-Asn(βGlcNAc)-Ala-Thr-NHMe", "force_field": "CHARMM36m protein / CHARMM36 carbohydrate",
                "patch": "NGLB", "water_model": "CHARMM-modified TIP3P", "added_salt_molar": 0.0,
                "source": args.source, "parameter_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                "seed": args.seed, "solute_atoms": dry.topology.getNumAtoms(), "waters": pack.water_count,
                "atoms": system.getNumParticles(), "net_charge_e": charge,
                "box_nm": [box[i][i].value_in_unit(unit.nanometer) for i in range(3)],
                "phi_atom_indices": phi, "psi_atom_indices": psi, "sugar_ring_atom_indices": ring, **seed_info}
    (args.output / "build.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
