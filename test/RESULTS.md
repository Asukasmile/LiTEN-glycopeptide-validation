# Glycopeptide validation updates

The target is the capped N-glycosylated tripeptide Ac–Asn(βGlcNAc)–Ala–Thr–NHMe. These updates compare pretrained LiTEN-FF with the QCell energy-difference fine-tuned checkpoint.

## Explicit-water checkpoint comparisons

- [Three paired 10 ps starts](glycopeptide_baseline/liten_water_qcell_comparison_10ps/analysis/summary.csv) and [three torsion traces](glycopeptide_baseline/liten_water_qcell_comparison_10ps/analysis/paired_torsion_traces.png). All six trajectories completed. The starting sign of glycosidic φ was retained in the saved frames.
- [Glycosidic ψ traces](glycopeptide_baseline/liten_water_qcell_comparison_10ps/analysis/paired_psi_traces.png) and [summary](glycopeptide_baseline/liten_water_qcell_comparison_10ps/analysis/psi_summary.csv). The ψ atom order is C1–ND2–CG–CB.
- [Two independent velocity repeats at the original gauche water box](glycopeptide_baseline/liten_water_qcell_gauche_velocity_repeats_10ps/analysis/summary.csv). The initial approximately 42° χ₂ difference over 5–10 ps fell to +3° and −11° in the two repeats. The corresponding ψ shifts also varied. The fine-tuned φ circular mean was more negative in all three pairs over 5–10 ps. This observation describes short trajectories in one starting water box.

## Gas-phase energy comparisons

- [Fixed-backbone φ scan at two χ₂ values](asn_bglcna_followup/parallel_conformer_screen/phi_chi2_scan/round1/results/energy_profiles.csv) and [energy curves](ppt_figures/glycopeptide_phi_chi2_energy_profiles.png). Ten structures were compared against PBE0-D3(BJ)/def2-TZVP. The archived plot uses the smoothed pretrained model and the original-cutoff fine-tuned model.
- [Large-negative-φ DFT inputs](asn_bglcna_followup/parallel_conformer_screen/water_phi_reference/round1/selected_pairs.csv). The four pairs include three from the checkpoint-comparison trajectories and one independent CHARMM pair. The latter pair has a larger 0.90 Å backbone RMSD. Both LiTEN-FF weights were evaluated with the same scoring routine.
- Eight new single points were running when these inputs were archived. The pair table reports model predictions.

## Reproducing the analyses

The run plans record the velocity and thermostat seeds, checkpoint hashes, and starting-state hashes. Paths in the shipped JSON files are relative to the `test` directory. The original QCell checkpoint and full MD trajectories are run inputs kept in the research workspace. The selected gas-phase coordinates and reference inputs are included here. PySCF and dftd3 are used for the reference energies, and the trajectory analysis uses NumPy, OpenMM, and Matplotlib.
