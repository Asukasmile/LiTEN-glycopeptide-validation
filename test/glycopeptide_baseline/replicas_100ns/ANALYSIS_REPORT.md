# CHARMM conformational analysis

Validated production through **100 ns per replica**, for **300 ns total**.

CHARMM supplies candidate conformations for LiTEN-FF transfer validation. The three replicas have equal weight. The first 0.5 ns of each production trajectory was excluded from ensemble summaries; stored coordinates are 5 ps apart.

OpenMM continued on OpenCL after a documented CPU state transfer: replica_01 at 21.300 ns, replica_02 at 21.250 ns, replica_03 at 27.900 ns. Coordinates, velocities and box lengths were retained within numerical precision. The OpenCL Langevin and barostat random streams were reinitialized.

## Coverage and slow coordinates

| Joint angles | Occupied 15° bins at 20 ns | Occupied bins at latest cutoff | Latest bins with at least five frames |
|---|---:|---:|---:|
| N-glycosidic φ / N-glycosidic ψ | 61 | 76 | 50 |
| N-glycosidic φ / Asn χ₁ | 92 | 134 | 92 |
| N-glycosidic φ / Asn χ₂ | 155 | 185 | 138 |
| Asn χ₁ / Asn χ₂ | 151 | 187 | 137 |

With cluster labels fixed from the latest common ensemble, 6 cluster labels across the two classifications were first observed after 20 ns. The counts describe resolution-dependent empirical coverage.

Observed negative-to-positive or positive-to-negative φ core exchanges by replica: **[2, 0, 1]**. The core boundaries are −25° and +25°.

| Replica | Positive φ core fraction | Asn χ₁ trans core fraction | Asn χ₂ trans core fraction |
|---|---:|---:|---:|
| replica_01 | 11.5% | 23.0% | 0.0% |
| replica_02 | 0.0% | 30.2% | 0.0% |
| replica_03 | 6.3% | 31.2% | 0.0% |

Smallest per-replica circular ESS estimates among the linkage angles: Asn χ₁ ≈ 8, N-glycosidic φ ≈ 10, Asn χ₂ ≈ 20, N-glycosidic ψ ≈ 6540. These are local correlation estimates. Constant or unvisited states yield undefined state-specific uncertainty.

## Replica agreement

| ns per replica | Mean pairwise JS distance across four linkage angles | Largest distance |
|---:|---:|---:|
| 20 | 0.348 | 0.764 |
| 40 | 0.227 | 0.416 |
| 60 | 0.171 | 0.320 |
| 80 | 0.132 | 0.281 |
| 100 | 0.107 | 0.248 |

Latest across-replica spans for positive φ, Asn χ₁ trans and Asn χ₂ trans are **11.5**, **8.2** and **0.0** percentage points, respectively. Review the 5 ns blocks, block-bootstrap intervals and transition counts together. Histograms and landscapes are empirical occupancies.

## Structural classes and DFT input library

Periodic K-means selected **K = 9** (silhouette 0.249, alternating-block adjusted Rand score 0.810). RMSD average linkage selected **1.55 Å**, then assigned all frames to the nearest heavy-atom medoid. Its 95th-percentile assignment distance is **1.44 Å**.

- dihedral largest states: cluster 1 (23.6%), cluster 2 (21.3%), cluster 3 (18.0%), cluster 4 (8.9%).
- rmsd largest states: cluster 1 (14.1%), cluster 2 (11.9%), cluster 3 (8.2%), cluster 4 (6.8%).

Largest contributions to the first two circular PCs: Asn backbone ψ, Ala backbone ψ, Asn χ₂, Asn χ₁.

The library contains **28 whole, unoptimized conformers**. Start with the entries labeled major-cluster medoid in [the manifest](analysis/100ns/representative_conformers.csv), then sample the lower-population and geometrically diverse entries. Selection used CHARMM trajectory geometry and cluster occupancy.

## Geometry of the major clusters

Each row is an observed medoid frame selected by at least one classification.

| Conformer | Dihedral / RMSD cluster | φ | ψ | Asn χ₁ | Asn χ₂ |
|---|---|---:|---:|---:|---:|
| conformer_01 | 1 / 2 | -65° | -2° | -76° | -45° |
| conformer_02 | 2 / 1 | -72° | -1° | -156° | 48° |
| conformer_03 | 3 / 3 | -65° | 4° | -71° | -62° |
| conformer_04 | 4 / 13 | -63° | -8° | -57° | 95° |
| conformer_05 | 5 / 6 | -61° | -12° | -73° | -53° |
| conformer_06 | 6 / 7 | -69° | 5° | -154° | -7° |
| conformer_07 | 7 / 8 | -69° | 4° | -58° | -58° |
| conformer_10 | 2 / 1 | -55° | -6° | -173° | 77° |
| conformer_11 | 1 / 2 | -57° | -21° | -58° | -43° |
| conformer_12 | 3 / 3 | -68° | -3° | -61° | -53° |
| conformer_13 | 3 / 4 | -67° | 1° | -65° | -67° |
| conformer_14 | 1 / 5 | -77° | 6° | -69° | -23° |

The [complete medoid geometry table](analysis/100ns/major_cluster_geometries.csv) includes backbone torsions.
The [sugar-ring and local-interaction figure](analysis/100ns/sugar_ring_and_local_interactions.png) shows puckering and hydration by replica.
The [burn-in sensitivity table](analysis/100ns/burn_in_sensitivity.csv) compares exclusion of the initial 0.5 and 5 ns.

## Sampling decision

The current replica disagreement and lack of repeated φ exchange across all replicas limit an equilibrium interpretation. If the same behavior persists at 100 ns, targeted enhanced sampling of the slow linkage coordinates is a candidate follow-up.

## Files and definitions

- [Figures, tables and structures](analysis/100ns/./)
- [Run and analysis metadata](analysis/100ns/analysis_metadata.json)
- Angle probabilities use periodic bins. Φ core crossings skip intermediate frames. Rotamer cores sit within 30° of −60°, +60° or 180°. Cluster transitions require a 25 ps observed dwell.
- Atomic RMSF is calculated after backbone alignment. Hydrogen bonds require donor–acceptor distance ≤3.5 Å and D–H···A angle ≥150°. The hydration observables count water oxygens by minimum-image distance under periodic boundary conditions.
- Methods references for [ring puckering](https://pubs.acs.org/jacsat/article/97/6/1354/547621/General-definition-of-ring-puckering-coordinates) and [correlated trajectory statistics](https://pmc.ncbi.nlm.nih.gov/articles/PMC6286151/).

## Independent DFT transferability benchmark

The downstream benchmark uses the frozen 24 Dataset A conformers and the 18 endpoints of the refined Dataset B. The reference is fixed-coordinate gas-phase PBE0-D3(BJ)/def2-TZVP with analytic forces. See the [experiment record](dft_benchmark/EXPERIMENT_LOG.md) and [analysis report](dft_benchmark/ANALYSIS_REPORT.md).
