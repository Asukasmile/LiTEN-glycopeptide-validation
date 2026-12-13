"""Circular sampling statistics and two complementary conformer classifications."""

from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import jensenshannon, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from extended_replica_geometry import REPLICAS, STRIDE_PS, rmsd_to_centered

BURN_PS = 500
MILESTONES = (20, 40, 60, 80, 100)
BINS = np.arange(-180., 181., 15.)
CORE = ("linkage_phi", "linkage_psi", "asn_chi1", "asn_chi2")
JOINT = ((CORE[0], CORE[1]), (CORE[0], CORE[2]), (CORE[0], CORE[3]), (CORE[2], CORE[3]))
CLUSTER_ANGLES = CORE + tuple(f"{aa}_backbone_{ang}" for aa in ("asn", "ala", "thr") for ang in ("phi", "psi"))


def wrap(x):
    return (x + 180.) % 360. - 180.


def eligible(data, cutoff, burn=BURN_PS):
    return (data["time_ps"] > burn) & (data["time_ps"] <= cutoff * 1000)


def probability(values):
    counts = np.histogram(wrap(values), BINS)[0]
    return counts / counts.sum()


def inefficiency(values):
    """Geyer-style initial-positive, monotone adjacent ACF pair estimate."""
    x = values - values.mean()
    n = len(x)
    if np.max(np.abs(x)) < 1.e-10:
        return None
    fft = np.fft.rfft(x, 2 * n)
    corr = np.fft.irfft(fft * fft.conj(), 2 * n)[:n] / np.dot(x, x)
    even_n = n // 2 * 2
    pairs = np.minimum.accumulate(corr[:even_n:2] + corr[1:even_n:2])
    return max(1., float(2. * pairs[pairs > 0].sum() - 1.))


def uncertainty(indicator):
    g = inefficiency(indicator.astype(float))
    if g is None:
        return None, None, None, None
    width = min(max(200, int(np.ceil(2 * g))), len(indicator) // 4)
    blocks = indicator[:len(indicator) // width * width].reshape(-1, width).mean(axis=1)
    rng = np.random.default_rng(18025)
    boot = rng.choice(blocks, size=(1000, len(blocks)), replace=True).mean(axis=1)
    lower, upper = np.quantile(boot, [.025, .975])
    return len(indicator) / g, width * STRIDE_PS, lower, upper


def cores(angle, linkage=False):
    if linkage:
        return np.where(angle <= -25, 0, np.where(angle >= 25, 1, -1))
    dist = np.abs(wrap(angle[:, None] - np.array([-60., 60., 180.])))
    return np.where(dist.min(axis=1) <= 30., dist.argmin(axis=1), -1)


def robust_changes(time, codes, dwell_frames=1):
    # Ignore intervening frames outside a core. A cluster entry requires 25 ps.
    change = np.flatnonzero(np.diff(codes)) + 1
    runs = np.r_[0, change, len(codes)]
    previous = None
    events = []
    for begin, end in zip(runs[:-1], runs[1:]):
        label = int(codes[begin])
        if label < 0 or end - begin < dwell_frames:
            continue
        if previous is not None and previous != label:
            events.append((int(time[begin]), previous, label))
        previous = label
    return events


def sampling_tables(data, angles, cutoffs):
    result = {name: [] for name in ("dihedral_probabilities", "joint_probabilities", "sampling_efficiency",
                                     "replica_distances", "state_populations", "transition_events",
                                     "convergence_blocks", "joint_coverage")}
    for end in cutoffs:
        observations = {r: (data["replica"] == r) & eligible(data, end) for r in REPLICAS}
        for key in angles:
            dists = {}
            for r, keep in observations.items():
                vals = data[key][keep]
                mass = probability(vals)
                dists[r] = mass
                for lower, upper, p in zip(BINS[:-1], BINS[1:], mass):
                    result["dihedral_probabilities"].append(dict(cutoff_ns=end, replica=r, angle=key,
                                                                 bin_lo_deg=lower, bin_hi_deg=upper, probability=p))
                radians = np.deg2rad(vals)
                gs = [g for g in (inefficiency(np.sin(radians)), inefficiency(np.cos(radians))) if g is not None]
                g = max(gs, default=None)
                result["sampling_efficiency"].append(dict(cutoff_ns=end, replica=r, angle=key, frames=len(vals),
                    effective_size=len(vals) / g if g else None, correlation_time_ps=g*STRIDE_PS/2 if g else None))
            for a, b in combinations(REPLICAS, 2):
                result["replica_distances"].append(dict(cutoff_ns=end, replica_a=a, replica_b=b,
                    observable=key, jensen_shannon_distance=float(jensenshannon(dists[a], dists[b], base=2))))
        for a, b in JOINT:
            masks = dict(observations, pooled=eligible(data, end))
            for r, keep in masks.items():
                n = np.histogram2d(wrap(data[a][keep]), wrap(data[b][keep]), bins=(BINS, BINS))[0]
                result["joint_coverage"].append(dict(cutoff_ns=end, replica=r, angle_x=a, angle_y=b,
                    frames=int(n.sum()), occupied_bins=int(np.count_nonzero(n)), bins_with_5_or_more_frames=int(np.sum(n >= 5))))
                nx, ny = np.indices(n.shape)
                for i, j, count in zip(nx.flat, ny.flat, n.flat):
                    result["joint_probabilities"].append(dict(cutoff_ns=end, replica=r, angle_x=a, angle_y=b,
                        x_bin_lo_deg=BINS[i], y_bin_lo_deg=BINS[j], count=int(count), probability=count/n.sum()))
        states = {"linkage_phi": cores(data["linkage_phi"], True)}
        states.update({k: cores(data[k]) for k in ("asn_chi1", "asn_chi2", "thr_chi1")})
        for key, codes in states.items():
            names = {-1: "intermediate", 0: "negative", 1: "positive"} if key == "linkage_phi" else {
                -1: "intermediate", 0: "gauche_minus", 1: "gauche_plus", 2: "trans"}
            for r, keep in observations.items():
                for state, label in names.items():
                    observe = codes[keep] == state
                    neff, block, low, high = uncertainty(observe)
                    result["state_populations"].append(dict(cutoff_ns=end, replica=r, angle=key, state=label,
                        frames=int(observe.sum()), fraction=observe.mean(), effective_size=neff,
                        block_ps=block, block_bootstrap_lo=low, block_bootstrap_hi=high))
                for time, a, b in robust_changes(data["time_ps"][keep], codes[keep]):
                    result["transition_events"].append(dict(cutoff_ns=end, replica=r, angle=key,
                        time_ps=time, state_from=names[a], state_to=names[b]))
                last = None
                for start in range(0, end * 1000, 5000):
                    local = keep & (data["time_ps"] > start) & (data["time_ps"] <= start + 5000)
                    dist = probability(data[key][local])
                    for state, label in names.items():
                        result["convergence_blocks"].append(dict(cutoff_ns=end, replica=r, angle=key,
                            state=label, start_ns=start / 1000, stop_ns=(start+5000) / 1000, frames=int(local.sum()),
                            fraction=(codes[local] == state).mean(), previous_block_js_distance=(
                                float(jensenshannon(dist, last, base=2)) if last is not None else None)))
                    last = dist
    return result


def circular_features(data):
    angles = np.column_stack([np.deg2rad(data[key]) for key in CLUSTER_ANGLES])
    return np.stack((np.sin(angles), np.cos(angles)), axis=2).reshape(len(angles), -1)


def ranked_labels(labels, medoids):
    count = np.bincount(labels, minlength=len(medoids))
    order = np.argsort(-count, kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return inverse[labels], np.asarray(medoids)[order]


def fit_clusters(data, xyz, g, valid):
    f = circular_features(data)
    pool = []
    for r in REPLICAS:
        take = np.flatnonzero(valid & (data["replica"] == r))
        pool.extend(take[np.linspace(0, len(take)-1, min(300, len(take)), dtype=int)])
    pool = np.asarray(pool)
    sample = f[pool]
    even = (data["time_ps"][pool] // 2000) % 2 == 0
    fits = []
    for k in range(3, 11):
        fit = KMeans(n_clusters=k, n_init=10, random_state=32).fit(sample)
        replicas = [KMeans(n_clusters=k, n_init=5, random_state=32).fit(sample[key]).predict(sample)
                    for key in (even, ~even)]
        silhouette = silhouette_score(sample, fit.labels_)
        ari = adjusted_rand_score(*replicas)
        fits.append((fit, dict(k=k, silhouette=silhouette, alternating_two_ns_ARI=ari,
                               selection_score=silhouette + .2 * ari)))
    fit, selected = max(fits, key=lambda item: (item[1]["selection_score"], -item[1]["k"]))
    members = fit.predict(f)
    medoids = []
    for k in range(len(fit.cluster_centers_)):
        indices = np.flatnonzero((members == k) & valid)
        medoids.append(indices[np.argmin(np.linalg.norm(f[indices] - fit.cluster_centers_[k], axis=1))])
    dihedral_labels, dihedral_medoids = ranked_labels(members, medoids)
    pca = PCA(n_components=2).fit(sample)
    pc = pca.transform(f)
    loading = []
    for j, key in enumerate(CLUSTER_ANGLES):
        c = pca.components_[:, 2*j:2*j+2]
        loading.append(dict(angle=key, PC1_squared_loading=float((c[0]**2).sum()),
                            PC2_squared_loading=float((c[1]**2).sum()),
                            weighted_two_PC_loading=float(pca.explained_variance_ratio_ @ (c*c).sum(axis=1))))

    centered = xyz[:, g.heavy].astype(float)
    centered -= centered.mean(axis=1, keepdims=True)
    training = centered[pool]
    distances = np.zeros((len(training), len(training)))
    for i in range(1, len(training)):
        distances[i,:i] = rmsd_to_centered(training[:i], training[i])
        distances[:i,i] = distances[i,:i]
    hierarchy = linkage(squareform(distances, checks=False), method="average")
    variants = []
    for threshold in (.8, 1.05, 1.3, 1.55):
        labels = fcluster(hierarchy, t=threshold, criterion="distance") - 1
        counts = np.bincount(labels)
        covered = counts[counts >= .02*len(training)].sum() / len(training)
        sil = silhouette_score(distances, labels, metric="precomputed") if len(counts) > 1 else -1.
        variants.append((labels, dict(threshold_A=threshold, training_clusters=len(counts),
                       training_fraction_in_clusters_ge_2pct=float(covered), silhouette=sil,
                       selection_score=sil - .25 * (1. - covered))))
    rmsd_fit, rmsd_selected = max(variants, key=lambda item: item[1]["selection_score"])
    training_medoids = []
    for c in np.unique(rmsd_fit):
        ii = np.flatnonzero(rmsd_fit == c)
        training_medoids.append(pool[ii[np.argmin(distances[np.ix_(ii, ii)].sum(axis=1))]])
    fit_medoids = np.array(training_medoids)
    nearest, closest = np.zeros(len(centered), int), np.full(len(centered), np.inf)
    for i, index in enumerate(fit_medoids):
        dist = rmsd_to_centered(centered, centered[index])
        take = dist < closest
        nearest[take], closest[take] = i, dist[take]
    rmsd_labels, rmsd_medoids = ranked_labels(nearest, fit_medoids)
    rmsd_selected["nearest_medoid_q95_A"] = float(np.quantile(closest[valid], .95))
    rmsd_selected["fraction_beyond_threshold"] = float(np.mean(closest[valid] > rmsd_selected["threshold_A"]))
    return {"dihedral": (dihedral_labels, dihedral_medoids), "rmsd": (rmsd_labels, rmsd_medoids),
            "dihedral_quality": [dict(row, selected=row is selected) for _, row in fits],
            "rmsd_quality": [dict(row, selected=row is rmsd_selected) for _, row in variants],
            "selected": selected, "rmsd_selected": rmsd_selected, "pc": pc, "loading": loading,
            "pca_variance": pca.explained_variance_ratio_, "features": f, "centered": centered}


def representatives(cluster, data, valid, target=28):
    chosen = {}
    methods = ("dihedral", "rmsd")
    for method in methods:
        labels, medoids = cluster[method]
        counts = np.bincount(labels[valid], minlength=len(medoids)) / valid.sum()
        for group in np.flatnonzero(counts >= .05):
            chosen.setdefault(int(medoids[group]), []).append(f"{method} major-cluster {group + 1} medoid")
        rare = np.flatnonzero((counts >= .005) & (counts < .05))
        for group in sorted(rare, key=lambda i: -counts[i])[:3]:
            chosen.setdefault(int(medoids[group]), []).append(f"{method} low-population cluster {group + 1} medoid")
    candidates = np.flatnonzero(valid)
    centered = cluster["centered"]
    f = cluster["features"]
    angle_nearest = np.full(len(candidates), np.inf)
    rmsd_nearest = np.full(len(candidates), np.inf)
    allowed = np.ones(len(candidates), bool)

    def register(i):
        same = data["replica"][candidates] == data["replica"][i]
        allowed[same & (np.abs(data["time_ps"][candidates] - data["time_ps"][i]) < 200)] = False
        np.minimum(angle_nearest, np.linalg.norm(f[candidates] - f[i], axis=1), out=angle_nearest)
        np.minimum(rmsd_nearest, rmsd_to_centered(centered[candidates], centered[i]), out=rmsd_nearest)

    for i in chosen:
        register(i)
    while len(chosen) < target:
        score = np.where(allowed & (rmsd_nearest >= .35), rmsd_nearest + .12*angle_nearest, -np.inf)
        if not np.isfinite(score).any():
            break
        idx = int(candidates[np.argmax(score)])
        chosen[idx] = ["geometrically diverse additional frame"]
        register(idx)
    return chosen
