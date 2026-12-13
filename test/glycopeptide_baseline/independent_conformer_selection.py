"""Fit state-local geometry clusters and select representative and matched structures."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score

from extended_replica_geometry import REPLICAS, rmsd_to_centered
from extended_replica_statistics import wrap
from independent_conformer_inputs import BACKBONE, CHART_LABELS, STATES

MIN_DUPLICATE_A = .30
TARGETS = {"phi": (4, "linkage_phi"), "chi1": (2, "asn_chi1"), "chi2": (1, "asn_chi2")}
TIER_LIMITS = {
    "preferred": (12., 18., .65, 20., 36.),
    "broader": (18., 25., .80, 28., 50.),
}


def centered_coordinates(coords, indices):
    x = coords[:,indices].astype(float)
    return x - x.mean(axis=1, keepdims=True)


def features(frame, angles):
    deg = frame[list(angles)].to_numpy()
    rad = np.deg2rad(deg)
    return np.stack((np.cos(rad),np.sin(rad)),axis=2).reshape(len(deg),-1) / np.sqrt(len(angles))


def by_reference(centered, indices, centers):
    return np.column_stack([rmsd_to_centered(centered[indices],centered[i]) for i in centers])



def medoid_partition(distance, k, rng):
    best = None
    for _ in range(12):
        seeds = [int(rng.integers(len(distance)))]
        while len(seeds) < k:
            closest = distance[:,seeds].min(axis=1)
            closest[seeds] = 0
            weight = closest**2
            index = rng.choice(len(distance),p=weight/weight.sum()) if weight.sum()>0 else (
                next(i for i in range(len(distance)) if i not in seeds))
            seeds.append(int(index))
        medoids = np.asarray(seeds)
        for _ in range(35):
            assigned = np.argmin(distance[:,medoids],axis=1)
            assigned[medoids] = np.arange(k)
            updated = []
            for j in range(k):
                ids = np.flatnonzero(assigned==j)
                updated.append(ids[np.argmin(distance[np.ix_(ids,ids)].sum(axis=1))])
            if np.array_equal(medoids,updated):
                break
            medoids = np.asarray(updated)
        assigned = np.argmin(distance[:,medoids],axis=1)
        assigned[medoids] = np.arange(k)
        objective = distance[np.arange(len(distance)),medoids[assigned]].sum()
        if best is None or objective < best[0]:
            best = objective,assigned
    return best[1]


def state_fit(frame, centered, periodic):
    raw = frame.state_code.to_numpy()
    replicas = frame.replica.to_numpy()
    labels = np.full(len(frame), -1, dtype=int)
    cluster_rows, fits = [], {}
    for state in range(8):
        select = np.flatnonzero(raw==state)
        if not len(select):
            continue
        groups = [select[replicas[select]==r] for r in REPLICAS]
        train = np.concatenate([part[np.linspace(0,len(part)-1,min(len(part),150),dtype=int)]
                                for part in groups if len(part)])
        r = by_reference(centered,train,train)
        r = (r+r.T)/2
        np.fill_diagonal(r,0.)
        a = cdist(periodic[train],periodic[train])
        tr = np.triu_indices(len(train),1)
        r_scale = max(.15,float(np.median(r[tr]))) if len(tr[0]) else .15
        a_scale = max(.15,float(np.median(a[tr]))) if len(tr[0]) else .15
        dissimilarity = .5*(r/r_scale + a/a_scale)
        variants = []
        if len(train) >= 12:
            rng = np.random.default_rng(90215+state)
            for k in range(2,min(5,len(train)-1)+1):
                lab = medoid_partition(dissimilarity,k,rng)
                minimum_population = int(np.bincount(lab).min())
                quality = silhouette_score(dissimilarity,lab,metric="precomputed")
                # Small groups are tracked in the diagnostic table, while the
                # representative model prefers clusters that recur in this state.
                variants.append((lab,dict(state_code=state,k=k,training_frames=len(train),
                            minimum_training_cluster_frames=minimum_population,silhouette=quality,
                            qualifying=minimum_population>=max(3,.04*len(train)))))
        acceptable = [row for row in variants if row[1]["qualifying"]]
        chosen = max(acceptable,key=lambda row:(row[1]["silhouette"],-row[1]["k"])) if acceptable else None
        if chosen is None or chosen[1]["silhouette"] < .07:
            fit_lab = np.zeros(len(train),int)
            best = {"state_code":state,"k":1,"training_frames":len(train),
                    "minimum_training_cluster_frames":len(train),"silhouette":None,"qualifying":True}
            variants.append((fit_lab,best))
        else:
            fit_lab,best = chosen
        cluster_rows.extend({**counts,"selected":counts is best} for _,counts in variants)
        medoids = []
        for k in np.unique(fit_lab):
            ids = np.flatnonzero(fit_lab==k)
            medoids.append(train[ids[np.argmin(dissimilarity[np.ix_(ids,ids)].sum(axis=1))]])
        medoids = np.array(medoids,int)
        d = .5*(by_reference(centered,select,medoids)/r_scale + cdist(periodic[select],periodic[medoids])/a_scale)
        cluster = np.argmin(d,axis=1)
        order = np.argsort(-np.bincount(cluster,minlength=len(medoids)),kind="stable")
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        labels[select] = inverse[cluster]+1
        state_medoid = int(train[np.argmin(dissimilarity.sum(axis=1))])
        fits[state] = dict(medoids=medoids[order],state_medoid=state_medoid,
                           r_scale=r_scale,a_scale=a_scale)
        print(f"{CHART_LABELS[state]}: {len(select)} frames, {len(medoids)} clusters",flush=True)
    return labels, fits, cluster_rows


def choose_A(frame, centered, periodic, fits):
    available = ~frame.excluded_prior.to_numpy()
    codes = frame.state_code.to_numpy()
    rep = frame.replica.to_numpy()
    t = frame.time_ps.to_numpy()
    visit = frame.separated_visit.to_numpy()
    lab = frame.cluster.to_numpy()
    chosen = {}
    for code,fit in fits.items():
        pool = np.flatnonzero((codes==code)&available)
        if not len(pool):
            continue
        m = fit["state_medoid"]
        d = .5*(rmsd_to_centered(centered[pool],centered[m])/fit["r_scale"]
                + cdist(periodic[pool],periodic[[m]])[:,0]/fit["a_scale"])
        order = np.argsort(d,kind="stable")
        # Keep state medoids when genuinely separate from already chosen structures.
        for j in pool[order]:
            existing = np.array(list(chosen),dtype=int)
            if not len(existing) or rmsd_to_centered(centered[existing],centered[j]).min() >= MIN_DUPLICATE_A:
                chosen[int(j)] = "state medoid" if j==m else "nearest admissible frame to state medoid"
                break
        while sum(codes[idx]==code for idx in chosen)<3:
            same = np.array([idx for idx in chosen if codes[idx]==code],dtype=int)
            if not len(same):
                break
            existing = np.array(list(chosen),dtype=int)
            d = by_reference(centered,pool,existing)
            ok = d.min(axis=1) >= MIN_DUPLICATE_A
            tempo = (rep[pool,None]!=rep[same]) | (np.abs(t[pool,None]-t[same])>=200)
            ok &= tempo.all(axis=1)
            by_state = d[:,np.isin(existing,same)].min(axis=1)
            ok &= by_state >= .40
            if not ok.any():
                break
            a = cdist(periodic[pool],periodic[same]).min(axis=1)
            other_replica = ~np.isin(rep[pool],rep[same])
            other_visit = (visit[pool]>=0)&~np.isin(visit[pool],visit[same])
            other_cluster = ~np.isin(lab[pool],lab[same])
            medoid = np.isin(pool,fit["medoids"])
            value = by_state/fit["r_scale"] + .45*a/fit["a_scale"] + .55*other_replica + .25*other_visit + .50*other_cluster + .22*medoid
            pick = np.argmax(np.where(ok,value,-np.inf))
            j = int(pool[pick])
            reasons = ["distinct state-local conformer",
                       *([f"cluster {lab[j]} medoid"] if medoid[pick] else []),
                       *(["different replica"] if other_replica[pick] else []),
                       *(["separated visit"] if other_visit[pick] else []),
                       *([f"additional cluster {lab[j]}"] if other_cluster[pick] else [])]
            chosen[j] = "; ".join(reasons)
    return chosen


def pairwise_rmsd(x,y):
    covariance = np.einsum("fai,faj->fij",x,y)
    s = np.linalg.svd(covariance,compute_uv=False)
    sign = np.where(np.linalg.det(covariance)>=0,1.,-1.)
    overlap = s[:,0]+s[:,1]+sign*s[:,2]
    return np.sqrt(np.maximum(0.,(np.sum(x*x,axis=(1,2))+np.sum(y*y,axis=(1,2))-2*overlap)/x.shape[1]))


def temporal_sample(frame, indices, a_ids):
    if len(indices)<=350:
        return indices
    rep = frame.replica.to_numpy()
    t = frame.time_ps.to_numpy()
    take = [values[np.r_[True, np.diff(t[values]//25) > 0]] for r in REPLICAS
            if len(values := indices[rep[indices]==r])]
    return np.unique(np.concatenate([*take,np.intersect1d(indices,a_ids)]))


def pair_candidates(frame, centered, backbone, target, a_ids):
    mask, changed = TARGETS[target]
    controls = [k for k in ("linkage_phi","linkage_psi","asn_chi1","asn_chi2") if k!=changed]
    radial = features(frame,controls+list(BACKBONE))
    scales = np.repeat([1.7 if k=="linkage_psi" else 1.3 for k in controls]+[.7]*len(BACKBONE),2)
    x = radial*scales
    model_valid = ~frame.excluded_prior.to_numpy()
    state = frame.state_code.to_numpy()
    candidates = []
    for low in range(8):
        if low&mask:
            continue
        high = low|mask
        a = temporal_sample(frame,np.flatnonzero(model_valid&(state==low)),a_ids)
        b = temporal_sample(frame,np.flatnonzero(model_valid&(state==high)),a_ids)
        if not len(a) or not len(b):
            continue
        links = []
        for aa,bb,rev in ((a,b,False),(b,a,True)):
            query = aa if len(aa)<=len(bb) else np.intersect1d(aa,a_ids)
            if not len(query):
                continue
            k = min(32,len(bb))
            _,idx = cKDTree(x[bb]).query(x[query],k=k,workers=2)
            pair = np.column_stack((np.repeat(query,k),bb[idx.ravel()]))
            links.append(pair[:,::-1] if rev else pair)
        # Explicitly test every possible reuse of two Dataset A structures.
        ax,bx = (np.intersect1d(v,a_ids) for v in (a,b))
        if len(ax) and len(bx):
            links.append(np.column_stack((np.repeat(ax,len(bx)),np.tile(bx,len(ax)))))
        candidates.append(np.unique(np.concatenate(links),axis=0))
    if not candidates:
        return [],controls
    left,right = np.concatenate(candidates).T
    arr = frame[controls+list(BACKBONE)].to_numpy()
    gap = np.abs(wrap(arr[right]-arr[left]))
    psi = gap[:,controls.index("linkage_psi")]
    others = gap[:,:len(controls)][:,[i for i,k in enumerate(controls) if k!="linkage_psi"]].max(axis=1)
    bb_gaps = gap[:,len(controls):]
    bb_rms = np.sqrt(np.mean(bb_gaps**2,axis=1))
    bb_max = bb_gaps.max(axis=1)
    rep,t = frame.replica.to_numpy(),frame.time_ps.to_numpy()
    separation = np.abs(t[left]-t[right])
    valid = ((rep[left]!=rep[right])|(separation>=750))&(psi<=18)&(others<=25)&(bb_rms<=28)&(bb_max<=50)
    left,right,gap,psi,others,bb_gaps,bb_rms,bb_max = (v[valid] for v in (
        left,right,gap,psi,others,bb_gaps,bb_rms,bb_max))
    bb_geometry = pairwise_rmsd(backbone[left],backbone[right])
    ok = bb_geometry<=.80
    left,right,gap,psi,others,bb_gaps,bb_rms,bb_max,bb_geometry = (v[ok] for v in (
        left,right,gap,psi,others,bb_gaps,bb_rms,bb_max,bb_geometry))
    if not len(left):
        return [],controls
    full = pairwise_rmsd(centered[left],centered[right])
    q = np.abs(frame.ring_Q_A.to_numpy()[left] - frame.ring_Q_A.to_numpy()[right])
    theta = np.abs(frame.ring_theta_deg.to_numpy()[left] - frame.ring_theta_deg.to_numpy()[right])
    score = (np.mean((gap[:,:len(controls)]/15.)**2,axis=1)+.60*(bb_rms/25.)**2
             + (bb_geometry/.65)**2 + .12*(q/.20)**2 + .12*(theta/25.)**2)
    strict = (psi<=12)&(others<=18)&(bb_geometry<=.65)&(bb_rms<=20)&(bb_max<=36)
    selected = np.flatnonzero(full>=MIN_DUPLICATE_A)
    candidates = []
    for j in selected:
        candidates.append(dict(a=int(left[j]),b=int(right[j]),score=float(score[j]),control_gaps=gap[j],
                               backbone_rmsd=float(bb_geometry[j]),full_rmsd=float(full[j]),
                               tier="preferred" if strict[j] else "broader",bb_angle_rms=float(bb_rms[j]),
                               bb_angle_max=float(bb_max[j]),ring_Q_gap=float(q[j]),ring_theta_gap=float(theta[j])))
    return sorted(candidates,key=lambda pair:pair["score"]),controls


def choose_B(frame, centered, backbone, dataset_a):
    cl = frame.state_code.to_numpy()
    r = frame.replica.to_numpy()
    time = frame.time_ps.to_numpy()
    visit = frame.visit_id.to_numpy()
    epoch = frame.phi_episode.to_numpy()
    results = []
    sizes = []
    all_saved = set(dataset_a)
    for name, (_,target) in TARGETS.items():
        candidates,controls = pair_candidates(frame,centered,backbone,name,list(dataset_a))
        sizes.append(dict(target=name,geometry_eligible_pairs=len(candidates),
                          preferred_pairs=sum(row["tier"]=="preferred" for row in candidates),
                          preferred_with_A=sum(row["tier"]=="preferred" and
                               (row["a"] in dataset_a or row["b"] in dataset_a) for row in candidates),
                          preferred_with_two_A=sum(row["tier"]=="preferred" and
                               row["a"] in dataset_a and row["b"] in dataset_a for row in candidates)))
        picked, endpoints, contexts, phi_episodes = [],set(),set(),set()
        while len(picked)<3:
            found = []
            for tier in TIER_LIMITS:
                pool = [row for row in candidates if row["tier"]==tier and not ({row["a"],row["b"]}&endpoints)]
                if not pool:
                    continue
                def preference(row):
                    a,b = row["a"],row["b"]
                    new_phi_episode = (r[b],epoch[b]) not in phi_episodes if name=="phi" else False
                    return (new_phi_episode,(a in dataset_a)+(b in dataset_a),
                            (a in all_saved)+(b in all_saved),cl[a] not in contexts,
                            r[a]!=r[b],-row["score"])
                for row in sorted(pool,key=preference,reverse=True):
                    a,b = row["a"],row["b"]
                    fresh = [idx for idx in (a,b) if idx not in all_saved]
                    previous = list(all_saved)
                    if any(len(previous) and rmsd_to_centered(centered[previous],centered[idx]).min()<MIN_DUPLICATE_A for idx in fresh):
                        continue
                    if any(r[idx]==r[old] and abs(time[idx]-time[old])<200 for idx in fresh for old in endpoints):
                        continue
                    found.append(row)
                    break
                if found:
                    break
            if not found:
                break
            chosen = found[0]
            a,b = chosen["a"],chosen["b"]
            picked.append(chosen)
            endpoints.update((a,b))
            all_saved.update((a,b))
            contexts.add(cl[a])
            phi_episodes.add((r[b],epoch[b]))
            desc = {"pair_id":f"B_{name}_{len(picked):02d}","target":name,"target_dihedral":target,
                    "i":a,"j":b,"state_a":CHART_LABELS[cl[a]],"state_b":CHART_LABELS[cl[b]],
                    "matching_tier":chosen["tier"],"geometry_score":chosen["score"],
                    "target_change_abs_deg":abs(wrap(frame.at[b,target]-frame.at[a,target])),
                    "backbone_RMSD_A":chosen["backbone_rmsd"],"heavy_RMSD_A":chosen["full_rmsd"],
                    "backbone_torsion_RMS_difference_deg":chosen["bb_angle_rms"],
                    "backbone_torsion_max_difference_deg":chosen["bb_angle_max"],
                    "ring_Q_abs_difference_A":chosen["ring_Q_gap"],"ring_theta_abs_difference_deg":chosen["ring_theta_gap"],
                    "reused_A_endpoints":(a in dataset_a)+(b in dataset_a),"different_replica":r[a]!=r[b],
                    "same_replica_time_separation_ps":abs(time[a]-time[b]) if r[a]==r[b] else None,
                    "visit_a":visit[a],"visit_b":visit[b],"phi_episode_a":epoch[a],"phi_episode_b":epoch[b],
                    **{f"{k}_abs_difference_deg":float(v) for k,v in zip(controls+list(BACKBONE),chosen["control_gaps"])}}
            results.append(desc)
        print(f"{name}: {len(picked)} matched pairs, {sizes[-1]['preferred_pairs']} preferred candidates",flush=True)
    return results,sizes
