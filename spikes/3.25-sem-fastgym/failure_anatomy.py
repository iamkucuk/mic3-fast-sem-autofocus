"""Kill-tests A2 and B (2026-12-15): why the 4 hard volumes fail, and can a gate see it from paid frames?

    $PY spikes/3.25-sem-fastgym/failure_anatomy.py        # needs the dataset, the feature cache and scikit-learn

Writes ``logs/failure_anatomy.json`` (recorded, not recomputed by ``replay.py``) and prints the tables.

**A2, per-volume indices (40 volumes).** Defined, with their expected sign, before they were computed.
Target: per-volume cap-15 failure rate of Ours as committed in 66c8736 (secondary: cap 50). Hard set for
the AUC, fixed by the task: vol_21, vol_16, vol_24, vol_13 against the other 36. Pass: Spearman rho >= 0.60
(sign-corrected) AND AUC >= 0.90 for the same index. Only recorded lattice points are used, never the
synthesised margin. Every index uses the optimum's location, so these are oracle diagnostics, not features
a controller could use.

- ``L1`` (+) strict 6-neighbour local maxima of the lmin_ms score on the lattice, the optimum excluded
- ``L2`` (+) share of lattice points whose steepest-ascent path ends on a maximum other than the optimum
- ``L3`` (+) largest topographic prominence of such a false maximum / the volume's score range
- ``L4`` (+) (highest lattice score - score at the optimum) / score range
- ``C1`` (+) best-focus frame: (l1 - l2) / (l1 + l2) of the image-mean structure tensor (sigma 2)
- ``C2`` (+) best-focus frame: mean per-pixel coherence (gradient sigma 1, window sigma 8)
- ``N1`` (-) best-focus frame: mean power at 0.06-0.17 cycles/px / white-noise floor (0.42-0.5 cycles/px)
- ``J1`` (-) min over the 6 axis neighbours of the one-step score drop / its standard error over 4 quadrants
- ``J2`` (-) min over the 3 axes of the mean drop of the two neighbours / its 4-quadrant standard error

**B, gate on paid frames (strict 7-fold leave-session-out).** Label: cap-50 wrong stop. Features: the CNN's 3
start frames (p - 2z, p, p + 2z: cached per-frame features and the CNN output on them) and the frames at
stop point q +/- 1z when the episode acquired both (else missing). Every threshold is set inside the
training fold at a 15% training flag rate.

- ``B1`` logistic regression on the start-frame features
- ``B2`` gradient-boosted trees on start-frame + wobble features
- ``B3`` wobble-only: |w(q + 1z) - w(q - 1z)|, w = ellipticity * (cos 2 theta, sin 2 theta); missing = not flagged

Pass: held-out flag rate <= 15% and >= 80% of the wrong stops caught.
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import experiments as ex  # sets one thread per process before numpy / OpenCV load

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import controller as ctl  # noqa: E402
import fastsim as fs  # noqa: E402

LOGS = Path(__file__).resolve().parent / "logs"
HARD = ("vol_21", "vol_16", "vol_24", "vol_13")
HARD15 = ("vol_14", "vol_16", "vol_17", "vol_21", "vol_24")
SIGN = {"L1": +1, "L2": +1, "L3": +1, "L4": +1, "C1": +1, "C2": +1, "N1": -1, "J1": -1, "J2": -1}
NB = [(a, s) for a in range(3) for s in (-1, 1)]
MID_RINGS = [4, 5, 6, 7]  # fastsim.PD_RING_EDGES 0.06-0.17 cycles/px
CNN_C = ["jump:cnn_pm2:pm2", "jump:cnn_pm2:pm2:sens_max_excursion_m50"]
OURS = CNN_C + ex.RESTART + ex.RESTART_ME3  # the 10 candidates of Ours in 66c8736
A1_POOL = OURS + ex.CLIPPED


def _session() -> dict[str, str]:
    with (LOGS / "volumes_meta.csv").open() as fh:
        return {r["volume_id"]: r["acquired_date"] for r in csv.DictReader(fh)}


SESSION = _session()
SESSIONS = sorted(set(SESSION.values()))


def _rows(spec: str, cap: int):
    d = np.load(ex.EPI / f"{spec.replace(':', '__')}__cap{cap}.npz")
    return d["rows"], d["vol"]


def loso_choice(cap: int, cands: list[str]) -> dict[str, str]:
    """Per held-out session, the candidate with most successes on the other 6 (ties -> earlier), as replay.py."""
    succ = {}
    for c in cands:
        r, v = _rows(c, cap)
        succ[c] = {vid: int((r[v == i][:, 3] == 0).sum()) for i, vid in enumerate(ex.VIDS)}
    return {s: max(cands, key=lambda c: (sum(succ[c][v] for v in ex.VIDS if SESSION[v] != s), -cands.index(c)))
            for s in SESSIONS}


def failure_rate(cap: int, cands: list[str]) -> dict[str, float]:
    ch = loso_choice(cap, cands)
    out = {}
    for i, vid in enumerate(ex.VIDS):
        r, v = _rows(ch[SESSION[vid]], cap)
        out[vid] = float((r[v == i][:, 3] != 0).mean())
    return out


# --------------------------------------------------------------------------- #
# A2: indices
# --------------------------------------------------------------------------- #

def landscape(d) -> dict:
    offs = [tuple(int(v) for v in o) for o in d["offsets"]]
    half = tuple(int(v) for v in d["half"])
    lat = [i for i, o in enumerate(offs) if all(abs(o[a]) <= half[a] for a in range(3))]
    pos = [offs[i] for i in lat]
    sc = np.array([d["phys"][i][0] for i in lat])
    idx = {p: k for k, p in enumerate(pos)}
    nbrs = []
    for p in pos:
        lst = []
        for a, s in NB:
            q = list(p)
            q[a] += s
            if tuple(q) in idx:
                lst.append(idx[tuple(q)])
        nbrs.append(lst)
    n, o = len(pos), idx[(0, 0, 0)]
    false_max = [k for k in range(n) if k != o and all(sc[k] > sc[j] for j in nbrs[k])]

    def climb(k):
        while True:
            j = max(nbrs[k], key=lambda j: sc[j])
            if sc[j] <= sc[k]:
                return k
            k = j

    catch = float(np.mean([climb(k) != o for k in range(n)]))
    # topographic prominence: add points from high to low; when two peaks' regions meet at a
    # saddle, the lower peak's prominence is its height above that saddle
    parent, top, prom = {}, {}, {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k in np.argsort(-sc):
        parent[k], top[k] = k, k
        roots = sorted({find(j) for j in nbrs[k] if j in parent}, key=lambda r: -sc[top[r]])
        for r in roots[1:]:
            prom[top[r]] = sc[top[r]] - sc[k]
            parent[r] = roots[0]
        if roots:
            parent[k] = roots[0]
    rng = sc.max() - sc.min()
    return {"L1": len(false_max), "L2": catch, "L3": max([prom.get(k, 0.0) for k in false_max], default=0.0) / rng,
            "L4": float((sc.max() - sc[o]) / rng)}


def _quad_scores(img) -> np.ndarray:
    h, w = img.shape
    return np.array([ctl.compute_physics_metrics(img[r:r + h // 2, c:c + w // 2]).score
                     for r in (0, h // 2) for c in (0, w // 2)])


def volume_indices(vid: str) -> dict:
    from sem_fastgym import SEMSimulator

    d = np.load(ex.CACHE / f"{vid}.npz")
    out = {"volume": vid, **landscape(d)}
    offs = [tuple(int(v) for v in o) for o in d["offsets"]]
    i0 = offs.index((0, 0, 0))
    out["N1"] = float(d["spec"][i0].reshape(11, 8)[MID_RINGS].mean() / float(d["floor"][i0]))
    sim = SEMSimulator(ex.DATA, volume_ids=[vid], max_steps=50, open_world_margin=2)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    gi = sim._grid_images  # noqa: SLF001 - recorded lattice frames only
    img0 = gi.image((0, 0, 0))
    g = img0.astype(np.float32)
    s2 = cv2.GaussianBlur(g, (0, 0), 2.0)
    gx = cv2.Sobel(s2, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
    gy = cv2.Sobel(s2, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
    a, b, c = (gx * gx).mean(), (gx * gy).mean(), (gy * gy).mean()
    out["C1"] = float(np.hypot(a - c, 2 * b) / (a + c))
    s1 = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx = cv2.Sobel(s1, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s1, cv2.CV_32F, 0, 1, ksize=3)
    A, B, C = (cv2.GaussianBlur(x, (0, 0), 8.0) for x in (gx * gx, gx * gy, gy * gy))
    out["C2"] = float((np.sqrt((A - C) ** 2 + 4 * B ** 2) / (A + C + 1e-9)).mean())
    q0 = _quad_scores(img0)
    drops = {}
    for ax, s in NB:
        p = [0, 0, 0]
        p[ax] = s
        drops[(ax, s)] = q0 - _quad_scores(gi.image(tuple(p)))
    t = lambda dq: float(dq.mean() / (dq.std(ddof=1) / 2 + 1e-12))  # noqa: E731
    out["J1"] = min(t(dq) for dq in drops.values())
    out["J2"] = min(t(0.5 * (drops[(ax, -1)] + drops[(ax, 1)])) for ax in range(3))
    return out


def _rank(x) -> np.ndarray:
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[o[j + 1]] == x[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y) -> float | None:
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None  # undefined for a constant index
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(score, positive) -> float:
    p = [s for s, f in zip(score, positive) if f]
    n = [s for s, f in zip(score, positive) if not f]
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / (len(p) * len(n))


def rho_interval(x, y, n_boot: int = 10000, seed: int = 0) -> tuple[float, float] | None:
    """95% interval of Spearman rho from resampling the 40 volumes with replacement."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        r = spearman(x[i], y[i])
        if r is not None:
            vals.append(r)
    if not vals:
        return None
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def a2(workers: int) -> dict:
    with ProcessPoolExecutor(workers) as pool:
        vols = list(pool.map(volume_indices, ex.VIDS))
    fr15, fr50 = failure_rate(15, OURS), failure_rate(50, OURS)
    res = {}
    for k, sg in SIGN.items():
        x = [sg * v[k] for v in vols]
        rho = spearman(x, [fr15[v["volume"]] for v in vols])
        ci = rho_interval(x, [fr15[v["volume"]] for v in vols]) if rho is not None else None
        a_ = auc(x, [v["volume"] in HARD for v in vols])
        res[k] = {"sign": sg, "rho_cap15": rho, "rho_cap15_ci95": ci,
                  "rho_cap50": spearman(x, [fr50[v["volume"]] for v in vols]),
                  "auc_hard4": a_, "auc_hard5_cap15": auc(x, [v["volume"] in HARD15 for v in vols]),
                  "pass": bool(rho is not None and rho >= 0.60 and a_ >= 0.90)}
    for v in vols:
        v["cap15_fail"], v["cap50_fail"] = fr15[v["volume"]], fr50[v["volume"]]
    return {"indices": res, "volumes": vols}


# --------------------------------------------------------------------------- #
# B: gate on paid frames
# --------------------------------------------------------------------------- #

def _trace_worker(task):
    spec, cap, vid = task
    tab = ex.tables()[vid]
    fn = ex.build_method(spec, cap, tab)
    out = []
    for st in tab.lattice_starts():
        sim = fs.FastSim(tab, cap)
        sim.reset(st)
        fn(sim)
        if not sim.done:
            sim.stop()
        acq = set(sim.trace) if sim.outcome != "left_area" else set(sim.trace[:-1])
        q = sim._pos
        both = int((q[0] - 1, q[1], q[2]) in acq and (q[0] + 1, q[1], q[2]) in acq)
        out.append((*st, "SWTL".index(ex.OUTCODE[sim.outcome]), *q, both))
    return vid, np.array(out, dtype=np.int16)


def trace(spec: str, cap: int, workers: int):
    """Re-run one spec with the stop point and whether q +/- 1z were acquired (the episode files lack both)."""
    with ProcessPoolExecutor(workers, initializer=ex.tables) as pool:
        res = dict(pool.map(_trace_worker, [(spec, cap, v) for v in ex.VIDS]))
    rows = np.concatenate([res[v] for v in ex.VIDS])
    vol = np.concatenate([[i] * len(res[v]) for i, v in enumerate(ex.VIDS)])
    ref, rv = _rows(spec, cap)
    assert (ref[:, :4] == rows[:, :4]).all() and (rv == vol).all(), "trace differs from the logged episodes"
    return rows, vol


def _frame_feats(d, idx, o) -> list[float]:
    i = idx[o]
    ph, sp, fl = d["phys"][i], d["spec"][i].reshape(11, 8), float(d["floor"][i])
    e, th = ph[3], ph[4]
    return [ph[0], ph[1], ph[2], e, e * np.cos(2 * th), e * np.sin(2 * th), ph[5], ph[6], ph[7], *d["rl"][i],
            np.log(fl + 1e-12), np.log(sp[MID_RINGS].mean() / (fl + 1e-12))]


def _wobble(d, idx, o) -> np.ndarray:
    e, th = d["phys"][idx[o]][3], d["phys"][idx[o]][4]
    return np.array([e * np.cos(2 * th), e * np.sin(2 * th)])


def gate_features(rows, vol):
    pred = {}
    with (ex.RUNS / "pred_cnn_pm2.csv").open() as fh:
        for r in csv.DictReader(fh):
            pred[(r["volume_id"], (int(r["z"]), int(r["x"]), int(r["y"])))] = [
                float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"])]
    X, W = [], []
    for vi, vid in enumerate(ex.VIDS):
        d = np.load(ex.CACHE / f"{vid}.npz")
        idx = {tuple(int(v) for v in o): k for k, o in enumerate(d["offsets"])}
        for r in rows[vol == vi]:
            p = tuple(int(v) for v in r[:3])
            f = [_frame_feats(d, idx, (p[0] + dz, p[1], p[2])) for dz in (-2, 0, 2)]
            c = pred[(vid, p)]
            X.append(sum(f, []) + [f[2][0] - f[1][0], f[0][0] - f[1][0]] + c + [sum(abs(v) for v in c)])
            q = tuple(int(v) for v in r[4:7])
            if r[7]:
                dw = _wobble(d, idx, (q[0] + 1, q[1], q[2])) - _wobble(d, idx, (q[0] - 1, q[1], q[2]))
                W.append([1.0, float(np.hypot(*dw)), *dw])
            else:
                W.append([0.0, np.nan, np.nan, np.nan])
    return np.array(X), np.array(W)


def loso_gate(kind: str, X, W, y, sess):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    flag, score = np.zeros(len(y), bool), np.zeros(len(y))
    for s in SESSIONS:
        tr, te = sess != s, sess == s
        if kind == "B1":
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[tr], y[tr])
            st, se = m.predict_proba(X[tr])[:, 1], m.predict_proba(X[te])[:, 1]
        elif kind == "B2":
            Z = np.hstack([X, W])
            m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Z[tr], y[tr])
            st, se = m.predict_proba(Z[tr])[:, 1], m.predict_proba(Z[te])[:, 1]
        else:
            st, se = np.nan_to_num(W[tr, 1], nan=-1.0), np.nan_to_num(W[te, 1], nan=-1.0)
        thr = np.quantile(st, 0.85)
        flag[te], score[te] = se > thr, se
    return flag, score


def b(spec: str, workers: int) -> dict:
    rows, vol = trace(spec, 50, workers)
    X, W = gate_features(rows, vol)
    y = rows[:, 3] == 1
    sess = np.array([SESSION[ex.VIDS[v]] for v in vol])
    out = {"spec": spec, "episodes": int(len(y)), "wrong_stops": int(y.sum()),
           "stop_pm1_paid": int(W[:, 0].sum()), "stop_pm1_paid_wrong": int(W[y, 0].sum()), "gates": {}}
    for kind in ("B1", "B2", "B3"):
        flag, sc = loso_gate(kind, X, W, y, sess)
        hind = sc > np.quantile(sc, 0.85)
        out["gates"][kind] = {
            "flagged": int(flag.sum()), "flag_rate": float(flag.mean()), "caught": int((flag & y).sum()),
            "recall": float((flag & y).sum() / y.sum()),
            "per_hard_volume": {v: [int((flag & y & (vol == ex.VIDS.index(v))).sum()), int((y & (vol == ex.VIDS.index(v))).sum())]
                                for v in HARD},
            "pass": bool(flag.mean() <= 0.15 and (flag & y).sum() / y.sum() >= 0.80),
            "hindsight_threshold_flag_rate": float(hind.mean()), "hindsight_caught": int((hind & y).sum())}
    D = np.nan_to_num(W[:, 1], nan=-1.0)
    t80 = np.sort(D[y])[int(0.2 * y.sum())]
    out["wobble_hindsight"] = {
        "flag_rate_for_80pct_recall": float((D >= t80).mean()),
        "median_D": {v: [float(np.median(D[(vol == ex.VIDS.index(v)) & y])), float(np.median(D[(vol == ex.VIDS.index(v)) & ~y]))]
                     for v in HARD},
        "median_D_all_successes": float(np.median(D[rows[:, 3] == 0]))}
    return out


def _f(x, nd=3):
    return "undefined" if x is None else f"{x:+.{nd}f}"


def main() -> int:
    warnings.filterwarnings("ignore")
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rep = {"A2": a2(workers)}
    ch50 = loso_choice(50, A1_POOL)
    specs = [OURS[6]] + sorted(set(ch50.values()))  # 66c8736 cap-50 choice, then the A1 choice(s)
    assert loso_choice(50, OURS) == {s: OURS[6] for s in SESSIONS}, "66c8736 cap-50 choice changed"
    rep["B"] = [b(s, workers) for s in specs]
    (LOGS / "failure_anatomy.json").write_text(json.dumps(rep, indent=1) + "\n")

    print("## Kill-test A2: per-volume indices vs failure (40 volumes; oracle diagnostics)\n")
    print("| Index | Expected sign | Spearman rho vs cap-15 failure (95% interval) | AUC hard 4 vs 36 | "
          "AUC cap-15 hard 5 vs 35 | rho vs cap-50 failure | Pass |")
    print("|---|---|---|---:|---:|---:|---|")
    for k, r in rep["A2"]["indices"].items():
        ci = r["rho_cap15_ci95"]
        print(f"| {k} | {'+' if r['sign'] > 0 else '-'} | {_f(r['rho_cap15'])}"
              + (f" ({ci[0]:+.2f} to {ci[1]:+.2f})" if ci else "") + f" | {r['auc_hard4']:.3f} | {r['auc_hard5_cap15']:.3f} | "
              f"{_f(r['rho_cap50'])} | {'PASS' if r['pass'] else 'fail'} |")
    for g in rep["B"]:
        print(f"\n## Kill-test B: {g['spec']} at cap 50: {g['episodes']} episodes, {g['wrong_stops']} wrong stops; "
              f"q +/- 1z both paid in {g['stop_pm1_paid']} episodes ({g['stop_pm1_paid_wrong']} wrong stops)\n")
        print("| Gate | Held-out flag rate (flagged) | Wrong stops caught | Recall | " + " | ".join(HARD) + " | Pass |")
        print("|---|---|---:|---:|" + "---:|" * len(HARD) + "---|")
        for kind, r in g["gates"].items():
            print(f"| {kind} | {r['flag_rate']:.3f} ({r['flagged']}) | {r['caught']}/{g['wrong_stops']} | {r['recall']:.3f} | "
                  + " | ".join(f"{a}/{n}" for a, n in r["per_hard_volume"].values()) + f" | {'PASS' if r['pass'] else 'fail'} |")
        print("\nNot a valid gate (threshold set on the held-out scores, to separate ranking from calibration): "
              + "; ".join(f"{k} flags {r['hindsight_threshold_flag_rate']:.3f}, catches {r['hindsight_caught']}"
                          for k, r in g["gates"].items()))
        w = g["wobble_hindsight"]
        print(f"Wobble D, hindsight: catching 80% of wrong stops needs a flag rate of {w['flag_rate_for_80pct_recall']:.3f}. "
              "Median D (wrong stops / successes): " + ", ".join(f"{v} {a:.3f} / {s:.3f}" for v, (a, s) in w["median_D"].items())
              + f"; all successes {w['median_D_all_successes']:.3f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
