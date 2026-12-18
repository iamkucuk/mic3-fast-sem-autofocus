#!/usr/bin/env python3
"""Replay of the 7-fold 5-crop DeepFocus baseline (DeepFocus5): standard library only.

    python3 replay_deepfocus5.py --replay   # verify digests, recompute every number; exit 0 / 1
    python3 replay_deepfocus5.py --write    # (once, after eval_deepfocus5.py) write the results JSON

``--replay``:
1. Checks the SHA-256 of every input (fold predictions, training logs, ONNX files, episode log,
   scripts, results JSON). Any changed byte exits 1.
2. Zero leakage: each fold file holds exactly the volumes of its held-out session (from
   ``train_log_<session>.json`` and ``../logs/volumes_meta.csv``); the 7 files partition the 40
   volumes; each ONNX file's SHA-256 equals the one its training log recorded.
3. Recomputes per-fold held-out lattice 5-crop MAE for DeepFocus5 and for predicting zero, checks
   them against the training logs, and names every fold where DeepFocus5 is worse than zero.
4. Recomputes exact-optimum success of every arm at caps 50 / 25 / 15 on Full-40 (25,346 starts)
   and Blind-14 (vol_18..vol_31, 10,206 starts), plus a leave-session-out choice among the 4
   iterated arms (for each held-out session, the arm with most successes on the other 6 sessions;
   ties go to the earlier arm), and checks all of it against the results JSON.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent

SESSIONS = ("2026-03-29", "2026-04-03", "2026-08-24", "2026-08-27", "2026-10-08", "2026-10-29", "2026-10-31")
CAPS = (50, 25, 15)
ARMS = ("df5:3:plain", "df5:3:rtb", "df5:all:plain", "df5:all:rtb", "df5:3:polish", "df5:all:polish")
ITER_ARMS = ARMS[:4]
BLIND14 = tuple("%02d" % i for i in range(18, 32))
N_STARTS = {"full40": 25346, "blind14": 10206}
CPU_CAP_S = 60.0

F_EPI = "logs/deepfocus5_episodes.csv.gz"
F_RUN = "logs/deepfocus5_run.json"
F_RESULTS = "logs/deepfocus5_results.json"
F_META = "../logs/volumes_meta.csv"

# Digests of every file the evaluation read or wrote (filled in after the single 40-volume run).
EXPECTED_SHA256 = {
    "raw/deepfocus5_2026-03-29.fp16.onnx": "bbc3059dd4a006cade84d33a4d4ca36804801bc5de0d99295dd23299a28f7ae5",
    "raw/deepfocus5_2026-04-03.fp16.onnx": "bb90245f80972d82bbb14389081dad6f38f673f3437e1957f718784d33f43a2b",
    "raw/deepfocus5_2026-08-24.fp16.onnx": "b6fb06df385565b654f6736ce7062d3776ff21ad9707975782583dc9cc42096b",
    "raw/deepfocus5_2026-08-27.fp16.onnx": "356e8353e49bad984f341a448b9c89449c65c51eb7444c4587decda5d80bcd23",
    "raw/deepfocus5_2026-10-08.fp16.onnx": "19329b6d4a46d932db8b8c7f392dde7a5110aa76e13ccaa4331f4342358a702e",
    "raw/deepfocus5_2026-10-29.fp16.onnx": "7d62b0ddfafc0b67efffd3e63cc5b4648ff53756880c9fbb2dfb1ed4591805e4",
    "raw/deepfocus5_2026-10-31.fp16.onnx": "c21b3198dba83f3e023625b6bf20c3ef1e5af2b63859d15641b11364d96aad36",
    "raw/pred_deepfocus5_2026-03-29.csv": "f755ce9d6f49b62fe75d8bb439bcf575bbfb0106eddfe86ab306b2dd8b18fbcd",
    "raw/pred_deepfocus5_2026-04-03.csv": "54da5a862e597c65857e6e2b191438f93771d07d704b2b9e0b7b66b4c1996771",
    "raw/pred_deepfocus5_2026-08-24.csv": "6ee7ed25254a4c5c3702d55c3b5999f4f89afb3cdcc1e3140bc9145a10e49c2f",
    "raw/pred_deepfocus5_2026-08-27.csv": "471fbe3f251c3ac0da046c74e05a77de58863ca0ec324ad3b74c3a09f7505e87",
    "raw/pred_deepfocus5_2026-10-08.csv": "b6ee13d4963edaad9fa623db0dded0fdf2bd0a4115e38ca9aa84acd0ece7864c",
    "raw/pred_deepfocus5_2026-10-29.csv": "caace414b2327c6f063710ed4899adf3dde07b37f3b7eba81f1b5bdd3a3eb483",
    "raw/pred_deepfocus5_2026-10-31.csv": "d1b9e05d0169d452201e0d28d457d67b5246584c258e81991075914fa2e8cdeb",
    "raw/train_log_2026-03-29.json": "4c9c2447b7aa35f16d5ae4c568cee8016eed8f7afc07a483238fe7a9506c372a",
    "raw/train_log_2026-04-03.json": "5434e5acbef7ba3c550fdd800bbb61303b9a3c26dc3be65ea3e71f521fe57c19",
    "raw/train_log_2026-08-24.json": "220a373ab2ac313b4a8f6d42bfc5360087ad1e0a6d0bb5be0b0bc52036b55402",
    "raw/train_log_2026-08-27.json": "3fbf0867ff37d45c62979065c62d9ae799f276abb1629926d12e3a02527c4bf2",
    "raw/train_log_2026-10-08.json": "93a91950d1184a2251528699e587820106a00f6e4d71a10fa067c1e87ff2f20b",
    "raw/train_log_2026-10-29.json": "818502c22aa508d6cd0285aac7ff04b3a7c6fa9bbf8c30cc02f8f23231fb7055",
    "raw/train_log_2026-10-31.json": "a1f5daa7f73f13bd4a307c6dd82c7e1ce39c7a72e824fb211abb757da20f2f85",
    "raw/train_log_deepfocus5.json": "f339c0d83d130405a1548da22064f229102acafdd836116fa4d913109397dcd5",
    "logs/deepfocus5_episodes.csv.gz": "d9a2c91ac6b08e82734ebd616393e812280ba5b5992cb71e5c894904b29841fd",
    "logs/deepfocus5_run.json": "a96c8664e7c6a456b884ea59c30608be80af51c36507e4d2571d6f56fca1a64e",
    "logs/deepfocus5_results.json": "713513a181c686b273307bf7d5a6f9dcfc08487905168f343a5b4f40b8547089",
    "eval_deepfocus5.py": "1ef749d33479d371ca058a5750de1bdaf1d265602ac57faf6f7196399019b365",
    "train_deepfocus5_rtx3090.py": "241d4dcc46b8973ade47edad8cd11a68974db358fb8239d41d6fb2b83ad95f30",
    "../logs/volumes_meta.csv": "f99a53e4448da91a34a0ed40662b3c7af30d5802077cb3e8dc4adf319f09b1e0",
    "../logs/pervolume_all_configs.csv.gz": "209fa8d53601668fd9f8edad446464473487721acc9179f2eabf5aa7ff2ded84",
    "../sota_baselines.py": "fe4c48587934d233c83fe1fa1b1470e281fab9016b72bd5b89a3a488d66fdb42",
    "../experiments.py": "5c74683c5d11799fd376fd6b65afb014a1d755628740b3457f88a7f8475550fc",
    "../fastsim.py": "2254c4ee60430f773a37022ca2a83dab7ed5237d948b9a35192e46ac0211ad7f",
    "../controller.py": "a22885403d8d3891be38d1ee6d80032e2057afd1a7b74ee57ba50f320090a892",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fail(msg: str) -> int:
    print("FAIL: " + msg)
    return 1


def fold_mae(root: Path) -> list[dict]:
    with (root / F_META).open(encoding="utf-8") as fh:
        session_of = {r["volume_id"]: r["acquired_date"] for r in csv.DictReader(fh)}
    seen: set[str] = set()
    out = []
    for s in SESSIONS:
        log = json.loads((root / ("raw/train_log_%s.json" % s)).read_text(encoding="utf-8"))
        rows = []
        with (root / ("raw/pred_deepfocus5_%s.csv" % s)).open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append((r["volume_id"], int(r["z"]), int(r["x"]), int(r["y"]),
                             float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"])))
        vols = sorted({r[0] for r in rows})
        want = sorted(v for v, d in session_of.items() if d == s)
        if vols != want or vols != sorted(log["held_out_volumes"]) or log["held_out_session"] != s:
            raise ValueError("fold %s: volumes %s are not exactly its held-out session %s" % (s, vols, want))
        if seen & set(vols):
            raise ValueError("fold %s: volume in two folds" % s)
        seen |= set(vols)
        onnx = root / ("raw/" + log["onnx_file"])
        if sha256_file(onnx) != log["onnx_sha256"] or onnx.stat().st_size != log["onnx_bytes"]:
            raise ValueError("fold %s: ONNX file differs from its training log" % s)
        # lattice half-extent from the file itself: x, y span the 2-step margin, [-h-2, h+2]
        half = {v: max(abs(r[2]) for r in rows if r[0] == v) - 2 for v in vols}
        n = 0
        m_sum = z_sum = 0.0
        for v, z, x, y, dz, dx, dy in rows:
            h = half[v]
            if abs(z) <= h and abs(x) <= h and abs(y) <= h:
                n += 1
                m_sum += (abs(dz + z) + abs(dx + x) + abs(dy + y)) / 3.0
                z_sum += (abs(z) + abs(x) + abs(y)) / 3.0
        mae, zero = round(m_sum / n, 4), round(z_sum / n, 4)
        if n != log["n_test_lattice"] or mae != log["test_lattice_5crop_mae"] or zero != log["predict_zero_mae"]["held_out_lattice"]:
            raise ValueError("fold %s: recomputed MAE (%d, %.4f, %.4f) differs from its training log" % (s, n, mae, zero))
        # 3-decimal values for display, rounded from the unrounded means (the 4-decimal log values sit on
        # rounding halves for 2 folds, so re-rounding them would be ambiguous)
        out.append({"session": s, "volumes": len(vols), "lattice_points": n, "deepfocus5_mae": mae,
                    "predict_zero_mae": zero, "deepfocus5_mae_3dp": round(m_sum / n, 3),
                    "predict_zero_mae_3dp": round(z_sum / n, 3), "worse_than_zero": mae > zero})
    if len(seen) != 40:
        raise ValueError("folds cover %d volumes, not 40" % len(seen))
    return out


def episode_tables(root: Path) -> dict:
    with (root / F_META).open(encoding="utf-8") as fh:
        session_of = {r["volume_id"][4:]: r["acquired_date"] for r in csv.DictReader(fh)}
    # succ[arm][cap][session] and n[cap][session]
    succ = {a: {c: {s: 0 for s in SESSIONS} for c in CAPS} for a in ARMS}
    n = {c: {s: 0 for s in SESSIONS} for c in CAPS}
    blind = {a: {c: 0 for c in CAPS} for a in ARMS}
    n_blind = {c: 0 for c in CAPS}
    with gzip.open(root / F_EPI, "rt", encoding="utf-8") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        if head != ["cap", "volume", "z", "x", "y", *ARMS]:
            raise ValueError("episode log header")
        for r in rd:
            c, v = int(r[0]), r[1]
            s = session_of["%s" % v]
            n[c][s] += 1
            b = v in BLIND14
            n_blind[c] += b
            for a, cell in zip(ARMS, r[5:]):
                if cell[0] not in "SWTL":
                    raise ValueError("cell %r" % cell)
                if cell[0] == "S":
                    succ[a][c][s] += 1
                    blind[a][c] += b
    for c in CAPS:
        if sum(n[c].values()) != N_STARTS["full40"] or n_blind[c] != N_STARTS["blind14"]:
            raise ValueError("start counts at cap %d" % c)

    def rate(k, d):
        return [k, d, round(100.0 * k / d, 2)]

    rows = {}
    for a in ARMS:
        rows[a] = {"full40": {str(c): rate(sum(succ[a][c].values()), N_STARTS["full40"]) for c in CAPS},
                   "blind14": {str(c): rate(blind[a][c], N_STARTS["blind14"]) for c in CAPS}}
    # leave-session-out choice among the 4 iterated arms
    choice = {}
    lso = {"full40": {}, "blind14": {}}
    for c in CAPS:
        picks = {}
        k_full = k_blind = 0
        for s in SESSIONS:
            best = max(ITER_ARMS, key=lambda a: (sum(v for t, v in succ[a][c].items() if t != s), -ITER_ARMS.index(a)))
            picks[s] = best
            k_full += succ[best][c][s]
            if s in ("2026-10-08", "2026-10-29"):
                k_blind += succ[best][c][s]
        choice[str(c)] = picks
        lso["full40"][str(c)] = rate(k_full, N_STARTS["full40"])
        lso["blind14"][str(c)] = rate(k_blind, N_STARTS["blind14"])
    rows["lso_choice_iter"] = lso
    return {"rates": rows, "lso_picks": choice}


def compute(root: Path) -> dict:
    return {"folds": fold_mae(root), **episode_tables(root)}


def _print(doc: dict) -> None:
    print("Per-fold leave-session-out lattice 5-crop MAE (grid steps per axis; lower is better):")
    for f in doc["folds"]:
        print("  %s  %d vols  %5d pts  DeepFocus5 %.4f  predict-zero %.4f  %s"
              % (f["session"], f["volumes"], f["lattice_points"], f["deepfocus5_mae"], f["predict_zero_mae"],
                 "WORSE than zero" if f["worse_than_zero"] else "better than zero"))
    worse = [f["session"] for f in doc["folds"] if f["worse_than_zero"]]
    print("Folds where DeepFocus5 is worse than predicting zero: %d (%s)" % (len(worse), ", ".join(worse) or "none"))
    print("Exact-optimum success, % (development; caps 50 / 25 / 15):")
    for a, r in doc["rates"].items():
        print("  %-16s Full-40 %s   Test-14 %s" % (
            a, " / ".join("%6.2f" % r["full40"][str(c)][2] for c in CAPS),
            " / ".join("%6.2f" % r["blind14"][str(c)][2] for c in CAPS)))
    for c in CAPS:
        print("  LSO picks at cap %d: %s" % (c, ", ".join("%s=%s" % kv for kv in doc["lso_picks"][str(c)].items())))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.write:
        doc = compute(_THIS_DIR)
        doc["run"] = json.loads((_THIS_DIR / F_RUN).read_text(encoding="utf-8"))
        (_THIS_DIR / F_RESULTS).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        _print(doc)
        return 0
    if not args.replay:
        ap.print_usage()
        return 2
    t0 = time.process_time()
    for rel, want in EXPECTED_SHA256.items():
        p = _THIS_DIR / rel
        if not p.is_file():
            return _fail("missing file " + rel)
        got = sha256_file(p)
        if got != want:
            return _fail("SHA-256 mismatch for %s: got %s" % (rel, got))
    print("SHA-256: %d of %d files match" % (len(EXPECTED_SHA256), len(EXPECTED_SHA256)))
    doc = json.loads((_THIS_DIR / F_RESULTS).read_text(encoding="utf-8"))
    try:
        got = json.loads(json.dumps(compute(_THIS_DIR), sort_keys=True))
    except (ValueError, KeyError) as e:
        return _fail("recompute: %s" % e)
    for k in ("folds", "rates", "lso_picks"):
        if got[k] != doc[k]:
            return _fail("%s differ from the results JSON" % k)
    run = doc["run"]
    if run["anchor"]["rows_differing"] != 0 or run["anchor"]["rows_checked"] != 120:
        return _fail("recorded anchor parity")
    print("Zero leakage: 7 folds = 7 sessions, 40 volumes, ONNX digests match the training logs")
    print("Recorded anchor: cnniter:p2:3:plain re-run, %d of %d volume x cap rows differ"
          % (run["anchor"]["rows_differing"], run["anchor"]["rows_checked"]))
    _print(got)
    cpu = time.process_time() - t0
    if cpu > CPU_CAP_S:
        return _fail("CPU %.1f s over the %.0f s cap" % (cpu, CPU_CAP_S))
    print("PASS (%.2f s CPU)" % cpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
