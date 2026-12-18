#!/usr/bin/env python3
"""Recording-day cluster bootstrap for the Challenge 3.25 headline comparisons (standard library only).

Why: the volume bootstraps elsewhere in this spike treat the 40 volumes as independent, but volumes
recorded on the same day share drift and sample conditions. This script resamples the 7 recording
days (``acquired_date`` in ``../logs/volumes_meta.csv``) instead of volumes.

Statistic: pooled exact-optimum success rate of method A minus method B, in percentage points, over
all episodes of the resampled days (episode-weighted, so it equals the difference of the headline
table rates). 10,000 resamples of days with replacement, ``random.Random(0)`` re-seeded for every
(comparison, split, cap); interval = 2.5th to 97.5th percentile. Blind-14 holds only 2 recording
days, so for it only the two single-day differences are reported (a bootstrap over 2 clusters has
3 attainable values and is not an interval).

Reads (episode logs already committed; nothing is re-run):
  ../logs/volumes_meta.csv                                   recording day per volume
  ../pcp_fusion/logs/pcp_polish_episodes.csv.gz              PCP-C3 -> PhysicsAFAS polish
  ../logs/jev_episodes.csv.gz                                System-1 typed head
  ../fairness_rl_polish/logs/rl_phys_polish_episodes.csv.gz  upstream RL -> same PhysicsAFAS polish
  ../logs/episodes_headline.csv.gz                           upstream RL + return-to-best (column rl_rtb)
  ../unified_3regime/logs/unified_3regime_episodes.csv.gz    unified 3-regime controller
Writes (``--write``): logs/day_cluster_bootstrap.json

Usage (from this folder):
  env -i PATH=/usr/bin:/bin /usr/bin/python3 day_cluster_bootstrap.py --replay   # check hashes, recompute, compare; exit 0 / 1
  /usr/bin/python3 day_cluster_bootstrap.py --write                              # rewrite the JSON log
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "logs" / "day_cluster_bootstrap.json"
CAPS = (50, 25, 15)
N_BOOT = 10_000
SEED = 0
BLIND14 = tuple(range(18, 32))
ALL40 = tuple(range(1, 41))

F_META = "../logs/volumes_meta.csv"
F_POLISH = "../pcp_fusion/logs/pcp_polish_episodes.csv.gz"
F_S1 = "../logs/jev_episodes.csv.gz"
F_RLPOL = "../fairness_rl_polish/logs/rl_phys_polish_episodes.csv.gz"
F_HEAD = "../logs/episodes_headline.csv.gz"
F_UNI = "../unified_3regime/logs/unified_3regime_episodes.csv.gz"

# SHA-256 of every input, copied from the committed files (the replays of the parent tracks pin the same values).
SHA256 = {
    F_META: "f99a53e4448da91a34a0ed40662b3c7af30d5802077cb3e8dc4adf319f09b1e0",
    F_POLISH: "edb8de94c7d9ed5aa72eec40392984cb03623c13f858499f7d9ab077a85cd091",
    F_S1: "75fdb4088f15b27d30d89246d6886b9a4d0def47f8b854d4d869f65a63b7a9a9",
    F_RLPOL: "ef5f2fafc1d7a695d7cf77d854028556ee0067a0386428d19ec69f046c685db3",
    F_HEAD: "d42e601f67860133c9a64b7c38f5e27df56b31bfe09f1ebfafecf8f6f77a737b",
    F_UNI: "ade831e272138c16134e942e8c7955ce1fd5ce89ffa14da0c79039508e8e82b0",
}

# (key, method A, method B): every row is "A minus B".
COMPARISONS = (
    ("polish_minus_system1", "polish", "system1"),
    ("polish_minus_rl_polish", "polish", "rl_polish"),
    ("polish_minus_rl_rtb", "polish", "rl_rtb"),
    ("unified_minus_rl_polish", "unified", "rl_polish"),
    ("unified_minus_rl_rtb", "unified", "rl_rtb"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts_oc(rel: str) -> dict:
    """(cap, volume) -> [successes, episodes] from a log with columns cap, vol, oc (oc 0 = success)."""
    out: dict = defaultdict(lambda: [0, 0])
    with gzip.open(HERE / rel, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = out[(int(r["cap"]), int(r["vol"]))]
            c[0] += r["oc"] == "0"
            c[1] += 1
    return dict(out)


def counts_headline(column: str) -> dict:
    """Same, from episodes_headline.csv.gz, whose cells start with S on success."""
    out: dict = defaultdict(lambda: [0, 0])
    with gzip.open(HERE / F_HEAD, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = out[(int(r["cap"]), int(r["volume"]))]
            c[0] += r[column][0] == "S"
            c[1] += 1
    return dict(out)


def pooled_diff(a: dict, b: dict, cap: int, vols) -> float:
    sa = sum(a[(cap, v)][0] for v in vols)
    na = sum(a[(cap, v)][1] for v in vols)
    sb = sum(b[(cap, v)][0] for v in vols)
    nb = sum(b[(cap, v)][1] for v in vols)
    return 100.0 * (sa / na - sb / nb)


def compute() -> dict:
    day = {}
    with open(HERE / F_META, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            day[int(r["volume_id"][4:])] = r["acquired_date"]
    m = {
        "polish": counts_oc(F_POLISH),
        "system1": counts_oc(F_S1),
        "rl_polish": counts_oc(F_RLPOL),
        "rl_rtb": counts_headline("rl_rtb"),
        "unified": counts_oc(F_UNI),
    }
    rates = {}
    for name, d in m.items():
        for split, vols in (("blind14", BLIND14), ("full40", ALL40)):
            s = [sum(d[(c, v)][0] for v in vols) for c in CAPS]
            n = [sum(d[(c, v)][1] for v in vols) for c in CAPS]
            rates[f"{name}:{split}"] = {"successes": s, "episodes": n}

    res: dict = {"statistic": "pooled exact-rate difference A minus B, percentage points",
                 "resampling": f"{N_BOOT} resamples of recording days with replacement, random.Random({SEED}) per row",
                 "days": {}, "counts": rates, "full40_day_bootstrap": {}, "blind14_single_day": {},
                 "full40_single_day": {}}
    for split, vols in (("blind14", BLIND14), ("full40", ALL40)):
        res["days"][split] = {d: [v for v in vols if day[v] == d] for d in sorted({day[v] for v in vols})}
    full_days = res["days"]["full40"]
    for key, a, b in COMPARISONS:
        for cap in CAPS:
            row = f"{key}:{cap}"
            point = pooled_diff(m[a], m[b], cap, ALL40)
            rng = random.Random(SEED)
            names = sorted(full_days)
            boot = []
            for _ in range(N_BOOT):
                vs = [v for d in (rng.choice(names) for _ in names) for v in full_days[d]]
                boot.append(pooled_diff(m[a], m[b], cap, vs))
            boot.sort()
            lo, hi = boot[int(0.025 * N_BOOT)], boot[int(0.975 * N_BOOT) - 1]
            res["full40_day_bootstrap"][row] = [round(point, 2), round(lo, 2), round(hi, 2)]
            for split in ("blind14", "full40"):
                res[f"{split}_single_day"][row] = {d: round(pooled_diff(m[a], m[b], cap, vs), 2)
                                                  for d, vs in res["days"][split].items()}
    return res


def main(argv: list[str]) -> int:
    if argv not in (["--replay"], ["--write"]):
        print(__doc__)
        return 2
    bad = [rel for rel, h in SHA256.items() if h and sha256(HERE / rel) != h]
    unpinned = [rel for rel, h in SHA256.items() if not h]
    if bad or unpinned:
        print(f"FAIL: SHA-256 mismatch {bad}; unpinned {unpinned}")
        return 1
    print(f"1. SHA-256 OK for {len(SHA256)} input logs")
    res = compute()
    if argv == ["--write"]:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {OUT.name}")
    want = json.loads(OUT.read_text(encoding="utf-8"))
    if want != json.loads(json.dumps(res)):
        print("FAIL: recomputed values differ from logs/day_cluster_bootstrap.json")
        return 1
    print("2. Recomputed counts, day bootstrap and single-day differences equal the committed JSON")
    print("\nFull-40, 7 recording days resampled (points, 95% interval):")
    for row, (p, lo, hi) in res["full40_day_bootstrap"].items():
        print(f"  {row:30s} {p:+7.2f} [{lo:+7.2f}, {hi:+7.2f}]  {'above 0' if lo > 0 else 'spans or below 0'}")
    print("\nTest-14 (development), the 2 recording days separately (points):")
    for row, per in res["blind14_single_day"].items():
        print(f"  {row:30s} " + "  ".join(f"{d} {v:+.2f}" for d, v in per.items()))
    print("REPLAY OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
