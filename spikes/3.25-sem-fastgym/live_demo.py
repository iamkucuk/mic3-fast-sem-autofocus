#!/usr/bin/env python3
"""Live CPU demo: leave-session-out CNN (FP16-weight ONNX) + PhysicsAFAS + restart on real SEM frames.

    python spikes/3.25-sem-fastgym/live_demo.py            # judges: needs numpy, opencv-python, onnxruntime

Unlike ``replay.py`` (which recomputes tables from logged outcomes), this runs the controller
itself: every CNN output comes from ``onnxruntime`` on the CPU and every focus score from
``controller.compute_physics_metrics`` on the real micrographs.

What it reads (all committed, about 28 MB + the demo frames):
- ``bundle/cnn_pm2_<session>.fp16.onnx``: the 7 leave-session-out 3-frame CNNs, weights stored as
  float16 and cast to float32 inside the graph (compute stays float32).
- ``bundle/demo_<volume>.npz``: the recorded micrographs (uint8, 388x388; no synthesised margin frames) that a few episodes acquire, the
  episodes' start points, the method run at each cap, and the outcome the table simulator logged.
  The frames come from the CC BY 4.0 SEM-FASTGym V1.0 dataset (attribution in THIRD_PARTY.md);
  only frames the demo episodes visit are included, unchanged.

The demo simulator follows the benchmark's rules (start frame = step 1, every move costs 1 step,
``stop()`` succeeds only at the optimum). If an episode asks for a frame that is not in the file,
it stops with an error: that would mean the live CNN chose a different path than when the frames
were recorded.

``--record`` (developers only; needs the dataset and the upstream package) rebuilds the demo file.

Scope (Wave 4): the episodes run the candidates the ``979b1fe`` bounded-jump pool picks for this
session. The unified 61-candidate controller (replay section 14) makes the same pick at cap 50 but
picks Idea C candidates at caps 25 and 15, which this demo does not run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
BUNDLE = _THIS_DIR / "bundle"


class DemoSim:
    """Benchmark episode rules over a dict of real frames keyed by absolute lattice offset."""

    def __init__(self, frames: dict, half: tuple[int, int, int], max_steps: int, margin: int = 2):
        self.frames, self.half, self.max_steps, self.margin = frames, half, int(max_steps), margin

    def reset(self, start):
        self._start = tuple(int(v) for v in start)
        self._pos = self._img_pos = self._start
        self._steps, self._done, self.outcome = 1, False, None
        return self.image

    @property
    def rel_pos(self):
        return tuple(self._pos[a] - self._start[a] for a in range(3))

    @property
    def steps_remaining(self):
        return max(0, self.max_steps - self._steps)

    @property
    def done(self):
        return self._done

    @property
    def image(self):
        if self._img_pos not in self.frames:
            raise KeyError(f"frame {self._img_pos} is not in the demo file (the live run left the recorded path)")
        return self.frames[self._img_pos]

    def step(self, dz=0, dx=0, dy=0):
        if self._done:
            raise RuntimeError("episode already done")
        if self._steps >= self.max_steps:
            self._done, self.outcome = True, "truncated"
            return self.image, True, {}
        tgt = (self._pos[0] + int(dz), self._pos[1] + int(dx), self._pos[2] + int(dy))
        self._steps += 1
        self._pos = tgt
        if not all(abs(tgt[a]) <= self.half[a] + self.margin for a in range(3)):
            self._done, self.outcome = True, "left_area"
            return None, True, {}
        self._img_pos = tgt
        return self.image, False, {}

    def move_to(self, rz, rx, ry):
        c = self.rel_pos
        return self.step(int(rz) - c[0], int(rx) - c[1], int(ry) - c[2])

    def stop(self):
        if not self._done:
            self._done = True
            self.outcome = "success" if self._pos == (0, 0, 0) else "wrong_stop"
        return self.outcome


def build_controller(spec: str, onnx_path: Path):
    """``jump:cnn_pm2:pm2[:<physics config>][:clip<N>]`` or
    ``restart:cnn_pm2:pm2:<gate>[:<physics config>][:clip<N>]`` (clipN bounds the start-time jump)."""
    import numpy as np
    import onnxruntime as ort

    import experiments as ex
    from cnn_jump import VARIANTS, preprocess

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def predict(frames, sim):
        return tuple(float(v) for v in sess.run(None, {"x": preprocess(list(frames))[None]})[0][0])

    parts, clip = ex._split_clip(spec.split(":"))
    dzs = VARIANTS[parts[2]]
    if parts[0] == "restart":
        kw = ex.physics_configs()[parts[4]] if len(parts) > 4 else {}
        return ex.make_jump_restart(dzs, predict, int(parts[3]), phys_kwargs=kw, jump_clip=clip), np
    kw = ex.physics_configs()[parts[3]] if len(parts) > 3 else {}
    return ex.make_jump_then_physics(dzs, predict, phys_kwargs=kw, jump_clip=clip), np


def run_demo(path: Path) -> int:
    import numpy as np

    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    frames = {tuple(int(v) for v in o): d["frames"][i] for i, o in enumerate(d["offsets"])}
    half = tuple(meta["half"])
    print(f"Demo volume {meta['volume']} (session {meta['session']}, left out of its CNN fold; development, not blind), "
          f"{len(frames)} real frames, {len(meta['episodes'])} episodes\n")
    print("Methods: the 979b1fe bounded-jump pool's leave-session-out picks (the unified controller picks the same "
          "at cap 50 and Idea C at caps 25 / 15; Idea C is not run here).\n")
    print("| Cap | Start (z, x, y) | Method (chosen leave-session-out) | Live outcome | Steps | Final L1 | Logged (table sim) | Same? |")
    print("|---:|---|---|---|---:|---:|---|---|")
    same = 0
    t0 = time.time()
    ctl_cache = {}
    for ep in meta["episodes"]:
        spec, cap = ep["spec"], ep["cap"]
        if spec not in ctl_cache:
            ctl_cache[spec], _ = build_controller(spec, BUNDLE / f"cnn_pm2_{meta['session']}.fp16.onnx")
        sim = DemoSim(frames, half, cap)
        sim.reset(ep["start"])
        ctl_cache[spec](sim)
        if not sim.done:
            sim.stop()
        fin = sum(abs(v) for v in sim._pos)
        live = [sim.outcome, sim._steps, fin]
        ok = live == ep["logged"]
        same += ok
        print(f"| {cap} | {tuple(ep['start'])} | {spec} | {live[0]} | {live[1]} | {live[2]} | "
              f"{ep['logged'][0]}, {ep['logged'][1]} steps, L1 {ep['logged'][2]} | {'yes' if ok else 'NO'} |")
    dt = time.time() - t0
    print(f"\n{same} of {len(meta['episodes'])} live episodes match the logged table-simulator outcome "
          f"(outcome, steps, final L1); {dt:.1f} s on CPU.")
    return 0 if same == len(meta["episodes"]) else 1


def record(vid: str, starts: list, caps: list, specs: dict, out: Path) -> None:
    """Run the live controller on the real SEMSimulator, keep every frame it acquires."""
    import os

    import numpy as np

    import experiments as ex
    import fastsim as fs
    from sem_fastgym import SEMSimulator

    man = fs.load_manifest(ex.DATA)
    session = man[vid]["acquired_date"]
    tab = ex.tables()[vid]
    keep: dict = {}
    episodes = []
    for cap in caps:
        spec = specs[cap]
        fn, _ = build_controller(spec, BUNDLE / f"cnn_pm2_{session}.fp16.onnx")
        fast = ex.build_method(spec, cap, tab)
        for st in starts:
            sim = SEMSimulator(ex.DATA, volume_ids=[vid], max_steps=cap, open_world_margin=2)
            sim.reset(volume_id=vid, start=tuple(st))
            real_step = sim.step

            def rec_step(dz=0, dx=0, dy=0, _s=sim, _rs=real_step):
                out_ = _rs(dz, dx, dy)
                pos = tuple(int(v) for v in _s._pos_offset)  # noqa: SLF001 - recorder only
                if not out_[1] or _s.outcome != "left_area":
                    keep[pos] = np.asarray(_s.image)
                return out_

            sim.step = rec_step
            keep[tuple(int(v) for v in st)] = np.asarray(sim.image)
            fn(sim)
            if not sim.done:
                sim.stop()
            fsim = fs.FastSim(tab, cap)
            fsim.reset(tuple(st))
            fast(fsim)
            if not fsim.done:
                fsim.stop()
            r = fsim.result_row()
            episodes.append({"cap": cap, "start": list(st), "spec": spec,
                             "logged": [r["outcome"], r["steps"], r["final_l1"]]})
            print(cap, st, "live", sim.outcome, "table", r["outcome"], r["steps"], flush=True)
    offs = sorted(keep)
    meta = {"volume": vid, "session": session, "half": list(tab.half), "episodes": episodes,
            "source": "SEM-FASTGym V1.0 (Zenodo 10.5281/zenodo.25042491), CC BY 4.0; frames unchanged"}
    np.savez_compressed(out, offsets=np.asarray(offs, dtype=np.int8),
                        frames=np.stack([keep[o] for o in offs]).astype(np.uint8), meta=json.dumps(meta))
    print("wrote", out, len(offs), "frames", round(os.path.getsize(out) / 1e6, 2), "MB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo", type=Path, default=None, help="demo file (default: the one in bundle/)")
    ap.add_argument("--record", action="store_true", help="developers: rebuild the demo file from the dataset")
    ap.add_argument("--volume", default="vol_25")
    ap.add_argument("--starts", default="[]", help="JSON list of absolute starts (record mode)")
    ap.add_argument("--specs", default="{}", help='JSON {"cap": "spec"} (record mode)')
    a = ap.parse_args(argv)
    if a.record:
        specs = {int(k): v for k, v in json.loads(a.specs).items()}
        record(a.volume, json.loads(a.starts), sorted(specs, reverse=True), specs,
               a.demo or BUNDLE / f"demo_{a.volume}.npz")
        return 0
    path = a.demo or next(iter(sorted(BUNDLE.glob("demo_*.npz"))), None)
    if path is None:
        print("no demo file in bundle/", file=sys.stderr)
        return 2
    return run_demo(path)


if __name__ == "__main__":
    raise SystemExit(main())
