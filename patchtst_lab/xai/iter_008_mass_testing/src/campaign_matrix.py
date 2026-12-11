"""Emit the queue job lists for the iter_008 stress campaign."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEUES = HERE.parent / "queues"
QUEUES.mkdir(exist_ok=True)


def sx(fe, P, seed=0, ckpt="cv_fold10", threads=4):
    return {"script": "run_sx_one.py",
            "args": ["--ckpt", ckpt, "--fe", fe, "--P", P, "--seed", seed,
                     "--threads", threads]}


def cl(mode, days=16, seed=0, ckpt="cv_fold10", threads=4, **kw):
    args = ["--ckpt", ckpt, "--mode", mode, "--days", days, "--seed", seed,
            "--threads", threads]
    for k, v in kw.items():
        args += [f"--{k}", v]
    return {"script": "run_cl_one.py", "args": args}


def build(ckpt, frontends, threads=4):
    return {"script": "build_keys_all.py",
            "args": ["--ckpt", ckpt, "--frontends", frontends]}


BEST3 = "stft16_8_3x1,stft16_8_9x1,stft8_4_5x1"


def write(name, jobs):
    (QUEUES / f"{name}.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"{name}: {len(jobs)} jobs")


def main():
    # ---- SpectralX on the forward-clean subject -------------------------
    qa = []
    for p in (500, 1000, 2000, 4000, 8000, 16000):
        qa.append(sx("stft8_4_5x1", p))
    for s in (1, 2):
        qa.append(sx("stft8_4_5x1", 4000, s))
    qa += [sx("stft8_4_1x13", 4000), sx("stft8_4_1x13", 4000, 1),
           sx("stft8_4_1x13", 4000, 2), sx("stft16_8_9x1", 1000)]
    write("sx_a", qa)

    qb = []
    for p in (500, 1000, 2000, 4000, 8000, 16000):
        qb.append(sx("stft16_8_3x1", p))
    for s in (1, 2):
        qb.append(sx("stft16_8_3x1", 4000, s))
    qb += [sx("stft32_16_17x1", 4000), sx("stft16_6_3x3", 4000),
           sx("stft16_6_3x3", 4000, 1)]
    write("sx_b", qb)

    qc = []
    for fe in ("stft16_8_1x7",):
        for p in (1000, 2000, 4000, 8000):
            qc.append(sx(fe, p))
        for s in (1, 2):
            qc.append(sx(fe, 4000, s))
    for p in (500, 2000, 4000, 8000):
        qc.append(sx("stft16_8_9x1", p))
    for s in (1, 2):
        qc.append(sx("stft16_8_9x1", 4000, s))
    write("sx_c", qc)

    qd = []
    qd += [sx("stft32_16_1x4", 4000), sx("stft32_16_1x4", 4000, 1),
           sx("stft32_16_17x1", 4000, 1), sx("stft16_6_3x3", 4000, 2),
           sx("stft8_4_5x1", 500, 1), sx("stft16_8_3x1", 1000, 1)]
    write("sx_d", qd)

    # ---- ContraLSP on the forward-clean subject -------------------------
    qcl_a = [cl("snapshot", seed=s) for s in (0, 1, 2)]
    qcl_a += [cl("snapshot", alpha=2.0), cl("snapshot", lr=0.02),
              cl("snapshot", epochs=400), cl("snapshot", hidden=128),
              cl("snapshot", mu_init=2.0), cl("snapshot", nec_weight=0.0),
              cl("lastpatch", seed=0), cl("lastpatch", seed=1)]
    write("cl_a", qcl_a)

    qcl_b = [cl("scope", 16, s) for s in (0, 1, 2)]
    qcl_b += [cl("scope", 16, alpha=2.0), cl("scope", 16, beta=2.0),
              cl("scope", 16, delta=1.0), cl("scope", 16, mu_init=2.0),
              cl("scope", 16, lr=0.02), cl("scope", 16, hidden=128),
              cl("scope", 16, nec_weight=0.0),
              cl("scope", 4, 1), cl("scope", 4, 2), cl("scope", 8, 0)]
    write("cl_b", qcl_b)

    qcl_c = [cl("scope", 4, 0), cl("scope", 8, 1),
             cl("scope", 20, 0), cl("scope", 32, 0), cl("scope", 32, 1),
             cl("scope", 48, 0), cl("scope", 48, 1), cl("lastpatch", seed=2)]
    write("cl_c", qcl_c)

    # ---- checkpoint transfer ------------------------------------------
    builds = [build(c, BEST3) for c in ("final_all", "all_s1", "cv_s1", "cv_s2")]
    write("transfer_build", builds)

    tsx_a = [sx("stft8_4_5x1", 4000, ckpt="final_all"),
             sx("stft16_8_9x1", 4000, ckpt="final_all"),
             sx("stft8_4_5x1", 4000, ckpt="all_s1"),
             sx("stft16_8_9x1", 4000, ckpt="all_s1")]
    write("transfer_sx_a", tsx_a)
    tsx_b = []
    for c in ("cv_s1", "cv_s2"):
        tsx_b += [sx("stft8_4_5x1", 4000, ckpt=c), sx("stft16_8_9x1", 4000, ckpt=c)]
    write("transfer_sx_b", tsx_b)

    tcl = []
    for c in ("final_all", "all_s1", "cv_s1", "cv_s2"):
        tcl += [cl("snapshot", ckpt=c), cl("scope", 16, ckpt=c)]
    write("transfer_cl", tcl)


if __name__ == "__main__":
    main()
