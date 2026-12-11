"""Run a JSON list of {script,args} jobs sequentially."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    jobs_path = Path(sys.argv[1])
    log_path = Path(sys.argv[2]) if len(sys.argv) > 2 else jobs_path.with_suffix(".log")
    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    t0 = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        for i, job in enumerate(jobs, 1):
            cmd = [sys.executable, str(HERE / job["script"])] + [str(a) for a in job["args"]]
            log.write(f"\n===== [{i}/{len(jobs)}] {time.time()-t0:.0f}s {' '.join(cmd)}\n")
            log.flush()
            t = time.time()
            r = subprocess.run(cmd, cwd=str(HERE), env=env, stdout=log,
                               stderr=subprocess.STDOUT)
            log.write(f"===== done rc={r.returncode} wall={time.time()-t:.0f}s\n")
            log.flush()
            print(f"[queue {jobs_path.name}] {i}/{len(jobs)} rc={r.returncode} "
                  f"{time.time()-t:.0f}s {Path(job['script']).stem}", flush=True)
    print(f"[queue {jobs_path.name}] finished in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
