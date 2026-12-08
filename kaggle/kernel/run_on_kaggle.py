"""Launcher that runs ON KAGGLE. It is pushed by `python kaggle/kgl.py push`; do not run it by hand.

Kaggle uploads only this file, so kgl.py push writes a copy of it in which the line
marked @JOB@ holds the settings from kaggle/kernel/job.json.

Steps:
1. Print GPU name, torch version and free GPU memory.
2. Use Kaggle's preinstalled transformers. (Pinning 4.41.2 failed on Kaggle's Python 3.13:
   its tokenizers dependency has no wheel there. reid/model.py handles old and new
   transformers versions.)
3. Copy the code from the reid-code dataset to a scratch folder and find Market-1501.
4. Run train.py with the job settings; results go to /kaggle/working/results/<run>/,
   the only place Kaggle keeps after the session ends. A run may carry its own "iters",
   "unfreeze" and "extra" (kgl.py push --plan), which replace or extend the job's.
5. Runs marked "msmt17" are then scored on MSMT17 with eval_cross.py (no retraining).
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile

JOB = None  # @JOB@ (replaced by kgl.py push)

# KGL_LOCAL_TEST=<folder> runs against a fake <folder>/input tree on the laptop (used only to
# test this script without spending GPU quota).
_TEST = os.environ.get("KGL_LOCAL_TEST")
INPUT = os.path.join(_TEST, "input") if _TEST else "/kaggle/input"
WORK = os.path.join(_TEST, "working") if _TEST else "/kaggle/working"
CODE = os.path.join(_TEST, "code") if _TEST else "/tmp/code"
NEEDED = ("bounding_box_train", "bounding_box_test", "query")


def find_dir(test):
    """First folder under INPUT for which test(dirnames, filenames) is true."""
    for root, dirs, files in os.walk(INPUT):
        if test(dirs, files):
            return root
    return None


def copy_code():
    """Copy the reid-code dataset to CODE. With --dir-mode zip, Kaggle may keep the reid/
    folder as an archive, so unpack it if the folder itself is missing."""
    src = find_dir(lambda d, f: "train.py" in f)
    if src is None:
        raise SystemExit(f"train.py not found under {INPUT}: is the reid-code dataset attached?")
    shutil.rmtree(CODE, ignore_errors=True)
    shutil.copytree(src, CODE)
    if not os.path.isdir(os.path.join(CODE, "reid")):
        tmp = CODE + "_unpack"
        for name in ("reid.zip", "reid.tar"):
            path = os.path.join(CODE, name)
            if os.path.exists(path):
                opener = zipfile.ZipFile if name.endswith(".zip") else tarfile.open
                with opener(path) as arc:
                    arc.extractall(tmp)
                inner = os.path.join(tmp, "reid")
                shutil.copytree(inner if os.path.isdir(inner) else tmp, os.path.join(CODE, "reid"))
                break
    if not os.path.exists(os.path.join(CODE, "reid", "model.py")):
        raise SystemExit(f"reid/ package not found in the code dataset (looked in {src})")
    print("code copied from", src, "to", CODE)


def main():
    job = JOB
    if job is None:  # not pushed through kgl.py: read job.json next to this file
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "job.json")) as f:
            job = json.load(f)
    print("job:", json.dumps(job), flush=True)

    import torch
    import transformers
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | python {sys.version.split()[0]}")
    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible. Check enable_gpu in kernel-metadata.json and the accelerator.")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)} | free {free / 2**30:.1f} of {total / 2**30:.1f} GiB", flush=True)

    copy_code()
    data_root = find_dir(lambda d, f: all(n in d for n in NEEDED))
    if data_root is None:
        raise SystemExit(f"Market-1501 folders {NEEDED} not found under {INPUT}")
    for n in NEEDED:
        count = len([f for f in os.listdir(os.path.join(data_root, n)) if f.endswith(".jpg")])
        print(f"{n:>20}: {count} images")
    print("Market-1501 at", data_root, flush=True)

    # One session can train several methods one after another (job["runs"]); a job with a
    # single "method"/"name" (the older form) is one run. A failed run does not stop the
    # later ones, but the session ends with an error so that it is noticed.
    out = os.path.join(WORK, "results")
    runs = job.get("runs") or [{"method": job["method"], "name": job["name"]}]
    failed = []
    for r in runs:
        cmd = [sys.executable, "train.py", "--method", r["method"],
               "--iters", str(r.get("iters", job["iters"])),
               "--unfreeze", str(r.get("unfreeze", job["unfreeze"])), "--name", r["name"],
               "--data", data_root, "--out", out] + job.get("extra", []) + r.get("extra", [])
        print("running:", " ".join(cmd), flush=True)
        if subprocess.run(cmd, cwd=CODE).returncode != 0:
            failed.append(r["name"])

    # Cross-domain scoring of the runs that asked for it and finished training.
    cross = [r["name"] for r in runs if r.get("msmt17") and r["name"] not in failed]
    if cross:
        msmt = find_dir(lambda d, f: "list_query.txt" in f and "list_gallery.txt" in f and "test" in d)
        if msmt is None:
            print(f"MSMT17 (list_query.txt, list_gallery.txt, test/) not found under {INPUT}", flush=True)
            failed.append("msmt17")
        else:
            cmd = [sys.executable, "eval_cross.py", "--runs", *cross, "--data", msmt, "--out", out]
            print("running:", " ".join(cmd), flush=True)
            if subprocess.run(cmd, cwd=CODE).returncode != 0:
                failed.append("msmt17")
    subprocess.run([sys.executable, "make_report.py", out], cwd=CODE, check=False)
    if failed:
        raise SystemExit(f"FAILED runs: {failed}")


if __name__ == "__main__":
    main()
