"""Manual, on-demand Kaggle GPU runs. Nothing here runs unless you call it yourself.

    python kaggle/kgl.py push --method tangent --unfreeze 12 --iters 6000 --name tangent_full [--extra "--seed 1"]
    python kaggle/kgl.py status
    python kaggle/kgl.py fetch
    python kaggle/kgl.py update-code -m "what changed"
    python kaggle/kgl.py quota-note

Every subcommand prints the exact kaggle command it runs. `push` asks for confirmation
(y/N) first, because it uses weekly GPU quota. See kaggle/README_KAGGLE.md.
"""
import argparse
import json
import os
import shlex
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from setup_code_dataset import ROOT, STAGE, UPLOADED_HASH, code_hash, kaggle, mark_uploaded, stage  # noqa: E402

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel")
JOB_FILE = os.path.join(KERNEL_DIR, "job.json")
PUSH_DIR = os.path.join(STAGE, "push")
OUTPUT_DIR = os.path.join(STAGE, "output")
DEFAULT_UNFREEZE = 2            # train.py default (laptop setting)
ACCELERATOR = "NvidiaTeslaT4"   # P100 is retired on Kaggle (see `kaggle kernels push -h`)
RESERVED = {"--method", "--iters", "--unfreeze", "--name", "--data", "--out"}


def kernel_id():
    with open(os.path.join(KERNEL_DIR, "kernel-metadata.json")) as f:
        return json.load(f)["id"]


def push(a):
    extra = shlex.split(a.extra) if a.extra else []
    clash = RESERVED & {e.split("=")[0] for e in extra}
    if clash:
        raise SystemExit(f"--extra may not contain {sorted(clash)}: use the push options instead "
                         "(--data and --out are set by the launcher)")
    # Several methods in one push train one after another in a single Kaggle session; the
    # run names are then <method>_<name>, so --name is a shared suffix such as "u12".
    if len(a.method) == 1:
        runs = [{"method": a.method[0], "name": a.name or f"{a.method[0]}_kaggle_u{a.unfreeze}"}]
    else:
        runs = [{"method": m, "name": f"{m}_{a.name or f'kaggle_u{a.unfreeze}'}"} for m in a.method]
    job = {"runs": runs, "iters": a.iters, "unfreeze": a.unfreeze, "extra": extra}
    with open(JOB_FILE, "w") as f:
        json.dump(job, f, indent=2)

    print(f"Kaggle job (written to {os.path.relpath(JOB_FILE, ROOT)}):")
    for k, v in job.items():
        print(f"  {k:>9}: {v}")
    print(f"  {'kernel':>9}: {kernel_id()}  on {ACCELERATOR}")
    if a.unfreeze != DEFAULT_UNFREEZE:
        print(f"\nWARNING: --unfreeze {a.unfreeze} differs from the laptop default ({DEFAULT_UNFREEZE}).\n"
              f"  Laptop runs ({DEFAULT_UNFREEZE} blocks trained) and runs with {a.unfreeze} blocks trained are NOT\n"
              "  comparable. Run all five methods (baseline, jepa, tangent, random, invariant) in the\n"
              "  same setting before comparing them.")
    uploaded = open(UPLOADED_HASH).read() if os.path.exists(UPLOADED_HASH) else None
    if uploaded != code_hash():
        print("\nWARNING: the local code differs from the last code uploaded from this laptop\n"
              "  (or nothing was uploaded yet). The job would run the OLD code on Kaggle.\n"
              "  Run `python kaggle/kgl.py update-code -m \"...\"` first if you changed the code.")
    try:
        answer = input("\nPush this job to Kaggle? It uses weekly GPU quota. [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() != "y":
        print("Not pushed.")
        return 0

    # Kaggle uploads only the code file, so the job settings are written into a copy of it.
    shutil.rmtree(PUSH_DIR, ignore_errors=True)
    os.makedirs(PUSH_DIR)
    shutil.copy2(os.path.join(KERNEL_DIR, "kernel-metadata.json"), PUSH_DIR)
    src = open(os.path.join(KERNEL_DIR, "run_on_kaggle.py")).read()
    marker = "JOB = None  # @JOB@ (replaced by kgl.py push)"
    if marker not in src:
        raise SystemExit("job marker not found in run_on_kaggle.py")
    with open(os.path.join(PUSH_DIR, "run_on_kaggle.py"), "w") as f:
        f.write(src.replace(marker, "JOB = " + json.dumps(job)))
    rc = kaggle("kernels", "push", "-p", PUSH_DIR, "--accelerator", ACCELERATOR)
    if rc == 0:
        print("\nPushed. Check with `python kaggle/kgl.py status`, then `python kaggle/kgl.py fetch`.")
    return rc


def status(a):
    return kaggle("kernels", "status", kernel_id())


def fetch(a):
    """Download the latest kernel output, then copy each results/<run>/ into the project's
    results/ folder. An existing run of the same name is never overwritten."""
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    os.makedirs(OUTPUT_DIR)
    rc = kaggle("kernels", "output", kernel_id(), "-p", OUTPUT_DIR)
    if rc != 0:
        return rc
    src = os.path.join(OUTPUT_DIR, "results")
    if not os.path.isdir(src):
        print(f"No results/ folder in the output. Downloaded files are in {OUTPUT_DIR} (see the .log file).")
        return 1
    dest_root = os.path.join(ROOT, "results")
    os.makedirs(dest_root, exist_ok=True)
    refused = 0
    for run in sorted(os.listdir(src)):
        if not os.path.isdir(os.path.join(src, run)):
            continue                      # summary.md etc. of the Kaggle session only
        dest = os.path.join(dest_root, run)
        if os.path.exists(dest):
            print(f"REFUSED: results/{run} already exists. Nothing copied for this run; it is still in "
                  f"{os.path.join(src, run)}. Rename or move one of them yourself.")
            refused += 1
            continue
        shutil.copytree(os.path.join(src, run), dest)
        print(f"copied results/{run}")
    return 1 if refused else 0


def update_code(a):
    rc = kaggle("datasets", "version", "-p", stage(), "-m", a.message, "--dir-mode", "zip")
    if rc == 0:
        mark_uploaded()
        print("Updated. Kaggle needs a few minutes to process the new version before the next push.")
    return rc


def quota_note(a):
    print("Kaggle GPU time is limited per week, and every push of a GPU job uses it until the run ends.\n"
          "Check your remaining quota on the Kaggle website (your profile / settings page) before pushing.\n"
          "Short smoke tests first (--iters 30); laptop runs stay the default.")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("push", help="write job.json and push a GPU job (asks y/N first)")
    s.add_argument("--method", nargs="+", choices=["baseline", "jepa", "tangent", "random", "invariant"],
                   required=True, help="one method, or several to train one after another in one session")
    s.add_argument("--iters", type=int, default=1500, help="same default as train.py")
    s.add_argument("--unfreeze", type=int, default=DEFAULT_UNFREEZE, help="same default as train.py")
    s.add_argument("--name", default=None, help="run name (default: <method>_kaggle_u<unfreeze>); "
                                                "with several methods, a suffix: <method>_<name>")
    s.add_argument("--extra", default="", help='more train.py flags in quotes, e.g. "--P 8 --seed 1"')
    s.set_defaults(fn=push)
    sub.add_parser("status", help="kaggle kernels status").set_defaults(fn=status)
    sub.add_parser("fetch", help="download output and copy new runs into results/").set_defaults(fn=fetch)
    u = sub.add_parser("update-code", help="upload a new version of the reid-code dataset")
    u.add_argument("-m", "--message", required=True)
    u.set_defaults(fn=update_code)
    sub.add_parser("quota-note", help="reminder about the weekly GPU quota").set_defaults(fn=quota_note)
    a = p.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
