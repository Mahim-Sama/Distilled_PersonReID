"""Manual, on-demand Kaggle GPU runs. Nothing here runs unless you call it yourself.

    python kaggle/kgl.py push --method tangent --unfreeze 12 --iters 6000 --name tangent_full [--extra "--seed 1"]
    python kaggle/kgl.py push --plan kaggle/plans/finish.json     # runs with different settings, one session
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
METHODS = ["baseline", "jepa", "tangent", "random", "invariant"]


def kernel_id():
    with open(os.path.join(KERNEL_DIR, "kernel-metadata.json")) as f:
        return json.load(f)["id"]


def check_extra(extra, where):
    clash = RESERVED & {e.split("=")[0] for e in extra}
    if clash:
        raise SystemExit(f"{where} may not contain {sorted(clash)}: use the push options or the plan's "
                         "own fields instead (--data and --out are set by the launcher)")


def load_plan(path):
    """A plan is a job file written by hand: runs with different settings for one session.

        {"iters": 1500, "unfreeze": 2, "extra": [],            <- defaults for every run
         "runs": [{"method": "jepa", "name": "jepa_u12_s1",    <- required per run
                   "iters": 6000, "unfreeze": 12,              <- optional: replace the defaults
                   "extra": ["--seed", "1"],                   <- optional: added to the default extra
                   "msmt17": true}]}                           <- optional: also score on MSMT17
    """
    with open(path) as f:
        job = json.load(f)
    job = {"runs": job["runs"], "iters": job.get("iters", 1500),
           "unfreeze": job.get("unfreeze", DEFAULT_UNFREEZE), "extra": job.get("extra", [])}
    check_extra(job["extra"], "the plan's extra")
    names = [r["name"] for r in job["runs"]]
    if len(set(names)) != len(names):
        raise SystemExit("the plan has two runs with the same name")
    for r in job["runs"]:
        if r["method"] not in METHODS:
            raise SystemExit(f"run {r['name']}: unknown method {r['method']!r}")
        unknown = set(r) - {"method", "name", "iters", "unfreeze", "extra", "msmt17"}
        if unknown:
            raise SystemExit(f"run {r['name']}: unknown fields {sorted(unknown)}")
        check_extra(r.get("extra", []), f"run {r['name']}: extra")
    return job


def render_launcher(job):
    """The launcher's source with the job settings written into it. The settings go in as a
    JSON string read by json.loads: pasting the JSON itself as Python code breaks on true/false/null."""
    src = open(os.path.join(KERNEL_DIR, "run_on_kaggle.py")).read()
    marker = "JOB = None  # @JOB@ (replaced by kgl.py push)"
    if marker not in src:
        raise SystemExit("job marker not found in run_on_kaggle.py")
    return src.replace(marker, "JOB = json.loads(" + repr(json.dumps(job)) + ")")


def push(a):
    if a.plan:
        if a.method or a.name or a.extra:
            raise SystemExit("--plan replaces --method, --name, --iters, --unfreeze and --extra")
        job = load_plan(a.plan)
    else:
        if not a.method:
            raise SystemExit("give --method (one or several) or --plan <file>")
        extra = shlex.split(a.extra) if a.extra else []
        check_extra(extra, "--extra")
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
    for r in job["runs"]:
        print(f"  {r['name']:<22} {r['method']:<9} unfreeze {r.get('unfreeze', job['unfreeze']):>2}  "
              f"iters {r.get('iters', job['iters']):>5}  {' '.join(job['extra'] + r.get('extra', [])):<28}"
              f"{'+ MSMT17' if r.get('msmt17') else ''}")
    print(f"  {'kernel':>9}: {kernel_id()}  on {ACCELERATOR}")
    exist = [r["name"] for r in job["runs"]
             if os.path.exists(os.path.join(ROOT, "results", r["name"], "metrics.json"))]
    if exist:
        print(f"\nWARNING: results/ already has {exist}. `fetch` never overwrites, so these runs would\n"
              "  stay in kaggle/_staging/output/ after the download. Rename them in the job or move the old folders.")
    print("\nNOTE: the Kaggle script keeps only the output of its LATEST session. Pushing replaces the\n"
          "  output of the previous job on Kaggle, so make sure it was fetched (results/<run>/ckpt.pt).")
    if not a.plan and a.unfreeze != DEFAULT_UNFREEZE:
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
    with open(os.path.join(PUSH_DIR, "run_on_kaggle.py"), "w") as f:
        f.write(render_launcher(job))
    rc = kaggle("kernels", "push", "-p", PUSH_DIR, "--accelerator", ACCELERATOR)
    if rc == 0:
        print("\nPushed. Check with `python kaggle/kgl.py status`, then `python kaggle/kgl.py fetch`.")
    return rc


def status(a):
    return kaggle("kernels", "status", kernel_id())


def fetch(a):
    """Download the latest kernel output, then copy each results/<run>/ into the project's
    results/ folder. A finished run of the same name is never overwritten; a folder without
    metrics.json is an interrupted run (train.py writes that file last) and is replaced."""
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
        if os.path.isdir(dest) and not os.path.exists(os.path.join(dest, "metrics.json")):
            print(f"results/{run} holds an interrupted run (no metrics.json): replaced")
            shutil.rmtree(dest)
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
    s.add_argument("--method", nargs="+", choices=METHODS,
                   help="one method, or several to train one after another in one session")
    s.add_argument("--plan", default=None, help="a job file listing runs with different settings "
                                                "(see load_plan); replaces the options below")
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
