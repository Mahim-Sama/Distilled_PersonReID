"""Package the project code into the private Kaggle dataset <username>/reid-code.

    python kaggle/setup_code_dataset.py            # stage only and print the upload command
    python kaggle/setup_code_dataset.py --create   # stage and create the dataset (first time only)

After later code changes:   python kaggle/kgl.py update-code -m "what changed"

Only an explicit allowlist is copied (train.py, make_report.py, eval_cross.py, reid/*.py) into
kaggle/_staging/code/, so data/, results*/, .git, __pycache__, *.pt, *.npz and any
kaggle.json can never be included. A final check refuses to continue if one slipped in.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STAGE = os.path.join(HERE, "_staging")
CODE_STAGE = os.path.join(STAGE, "code")
UPLOADED_HASH = os.path.join(STAGE, "uploaded_code_hash.txt")
FILES = ["train.py", "make_report.py", "eval_cross.py"]
FORBIDDEN_NAMES = {"kaggle.json", "__pycache__", ".git", "data"}
FORBIDDEN_SUFFIXES = (".pt", ".npz")


def username():
    """Taken from the kernel id, so it is written in one place only."""
    with open(os.path.join(HERE, "kernel", "kernel-metadata.json")) as f:
        return json.load(f)["id"].split("/")[0]


def kaggle(*args):
    """Run one Kaggle CLI command, printing it first. Returns the exit code."""
    exe = shutil.which("kaggle") or os.path.join(os.path.dirname(sys.executable), "kaggle")
    print("> " + subprocess.list2cmdline(["kaggle", *args]), flush=True)
    return subprocess.run([exe, *args]).returncode


def code_files():
    return [os.path.join(ROOT, f) for f in FILES] + sorted(glob.glob(os.path.join(ROOT, "reid", "*.py")))


def code_hash():
    """Fingerprint of the code that would be uploaded (used to warn about stale uploads)."""
    h = hashlib.sha256()
    for path in code_files():
        h.update(os.path.relpath(path, ROOT).encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def stage():
    """Copy the allowlisted code into kaggle/_staging/code/ and write dataset-metadata.json."""
    shutil.rmtree(CODE_STAGE, ignore_errors=True)
    os.makedirs(os.path.join(CODE_STAGE, "reid"))
    for path in code_files():
        shutil.copy2(path, os.path.join(CODE_STAGE, os.path.relpath(path, ROOT)))
    for root, dirs, files in os.walk(CODE_STAGE):
        for name in dirs + files:
            if name in FORBIDDEN_NAMES or name.endswith(FORBIDDEN_SUFFIXES):
                raise SystemExit(f"Refusing to upload: {os.path.join(root, name)}")
    with open(os.path.join(CODE_STAGE, "dataset-metadata.json"), "w") as f:
        json.dump({"title": "reid-code", "id": f"{username()}/reid-code",
                   "licenses": [{"name": "CC0-1.0"}]}, f, indent=2)
    print("staged:", ", ".join(sorted(os.path.relpath(p, CODE_STAGE)
                                      for p in glob.glob(os.path.join(CODE_STAGE, "**", "*.*"), recursive=True))))
    return CODE_STAGE


def mark_uploaded():
    with open(UPLOADED_HASH, "w") as f:
        f.write(code_hash())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--create", action="store_true", help="also create the private dataset on Kaggle")
    a = p.parse_args()
    path = stage()
    cmd = ["datasets", "create", "-p", path, "--dir-mode", "zip"]   # private by default
    if not a.create:
        print("\nNothing uploaded. To create the private dataset, run:\n  python kaggle/setup_code_dataset.py --create")
        return
    if kaggle(*cmd) == 0:
        mark_uploaded()
        print("\nCreated. Kaggle needs a few minutes to process it before a kernel can use it.")


if __name__ == "__main__":
    main()
