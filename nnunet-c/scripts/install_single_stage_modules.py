#!/usr/bin/env python3
"""Put the single-stage trainer into nnunetv2, next to B's four runtime modules.

Same destination as step (6b) of run_train.sh (the folder of
``nnunetv2.training.nnUNetTrainer.nnUNetTrainer``), with one difference: nothing
that is already installed is ever overwritten.

  * the four runtime modules of B (nnUNetTrainer_corrector, nnUNetTrainer_
    OrbitalCascade, corrector_augment, corrector_stratified_loader):
        installed and byte-identical to the repo's  -> left alone
        not installed                               -> copied (as step 6b does)
        installed but DIFFERENT                     -> STOP, with the diff. That
        copy is evidence of what B and C run with; D1 does not replace it.
  * the new trainer nnUNetTrainer_OrbitalSingleStage:
        not installed -> copied;  identical -> left alone;  different -> STOP.

Each run that installs something writes a record with its date
(nnunet-c/staging/_stage2_regen/module_install*.json); the inventory copies it
into inventory.json. An installed copy shows that it equals the repository now,
not what B and C ran with in July; the environment check (B0) covers that.

The launchers do not call this script: they refuse to run when an installed
copy is missing or different, and install nothing.

Usage (GPU box):
    python3 nnunet-c/scripts/install_single_stage_modules.py           # verify + install
    python3 nnunet-c/scripts/install_single_stage_modules.py --check   # verify only, write nothing
"""

from __future__ import annotations

import argparse
import difflib
import json
import platform
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402


def _diff(a: Path, b: Path, n: int = 200) -> str:
    lines = list(difflib.unified_diff(
        a.read_text(errors="replace").splitlines(), b.read_text(errors="replace").splitlines(),
        fromfile=f"installed {a}", tofile=f"repo {b}", lineterm=""))
    more = f"\n... ({len(lines) - n} more lines)" if len(lines) > n else ""
    return "\n".join(lines[:n]) + more


def compare(installed: Path, repo: Path) -> str:
    """'missing' | 'identical' | 'different'."""
    if not installed.is_file():
        return "missing"
    return "identical" if installed.read_bytes() == repo.read_bytes() else "different"


def run(check_only: bool) -> int:
    pkg = ss.nnunet_trainer_dir()
    print(f"[install] nnunetv2 trainer folder: {pkg}")
    problems = []
    installed = []
    for name in ss.RUNTIME_MODULES + (ss.S_TRAINER_FILE,):
        repo = ss.ENGINE_DIR / name
        if not repo.is_file():
            raise ss.Stop(f"{repo} is missing from the checkout")
        dst = pkg / name
        state = compare(dst, repo)
        sha = ss.sha256_file(repo)[:12]
        if state == "identical":
            print(f"[install] identical  {name}  (sha256 {sha}..)")
        elif state == "missing":
            if check_only:
                print(f"[install] MISSING    {name}  (--check: not installed)")
                problems.append(f"{name} is not installed in nnunetv2")
            else:
                with open(dst, "xb") as f, open(repo, "rb") as src:
                    shutil.copyfileobj(src, f)
                print(f"[install] installed  {name} -> {dst}  (sha256 {sha}..)")
                installed.append({"name": name, "path": str(dst), "sha256": ss.sha256_file(dst)})
        else:
            print(f"[install] DIFFERENT  {name}: installed copy is not the repo's file")
            print(_diff(dst, repo))
            if name == ss.S_TRAINER_FILE:
                problems.append(
                    f"an older {name} is installed. D1 does not overwrite; if it is a "
                    f"stale copy of this trainer, remove it yourself:  rm {dst}")
            else:
                problems.append(
                    f"installed {name} differs from the repo's. That file is what B and C "
                    f"run with; D1 does not replace it.")
    if installed:
        # the date of this install, for inventory.json (it shows that the copies
        # equal the repository now, not what B and C ran with in July)
        rec = rg.INSTALL_JSON
        if rec.exists():
            rec = rec.with_name(f"module_install_{time.strftime('%Y%m%d_%H%M%S')}.json")
        rec.parent.mkdir(parents=True, exist_ok=True)
        with open(rec, "x") as f:
            json.dump({"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host": platform.node(),
                       "installed": [r["name"] for r in installed], "files": installed,
                       "nnunet_trainer_dir": str(pkg),
                       "nnunetv2_dir_mtime": pkg.parents[1].stat().st_mtime,
                       "git_head": ss.git_head()}, f, indent=1)
        print(f"[install] install record -> {rec}")
    if problems:
        raise ss.Stop("module check failed:\n" + "\n".join(f"      - {p}" for p in problems))
    print("[install] all five modules in nnunetv2 are the repo's files")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify only, write nothing")
    args = ap.parse_args()
    return run(args.check)


if __name__ == "__main__":
    sys.exit(main())
