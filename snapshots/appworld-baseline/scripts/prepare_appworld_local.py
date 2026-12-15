"""Prepare isolated AppWorld package/data from verified upstream release bundles."""
from pathlib import Path
import os
import hashlib
import json
import shutil
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
source = Path(os.environ.get("ACG_STAGE1_ROOT", ROOT.parent / "InterventionBench-stage01-20261203"))
pins = json.loads((source / "bundle_hashes.json").read_text())
if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != (ROOT/".venv-world").resolve():
    raise RuntimeError("Run in the dedicated .venv-world virtual environment")
bundles = ROOT/"output/world_bundles"
target = Path(sysconfig.get_path("purelib"))/"appworld"
world = ROOT/"output/world_local"
os.environ["APPWORLD_ROOT"] = str(world)
os.environ["APPWORLD_CACHE"] = str(ROOT/"output/world_cache")
for key, expected in pins.items():
    file = bundles/Path(key).name
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Bundle hash mismatch: {key}")
if not target.exists():
    shutil.copytree(source/"third_party/appworld/src/appworld", target, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("apps.bundle","tests.bundle"):
        shutil.copyfile(bundles/name,target/".source"/name)
import appworld
if Path(appworld.__file__).resolve().parent != target.resolve():
    raise RuntimeError("Package path mismatch")
from appworld.install import install_package
from appworld.common.constants import PASSWORD, SALT
from appworld.common.crypto import unpack_bundle
if not (target/"apps/amazon/apis.py").exists():
    install_package()
if not (world/"data").exists():
    unpack_bundle(str(bundles/"data-0.2.0.bundle"),str(world),PASSWORD,SALT)
print("AppWorld:",appworld.__file__,world)
