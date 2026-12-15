"""Offline environment setup: never imports or calls a model client."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
COMMIT = "a072b7a86e7c1d5b1d7175659d750ebb9b79f10a"
os.environ["APPWORLD_ROOT"] = str(ROOT / "world")
os.environ['PATH'] = str(ROOT / '.venv/bin') + os.pathsep + os.environ['PATH']
os.environ['NO_PROXY'] = 'localhost,127.0.0.1,::1'

def run(*args, cwd=ROOT):
    print("RUN", *args, flush=True)
    subprocess.run(args, cwd=cwd, check=True)

def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return hashlib.sha256(dest.read_bytes()).hexdigest()
    print("DOWNLOAD", url, flush=True)
    urllib.request.urlretrieve(url, dest)
    if dest.read_bytes()[:70].startswith(b"version https://git-lfs"):
        raise RuntimeError("Downloaded LFS pointer, not bundle")
    return hashlib.sha256(dest.read_bytes()).hexdigest()

def main():
    hashes = {}
    source = ROOT / "third_party" / "appworld"
    for name in ("apps", "tests"):
        relative = f"src/appworld/.source/{name}.bundle"
        hashes[relative] = download(
            f"https://media.githubusercontent.com/media/StonyBrookNLP/appworld/{COMMIT}/{relative}",
            source / relative,
        )
    run(sys.executable, "-m", "pip", "install", "-e", str(source),
        "pydantic==2.12.5", "fastapi==0.115.12", "sqlmodel==0.0.24",
        "sqlalchemy==2.0.41", "openapi-spec-validator", "pytest-timeout")
    # Package installation unpacks only the runtime and public CPU test suite;
    # task/data generation bundles and reference solutions are not inspected.
    run(sys.executable, "-m", "appworld.cli", "install")
    bundle = ROOT / "downloads" / "data-0.2.0.bundle"
    hashes["data-0.2.0.bundle"] = download(
        "https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.2.0.bundle", bundle)
    from appworld.common.constants import PASSWORD, SALT
    from appworld.common.crypto import unpack_bundle
    (ROOT / "world").mkdir(exist_ok=True)
    unpack_bundle(bundle_file_path=str(bundle), base_directory=str(ROOT / "world"),
                  password=PASSWORD, salt=SALT)
    (ROOT / "bundle_hashes.json").write_text(json.dumps(hashes, indent=2))
    with (ROOT / "requirements.freeze.txt").open("w") as out:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=out, check=True)
    # Editable installs are detected as repository installs by the CLI; its
    # verify wrapper then looks in the wrong directory. Run the unmodified
    # official public CPU test files unpacked by install_package directly.
    from appworld.common.path_store import path_store
    tests = Path(path_store.cache) / "tests" / "package"
    for category in ['apps', 'common']:
        run(sys.executable, '-m', 'pytest', str(tests / category), '-q', '-n', '5',
            '--dist=loadfile', '--disable-warnings',
            '--junitxml=' + str(ROOT / f'appworld_{category}_tests.xml'), cwd=Path(path_store.cache))
    names = ['test_model_collection', 'test_sqlite_fts', 'test_load_task_ids',
             'test_safety_guard', 'test_sqlmodel', 'test_factories', 'test_responses', 'test_appworld']
    run(sys.executable, '-m', 'pytest', *[str(tests / (n + '.py')) for n in names],
        '-q', '-p', 'no:xdist', '--disable-warnings',
        '--junitxml=' + str(ROOT / 'appworld_misc_tests.xml'), cwd=Path(path_store.cache))
    (ROOT / "appworld_cpu_verified.json").write_text(json.dumps({
        "passed": True, "command": "pytest official tests/package", "model_calls": 0}))

if __name__ == "__main__":
    main()
