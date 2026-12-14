"""Match archive payloads to tracked source and allow only expected packaging metadata."""
from email.parser import BytesParser
from pathlib import Path
import subprocess
import sys
import tarfile
import tomllib
import zipfile

root = Path(__file__).resolve().parents[2]
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
stem = f"{project['name']}-{project['version']}"
dist = Path(sys.argv[1])
wheel = dist / f"{stem}-py3-none-any.whl"
sdist = dist / f"{stem}.tar.gz"
assert set(dist.iterdir()) == {wheel, sdist}, "Unexpected distribution set"
tracked = set(subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines())
sources = tracked - {".gitignore"}
modules = {name.removeprefix("src/") for name in sources if name.startswith("src/parion/")}

def verify_metadata(data):
    metadata = BytesParser().parsebytes(data)
    assert metadata["Name"] == project["name"] and metadata["Version"] == project["version"]
    assert metadata["License-Expression"] == project["license"]
    assert metadata["Requires-Python"] == project["requires-python"]

def verify_payload(entries, expected, generated):
    private_resources = {"local-report-v1.json", "local-report-v1.sha256"}
    assert all(Path(name).name not in private_resources for name in entries), "Local report in distribution"
    assert set(entries) == set(expected) | set(generated), (
        "Distribution manifest mismatch", sorted(set(entries) ^ (set(expected) | set(generated))))
    for member, source in expected.items():
        assert entries[member] == (root / source).read_bytes(), f"Different source bytes: {member}"
    print(f"Verified {len(expected)} source and {len(generated)} packaging files.")

with tarfile.open(sdist) as tar:
    files = {}
    for member in tar:
        if member.isdir():
            continue
        assert member.isfile() and member.name.startswith(stem + "/")
        name = member.name.removeprefix(stem + "/")
        assert name not in files
        files[name] = tar.extractfile(member).read()
    generated = {"PKG-INFO", "setup.cfg"} | {
        f"src/parion.egg-info/{f}" for f in (
            "PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt",
            "requires.txt", "top_level.txt")}
    verify_payload(files, {name: name for name in sources}, generated)
    verify_metadata(files["PKG-INFO"])

with zipfile.ZipFile(wheel) as archive:
    files = {name: archive.read(name) for name in archive.namelist()}
    assert len(files) == len(archive.infolist())
    info = stem + ".dist-info/"
    expected = {name: "src/" + name for name in modules}
    expected[info + "licenses/LICENSE"] = "LICENSE"
    verify_payload(files, expected, {info + f for f in (
        "METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD")})
    verify_metadata(files[info + "METADATA"])
