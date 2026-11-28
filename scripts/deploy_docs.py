"""Copies a built HTML documentation into a checkout of the gh-pages branch.

The gh-pages branch hosts one folder per minor version (e.g. "2.1.x"), the
"stable" and "latest" symlinks, and versions.json, which is read by the version
selector in the docs. This script:

- replaces the folder of the given version with the newly built docs,
- points "stable" and "latest" at it, unless a newer version is already
  published (so rebuilding the docs of an older series is safe), and
- adds the version to versions.json if it is new.

Usage:
    python scripts/deploy_docs.py --html docs/_build/html --site <gh-pages checkout>
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import tomllib

BASE_URL = "https://singroup.github.io/dscribe"
ALIASES = ("stable", "latest")


def version_key(name):
    """Sort key for folder names such as "2.1.x"."""
    return tuple(int(part) for part in re.findall(r"\d+", name))


def default_version():
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    with pyproject.open("rb") as f:
        version = tomllib.load(f)["project"]["version"]
    major, minor = version.split(".")[:2]
    return f"{major}.{minor}.x"


def update_versions_json(path, version):
    if path.exists():
        data = json.loads(path.read_text())
    else:
        data = {"versions": []}
    entries = data["versions"]
    names = {entry["versionNumber"] for entry in entries}
    for alias in ALIASES:
        if alias not in names:
            entries.append(
                {
                    "versionNumber": alias,
                    "description": "",
                    "url": f"{BASE_URL}/{alias}",
                }
            )
    if version not in names:
        entries.append(
            {
                "versionNumber": version,
                "description": "",
                "url": f"{BASE_URL}/{version}",
            }
        )
    # Aliases first, then versions from newest to oldest.
    aliases = [e for e in entries if e["versionNumber"] in ALIASES]
    aliases.sort(key=lambda e: ALIASES.index(e["versionNumber"]))
    versions = [e for e in entries if e["versionNumber"] not in ALIASES]
    versions.sort(key=lambda e: version_key(e["versionNumber"]), reverse=True)
    data["versions"] = aliases + versions
    path.write_text(json.dumps(data, indent=4) + "\n")


def update_alias(site, alias, version):
    link = site / alias
    if link.is_symlink():
        current = os.readlink(link)
        if version_key(current) > version_key(version):
            print(f"Keeping {alias} -> {current} (newer than {version})")
            return
        link.unlink()
    elif link.exists():
        raise RuntimeError(f"{link} exists and is not a symlink")
    link.symlink_to(version, target_is_directory=True)
    print(f"{alias} -> {version}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--html", type=Path, required=True, help="Built HTML docs")
    parser.add_argument("--site", type=Path, required=True, help="gh-pages checkout")
    parser.add_argument(
        "--version",
        default=None,
        help="Folder name to publish under, e.g. 2.1.x. Defaults to the version "
        "in pyproject.toml.",
    )
    args = parser.parse_args()
    version = args.version or default_version()
    if not re.fullmatch(r"\d+\.\d+\.x", version):
        parser.error(f"Version should look like 2.1.x, got {version!r}")
    if not (args.html / "index.html").exists():
        parser.error(f"No index.html in {args.html}")

    target = args.site / version
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(args.html, target)
    # Build artifacts that are not needed on the site
    for leftover in (".buildinfo", ".doctrees"):
        path = target / leftover
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    print(f"Copied {args.html} to {target}")

    for alias in ALIASES:
        update_alias(args.site, alias, version)
    update_versions_json(args.site / "versions.json", version)
    (args.site / ".nojekyll").touch()


if __name__ == "__main__":
    main()
