"""Build the README examples as a clean consumer of the package or registry."""

import argparse
import json
import re
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile


def metadata(root, *options):
    result = subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", *options], cwd=root
    )
    return json.loads(result)


def check_payload(files, package):
    if any(d["kind"] != "dev" for d in package["dependencies"]):
        raise SystemExit("Packaged tensor-geometry has a production dependency")
    roots = {"src", "tests", "examples"}
    top_files = {
        "Cargo.toml", "Cargo.toml.orig", "Cargo.lock", "README.md", "LICENSE",
        "CHANGELOG.md", ".cargo_vcs_info.json", ".cargo-ok", ".cargo-checksum.json",
    }
    for file in files:
        parts = file.parts
        if (
            (len(parts) == 1 and parts[0] in top_files)
            or (len(parts) > 1 and parts[0] in roots and not any(
                p.startswith(".") or p == "__pycache__" for p in parts[1:]
            ) and not file.name.endswith(".pyc"))
        ):
            continue
        raise SystemExit(f"Unexpected packaged file: {file}")


def archived_files(archive, prefix):
    with tarfile.open(archive, "r:gz") as crate:
        for member in crate:
            if member.isdir():
                continue
            path = PurePosixPath(member.name)
            if not member.isfile() or path.parts[:1] != (prefix,) or ".." in path.parts:
                raise SystemExit(f"Unexpected crate archive entry: {member.name}")
            yield PurePosixPath(*path.parts[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-sha", help="Require a registry crate from this Git commit")
    parser.add_argument(
        "--compat-readme-rev",
        action="append",
        default=[],
        help="Also run examples from a pinned Git commit; accepts multiple revisions",
    )
    args = parser.parse_args()
    for rev in args.compat_readme_rev:
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            parser.error("--compat-readme-rev requires a full lowercase Git SHA")
    root = Path(__file__).resolve().parents[2]
    workspace = metadata(root, "--locked", "--no-deps")
    version = next(p["version"] for p in workspace["packages"] if p["name"] == "tensor-geometry")
    prefix = f"tensor-geometry-{version}"
    package_dir = Path(workspace["target_directory"]) / "package"
    dependency = {"version": f"={version}"}
    if not args.registry_sha:
        subprocess.run(["cargo", "package", "--locked"], cwd=root, check=True)
        dependency["path"] = str(package_dir / prefix)

    with tempfile.TemporaryDirectory() as tmp:
        consumer = Path(tmp)
        spec = ", ".join(f"{key} = {json.dumps(value)}" for key, value in dependency.items())
        (consumer / "Cargo.toml").write_text(
            '[package]\nname = "tensor_geometry_consumer"\nversion = "0.0.0"\nedition = "2024"\n'
            f'[dependencies]\ntensor-geometry = {{ {spec} }}\n[workspace]\n', encoding="utf-8"
        )
        (consumer / "src").mkdir()
        main_rs = consumer / "src" / "main.rs"
        main_rs.write_text("fn main() {}", encoding="utf-8")
        package = next(p for p in metadata(consumer)["packages"] if p["name"] == "tensor-geometry")
        directory = Path(package["manifest_path"]).parent
        if args.registry_sha:
            check_payload((file.relative_to(directory) for file in directory.rglob("*") if file.is_file()), package)
            vcs = json.loads((directory / ".cargo_vcs_info.json").read_text(encoding="utf-8"))
            if not (package["source"] or "").startswith("registry+") or (
                vcs["git"]["sha1"] != args.registry_sha or vcs["git"].get("dirty")
            ):
                raise SystemExit("Unexpected crate source or Git revision")
        else:
            if directory.resolve() != Path(dependency["path"]).resolve():
                raise SystemExit("Expected the unpacked crate")
            # Cargo's local verification creates build files in the extracted
            # directory. Check the distributable archive, not that scratch tree.
            check_payload(archived_files(package_dir / f"{prefix}.crate", prefix), package)
        readme = (directory / "README.md").read_text(encoding="utf-8")
        if readme != (root / "README.md").read_text(encoding="utf-8"):
            raise SystemExit("Packaged README differs from the checkout")
        examples = [block.split("```", 1)[0] for block in readme.split("```rust\n")[1:]]
        if not examples:
            raise SystemExit("No Rust examples found")
        current_count = len(examples)
        compatibility_counts = []
        for rev in args.compat_readme_rev:
            baseline = subprocess.check_output(
                ["git", "show", f"{rev}:README.md"], cwd=root
            ).decode("utf-8")
            old_examples = [
                block.split("```", 1)[0] for block in baseline.split("```rust\n")[1:]
            ]
            if not old_examples:
                raise SystemExit("No Rust examples found in the compatibility README")
            compatibility_counts.append((rev, len(old_examples)))
            examples.extend(re.sub(r"\badelica(?=::)", "tensor_geometry", block) for block in old_examples)
        main_rs.write_text(
            "fn main() {\n" + "\n".join("{" + body + "}" for body in examples) + "\n}",
            encoding="utf-8",
        )
        subprocess.run(["cargo", "run", "--release", "--locked", "--offline"], cwd=consumer, check=True)
        print(f"Verified tensor-geometry {version} and {current_count} packaged examples")
        for rev, count in compatibility_counts:
            print(f"Verified {count} compatibility examples at {rev}")


if __name__ == "__main__":
    main()
