"""Run directly: python codes/prepare_data.py fetch --sample, inventory, or paths."""
import argparse
from pathlib import Path
import subprocess

LOCAL_IGNORE_RULES = """# Brain-Body local files (not shared)
.gitignore
.gitattributes
AGENTS.md
agents.md
/.venv/
/data/
/outputs/
/_local/
/tests/
/pyproject.toml
/requirements-lock.txt
/Final_Project_Overview.docx
/docs/
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.ipynb_checkpoints/
.DS_Store
.env
.env.*
*.edf
*.seizures
*.zip
*.tar
*.gz
*.npy
*.npz
*.h5
*.hdf5
*.pkl
*.joblib
*.pt
*.pth
*.ckpt
"""


def configure_local_git(root: Path | None = None) -> None:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--git-path", "info/exclude"],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        result = None
    if result is not None and result.returncode == 0:
        exclude = Path(result.stdout.strip())
        if not exclude.is_absolute():
            exclude = root / exclude
        exclude.parent.mkdir(parents=True, exist_ok=True)
        previous = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        missing = [rule for rule in (".gitignore", ".gitattributes", "AGENTS.md", "agents.md")
                   if rule not in previous.splitlines()]
        if missing:
            exclude.write_text(previous.rstrip() + "\n\n# Personal files\n" + "\n".join(missing) + "\n", encoding="utf-8")
    ignore = root / ".gitignore"
    previous = ignore.read_text(encoding="utf-8") if ignore.exists() else ""
    missing = [rule for rule in LOCAL_IGNORE_RULES.splitlines() if rule not in previous.splitlines()]
    if missing:
        ignore.write_text(previous.rstrip() + ("\n\n" if previous.strip() else "") + "\n".join(missing) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and inspect local CHB-MIT data")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="Set local ignore rules without downloading anything")
    sub.add_parser("paths", help="Show the project and local data paths")
    fetch = sub.add_parser("fetch", help="Fetch small official metadata")
    fetch.add_argument("--sample", action="store_true", help="Also verify/download the one training sample")
    inventory = sub.add_parser("inventory", help="List local and missing recordings")
    inventory.add_argument("--no-headers", action="store_true", help="Skip EDF headers")
    inventory.add_argument("--output", default="outputs/inventory.csv", help="CSV path relative to this project")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        configure_local_git(root)
        if args.command == "setup":
            print("Local ignore rules configured. Data and personal settings stay off GitHub.")
        elif args.command == "paths":
            print(f"Project: {root}\nData: {root / 'data'}\nOutputs: {root / 'outputs'}")
        elif args.command == "fetch":
            from dependency.data_utils import fetch_metadata, fetch_sample
            print(f"Downloaded {len(fetch_metadata())} metadata files; existing files preserved.")
            if args.sample:
                print(f"Verified training sample: {fetch_sample()}")
        else:
            from dependency.data_utils import inventory_recordings, coverage_table, save_inventory
            table = inventory_recordings(read_headers=not args.no_headers)
            if table.empty:
                print("Run python codes/prepare_data.py fetch, then copy EDFs into data/chbXX/.")
                return 0
            destination = Path(args.output)
            if not destination.is_absolute():
                destination = root / destination
            save_inventory(table, destination)
            print(coverage_table(table).to_string())
            print(f"\nInventory: {destination}")
            issues = table[table["issue"] != ""]
            if not issues.empty:
                print(issues[["relative_path", "issue"]].to_string(index=False))
                return 1
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
