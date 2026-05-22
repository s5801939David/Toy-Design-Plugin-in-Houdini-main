"""
Inflatable Designer - one-command installer

Usage:
  python3 install.py            # install to the current user's Houdini prefs dir
  python3 install.py --uninstall  # uninstall
  python3 install.py --user-dir /path/to/houdini21.0   # custom install location

This script will:
  1. Find the Houdini user preferences directory on macOS, Linux, or Windows.
  2. Create InflatableDesigner.json under $HOUDINI_USER_PREF_DIR/packages/.
  3. Point the JSON to this repository location, so code updates do not require
     reinstalling the package.
"""
import os
import sys
import json
import platform
import shutil
import argparse
from pathlib import Path


def find_houdini_user_dir():
    """
    Automatically find the Houdini user preferences directory.
    Priority: environment variable, platform default paths, then user input.
    """
    # 1. Prefer the environment variable.
    env = os.environ.get("HOUDINI_USER_PREF_DIR")
    if env and Path(env).exists():
        return Path(env)

    # 2. Platform default paths, taking the newest version.
    home = Path.home()
    candidates = []
    if platform.system() == "Windows":
        # Windows: %USERPROFILE%\Documents\houdini21.0
        docs = home / "Documents"
        if docs.exists():
            candidates = sorted(docs.glob("houdini*"))
    elif platform.system() == "Darwin":
        # macOS: ~/Library/Preferences/houdini/21.0
        lib = home / "Library" / "Preferences" / "houdini"
        if lib.exists():
            candidates = sorted(lib.glob("[0-9]*"))
    else:
        # Linux: ~/houdini21.0
        candidates = sorted(home.glob("houdini*"))

    # Use the newest version by lexicographic order, e.g. 21.0 > 20.5.
    if candidates:
        return candidates[-1]
    return None


def write_package_json(houdini_user_dir, package_root, name="InflatableDesigner"):
    """Generate packages/<name>.json pointing to package_root."""
    pkg_dir = houdini_user_dir / "packages"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    json_path = pkg_dir / f"{name}.json"
    config = {
        "env": [
            {"INFLATABLE_ROOT": str(package_root)}
        ],
        "path": str(package_root),
        "load_package_once": True,
        "version": "1.0.0",
        "package_description": "Inflatable Structure Designer (Skouras et al. 2014)"
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    return json_path


def verify_package_structure(package_root):
    """Check package folder completeness and warn if required pieces are missing."""
    required = [
        "python3.11libs/inflatable",
        "otls/inflatable_pattern_designer.hdanc",
    ]
    optional = ["otls", "toolbar", "help"]
    missing = []
    for sub in required:
        if not (package_root / sub).exists():
            missing.append(sub)
    if missing:
        print(f"  [!] Warning: missing required package items: {missing}")
        return False
    for sub in optional:
        exists = "OK" if (package_root / sub).exists() else "--"
        print(f"  [{exists}] {sub}/")
    return True


def install(custom_user_dir=None):
    print("=" * 60)
    print("Inflatable Designer - Install")
    print("=" * 60)

    # Locate the package root, which is the script directory.
    package_root = Path(__file__).resolve().parent
    print(f"\nPackage root: {package_root}")

    # Validate package structure.
    print("\nChecking package structure...")
    if not verify_package_structure(package_root):
        print("\n[X] Package structure is incomplete. Check the download/extraction.")
        return False

    # Find the Houdini user directory.
    if custom_user_dir:
        houdini_dir = Path(custom_user_dir).expanduser().resolve()
    else:
        houdini_dir = find_houdini_user_dir()

    if not houdini_dir or not houdini_dir.exists():
        print("\n[X] Houdini user preferences directory was not found.")
        print("    Specify it manually with --user-dir, for example:")
        print("    python3 install.py --user-dir ~/houdini21.0")
        return False

    print(f"\nHoudini user directory: {houdini_dir}")

    # Write package JSON.
    json_path = write_package_json(houdini_dir, package_root)
    print(f"\n[OK] Wrote: {json_path}")

    print("\n" + "=" * 60)
    print("Install complete. Next steps:")
    print("  1. Close all Houdini processes.")
    print("  2. Restart Houdini.")
    print("  3. In the SOP context, press Tab and search for")
    print("     'inflatable_pattern_designer'.")
    print("=" * 60)
    return True


def uninstall(custom_user_dir=None, name="InflatableDesigner"):
    print("=" * 60)
    print("Inflatable Designer - Uninstall")
    print("=" * 60)

    if custom_user_dir:
        houdini_dir = Path(custom_user_dir).expanduser().resolve()
    else:
        houdini_dir = find_houdini_user_dir()

    if not houdini_dir:
        print("[X] Houdini user directory was not found; nothing to uninstall.")
        return

    json_path = houdini_dir / "packages" / f"{name}.json"
    if json_path.exists():
        json_path.unlink()
        print(f"[OK] Removed: {json_path}")
    else:
        print(f"[--] Not found: {json_path} (probably not installed)")

    print("\nNote: this script only removes the Houdini package reference.")
    print(f"      Source folder remains: {Path(__file__).resolve().parent}")
    print("      Delete it manually if needed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inflatable Designer Installer")
    parser.add_argument("--uninstall", action="store_true", help="uninstall")
    parser.add_argument("--user-dir", default=None,
                        help="custom Houdini user directory")
    args = parser.parse_args()

    if args.uninstall:
        uninstall(args.user_dir)
    else:
        install(args.user_dir)
