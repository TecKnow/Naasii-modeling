"""Build the static site that GitHub Pages serves.

Each chapter in `naasii.site.CHAPTERS` whose notebook exists is exported with
`marimo export html-wasm` to `_site/<slug>.html`, so the notebooks run in the
reader's browser. The shared `naasii` package is copied to `_site/public/naasii/`
with a `MANIFEST.txt`; every notebook's setup block downloads it from there.

Usage:
    .venv/bin/python scripts/build_site.py
    python -m http.server --directory _site
"""

import shutil
import subprocess
import sys
from pathlib import Path

from naasii.site import CHAPTERS

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
PACKAGE_DIR = ROOT / "src" / "naasii"
SITE_DIR = ROOT / "_site"
# Files the exporter drops next to the pages that the site does not need.
UNWANTED_FILES = ("CLAUDE.md",)


def export_notebook(slug: str) -> None:
    """Export one notebook to a page that runs in the browser."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "marimo",
            "export",
            "html-wasm",
            str(NOTEBOOK_DIR / f"{slug}.py"),
            "-o",
            str(SITE_DIR / f"{slug}.html"),
            "--mode",
            "run",
            "-f",
        ],
        check=True,
        cwd=ROOT,
    )


def copy_shared_package() -> list[str]:
    """Copy the shared package into the site and list its files in a manifest."""
    target = SITE_DIR / "public" / "naasii"
    target.mkdir(parents=True, exist_ok=True)
    names = sorted(path.name for path in PACKAGE_DIR.glob("*.py"))
    for name in names:
        shutil.copyfile(PACKAGE_DIR / name, target / name)
    (target / "MANIFEST.txt").write_text("\n".join(names) + "\n")
    return names


def main() -> None:
    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    SITE_DIR.mkdir()

    built, skipped = [], []
    for chapter in CHAPTERS:
        if (NOTEBOOK_DIR / f"{chapter.slug}.py").exists():
            export_notebook(chapter.slug)
            built.append(chapter.slug)
        else:
            skipped.append(chapter.slug)

    module_names = copy_shared_package()
    (SITE_DIR / ".nojekyll").touch()
    for name in UNWANTED_FILES:
        (SITE_DIR / name).unlink(missing_ok=True)

    print(f"Built {len(built)} pages in {SITE_DIR}: {', '.join(built)}")
    print(f"Shared package files: {', '.join(module_names)}")
    if skipped:
        print(f"Skipped chapters with no notebook yet: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
