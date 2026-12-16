#!/usr/bin/env python3
"""Patch predownloaded Ubuntu-24.04 vkcube/vkmark binaries for Debian Bookworm (GLIBC 2.36).

Rewrites GLIBC 2.38 __isoc23_sscanf / __isoc23_strtol dynamic symbol references and
.gnu.version_r requirements so predownloaded/vkcube and predownloaded/vkmark run cleanly
on Debian Bookworm hosts (including the sandbox container), outputting patched binaries
under third_party/prebuilts/vkapps/.
"""

import argparse
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path


def patch_elf_glibc236(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` and patch GLIBC_2.38 __isoc23_* symbols to GLIBC_2.36."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = bytearray(src.read_bytes())

    # Replace __isoc23_sscanf / __isoc23_strtol symbol names in-place (preserving length via NUL pad)
    replacements = [
        (b"__isoc23_sscanf\x00", b"sscanf\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"),
        (b"__isoc23_strtol\x00", b"strtol\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"),
        (b"__isoc23_strtoul\x00", b"strtoul\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"),
        (b"GLIBC_2.38\x00", b"GLIBC_2.36\x00"),
    ]
    for old, new in replacements:
        assert len(old) == len(new)
        idx = 0
        while True:
            pos = data.find(old, idx)
            if pos == -1:
                break
            data[pos : pos + len(new)] = new
            idx = pos + len(new)

    dst.write_bytes(data)
    st = dst.stat()
    dst.chmod(st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch vkcube/vkmark for Bookworm GLIBC 2.36")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (repo / "third_party/prebuilts/vkapps")
    out_dir.mkdir(parents=True, exist_ok=True)

    vkmark_helper = repo / "tools/patch_vkmark_bookworm.py"
    for name in ("vkcube", "vkmark"):
        src = repo / "predownloaded" / name
        dst = out_dir / f"{name}_patched"
        if not src.exists():
            print(f"[patch_vkapps] SKIP {name}: {src} not found")
            continue
        if name == "vkmark" and vkmark_helper.exists():
            rc = subprocess.call([sys.executable, str(vkmark_helper), str(src), str(dst)])
            if rc != 0:
                patch_elf_glibc236(src, dst)
        else:
            patch_elf_glibc236(src, dst)
        print(f"[patch_vkapps] OK {src.name} -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
