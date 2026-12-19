#!/usr/bin/env python3
"""Patch predownloaded Ubuntu-24.04 vkcube/vkmark binaries for Debian Bookworm (GLIBC 2.36).

Rewrites GLIBC 2.38 __isoc23_sscanf / __isoc23_strtol dynamic symbol references and
redirects the `.gnu.version_r` GLIBC_2.38 entry (updating both `vna_hash` and
`vna_name`) to the existing GLIBC_2.2.5 entry so predownloaded/vkcube and
predownloaded/vkmark run cleanly on Debian Bookworm hosts.
"""

import argparse
import stat
import struct
import subprocess
import sys
from pathlib import Path


def _elf_hash(name: bytes) -> int:
    h = 0
    for b in name:
        h = (h << 4) + b
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g
    return h


def _redirect_verneed_entry(data: bytearray, old_ver: bytes, new_ver: bytes) -> int:
    """Redirect `.gnu.version_r` `old_ver` entry to existing `new_ver` in `.dynstr`."""
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]

    sections = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, _sh_type, _flags, _addr, sh_off, sh_size, sh_link = struct.unpack_from("<IIQQQQI", data, off)
        end = data.find(b"\x00", shstr_off + sh_name)
        name = bytes(data[shstr_off + sh_name : end]).decode("ascii", "replace")
        sections[name] = (sh_off, sh_size, sh_link)

    if ".gnu.version_r" not in sections or ".dynstr" not in sections:
        return 0

    vnr_off, vnr_size, _ = sections[".gnu.version_r"]
    dynstr_off, dynstr_size, _ = sections[".dynstr"]
    target_off = data.find(new_ver + b"\x00", dynstr_off, dynstr_off + dynstr_size)
    if target_off == -1:
        return 0
    target_rel = target_off - dynstr_off
    target_hash = _elf_hash(new_ver)

    patched = 0
    pos = vnr_off
    while pos < vnr_off + vnr_size:
        _vn_ver, vn_cnt, _vn_file, vn_aux, vn_next = struct.unpack_from("<HHIII", data, pos)
        apos = pos + vn_aux
        for _ in range(vn_cnt):
            _vna_hash, _vna_flags, _vna_other, vna_name, vna_next = struct.unpack_from("<IHHII", data, apos)
            end = data.find(b"\x00", dynstr_off + vna_name)
            vname = bytes(data[dynstr_off + vna_name : end])
            if vname == old_ver:
                struct.pack_into("<I", data, apos, target_hash)
                struct.pack_into("<I", data, apos + 8, target_rel)
                patched += 1
            if vna_next == 0:
                break
            apos += vna_next
        if vn_next == 0:
            break
        pos += vn_next
    return patched


def patch_elf_glibc236(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` and patch GLIBC_2.38 `__isoc23_*` symbols to GLIBC_2.2.5."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = bytearray(src.read_bytes())

    replacements = [
        (b"__isoc23_sscanf\x00", b"sscanf\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"),
        (b"__isoc23_strtol\x00", b"strtol\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"),
        (b"__isoc23_strtoul\x00", b"strtoul\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"),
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

    _redirect_verneed_entry(data, b"GLIBC_2.38", b"GLIBC_2.2.5")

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
