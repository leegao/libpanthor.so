#!/usr/bin/env python3
"""Patch an Ubuntu 24.04/26.04 vkmark ELF binary to run on Debian Bookworm (GLIBC 2.36 / GLIBCXX 3.4.30).

Patches:
  - .gnu.version_r: GLIBC_2.38 -> GLIBC_2.2.5 (for fmod)
  - .gnu.version_r: GLIBCXX_3.4.32 -> GLIBCXX_3.4
  - .gnu.version:   _ZSt21ios_base_library_initv -> VER_NDX_GLOBAL (1), resolved from companion libassimp.so.6 shim
"""

from __future__ import annotations

import argparse
import struct
import subprocess
from pathlib import Path

SHIM_CPP = """#include <iostream>
#include <cstddef>

extern "C" {
void _ZSt21ios_base_library_initv(void) {
    static std::ios_base::Init init;
}
void _ZN6Assimp8ImporterC1Ev(void *self) { (void)self; }
void _ZN6Assimp8ImporterD1Ev(void *self) { (void)self; }
int _ZN6Assimp8Importer18SetPropertyIntegerEPKci(void *self, const char *name, int val) {
    (void)self; (void)name; (void)val;
    return 0;
}
const void *_ZN6Assimp8Importer8ReadFileEPKcj(void *self, const char *path, unsigned int flags) {
    (void)self; (void)path; (void)flags;
    return nullptr;
}
const void *_ZNK6Assimp8Importer8GetSceneEv(const void *self) {
    (void)self;
    return nullptr;
}
}
"""


def elf_hash(name: bytes) -> int:
    h = 0
    for b in name:
        h = (h << 4) + b
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g
    return h


def patch_vkmark_elf(src: Path, dst: Path) -> None:
    data = bytearray(src.read_bytes())
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]

    sections = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, _sh_type, _sh_flags, _sh_addr, sh_offset, sh_size, _sh_link, _sh_info, _sh_align, sh_entsize = (
            struct.unpack_from("<IIQQQQIIQQ", data, off)
        )
        end = data.index(b"\x00", shstr_off + sh_name)
        name = data[shstr_off + sh_name : end].decode()
        sections[name] = (sh_offset, sh_size, sh_entsize)

    dynstr_off, dynstr_sz, _ = sections[".dynstr"]
    dynsym_off, dynsym_sz, dynsym_ent = sections[".dynsym"]
    versym_off, _versym_sz, _ = sections[".gnu.version"]
    verneed_off, _verneed_sz, _ = sections[".gnu.version_r"]

    def find_dynstr(s: bytes) -> int:
        idx = data.find(s + b"\x00", dynstr_off, dynstr_off + dynstr_sz)
        if idx < 0:
            raise RuntimeError(f"Could not find {s!r} in .dynstr")
        return idx - dynstr_off

    off_glibc_225 = find_dynstr(b"GLIBC_2.2.5")
    off_glibcxx_34 = find_dynstr(b"GLIBCXX_3.4")

    pos = verneed_off
    while True:
        _vn_ver, vn_cnt, _vn_file, vn_aux, vn_next = struct.unpack_from("<HHIII", data, pos)
        apos = pos + vn_aux
        for _ in range(vn_cnt):
            _vna_hash, vna_flags, vna_other, vna_name, vna_next = struct.unpack_from("<IHHII", data, apos)
            s_end = data.index(b"\x00", dynstr_off + vna_name)
            vname = bytes(data[dynstr_off + vna_name : s_end])
            if vname == b"GLIBC_2.38":
                struct.pack_into("<IHHI", data, apos, elf_hash(b"GLIBC_2.2.5"), vna_flags, vna_other, off_glibc_225)
            elif vname == b"GLIBCXX_3.4.32":
                struct.pack_into("<IHHI", data, apos, elf_hash(b"GLIBCXX_3.4"), vna_flags, vna_other, off_glibcxx_34)
            if vna_next == 0:
                break
            apos += vna_next
        if vn_next == 0:
            break
        pos += vn_next

    nsyms = dynsym_sz // dynsym_ent
    for i in range(nsyms):
        st_name = struct.unpack_from("<I", data, dynsym_off + i * dynsym_ent)[0]
        s_end = data.index(b"\x00", dynstr_off + st_name)
        if bytes(data[dynstr_off + st_name : s_end]) == b"_ZSt21ios_base_library_initv":
            struct.pack_into("<H", data, versym_off + i * 2, 1)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    dst.chmod(0o755)


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch Ubuntu vkmark binary for Debian Bookworm.")
    parser.add_argument("--src", type=Path, required=True, help="Path to upstream vkmark ELF binary.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for vkmark_patched + libassimp.so.6.")
    args = parser.parse_args()

    out_bin = args.out_dir / "vkmark_patched"
    patch_vkmark_elf(args.src, out_bin)

    shim_cpp = args.out_dir / "vkmark_compat_shim.cpp"
    shim_cpp.write_text(SHIM_CPP, encoding="utf-8")
    shim_so = args.out_dir / "libassimp.so.6"
    subprocess.run(
        ["g++", "-shared", "-fPIC", "-O2", "-Wl,-soname,libassimp.so.6", "-o", str(shim_so), str(shim_cpp)],
        check=True,
    )
    print(f"Patched {out_bin} and built {shim_so}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
