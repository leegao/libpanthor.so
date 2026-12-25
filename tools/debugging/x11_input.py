#!/usr/bin/env python3
"""Zero-dependency X11 input injector using libX11.so.6 + libXtst.so.6 via ctypes.

Works without xdotool / python3-xlib. Supports:
  - focus <wid>
  - key <wid> <keysym> [--hold-ms N]
  - click <wid> <x> <y> [--button 1] [--hold-ms N]
"""

from __future__ import annotations

import argparse
import ctypes
import time

libX11 = ctypes.CDLL("libX11.so.6")
libXtst = ctypes.CDLL("libXtst.so.6")

libX11.XOpenDisplay.argtypes = [ctypes.c_char_p]
libX11.XOpenDisplay.restype = ctypes.c_void_p
libX11.XCloseDisplay.argtypes = [ctypes.c_void_p]
libX11.XFlush.argtypes = [ctypes.c_void_p]
libX11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
libX11.XStringToKeysym.argtypes = [ctypes.c_char_p]
libX11.XStringToKeysym.restype = ctypes.c_ulong
libX11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
libX11.XKeysymToKeycode.restype = ctypes.c_ubyte
libX11.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
libX11.XSetInputFocus.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
libX11.XTranslateCoordinates.argtypes = [
    ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong,
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_ulong),
]
libX11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
libX11.XDefaultRootWindow.restype = ctypes.c_ulong

libXtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
libXtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
libXtst.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]

REVERT_TO_PARENT = 2
CURRENT_TIME = 0


def parse_wid(s: str) -> int:
    return int(s, 0)


def focus_window(dpy: int, wid: int) -> None:
    libX11.XRaiseWindow(dpy, wid)
    libX11.XSetInputFocus(dpy, wid, REVERT_TO_PARENT, CURRENT_TIME)
    libX11.XSync(dpy, 0)
    time.sleep(0.05)


def send_key(dpy: int, wid: int, keysym_name: str, hold_ms: int = 80) -> None:
    ks = libX11.XStringToKeysym(keysym_name.encode("ascii"))
    if not ks:
        raise ValueError(f"Unknown X11 keysym: {keysym_name}")
    kc = libX11.XKeysymToKeycode(dpy, ks)
    if not kc:
        raise ValueError(f"No keycode mapped for keysym: {keysym_name} (0x{ks:x})")
    focus_window(dpy, wid)
    libXtst.XTestFakeKeyEvent(dpy, kc, 1, CURRENT_TIME)
    libX11.XFlush(dpy)
    time.sleep(max(0.02, hold_ms / 1000.0))
    libXtst.XTestFakeKeyEvent(dpy, kc, 0, CURRENT_TIME)
    libX11.XSync(dpy, 0)


def send_click(dpy: int, wid: int, x: int, y: int, button: int = 1, hold_ms: int = 80) -> None:
    focus_window(dpy, wid)
    root = libX11.XDefaultRootWindow(dpy)
    rx = ctypes.c_int(0)
    ry = ctypes.c_int(0)
    child = ctypes.c_ulong(0)
    libX11.XTranslateCoordinates(dpy, wid, root, x, y, ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(child))
    libXtst.XTestFakeMotionEvent(dpy, -1, rx.value, ry.value, CURRENT_TIME)
    libX11.XFlush(dpy)
    time.sleep(0.05)
    libXtst.XTestFakeButtonEvent(dpy, button, 1, CURRENT_TIME)
    libX11.XFlush(dpy)
    time.sleep(max(0.02, hold_ms / 1000.0))
    libXtst.XTestFakeButtonEvent(dpy, button, 0, CURRENT_TIME)
    libX11.XSync(dpy, 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_focus = sub.add_parser("focus")
    p_focus.add_argument("wid", type=parse_wid)

    p_key = sub.add_parser("key")
    p_key.add_argument("wid", type=parse_wid)
    p_key.add_argument("keysym")
    p_key.add_argument("--hold-ms", type=int, default=80)

    p_click = sub.add_parser("click")
    p_click.add_argument("wid", type=parse_wid)
    p_click.add_argument("x", type=int)
    p_click.add_argument("y", type=int)
    p_click.add_argument("--button", type=int, default=1)
    p_click.add_argument("--hold-ms", type=int, default=80)

    args = ap.parse_args()
    dpy = libX11.XOpenDisplay(None)
    if not dpy:
        raise SystemExit("Failed to open X11 display")
    try:
        if args.cmd == "focus":
            focus_window(dpy, args.wid)
        elif args.cmd == "key":
            send_key(dpy, args.wid, args.keysym, args.hold_ms)
        elif args.cmd == "click":
            send_click(dpy, args.wid, args.x, args.y, args.button, args.hold_ms)
    finally:
        libX11.XCloseDisplay(dpy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
