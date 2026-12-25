#!/usr/bin/env python3
"""Zero-dependency X11 input injector using libX11.so.6 (+ optional libXtst.so.6) via ctypes.

Works without xdotool / python3-xlib. Supports:
  - focus <wid>
  - key <wid> <keysym> [--hold-ms N] [--mode sendevent|xtest]
  - click <wid> <x> <y> [--button 1] [--hold-ms N] [--mode sendevent|xtest]

Default mode is `sendevent`, which delivers events directly to the target
window without stealing desktop focus or moving the user's pointer. Use
`--mode xtest` only if a target window ignores synthetic XSendEvent events.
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
libX11.XSendEvent.argtypes = [
    ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_long, ctypes.c_void_p,
]
libX11.XSendEvent.restype = ctypes.c_int

libXtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
libXtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
libXtst.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]

REVERT_TO_PARENT = 2
CURRENT_TIME = 0
KEY_PRESS = 2
KEY_RELEASE = 3
BUTTON_PRESS = 4
BUTTON_RELEASE = 5
MOTION_NOTIFY = 6
KEY_PRESS_MASK = 1 << 0
KEY_RELEASE_MASK = 1 << 1
BUTTON_PRESS_MASK = 1 << 2
BUTTON_RELEASE_MASK = 1 << 3
POINTER_MOTION_MASK = 1 << 6


class XKeyEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("root", ctypes.c_ulong),
        ("subwindow", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("x_root", ctypes.c_int),
        ("y_root", ctypes.c_int),
        ("state", ctypes.c_uint),
        ("keycode", ctypes.c_uint),
        ("same_screen", ctypes.c_int),
    ]


class XButtonEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("root", ctypes.c_ulong),
        ("subwindow", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("x_root", ctypes.c_int),
        ("y_root", ctypes.c_int),
        ("state", ctypes.c_uint),
        ("button", ctypes.c_uint),
        ("same_screen", ctypes.c_int),
    ]


class XMotionEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("root", ctypes.c_ulong),
        ("subwindow", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("x_root", ctypes.c_int),
        ("y_root", ctypes.c_int),
        ("state", ctypes.c_uint),
        ("is_hint", ctypes.c_char),
        ("same_screen", ctypes.c_int),
    ]


class XEvent(ctypes.Union):
    _fields_ = [
        ("type", ctypes.c_int),
        ("xkey", XKeyEvent),
        ("xbutton", XButtonEvent),
        ("xmotion", XMotionEvent),
        ("pad", ctypes.c_long * 24),
    ]


def parse_wid(s: str) -> int:
    return int(s, 0)


def focus_window(dpy: int, wid: int) -> None:
    libX11.XRaiseWindow(dpy, wid)
    libX11.XSetInputFocus(dpy, wid, REVERT_TO_PARENT, CURRENT_TIME)
    libX11.XSync(dpy, 0)
    time.sleep(0.05)


def send_key(dpy: int, wid: int, keysym_name: str, hold_ms: int = 80, mode: str = "sendevent") -> None:
    ks = libX11.XStringToKeysym(keysym_name.encode("ascii"))
    if not ks:
        raise ValueError(f"Unknown X11 keysym: {keysym_name}")
    kc = libX11.XKeysymToKeycode(dpy, ks)
    if not kc:
        raise ValueError(f"No keycode mapped for keysym: {keysym_name} (0x{ks:x})")
    if mode == "xtest":
        focus_window(dpy, wid)
        libXtst.XTestFakeKeyEvent(dpy, kc, 1, CURRENT_TIME)
        libX11.XFlush(dpy)
        time.sleep(max(0.02, hold_ms / 1000.0))
        libXtst.XTestFakeKeyEvent(dpy, kc, 0, CURRENT_TIME)
        libX11.XSync(dpy, 0)
        return

    root = libX11.XDefaultRootWindow(dpy)
    ev = XEvent()
    ev.xkey.type = KEY_PRESS
    ev.xkey.send_event = 1
    ev.xkey.display = dpy
    ev.xkey.window = wid
    ev.xkey.root = root
    ev.xkey.subwindow = 0
    ev.xkey.time = CURRENT_TIME
    ev.xkey.keycode = kc
    ev.xkey.same_screen = 1
    libX11.XSendEvent(dpy, wid, 1, KEY_PRESS_MASK, ctypes.byref(ev))
    libX11.XFlush(dpy)
    time.sleep(max(0.02, hold_ms / 1000.0))
    ev.xkey.type = KEY_RELEASE
    libX11.XSendEvent(dpy, wid, 1, KEY_RELEASE_MASK, ctypes.byref(ev))
    libX11.XSync(dpy, 0)


def send_move(dpy: int, wid: int, x: int, y: int, mode: str = "sendevent") -> None:
    root = libX11.XDefaultRootWindow(dpy)
    rx = ctypes.c_int(0)
    ry = ctypes.c_int(0)
    child = ctypes.c_ulong(0)
    libX11.XTranslateCoordinates(dpy, wid, root, x, y, ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(child))
    if mode == "xtest":
        focus_window(dpy, wid)
        libXtst.XTestFakeMotionEvent(dpy, -1, rx.value, ry.value, CURRENT_TIME)
        libX11.XSync(dpy, 0)
        return

    ev = XEvent()
    ev.xmotion.type = MOTION_NOTIFY
    ev.xmotion.send_event = 1
    ev.xmotion.display = dpy
    ev.xmotion.window = wid
    ev.xmotion.root = root
    ev.xmotion.subwindow = 0
    ev.xmotion.time = CURRENT_TIME
    ev.xmotion.x = x
    ev.xmotion.y = y
    ev.xmotion.x_root = rx.value
    ev.xmotion.y_root = ry.value
    ev.xmotion.same_screen = 1
    libX11.XSendEvent(dpy, wid, 1, POINTER_MOTION_MASK, ctypes.byref(ev))
    libX11.XSync(dpy, 0)


def send_click(dpy: int, wid: int, x: int, y: int, button: int = 1, hold_ms: int = 80,
               mode: str = "sendevent") -> None:
    root = libX11.XDefaultRootWindow(dpy)
    rx = ctypes.c_int(0)
    ry = ctypes.c_int(0)
    child = ctypes.c_ulong(0)
    libX11.XTranslateCoordinates(dpy, wid, root, x, y, ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(child))
    if mode == "xtest":
        focus_window(dpy, wid)
        libXtst.XTestFakeMotionEvent(dpy, -1, rx.value, ry.value, CURRENT_TIME)
        libX11.XFlush(dpy)
        time.sleep(0.05)
        libXtst.XTestFakeButtonEvent(dpy, button, 1, CURRENT_TIME)
        libX11.XFlush(dpy)
        time.sleep(max(0.02, hold_ms / 1000.0))
        libXtst.XTestFakeButtonEvent(dpy, button, 0, CURRENT_TIME)
        libX11.XSync(dpy, 0)
        return

    ev = XEvent()
    ev.xbutton.type = BUTTON_PRESS
    ev.xbutton.send_event = 1
    ev.xbutton.display = dpy
    ev.xbutton.window = wid
    ev.xbutton.root = root
    ev.xbutton.subwindow = 0
    ev.xbutton.time = CURRENT_TIME
    ev.xbutton.x = x
    ev.xbutton.y = y
    ev.xbutton.x_root = rx.value
    ev.xbutton.y_root = ry.value
    ev.xbutton.button = button
    ev.xbutton.same_screen = 1
    libX11.XSendEvent(dpy, wid, 1, BUTTON_PRESS_MASK, ctypes.byref(ev))
    libX11.XFlush(dpy)
    time.sleep(max(0.02, hold_ms / 1000.0))
    ev.xbutton.type = BUTTON_RELEASE
    ev.xbutton.state = 1 << (7 + button)
    libX11.XSendEvent(dpy, wid, 1, BUTTON_RELEASE_MASK, ctypes.byref(ev))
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
    p_key.add_argument("--mode", choices=("sendevent", "xtest"), default="sendevent")

    p_move = sub.add_parser("move")
    p_move.add_argument("wid", type=parse_wid)
    p_move.add_argument("x", type=int)
    p_move.add_argument("y", type=int)
    p_move.add_argument("--mode", choices=("sendevent", "xtest"), default="sendevent")

    p_click = sub.add_parser("click")
    p_click.add_argument("wid", type=parse_wid)
    p_click.add_argument("x", type=int)
    p_click.add_argument("y", type=int)
    p_click.add_argument("--button", type=int, default=1)
    p_click.add_argument("--hold-ms", type=int, default=80)
    p_click.add_argument("--mode", choices=("sendevent", "xtest"), default="sendevent")

    args = ap.parse_args()
    dpy = libX11.XOpenDisplay(None)
    if not dpy:
        raise SystemExit("Failed to open X11 display")
    try:
        if args.cmd == "focus":
            focus_window(dpy, args.wid)
        elif args.cmd == "key":
            send_key(dpy, args.wid, args.keysym, args.hold_ms, args.mode)
        elif args.cmd == "move":
            send_move(dpy, args.wid, args.x, args.y, args.mode)
        elif args.cmd == "click":
            send_click(dpy, args.wid, args.x, args.y, args.button, args.hold_ms, args.mode)
    finally:
        libX11.XCloseDisplay(dpy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
