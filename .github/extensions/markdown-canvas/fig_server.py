#!/usr/bin/env python
"""Serve a pickled Matplotlib figure with the WebAgg backend.

Prints one machine-readable line and then blocks:

    FIG_READY <url>

The URL is matplotlib's own single-figure page, so the canvas gets the real
navigation toolbar: pan, zoom-to-rectangle, home, back, forward and download.
"""

from __future__ import annotations

import argparse
import os
import pickle
import socket
import sys
import threading


def free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def exit_with_parent() -> None:
    """Exit when the parent closes our stdin.

    The canvas spawns this process with a pipe on stdin. When the extension
    exits, for any reason including SIGKILL, the pipe closes and the read
    returns EOF, so the server never outlives the canvas.
    """

    def watch() -> None:
        try:
            sys.stdin.buffer.read()
        finally:
            os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def patch_page() -> None:
    """Teach mpl.js to accept ArrayBuffer frames.

    ``mpl.js`` only recognises ``Blob`` frames and falls through to
    ``JSON.parse`` for anything else. Embedded browsers deliver binary
    websocket frames as ``ArrayBuffer``, so the figure never paints.
    """
    from matplotlib.backends import backend_webagg_core as core

    original = core.FigureManagerWebAgg.get_javascript

    def get_javascript(cls, stream=None):
        source = original.__func__(cls, stream)
        if stream is not None:
            return None
        return source.replace(
            "if (evt.data instanceof Blob) {",
            "if (evt.data instanceof ArrayBuffer) {\n"
            "            evt.data = new Blob([evt.data], {type: 'image/png'});\n"
            "        }\n"
            "        if (evt.data instanceof Blob) {",
            1,
        )

    core.FigureManagerWebAgg.get_javascript = classmethod(get_javascript)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("figure")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    exit_with_parent()

    import matplotlib

    matplotlib.use("WebAgg", force=True)
    matplotlib.rcParams["webagg.open_in_browser"] = False

    from matplotlib import _pylab_helpers
    from matplotlib.backends import backend_webagg as webagg

    with open(args.figure, "rb") as handle:
        figure = pickle.load(handle)

    manager = webagg.new_figure_manager_given_figure(1, figure)
    _pylab_helpers.Gcf._set_new_active_manager(manager)

    matplotlib.rcParams["webagg.address"] = args.host
    matplotlib.rcParams["webagg.port"] = free_port(args.host)
    matplotlib.rcParams["webagg.port_retries"] = 10
    webagg.WebAggApplication.initialize()
    patch_page()

    url = (
        f"http://{webagg.WebAggApplication.address}:"
        f"{webagg.WebAggApplication.port}/{manager.num}"
    )
    print(f"FIG_READY {url}", flush=True)

    webagg.WebAggApplication.start()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"fig-server error: {exc}", file=sys.stderr, flush=True)
        raise
