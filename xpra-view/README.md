# xpra-view

A small Xpra client for X11: every window of an Xpra session becomes a
window on the local display.

It is one process with one thread, about 3,000 lines of C++ and C on plain
Xlib. No Python, no GTK, no GStreamer: there is little in it that can go
wrong, and when the connection drops it closes its windows and reconnects
on its own.

It attaches to

- a stock xpra server (`xpra seamless`, `xpra start`; tested with 6.5.5 and 7.0), and
- TightVNC's `Xvnc -xpra` (`/usr/local/src/TightVNC`, installed as
  `Xtightvnc`), which shares the windows of a VNC desktop.

## Build and install

    smak                 # or make
    smak check           # the tests, see below
    sudo make install    # /usr/local/bin/xpra-view and its manual page

`make install` builds nothing, so it can run as root; after a `git pull` it
stops until `make` has been run again, so that the old program cannot go in.

It needs a C++17 compiler and the headers of libX11, libXrender, libpng,
libjpeg and zlib, and libbrotli if it is there. On Debian:

    sudo apt install g++ libx11-dev libxrender-dev libpng-dev libjpeg-dev zlib1g-dev libbrotli-dev

## Use

    xpra-view :7                         # the session of display 7 on this machine
    xpra-view ssh://nas3/1               # display 1 on nas3, through ssh
    xpra-view tcp://127.0.0.1:14500/     # a TCP port
    xpra-view socket:///path/to/socket

`ssh://` runs ssh, and at the far end `socat` or `nc -U` on the session's
socket (`$XDG_RUNTIME_DIR/xpra/HOST-N` or `~/.xpra/HOST-N`); when neither is
installed, or there is no socket in those places, `xpra _proxy :N`, which is
what the stock client runs. So the far end needs one of the three, and a
machine that only runs TightVNC's `Xvnc -xpra` needs no xpra at all.
`--remote-command` replaces the lot, for a socket somewhere unusual:

    xpra-view --remote-command='socat - UNIX-CONNECT:/path/to/socket' ssh://nas3/1

Options: `--jpeg` (allow lossy pictures, for slow links), `--show-desktop`,
`--no-clipboard`, `--no-reconnect`, `--ssh=COMMAND`, `--remote-command=COMMAND`, `-v`,
`--packets`. The manual
page (`xpra-view.1`) has the details.

## What it does

- Windows: title, class, size hints, transient-for, window type and icon
  are passed on to the local window manager. Menus and tooltips
  (override-redirect windows) appear where they belong.
- Moving and resizing a window here is reported to the server; closing it
  asks the program to close it.
- A session with a desktop of its own (a VNC desktop, usually) has a
  background window and panels. They do not take over the local desktop:
  the background is not shown unless `--show-desktop` is given, and panels
  are ordinary windows.
- Keyboard, pointer, wheel, focus, the pointer's shape, the bell.
- The clipboard: CLIPBOARD and PRIMARY, both ways. Copy in a remote window
  and paste here, or the other way round; contents travel only when
  something is pasted, large ones included (up to 16 MB). `--no-clipboard`
  turns it off. A stock server compresses large contents with brotli, so
  build with libbrotli-dev (`--version` says whether it is in); without it,
  only those large pastes from a stock server fail.
- Pictures: raw pixels (with lz4 or zlib) and PNG, which are exact, and
  JPEG with `--jpeg`.
- Reconnects every two seconds after a lost connection. A server that ends
  the session, or a signal, ends the client.
- `--version` says which commit it was built from (`xpra-view 0.3 (build
  89c4a59; ...)`; `-dirty` after it: files in `xpra-view/` had changes not
  committed; `-unchecked`: git could not be asked about changes, because
  the checkout belongs to another user than the one who built it or git
  is missing, so the commit was read from `.git`; `unknown`: not built
  from a checkout git could tell about). The line it prints when it
  connects names a TightVNC server's release and build.

## What it does not do

No sound, notifications, system tray, printing or file transfer,
and no video encodings. No password or encryption on `tcp://`: use ssh.
The display needs a 24 bit true colour default visual.

## Tests

    smak check                       # or: python3 tests/run-tests
    python3 tests/run-tests --list

Each test starts a server and an Xvfb of its own, runs xpra-view on the
Xvfb and compares what its windows show, pixel for pixel, with what the
server has; keys and clicks are made with xdotool and looked for at the far
end. Most tests run twice, against TightVNC's `Xvnc -xpra` and against a
stock xpra server; a test whose server is not installed is skipped.
`bad_server` feeds the client malformed and hostile packets from a fake
server.

What a test starts goes when it ends, whether it passes, fails or is
stopped: its servers, displays and the programs on them, and the files that
name a display's own D-Bus and IBus daemons, which those daemons leave
behind (`~/.dbus/session-bus`, `~/.config/ibus/bus`, `~/.cache/ibus`). Only
the test's own is touched: a display counts as the test's while its own
server holds the display's lock, only what was started on it since then is
ended, and a daemon's files go only once it has gone, so runs at the same
time, or on other machines sharing the home, leave each other alone.
Everything a test starts runs in a session of its own, so Ctrl-C, SIGTERM
(a timeout) or SIGHUP reaches only `run-tests`: it stops the test under way,
which is cleared away like any other, and the run then ends as the signal
would have ended it. A signal ignored when the run started (nohup) stays
ignored. The logs of a test that failed or was stopped stay under
`tests/out`.

To run them with a build that has AddressSanitizer in it:

    python3 tests/run-tests --client /path/to/asan/xpra-view

A test fails if its client reports a sanitizer finding.

They need Xvfb, xdotool, xwd, xwininfo, xprop, xterm, xclock, xmessage and
a window manager (marco, metacity, openbox, xfwm4 or twm) for the `wm_`
tests. The TightVNC server is `$TIGHTVNC_XVNC`, or the one built in
`/usr/local/src/TightVNC`, or an `Xtightvnc` on the PATH.

## Sources

| File | |
|------|---|
| `xpra-view.cc` | the client: windows, input, the loop |
| `conn.cc` | transports and packet framing |
| `pixels.cc` | picture decoding |
| `xpra_wire.c`, `xpra_wire.h` | the wire format: rencodeplus, lz4. The same two files as in TightVNC's `hw/vnc`; keep them identical |
| `tests/xpraproto.py` | the protocol in Python, for the tests; also TightVNC's |

Some things about stock servers that cost time to find are written down
where they matter in `xpra-view.cc` (`sendHello`, `tellGeometry`): the
hello has to ask for `ping`, `pointer` and `mouse` or the server drops
those packets without a word, and a `configure-window` with an empty
pointer position is thrown away whole.

## Licence

GPL-2.0-or-later (`LICENCE.TXT`), like xpra and TightVNC, with which it
shares code. The rest of xpra-tools is under its own licence.
