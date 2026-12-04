# xpra-view

A small Xpra client for X11: every window of an Xpra session becomes a
window on the local display.

It is one process with one thread, about 6,500 lines of C++ and C on plain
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

xpra-tools' own `make` and `sudo make install`, one directory up, do the
first and the last with the scripts (find-xpra and the rest). `make install`
builds nothing, so it can run as root; after a `git pull` it stops until
`make` has been run again, so that the old program cannot go in (from the
top directory, before anything at all is copied).

It needs a C++17 compiler and the headers of libX11, libXrender, libpng,
libjpeg and zlib, and libbrotli if it is there. On Debian:

    sudo apt install g++ libx11-dev libxrender-dev libpng-dev libjpeg-dev zlib1g-dev libbrotli-dev

## Use

    xpra-view :7                         # the session of display 7 on this machine
    xpra-view ssh://nas3/1               # display 1 on nas3, through ssh
    xpra-view tcp://127.0.0.1:14500/     # a TCP port
    xpra-view socket:///path/to/socket

`ssh://` runs ssh, and at the far end `socat` or `nc -U` on the session's
socket (`$XDG_RUNTIME_DIR/xpra/HOST-N` or `~/.xpra/HOST-N`, else one for the
display that `/proc/net/unix` lists, as for an Xvnc started under another
host name); when neither is installed, or there is no socket in those
places, `xpra _proxy :N`, which is what the stock client runs. A socket
found that the login cannot reach (another user's `~/.xpra`) is said, with
the display's owner, who is the one to log in. So the far end needs one of the three, and a
machine that only runs TightVNC's `Xvnc -xpra` needs no xpra at all.
`--remote-command` replaces the lot, for a socket somewhere unusual:

    xpra-view --remote-command='socat - UNIX-CONNECT:/path/to/socket' ssh://nas3/1

Options: `--jpeg` (allow lossy pictures, for slow links), `--show-desktop`,
`--no-clipboard`, `--no-reconnect`, `--ssh=COMMAND`, `--remote-command=COMMAND`, `-v`,
`--packets`, `--list`, `--list-timeout=SECONDS`, `--app=PATTERN`, `--choose`. The manual
page (`xpra-view.1`) has the details.

### One application of a desktop

`--list` prints the applications of a session, and `--app` relays only the
chosen ones, much as `xpra attach` would relay a whole seamless session:

    $ xpra-view --list ssh://nas3/1
    #SELECTOR  PID   WINDOWS  HIDDEN  TYPES          CLASS             MACHINE  RELAYED  TITLE       COMMAND
    @3         1301  1        0       NORMAL         xterm.XTerm       nas3     no       kc@nas3: ~  xterm
    @4         1340  2        0       NORMAL,DIALOG  Mail.thunderbird  nas3     no       Inbox       thunderbird
    @1         1234  1        0       DESKTOP        desktop.Caja      nas3     no       Desktop     caja -n
    $ xpra-view --app=thunderbird --app=@3 ssh://nas3/1

A pattern is `@N` (TightVNC's number for it), `pid:N`, `class:NAME`,
`title:TEXT`, `cmd:TEXT`, or a name (instance, class or program). It is
tried on an application once, when the application first appears, so a
Thunderbird started later is relayed too. TightVNC's `Xvnc -xpra` (from the
release with application support) numbers its applications (X connections)
and sends only the chosen ones' windows, with the dialogs other programs
show for them. A stock server, or an older TightVNC, sends every window:
xpra-view then makes the applications itself, from the windows' processes
(or classes), and hides the windows of the others; a stock server unmaps
those in the session until a client shows them. `--list` opens no display
and leaves an attached client attached; for a program reading it, the
fields are separated by tabs. Its first column is what `--app=` takes for
exactly that application in that list: `@N`, or else `pid:N`, `class:NAME`
or `title:TEXT`, whichever chooses no other. Through ssh it waits two
minutes for the answer, time to type a password, and 15 seconds elsewhere
(`--list-timeout=SECONDS` changes that); a signal stops it, and its ssh
with it.
The manual page has the rest (minimised applications, the clipboard, exit
status).

`--choose` opens a window with a check box for each application (its
class, its title, how many windows it has), ticked at first where an
`--app` pattern chooses it:

    $ xpra-view --choose --app=thunderbird ssh://nas3/1

A click, or Space, ticks or unticks a row, and the application's windows
come or go at once; the keys move from row to row, and a long list scrolls.
Its two buttons (or the keys `+` and `-`, and Ctrl with the wheel; `0` for
100%) draw it larger and smaller, from 50% to 300%. 100% follows the
desktop's Xft.dpi, as GTK, Qt and Tk do: 26-pixel text where that is 192,
a desktop set to twice the size. The size last chosen is kept in
`~/.config/xpra-view/chooser` for the next one.
Against TightVNC the server is told; elsewhere xpra-view hides the windows
itself, and one shown again comes back as it was, icon and all. The rows
are greyed while the connection is down, and the window is still drawn and
can still be closed then. Closing it ends the relay (with exit status 0);
the programs keep running. find-xpra's "Relay apps..." starts its relays
with `--choose` unless its "and a chooser" is unticked.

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
- Reconnects every two seconds after a lost connection. When the server
  says it is being upgraded ("server upgrade": TightVNC's `Xvnc` reloading
  its Xpra relay, or a stock server's `xpra upgrade`), it reconnects at
  once, keeping the chosen applications: an upgrade is not the end of the
  session, except with `--no-reconnect` (exit status 1). A server that ends
  the session in any other way, or a signal, ends the client.
- Files lent in a TightVNC desktop: `xpra-player FILE` there plays the
  file with a player here (`--player`, else vlc, mpv or mplayer), not
  copied but lent through the Xpra connection to a `chanfs` here (the
  libfuse fork's), which mounts it under `--files-dir` as part of the
  session's whole tree: the player reads as it plays, seeks, and can
  browse. The player's end closes the channel. Without `chanfs` (on the
  PATH, or `XPRA_VIEW_CHANFS`; Cygwin has no FUSE), or with
  `--files-via=http`, xpra-view serves the one file to the player itself
  at `http://127.0.0.1:PORT/TOKEN/NAME`, each range (seek) read from
  xpra-player as it is asked for; on Cygwin Windows' VLC plays it.
  `--no-files` turns it off. See FILES in the manual page.
- `--version` says which commit it was built from (`xpra-view 0.5 (build
  89c4a59; ...)`; `-dirty` after it: files in `xpra-view/` had changes not
  committed; `-unchecked`: git could not be asked about changes, because
  the checkout belongs to another user than the one who built it or git
  is missing, so the commit was read from `.git`; `unknown`: not built
  from a checkout git could tell about). The line it prints when it
  connects names a TightVNC server's release and build.

## What it does not do

No sound, notifications, system tray, printing or file transfer (but
see xpra-player above),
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

`list` and `apps` (`--list`, `--app`) run three times: against a stock
server, against a TightVNC that lists its applications (they fail with
"build the TightVNC tree first" when the TightVNC server found does not),
and against one that does not, where xpra-view makes the applications
itself: `$TIGHTVNC_OLD_XVNC`, or else the TightVNC server found if it is
one (otherwise these are skipped; one that can load its Xpra relay again
always lists them). `list_fake` and the `apps_` tests drive
a fake server that records what the client sends: TightVNC's list and the
selection, patterns, reconnecting to a server started again, hidden
windows, mistakes, and `--list`'s output and failures (one waits out the
15 seconds of a server that never answers; through an ssh that never
answers it is still waiting then, and a signal ends it and the ssh).
`list_nohup` starts `--list` with SIGHUP, SIGINT or SIGTERM ignored, as
nohup does: that signal, sent to the whole job, ends neither it nor its
ssh, and another still does.
`apps_startup` has a dialog announced before its main window, which must
not keep a title pattern from choosing the application, and five thousand
windows that must cost one grouping; `list_fake` lists twenty thousand
in moments; `apps_selectors` checks that each selector `--list` prints
chooses its application alone, where pids and classes are shared.
`apps_minimised` minimises a stock session's first window: `--list`'s
title still chooses the application, and the client counts the window as
minimised.

`choose` (`--choose`) runs on the same three kinds of server: rows are
found by their windows' names (the selectors) and clicked with xdotool,
and the windows looked for, with the client's `-v` lines as the moment
from which one must be there or must be gone; a window shown again is
compared with the server's pixel for pixel, and on a stock server it gets
the icon that came while it was hidden. `choose_fake` drives the chooser
against a fake server: eighty rows (it scrolls, with the keys and the
wheel), titles in every script and none (a title that changes changes the
row's pixels, in ASCII and in Cyrillic), ticks by click and by key,
closing it (exit status 0), greyed rows while the connection is down, and
closing it while the client waits between two tries, or for a TCP
connection that is never answered. `choose_zoom` zooms it in and out with
the keys, the buttons and Ctrl with the wheel, and measures what that
does: rows twice as high, and their text, check boxes and tick marks twice
as large, at 200%; the window as large as at first back at 100%, even
after + - + at once (not taken for sizing by hand), and left as it is once
it is sized by hand, where its bottom line then stops short of the
buttons; 50% the smallest, its button grey; 0 on a French keyboard, where
0 is shifted; the size kept for the next chooser (the nearest it has for
one it has not, 100% for one it cannot read, kept too in an
XDG_CONFIG_HOME not made yet); 26 pixels at 100% on a desktop of Xft.dpi
192, where of 1000 applications it lists the 780 that X's coordinates can
place (885 at 90%); and at Xft.dpi 120, a zoom out that skips a size whose
font would be wider. The tests' displays have X resources of their own,
none, so that those of the one who runs them are not read.

`upgrade_fake`, `upgrade_fake_nohello`, `upgrade_fake_expiry`,
`upgrade_fake_burst`, `upgrade_fake_burst_close`, `upgrade_fake_burst_reset`
and `upgrade_no_reconnect` drive a fake server that says "server upgrade":
the client must be back within a second with the same hello and the same
choice (and exit on any other reason), try again for a minute when a
connection then ends before its hello (as one through ssh can), and not
after (`upgrade_fake_expiry` makes the minute 3 s through
`XPRA_VIEW_TEST_UPGRADE_MS`, which is for the tests only and can only
shorten it), handle the packet when it is read in one go with draws and
the end of the connection (the client is stopped while they arrive, and
the draws take it several turns of its loop), also when the server's end
is then closed, so that the client's writes fail meanwhile, or reset, so
that its read fails right after the packets, and exit with
`--no-reconnect`. `write_fails` fails the client's writes while the server
goes on sending (a unix socket shut for reading at the server's end): the
session must end 2 s later. `reload`, `reload_choose`, `reload_ssh` and
`reload_clipboard` have a TightVNC server load its Xpra relay again
(SIGUSR2) under a client with `--app`, with `--choose`, through `ssh://`
(with socat), and with something copied on each side. They need a server
that can (its `-help` names `-xpramodule`), and are skipped otherwise.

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

They need Xvfb, xdotool, xwd, xwininfo, xprop, xterm, xclock, xmessage, a C
compiler (for the helpers `typedwin.c`, `appwin.c`...) and a window manager
(marco, metacity, openbox, xfwm4 or twm) for the `wm_` tests. The TightVNC
server is `$TIGHTVNC_XVNC`, or the one built in `/usr/local/src/TightVNC`,
or an `Xtightvnc` on the PATH.

## Sources

| File | |
|------|---|
| `xpra-view.cc` | the client: windows, input, the loop; which windows are shown |
| `apps.cc` | applications: TightVNC's list, or made from windows; `--app` patterns; the choice |
| `list.cc` | `--list` |
| `chooser.cc` | `--choose`: the window with a check box for each application |
| `conn.cc` | transports and packet framing |
| `pixels.cc` | picture decoding |
| `files.cc` | files lent in the session (xpra-player): chanfs started, the "chanfs" packets passed to it, the player started; or, without chanfs, the file served to the player by HTTP on 127.0.0.1 (xpra-view speaking chanfs's side) |
| `xpra_wire.c`, `xpra_wire.h` | the wire format: rencodeplus, lz4. The same two files as in TightVNC's `hw/vnc`; keep them identical |
| `tests/xpraproto.py` | the protocol in Python, for the tests; also TightVNC's |
| `tests/appwin.c` | an application with a dialog and a popup, for the tests; also TightVNC's |

Some things about stock servers that cost time to find are written down
where they matter in `xpra-view.cc` (`sendHello`, `tellGeometry`): the
hello has to ask for `ping`, `pointer` and `mouse` or the server drops
those packets without a word, and a `configure-window` with an empty
pointer position is thrown away whole.

## Licence

GPL-2.0-or-later (`LICENCE.TXT`), like xpra and TightVNC, with which it
shares code. The rest of xpra-tools is under its own licence.
