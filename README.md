# xpra-tools: AI Control Layer for X11 via Xpra

An AI control layer that inserts into the Xpra stack, enabling autonomous or supervised AI interaction with X11 applications.

## Architecture

```
X11 Apps ↔ Xvfb ↔ Xpra Server + AI Plugin ↔ Xpra Client ↔ Display
                        ↕ ZMQ IPC
                   AI Agent Process
```

The plugin taps Xpra's internal frame and input pipelines, exposing them over a ZMQ control plane to an external AI agent process. This gives the agent:

- **Observation**: Window frames, metadata (title, class, geometry, focus), clipboard
- **Actuation**: Mouse clicks, keyboard input, scroll, window management
- **Gating**: Observer / Supervised / Autonomous / Collaborative input modes

## Components

| File | Purpose |
|------|---------|
| `xpra_ai_control/plugin.py` | Xpra server plugin — frame tap, input injection, ZMQ bridge |
| `xpra_ai_control/agent.py` | Standalone AI agent process with ZMQ client |
| `xpra_ai_control/protocol.py` | Shared message definitions and serialisation |
| `xpra_ai_control/config.py` | Configuration loading and defaults |
| `xpra_ai_control/framebuffer.py` | Per-window composited framebuffer management |
| `examples/simple_agent.py` | Minimal agent that screenshots and clicks |
| `config.yaml` | Default configuration |

## Quick Start

### Prerequisites

```bash
# Xpra with X11 bindings
apt install xpra xvfb python3-xpra

# Python deps
pip install pyzmq pillow numpy pyyaml
```

### Running

```bash
# 1. Start Xpra with the AI control plugin
xpra start :100 \
  --start="xterm" \
  --bind-tcp=0.0.0.0:14500 \
  --env=XPRA_AI_CONTROL_CONFIG=./config.yaml

# 2. In another terminal, run the AI agent
python -m xpra_ai_control.agent --config config.yaml

# 3. Optionally attach a viewer
xpra attach tcp://localhost:14500
```

### Input Modes

| Mode | AI Sees | AI Acts | Human Acts |
|------|---------|---------|------------|
| `observer` | ✓ | ✗ | ✓ |
| `supervised` | ✓ | proposes → human approves | ✓ |
| `autonomous` | ✓ | ✓ | suppressed (kill switch active) |
| `collaborative` | ✓ | ✓ | ✓ (AI yields on conflict) |

**Kill switch**: `Ctrl+Pause` always passes through and forces mode back to `observer`.

## Configuration

See `config.yaml` for all options. Key settings:

```yaml
frame_capture:
  fps: 3.0              # Frame delivery rate to agent
  format: jpeg           # jpeg | png | raw
  quality: 70            # JPEG quality (1-100)
  scale: 1.0             # Downscale factor

control:
  mode: observer         # Default input mode
  kill_switch: ctrl+Pause

zmq:
  frame_endpoint: ipc:///tmp/xpra-ai-frames.sock
  event_endpoint: ipc:///tmp/xpra-ai-events.sock
  control_endpoint: ipc:///tmp/xpra-ai-control.sock
```

## Developing an Agent

```python
from xpra_ai_control.agent import AIAgent

agent = AIAgent("config.yaml")
agent.connect()

# Get current window list
windows = agent.query_windows()

# Grab a frame
frame = agent.get_frame(wid=windows[0]["wid"])
# frame.image is a PIL Image

# Perform actions
agent.click(wid=1, x=100, y=200)
agent.type_text("hello world")
agent.key_press("Return")

# Switch mode
agent.set_mode("autonomous")
```

## xpra-view

`xpra-view/` is a small Xpra client of our own for X11, in C++ on plain
Xlib: it shows the windows of a stock xpra session, or of TightVNC's
`Xvnc -xpra`, without Python or GTK, and reconnects by itself. The top
directory's `make` builds it (by its own Makefile, in `xpra-view/`), and
`sudo make install` installs it, with its manual page, along with the
scripts (find-xpra and the rest); `make help` lists the rest, and
`XPRA_VIEW=no` leaves it out where it cannot be compiled. `make install`
builds nothing, so it can run as root, and stops before copying anything
if xpra-view has not been built since a source changed. Its tests: `make
-C xpra-view check`; see `xpra-view/README.md`. It is GPL-2.0-or-later,
like the two projects it shares code with.

## Dependencies (Linux, Cygwin)

`make deps` checks what the scripts need and `make build-deps` what
compiling xpra-view needs; both print the commands that install what is
missing on this platform (`deps.sh`): `sudo apt install ...` on
Debian/Ubuntu, `sudo dnf install ...` on Fedora, and on Cygwin
`setup-x86_64.exe -q -P ...` with Cygwin's package names (in Cygwin's and
in Windows' form), plus what is not a package there: xpra's Windows
installer (https://xpra.org/dists/windows/; find-xpra runs
`C:\Program Files\Xpra\Xpra_cmd.exe`), nmap's (or fallback/'s stand-in,
below), net-mgr. A `make` that
fails to build xpra-view says the same of what it lacks. They install
nothing. On Cygwin, xpra-view and find-xpra draw on Cygwin/X
(`xorg-server`, `startxwin`); a file lent by xpra-player is served to
the player there by HTTP on 127.0.0.1 (no FUSE for chanfs), and played
with Windows' VLC if no other player is set.

## fallback/: ip, ifconfig and nmap where there are none

Cygwin has none of the three, which find-xpra (and net-mgr) ask for this
machine's addresses and networks, the address its subnet scan starts from,
and that scan (`nmap -p 7531` of the /24). `fallback/` has stand-ins for
them, in Perl with its core modules only: put it at the END of PATH
(`PATH=$PATH:/path/to/xpra-tools/fallback`), so that a real tool, where
there is one, comes first.

- `ip` shows what Windows' `ipconfig /all`, `route print` and `arp -a`
  say, in ip's forms: `ip [-4|-6] [-o] [-br] addr`, `ip link`,
  `ip route [default] [dev NAME]`, `ip route get ADDRESS`, `ip neigh`.
  Interfaces have Windows' names, with blanks as `_` (`Ethernet_2`); lo is
  there too. Not on Windows, it runs the real ip (from /sbin and /usr/sbin
  too).
- `ifconfig [-a] [NAME]` shows what ip says (the real ip, or fallback/'s on
  Windows) as ifconfig does; where there is a real ifconfig, that is run.
- `nmap` makes TCP connect scans of addresses, names, networks of up to a
  /16 and ranges (192.168.1.10-20), with `-p`, `-sn`, `-Pn`, `--open`,
  `-T0`..`-T5`, `-iL` and normal or grepable output (`-oN`, `-oG`); on
  Windows, an nmap installed but not on PATH is run in its place.

They change nothing and do nothing more: anything else fails, saying what
does it (netsh, route, arp, the real nmap). `fallback/tests/run-tests`
tests them, as on Windows on Windows' outputs held there (in English,
German and a language they know no word of), and against this machine's
loopback; `bin/tests/run-tests fallback` runs it.

## xpra-player

`bin/xpra-player FILE`, run in a TightVNC desktop viewed with xpra-view,
plays a video that is in the session with a player where it is viewed.
The file is not copied: xpra-player lends the session's files, through the
Xpra connection (TightVNC's relay passes them on, reading nothing), to the
viewer's `chanfs`, which mounts them as ordinary files (read-only, read as
they are played, the whole tree browsable); where the viewer has no chanfs
(Cygwin), xpra-view serves the file to its player by HTTP on 127.0.0.1
instead (seekable; that file only). chanfs and its protocol are in
the libfuse fork (kev-cam/libfuse: `chanfs/`, `include/chanfs_proto.h`);
xpra-player is a chanfs provider in Perl. Anywhere else, or with
`--local`, it plays the file in the session. `xpra-player.desktop` makes it
a handler for video files there. See `xpra-player --help` and FILES in
xpra-view's manual page.

## License

MIT
