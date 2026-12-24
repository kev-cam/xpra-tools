#!/bin/sh
# deps.sh: what xpra-tools needs, checked, and the commands that install
# what is missing on this platform (Debian/Ubuntu, Fedora, Cygwin).
#
#   sh deps.sh runtime [NETMGR_PERL5DIR]    the scripts' needs (make deps)
#   sh deps.sh build                        what compiling xpra-view needs
#                                           (make build-deps)
#   sh deps.sh build --quiet                the same, saying only what is
#                                           missing and how to install it
#
# Exit status: 0 when nothing required is missing, 1 otherwise.  Only
# prints: it installs nothing.
#
# Each need is named by its Debian package; pkg() gives this platform's,
# note() says where to get one that is not a package here.

what=${1:-runtime}
quiet=
netmgr=/usr/local/share/perl5
case "${2:-}" in
--quiet) quiet=1 ;;
?*) netmgr=$2 ;;
esac

case "$(uname -o 2>/dev/null)" in
Cygwin) plat=cygwin ;;
*)
    if command -v apt-get >/dev/null 2>&1; then plat=debian
    elif command -v dnf >/dev/null 2>&1; then plat=fedora
    else plat=other
    fi ;;
esac

miss=
opt_miss=

say() { [ -n "$quiet" ] || printf "$@"; }

check() {       # check TEST NAME DESCRIPTION
    if ( eval "$1" ) >/dev/null 2>&1; then
        say "  ok       %-20s %s\n" "$2" "$3"
    else
        say "  MISSING  %-20s %s\n" "$2" "$3"
        miss="$miss $2"
    fi
}
check_opt() {   # check_opt TEST NAME DESCRIPTION
    if ( eval "$1" ) >/dev/null 2>&1; then
        say "  ok       %-20s %s (optional)\n" "$2" "$3"
    else
        say "  optional %-20s %s\n" "$2" "$3"
        opt_miss="$opt_miss $2"
    fi
}

# This platform's package for a need, "" when it is not a package here.
pkg() {
    case $plat in
    cygwin)
        case $1 in
        perl|make|socat) echo "$1" ;;
        openssh-client) echo openssh ;;
        libtk-perl) echo perl-Tk ;;
        ssh-askpass-gnome) echo gnome-ssh-askpass ;;
        x11-utils) echo xprop ;;
        xorg-server) echo "xorg-server xinit" ;;
        g++) echo gcc-g++ ;;
        pkg-config) echo pkgconf ;;
        libx11-dev) echo libX11-devel ;;
        libxrender-dev) echo libXrender-devel ;;
        libpng-dev) echo libpng-devel ;;
        libjpeg-dev) echo libjpeg-devel ;;
        zlib1g-dev) echo zlib-devel ;;
        libbrotli-dev) echo libbrotli-devel ;;
        *) echo "" ;;
        esac ;;
    fedora)
        case $1 in
        perl|make|socat|xpra|nmap|gocryptfs) echo "$1" ;;
        openssh-client) echo openssh-clients ;;
        libtk-perl) echo perl-Tk ;;
        ssh-askpass-gnome) echo openssh-askpass ;;
        x11-utils) echo xprop ;;
        fuse) echo fuse3 ;;
        g++) echo gcc-c++ ;;
        pkg-config) echo pkgconf-pkg-config ;;
        libx11-dev) echo libX11-devel ;;
        libxrender-dev) echo libXrender-devel ;;
        libpng-dev) echo libpng-devel ;;
        libjpeg-dev) echo libjpeg-turbo-devel ;;
        zlib1g-dev) echo zlib-devel ;;
        libbrotli-dev) echo brotli-devel ;;
        *) echo "" ;;
        esac ;;
    *)
        case $1 in
        net-mgr|chanfs|sudo-cat) echo "" ;;
        *) echo "$1" ;;
        esac ;;
    esac
}

# Where to get a need that is not a package here.
note() {
    case $1 in
    xpra)
        if [ $plat = cygwin ]; then
            echo "xpra: the Windows installer, or its zip unpacked under C:\\Program Files (Xpra-VERSION), from https://xpra.org/dists/windows/ (find-xpra runs Xpra_cmd.exe there)"
        else
            echo "xpra: not a package here; xpra.org's repository: see https://github.com/Xpra-org/xpra/wiki/Download"
        fi ;;
    nmap) echo "nmap: the Windows installer from https://nmap.org/download.html, or fallback/nmap here (a stand-in: TCP connect scans), with fallback/ at the end of PATH" ;;
    net-mgr) echo "net-mgr: make install in its checkout (/usr/local/src/net-mgr), so that NetMgr/Client.pm is under $netmgr" ;;
    chanfs) echo "chanfs: from the libfuse fork (github.com/kev-cam/libfuse, master): build it (meson, ninja), then install build/chanfs/chanfs in /usr/local/bin" ;;
    sudo-cat) echo "sudo-cat: a local helper, no package (show-x11 reads other users' /proc/PID/cmdline with it; DONT_SUDO=1 does without)" ;;
    gocryptfs|fuse) echo "$1: no Cygwin package (needed only with ~/.ssh/keys-gocryptfs)" ;;
    *) echo "$1: no package known here" ;;
    esac
}

# Cygwin's installer: run again with -P, it adds packages.
cygwin_setup() {
    for f in "${CYGWIN_SETUP:-}" /cygdrive/c/Users/Public/Downloads/setup-x86_64.exe \
             "$HOME/Downloads/setup-x86_64.exe" /cygdrive/c/cygwin64/setup-x86_64.exe \
             /cygdrive/c/Users/*/Downloads/setup-x86_64.exe; do
        [ -n "$f" ] && [ -f "$f" ] && { echo "$f"; return; }
    done
    echo "setup-x86_64.exe"
}

# The commands that install NAMES (needs): packages in one command, the
# rest one note each.
hint() {        # hint WHAT NAMES...
    label=$1; shift
    pkgs= notes=
    for n in "$@"; do
        p=$(pkg "$n")
        # (a package this system's apt cannot install - Ubuntu 26.04 has
        # no xpra - is a note, not part of the apt command)
        if [ -n "$p" ] && [ $plat = debian ] && command -v apt-cache >/dev/null 2>&1 &&
           ! apt-cache policy $p 2>/dev/null | grep -q 'Candidate: [^(]'; then
            p=
        fi
        if [ -n "$p" ]; then pkgs="$pkgs $p"
        else notes="$notes
  $(note "$n")"
        fi
    done
    pkgs=$(echo $pkgs | tr ' ' '\n' | awk '!seen[$0]++' | tr '\n' ' ')
    pkgs=${pkgs% }
    if [ -n "$pkgs" ]; then
        case $plat in
        cygwin)
            s=$(cygwin_setup)
            echo "To install $label (Cygwin), as the user who installed Cygwin, with Cygwin's own programs closed if setup asks:"
            echo "  \"$s\" -q -P $(echo $pkgs | tr ' ' ',')"
            w=$(cygpath -w "$s" 2>/dev/null) && [ "$s" != setup-x86_64.exe ] &&
                echo "  (from a Windows prompt: \"$w\" -q -P $(echo $pkgs | tr ' ' ','))"
            [ "$s" = setup-x86_64.exe ] && echo "  (setup-x86_64.exe from https://cygwin.com/setup-x86_64.exe)" ;;
        debian) echo "To install $label (Debian/Ubuntu):"; echo "  sudo apt install $pkgs" ;;
        fedora) echo "To install $label (Fedora):"; echo "  sudo dnf install $pkgs" ;;
        *) echo "To install $label, packages named about: $pkgs" ;;
        esac
    fi
    [ -n "$notes" ] && echo "Not packages here:$notes"
    return 0
}

# can the C++ compiler build against HEADER and LIBS?
probe() {       # probe HEADER LIBS
    cxx=${CXX:-c++}
    command -v "$cxx" >/dev/null 2>&1 || cxx=g++
    printf '#include <stdio.h>\n#include <%s>\nint main(void) { return 0; }\n' "$1" |
        "$cxx" -x c++ - $(pkg-config --cflags libpng 2>/dev/null) $2 -o "${TMPDIR:-/tmp}/xpra-tools-probe.$$" >/dev/null 2>&1
    rc=$?
    rm -f "${TMPDIR:-/tmp}/xpra-tools-probe.$$" "${TMPDIR:-/tmp}/xpra-tools-probe.$$.exe"
    return $rc
}

case $what in
runtime)
    check 'command -v perl' perl 'Perl interpreter'
    check 'command -v xpra && exit 0; for f in "/cygdrive/c/Program Files"*/Xpra/Xpra_cmd.exe "/cygdrive/c/Program Files"*/Xpra-*/Xpra_cmd.exe; do [ -x "$f" ] && exit 0; done; exit 1' \
          xpra 'xpra (attach/start sessions; on Cygwin the Windows install under Program Files is detected automatically)'
    check 'command -v ssh' openssh-client 'ssh client (remote show-x11 probe)'
    check_opt 'command -v ip || command -v ifconfig || command -v ipconfig' \
          iproute2 'ip / ifconfig / ipconfig (local-IP detection + nmap-scan source IP; any one is fine; fallback/ip on Cygwin)'
    check "perl -MNetMgr::Client -I'$netmgr' -e 1" net-mgr "NetMgr::Client at $netmgr (install net-mgr)"
    check 'perl -MTk -e 1' libtk-perl 'Perl/Tk (find-xpra chooser window)'
    check '[ -x /usr/bin/ssh-askpass ] || [ -x /usr/libexec/gnome-ssh-askpass ]' ssh-askpass-gnome \
          'ssh-askpass GUI (find-xpra password prompts; any ssh-askpass provider works: ssh-askpass-gnome, ksshaskpass, ...)'
    if [ $plat = cygwin ]; then
        check_opt 'command -v XWin' xorg-server 'Cygwin/X (find-xpra, xpra-view and Tk draw on an X display: startxwin)'
    fi
    check_opt 'command -v nmap' nmap 'nmap — fallback discovery if NET_MGR_LISTEN unset'
    check_opt 'command -v xprop' x11-utils 'xprop — xpra-player finds the TightVNC relay that lends files with it'
    if [ $plat != cygwin ]; then
        # no FUSE on Cygwin: xpra-player's files are played in the session
        check_opt 'command -v chanfs' chanfs "chanfs (the libfuse fork's) — xpra-view takes files lent by xpra-player with it"
        check_opt 'command -v sudo-cat' sudo-cat 'sudo-cat — show-x11 reads /proc/*/cmdline with it'
        check_opt 'command -v gocryptfs' gocryptfs 'gocryptfs — needed only if ~/.ssh/keys-gocryptfs is configured (find-xpra-gocryptfs mounts the cleartext at ~/.keys on demand)'
        check_opt 'command -v fusermount || command -v fusermount3' fuse 'fusermount — companion to gocryptfs; same condition as above'
    fi
    ;;
build)
    say "Compiling xpra-view needs:\n"
    check 'command -v "${CXX:-c++}" || command -v g++' g++ 'a C++17 compiler'
    check 'command -v make' make 'make (or smak)'
    check_opt 'command -v pkg-config' pkg-config 'pkg-config (finds libpng and brotli where they are not on the default path)'
    if command -v "${CXX:-c++}" >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1; then
        check 'probe X11/Xlib.h -lX11' libx11-dev 'Xlib headers and library'
        check 'probe X11/extensions/Xrender.h "-lXrender -lX11"' libxrender-dev 'XRender headers and library'
        check 'probe png.h -lpng' libpng-dev 'libpng headers and library'
        check 'probe jpeglib.h -ljpeg' libjpeg-dev 'libjpeg headers and library'
        check 'probe zlib.h -lz' zlib1g-dev 'zlib headers and library'
        check_opt 'probe brotli/decode.h -lbrotlidec' libbrotli-dev 'brotli (large pastes from a stock xpra server)'
    else
        # no compiler to try them with: all of them, then
        for n in libx11-dev libxrender-dev libpng-dev libjpeg-dev zlib1g-dev; do miss="$miss $n"; done
        opt_miss="$opt_miss libbrotli-dev"
        say "  (no compiler to look for the libraries with: they are listed as missing)\n"
    fi
    ;;
*)
    echo "usage: sh deps.sh runtime [NETMGR_PERL5DIR] | build [--quiet]" >&2
    exit 2 ;;
esac

miss=$(echo $miss)
opt_miss=$(echo $opt_miss)
if [ -n "$miss" ]; then
    echo
    echo "Missing required: $miss"
    hint "them" $miss
fi
if [ -n "$opt_miss" ] && [ -z "$quiet" ]; then
    echo
    echo "Missing optional: $opt_miss"
    hint "those too" $opt_miss
fi
[ -z "$miss" ]
