# xpra-view: a small Xpra client for X11.
#
#   smak                build it
#   smak check          run its tests (tests/run-tests)
#   smak install        copy it and its manual page under $(PREFIX)
#
# xpra-tools' own make and make install, one directory up, do the first and
# the last of these too, with its scripts.
#
# Needs a C++17 compiler and the headers of libX11, libXrender, libpng,
# libjpeg and zlib (Debian: libx11-dev libxrender-dev libpng-dev
# libjpeg-dev zlib1g-dev; make build-deps, one directory up, says what is
# missing on this platform, Cygwin's too).  Plain make builds it as well.
# _GNU_SOURCE: Cygwin's headers hide POSIX (gethostname, sigaction, pipe2)
# under -std=c++17 without it; Linux's g++ defines it anyway.

CXX ?= c++
CC ?= cc
CXXFLAGS ?= -O2 -g -Wall -Wextra
CFLAGS ?= -O2 -g -Wall
LIBS = -lX11 -lXrender -lpng -ljpeg -lz
# where png.h is, when it is not on the default path (libpng16/ on Ubuntu)
PNG_CFLAGS := $(shell pkg-config --cflags libpng 2>/dev/null)
# brotli, if there: a stock server compresses large clipboard contents with
# it (Debian: libbrotli-dev).  Without it those pastes fail, nothing else.
BROTLI_LIBS := $(shell pkg-config --libs libbrotlidec 2>/dev/null)
BROTLI_CFLAGS := $(if $(BROTLI_LIBS),-DXV_BROTLI $(shell pkg-config --cflags libbrotlidec 2>/dev/null))

PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
MANDIR ?= $(PREFIX)/share/man/man1
DESTDIR ?=
INSTALL ?= install

OBJS = xpra-view.o conn.o pixels.o apps.o list.o chooser.o files.o xpra_wire.o
# what the objects are made from (install looks at these)
SRCS = xpra-view.cc conn.cc pixels.cc apps.cc list.cc chooser.cc files.cc xpra_wire.c
HDRS = xv.h xpra_wire.h

# The version, and the commit it is built from (build-id), for --version.
# build-id.h is written again only when one of them changes, so that a
# build with nothing new compiles nothing.
VERSION = 0.7

all: xpra-view

xpra-view: $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $(OBJS) $(LIBS) $(BROTLI_LIBS)

xpra-view.o conn.o pixels.o apps.o list.o chooser.o files.o: $(HDRS) Makefile
xpra-view.o: build-id.h

build-id.h: FORCE
	@id=`sh ./build-id 2>/dev/null`; [ -n "$$id" ] || id=unknown; \
	printf '#define XV_VERSION "%s"\n#define XV_BUILD "%s"\n' '$(VERSION)' "$$id" > build-id.h.new; \
	if cmp -s build-id.h.new build-id.h; then rm -f build-id.h.new; else mv -f build-id.h.new build-id.h; fi

%.o: %.cc
	$(CXX) -std=c++17 -D_GNU_SOURCE $(PNG_CFLAGS) $(BROTLI_CFLAGS) $(CPPFLAGS) $(CXXFLAGS) -c -o $@ $<

xpra_wire.o: xpra_wire.c xpra_wire.h
	$(CC) -D_GNU_SOURCE $(CPPFLAGS) $(CFLAGS) -c -o $@ xpra_wire.c

check: xpra-view
	python3 tests/run-tests

# Installs what has been built; it builds nothing, so that it can be run
# as another user than the one who compiled.  A file it is built from that
# has changed since (after a git pull, say) stops it, rather than the old
# program going in; other files, an editor's among them, do not.
# installable is that check alone: xpra-tools' make install makes it before
# it copies anything.
installable:
	@test -x xpra-view || { echo "xpra-view is not built: run make (or smak) first" >&2; exit 1; }
	@for f in $(SRCS) $(HDRS) Makefile; do \
	    if [ "$$f" -nt xpra-view ]; then \
		echo "$$f has changed since xpra-view was built: run make (or smak) first" >&2; \
		exit 1; \
	    fi; \
	done

install: installable
	$(INSTALL) -d $(DESTDIR)$(BINDIR) $(DESTDIR)$(MANDIR)
	$(INSTALL) -m 755 xpra-view $(DESTDIR)$(BINDIR)/xpra-view
	$(INSTALL) -m 644 xpra-view.1 $(DESTDIR)$(MANDIR)/xpra-view.1

uninstall:
	unlink $(DESTDIR)$(BINDIR)/xpra-view
	unlink $(DESTDIR)$(MANDIR)/xpra-view.1

clean:
	$(RM) $(OBJS) xpra-view build-id.h build-id.h.new

# A command, not an empty rule: smak drops an empty rule's target as a
# prerequisite in a sub-make, and then never remakes build-id.h.  Phony, or
# "make -t" would make a file of that name, and build-id.h never again.
FORCE:
	@:

.PHONY: all check installable install uninstall clean FORCE
