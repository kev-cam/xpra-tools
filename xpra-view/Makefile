# xpra-view: a small Xpra client for X11.
#
#   smak                build it
#   smak check          run its tests (tests/run-tests)
#   smak install        copy it and its manual page under $(PREFIX)
#
# Needs a C++17 compiler and the headers of libX11, libXrender, libpng,
# libjpeg and zlib (Debian: libx11-dev libxrender-dev libpng-dev
# libjpeg-dev zlib1g-dev).  Plain make builds it as well.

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

OBJS = xpra-view.o conn.o pixels.o xpra_wire.o
# what the objects are made from (install looks at these)
SRCS = xpra-view.cc conn.cc pixels.cc xpra_wire.c
HDRS = xv.h xpra_wire.h

all: xpra-view

xpra-view: $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $(OBJS) $(LIBS) $(BROTLI_LIBS)

xpra-view.o conn.o pixels.o: $(HDRS) Makefile

%.o: %.cc
	$(CXX) -std=c++17 $(PNG_CFLAGS) $(BROTLI_CFLAGS) $(CPPFLAGS) $(CXXFLAGS) -c -o $@ $<

xpra_wire.o: xpra_wire.c xpra_wire.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ xpra_wire.c

check: xpra-view
	python3 tests/run-tests

# Installs what has been built; it builds nothing, so that it can be run
# as another user than the one who compiled.  A file it is built from that
# has changed since (after a git pull, say) stops it, rather than the old
# program going in; other files, an editor's among them, do not.
install:
	@test -x xpra-view || { echo "xpra-view is not built: run make (or smak) first" >&2; exit 1; }
	@for f in $(SRCS) $(HDRS) Makefile; do \
	    if [ "$$f" -nt xpra-view ]; then \
		echo "$$f has changed since xpra-view was built: run make (or smak) first" >&2; \
		exit 1; \
	    fi; \
	done
	$(INSTALL) -d $(DESTDIR)$(BINDIR) $(DESTDIR)$(MANDIR)
	$(INSTALL) -m 755 xpra-view $(DESTDIR)$(BINDIR)/xpra-view
	$(INSTALL) -m 644 xpra-view.1 $(DESTDIR)$(MANDIR)/xpra-view.1

uninstall:
	unlink $(DESTDIR)$(BINDIR)/xpra-view
	unlink $(DESTDIR)$(MANDIR)/xpra-view.1

clean:
	$(RM) $(OBJS) xpra-view

.PHONY: all check install uninstall clean
