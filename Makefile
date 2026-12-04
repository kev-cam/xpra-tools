# xpra-tools: building and installing.
#
#   make            build xpra-view, the one part that is compiled (in
#                   xpra-view/, by its own Makefile, which keeps its build
#                   id and its tests: make -C xpra-view check)
#   make install    install the scripts (bin/*), their Perl modules and
#                   desktop file, and xpra-view with its manual page
#   make list       show what install would put where; nothing is changed
#   make uninstall  take out what install put in
#   make clean      remove what make built
#   make deps       check the scripts' runtime dependencies, and print the
#                   commands that install what is missing (deps.sh)
#   make build-deps the same for compiling xpra-view
#   make help       the targets and the variables
#
# install builds nothing, so that root can install what the checkout's
# owner built: an xpra-view not built, or older than what it is made from
# (after a git pull, say), stops it before anything is copied.
# XPRA_VIEW=no leaves xpra-view out of all of them: the scripts alone,
# where xpra-view cannot be compiled.
# Override paths on the command line, e.g.  make install PREFIX=/opt
#
# find-xpra has a hardcoded `use lib '/usr/local/src/net-mgr/lib';` in the
# source tree; install rewrites it to NETMGR_PERL5DIR so the deployed
# binary doesn't depend on the net-mgr source tree being checked out.

PREFIX           ?= /usr/local
BINDIR           ?= $(PREFIX)/bin
MANDIR           ?= $(PREFIX)/share/man/man1
NETMGR_PERL5DIR  ?= $(PREFIX)/share/perl5
XPRATOOLS_PERL5DIR ?= $(PREFIX)/share/perl5
APPSDIR          ?= $(PREFIX)/share/applications
DESTDIR          ?=
# Set FORCE=1 to skip the dependency prompt entirely (useful in CI or when
# you know your package manager differs from Debian/Ubuntu — e.g. Cygwin;
# where xpra-view cannot be built, XPRA_VIEW=no as well).
FORCE            ?=
# Set XPRA_VIEW=no to build and install the scripts without xpra-view.
XPRA_VIEW        ?= yes

BINS = launch-xpra show-x11 find-xpra find-xpra-gocryptfs xpra-helper xpra-web \
       xpra-pod xpra-pod-build xpra-player

LIBS = lib/XpraPod/Registry.pm

APPS = xpra-helper.desktop xpra-player.desktop

INSTALL ?= install

.PHONY: all xpra-view xpra-view-installable list install uninstall clean deps build-deps help

# The default: xpra-view built, by make or smak, whichever runs this.
all: xpra-view

# A build that fails says what of its needs is missing, and how to install it
# here (deps.sh build); a build that works costs no look.
xpra-view:
	@if [ "$(XPRA_VIEW)" != no ]; then \
	  $(MAKE) -C xpra-view || { \
	    sh ./deps.sh build --quiet; \
	    echo "(make build-deps: the whole list; XPRA_VIEW=no: the scripts without xpra-view)" >&2; \
	    exit 1; }; \
	fi

help:
	@echo 'Targets:'
	@echo '  all        — build xpra-view (the default)'
	@echo '  install    — install bin/* to $$(BINDIR) (default $(BINDIR)), and xpra-view'
	@echo '               with its manual page; builds nothing (run make first)'
	@echo '  list       — show what would be installed'
	@echo '  uninstall  — remove what install put in'
	@echo '  clean      — remove what make built'
	@echo '  deps       — check runtime dependencies, and print the commands that install'
	@echo '               what is missing (apt, dnf, or Cygwin'"'"'s setup-x86_64.exe)'
	@echo '  build-deps — the same for what compiling xpra-view needs'
	@echo
	@echo 'Vars (override on command line):'
	@echo '  PREFIX            ($(PREFIX))'
	@echo '  BINDIR            ($(BINDIR))'
	@echo '  MANDIR            ($(MANDIR))    — xpra-view.1'
	@echo '  NETMGR_PERL5DIR   ($(NETMGR_PERL5DIR))    — where NetMgr/*.pm lives'
	@echo '  APPSDIR           ($(APPSDIR))'
	@echo '  DESTDIR           ($(DESTDIR))'
	@echo '  FORCE             (set to 1 to skip the deps prompt)'
	@echo '  XPRA_VIEW         ($(XPRA_VIEW); no: leave xpra-view out)'

list:
	@for f in $(BINS); do echo "  bin/$$f → $(DESTDIR)$(BINDIR)/$$f"; done
	@for f in $(LIBS); do echo "  $$f → $(DESTDIR)$(XPRATOOLS_PERL5DIR)/$${f#lib/}"; done
	@for f in $(APPS); do echo "  share/applications/$$f → $(DESTDIR)$(APPSDIR)/$$f"; done
	@if [ "$(XPRA_VIEW)" != no ]; then \
	  echo "  xpra-view/xpra-view → $(DESTDIR)$(BINDIR)/xpra-view"; \
	  echo "  xpra-view/xpra-view.1 → $(DESTDIR)$(MANDIR)/xpra-view.1"; \
	fi

# --- dependencies ----------------------------------------------------------
# deps.sh checks them and prints the commands that install what is missing,
# for this platform (Debian/Ubuntu: apt; Fedora: dnf; Cygwin: setup-x86_64.exe
# -P); it installs nothing.

deps:
	@sh ./deps.sh runtime "$(NETMGR_PERL5DIR)"

build-deps:
	@sh ./deps.sh build

# xpra-view is checked first, as a prerequisite (built, and not older than
# what it is made from), so that when it would stop install nothing is
# copied, nor the dependencies checked: a failed line of a recipe does not
# stop the next under every make (smak -j runs on).  Then the dependencies,
# then xpra-view and the rest, copied from here, so that a relative DESTDIR
# or PREFIX puts them all in the same place.  (No $(MAKE) on a line that
# copies: make -n runs such a line.)
xpra-view-installable:
	@if [ "$(XPRA_VIEW)" != no ]; then \
	  $(MAKE) -C xpra-view installable || \
	  { echo "(or XPRA_VIEW=no: install the scripts without xpra-view)" >&2; exit 1; }; \
	fi

install: xpra-view-installable
	@if ! sh ./deps.sh runtime "$(NETMGR_PERL5DIR)"; then \
	  if [ "$(FORCE)" = "1" ]; then \
	    echo "(FORCE=1: continuing despite missing dependencies)"; \
	  elif [ -t 0 ]; then \
	    printf "Continue install anyway? [y/N] "; \
	    read ans; \
	    case "$$ans" in [yY]*) ;; *) echo "Aborted."; exit 1 ;; esac; \
	  else \
	    echo "(non-interactive: aborting; rerun with FORCE=1 to override)" >&2; \
	    exit 1; \
	  fi; \
	fi
	@if [ "$(XPRA_VIEW)" != no ]; then \
	  echo "  xpra-view/xpra-view → $(DESTDIR)$(BINDIR)/xpra-view"; \
	  echo "  xpra-view/xpra-view.1 → $(DESTDIR)$(MANDIR)/xpra-view.1"; \
	  $(INSTALL) -d $(DESTDIR)$(BINDIR) $(DESTDIR)$(MANDIR) && \
	  $(INSTALL) -m 755 xpra-view/xpra-view $(DESTDIR)$(BINDIR)/xpra-view && \
	  $(INSTALL) -m 644 xpra-view/xpra-view.1 $(DESTDIR)$(MANDIR)/xpra-view.1; \
	fi
	@$(INSTALL) -d $(DESTDIR)$(BINDIR)
	@for f in $(BINS); do \
	  echo "  bin/$$f → $(DESTDIR)$(BINDIR)/$$f"; \
	  sed -e "s|^use lib '/usr/local/src/net-mgr/lib';|use lib '$(NETMGR_PERL5DIR)';|" \
	      -e "s|^use lib '/usr/local/src/xpra-tools/lib';|use lib '$(XPRATOOLS_PERL5DIR)';|" \
	      -e "s|__GIT_VERSION__|$$(git -c safe.directory='$(CURDIR)' describe --always 2>/dev/null || echo unknown)|" \
	      -e "s|__SRC_DIR__|$(CURDIR)|" \
	      bin/$$f > $(DESTDIR)$(BINDIR)/$$f.tmp && \
	  mv $(DESTDIR)$(BINDIR)/$$f.tmp $(DESTDIR)$(BINDIR)/$$f && \
	  chmod 755 $(DESTDIR)$(BINDIR)/$$f; \
	done
	@$(INSTALL) -d $(DESTDIR)$(XPRATOOLS_PERL5DIR)/XpraPod
	@for f in $(LIBS); do \
	  echo "  $$f → $(DESTDIR)$(XPRATOOLS_PERL5DIR)/$${f#lib/}"; \
	  $(INSTALL) -m 644 $$f $(DESTDIR)$(XPRATOOLS_PERL5DIR)/$${f#lib/}; \
	done
	@$(INSTALL) -d $(DESTDIR)$(APPSDIR)
	@for f in $(APPS); do \
	  echo "  share/applications/$$f → $(DESTDIR)$(APPSDIR)/$$f"; \
	  $(INSTALL) -m 644 share/applications/$$f $(DESTDIR)$(APPSDIR)/$$f; \
	done

uninstall:
	@for f in $(BINS); do rm -fv $(DESTDIR)$(BINDIR)/$$f; done
	@for f in $(LIBS); do rm -fv $(DESTDIR)$(XPRATOOLS_PERL5DIR)/$${f#lib/}; done
	@for f in $(APPS); do rm -fv $(DESTDIR)$(APPSDIR)/$$f; done
	@if [ "$(XPRA_VIEW)" != no ]; then rm -fv $(DESTDIR)$(BINDIR)/xpra-view $(DESTDIR)$(MANDIR)/xpra-view.1; fi

clean:
	@if [ "$(XPRA_VIEW)" != no ]; then $(MAKE) -C xpra-view clean; fi
