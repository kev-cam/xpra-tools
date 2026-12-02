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
#   make deps       check the scripts' runtime dependencies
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

.PHONY: all xpra-view xpra-view-installable list install uninstall clean deps help

# The default: xpra-view built, by make or smak, whichever runs this.
all: xpra-view

xpra-view:
	@if [ "$(XPRA_VIEW)" != no ]; then $(MAKE) -C xpra-view; fi

help:
	@echo 'Targets:'
	@echo '  all        — build xpra-view (the default)'
	@echo '  install    — install bin/* to $$(BINDIR) (default $(BINDIR)), and xpra-view'
	@echo '               with its manual page; builds nothing (run make first)'
	@echo '  list       — show what would be installed'
	@echo '  uninstall  — remove what install put in'
	@echo '  clean      — remove what make built'
	@echo '  deps       — check runtime dependencies'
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

# --- shared dependency-check shell snippet --------------------------------
# Sets $$miss to the space-separated list of missing required packages and
# $$opt_miss to missing optionals.  Used by both `deps` and `install`.

define DEPS_CHECK_SH
miss=""; opt_miss=""; \
check() { \
  if /bin/sh -c "$$1" >/dev/null 2>&1; then \
    printf "  ok       %-20s %s\n" "$$2" "$$3"; \
  else \
    printf "  MISSING  %-20s %s\n" "$$2" "$$3"; \
    miss="$$miss $$2"; \
  fi; \
}; \
check_opt() { \
  if /bin/sh -c "$$1" >/dev/null 2>&1; then \
    printf "  ok       %-20s %s (optional)\n" "$$2" "$$3"; \
  else \
    printf "  optional %-20s %s\n" "$$2" "$$3"; \
    opt_miss="$$opt_miss $$2"; \
  fi; \
}; \
check 'command -v perl'  perl       'Perl interpreter'; \
check 'command -v xpra || [ -x "/cygdrive/c/Program Files/Xpra/Xpra_cmd.exe" ] || [ -x "/cygdrive/c/Program Files (x86)/Xpra/Xpra_cmd.exe" ]' \
                         xpra       'xpra (attach/start sessions; on Cygwin the Windows install under Program Files is detected automatically)'; \
check 'command -v ssh'   openssh-client 'ssh client (remote show-x11 probe)'; \
check_opt 'command -v ip || command -v ifconfig || command -v ipconfig' \
                         iproute2   'ip / ifconfig / ipconfig (local-IP detection + nmap-scan source IP; any one is fine)'; \
check '/usr/bin/perl -MNetMgr::Client -I$(NETMGR_PERL5DIR) -e 1' \
                         net-mgr    "NetMgr::Client at $(NETMGR_PERL5DIR) (install net-mgr)"; \
check '/usr/bin/perl -MTk -e 1' libtk-perl 'Perl/Tk (find-xpra chooser window)'; \
check '[ -x /usr/bin/ssh-askpass ]' ssh-askpass-gnome \
                         'ssh-askpass GUI (find-xpra password prompts; any /usr/bin/ssh-askpass provider works: ssh-askpass-gnome, ssh-askpass, ksshaskpass, ...)'; \
check_opt 'command -v nmap'   nmap   'nmap — fallback discovery if NET_MGR_LISTEN unset'; \
check_opt 'command -v xprop' x11-utils 'xprop — xpra-player finds the TightVNC relay that lends files with it'; \
check_opt 'command -v chanfs' chanfs 'chanfs (the libfuse fork'"'"'s) — xpra-view takes files lent by xpra-player with it'; \
check_opt 'command -v sudo-cat' sudo-cat 'sudo-cat — required by show-x11 to read /proc/*/cmdline'; \
check_opt 'command -v gocryptfs' gocryptfs 'gocryptfs — needed only if ~/.ssh/keys-gocryptfs is configured (find-xpra-gocryptfs mounts the cleartext at ~/.keys on demand)'; \
check_opt 'command -v fusermount' fuse 'fusermount — companion to gocryptfs; same condition as above'; \
miss=$$(echo $$miss | tr ' ' '\n' | sort -u | tr '\n' ' '); \
miss=$${miss% }; miss=$${miss# }
endef

deps:
	@$(DEPS_CHECK_SH); \
	if [ -n "$$miss" ]; then \
	  echo; echo "Missing required: $$miss"; \
	  echo "Install on Debian/Ubuntu:  sudo apt install $$miss"; \
	  exit 1; \
	fi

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
	@$(DEPS_CHECK_SH); \
	if [ -n "$$miss" ]; then \
	  echo; echo "Missing required: $$miss"; \
	  echo "Install on Debian/Ubuntu:  sudo apt install $$miss"; \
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
	      -e "s|__GIT_VERSION__|$$(git describe --always 2>/dev/null || echo unknown)|" \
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
