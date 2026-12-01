// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view --list: the applications of a session, printed.  It makes one
// request, as "xpra info" does: the server answers and closes the
// connection, and a client attached to the session stays attached.  No X
// display is opened.

#include "xv.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <algorithm>

namespace {

int allowed;                        // seconds, from the start, connecting included
long long deadline;                 // when they are up, in nowMs()
volatile sig_atomic_t timedOut = 0;
volatile sig_atomic_t stopped = 0;  // SIGTERM, SIGINT, SIGHUP
// A byte is written here at each of those signals, so that no wait goes on
// past one, whenever it comes.
int wakePipe[2] = {-1, -1};

void wake()
{
    int saved = errno;
    if (wakePipe[1] >= 0 && write(wakePipe[1], "", 1) < 0) {
        // full: a wait ends all the same
    }
    errno = saved;
}

void onAlarm(int)
{
    timedOut = 1;
    wake();
}

void onStop(int)
{
    stopped = 1;
    wake();
}

void drainWakes()
{
    char buf[64];
    while (wakePipe[0] >= 0 && read(wakePipe[0], buf, sizeof(buf)) > 0) {
    }
}

void complain(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("xpra-view: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

long long nowMs()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

std::string str(const XwValue *v)
{
    if (!v || (v->type != XW_STR && v->type != XW_BYTES))
        return "";
    return std::string((const char *)v->s, v->n);
}

// reached through ssh (what Conn::open takes for it)
bool throughSsh(const std::string &target)
{
    return target.compare(0, 4, "ssh:") == 0;
}

// The time is up and no answer came.  Through ssh, when nothing at all came
// back, the likely reason is that ssh asked for a password or a passphrase
// (a prompt of its own, or an askpass window) and nobody gave it.
void noAnswer(const std::string &target, const Conn &conn)
{
    if (throughSsh(target) && conn.bytesIn == 0)
        complain("no answer from %s within %d seconds: nothing came back through ssh, which may have been "
                 "waiting for a password or passphrase that was not given (--list-timeout=SECONDS allows longer)",
                 target.c_str(), allowed);
    else
        complain("no answer from %s within %d seconds", target.c_str(), allowed);
}

void stoppedNow(const std::string &target)
{
    complain("stopped by a signal before %s answered", target.c_str());
}

void sendRequest(Conn &conn)
{
    char host[256] = "";
    gethostname(host, sizeof(host) - 1);
    const char *user = getenv("USER");
    XwBuf *b = conn.begin("hello");
    xwDictOpen(b);
    xwKeyStr(b, "version", XV_PROTOCOL_VERSION);
    xwKeyStr(b, "client_type", "xpra-view");
    xwKeyStr(b, "username", user ? user : "");
    xwKeyStr(b, "hostname", host);
    xwKeyStr(b, "request", "info");
    // a TightVNC server with application support answers with its list
    xwKeyBool(b, "tightvnc.apps", 1);
    // a stock server's answer, cut down to its windows
    xwPutStr(b, "subsystems");
    xwListOpen(b);
    xwPutStr(b, "window");
    xwClose(b);
    xwKeyBool(b, "rencodeplus", 1);
    xwPutStr(b, "encoders");
    xwListOpen(b);
    xwPutStr(b, "rencodeplus");
    xwClose(b);
    xwPutStr(b, "compressors");
    xwListOpen(b);
    xwPutStr(b, "lz4");
#ifdef XV_BROTLI
    xwPutStr(b, "brotli");
#endif
    xwPutStr(b, "none");
    xwClose(b);
    xwPutStr(b, "lz4");
    xwDictOpen(b);
    xwKeyBool(b, "", 1);
    xwClose(b);
    xwClose(b);
    conn.send();
}

// Who is attached to a stock session: the address of the client that
// drives it, as its connection gives it.
std::string stockAttached(const XwValue *caps)
{
    if (xwInt(xwGet(xwGet(caps, "clients"), ""), 0) <= 0)
        return "";
    const XwValue *clients = xwGet(caps, "client"), *which = nullptr;
    for (const XwValue *k = clients && clients->type == XW_DICT ? clients->first : nullptr; k && k->next;
         k = k->next->next) {
        if (k->next->type != XW_DICT)
            continue;
        if (!which || xwBool(xwGet(k->next, "ui-driver"), 0))
            which = k->next;
    }
    const XwValue *c = xwGet(which, "connection");
    const XwValue *remote = xwGet(c, "remote");
    if (remote && remote->type == XW_LIST && remote->n >= 2 && !str(xwItem(remote, 0)).empty())
        return str(xwItem(remote, 0)) + ":" + std::to_string(xwInt(xwItem(remote, 1), 0));
    if (!str(remote).empty())
        return str(remote);
    if (!str(xwGet(c, "type")).empty())
        return "a client (" + str(xwGet(c, "type")) + ")";
    return "a client";
}

// A stock server's windows, made into applications.  Its info gives every
// window's metadata with defaults filled in: pid 0, class-instance ["",""],
// title "" mean none.
std::vector<App> stockApps(const XwValue *caps)
{
    const XwValue *windows = xwGet(caps, "windows");
    std::vector<WinInfo> wins;
    for (const XwValue *k = windows->first; k && k->next && wins.size() < 100000; k = k->next->next) {
        // beside the windows, keyed by their ids: "count", "total"
        if (k->type != XW_INT || k->i < 1 || k->i > INT_MAX || k->next->type != XW_DICT)
            continue;
        WinInfo w;
        w.wid = (int)k->i;
        w.read(k->next);
        wins.push_back(w);
    }
    std::vector<App> apps = groupWindows(wins);
    bool attached = xwInt(xwGet(xwGet(caps, "clients"), ""), 0) > 0;
    for (App &a : apps)
        a.relayed = attached;     // a stock server sends every window to its clients
    return apps;
}

void print(const std::vector<App> &apps, const std::string &attached)
{
    static const char *const header[] = {"#SELECTOR", "PID", "WINDOWS", "HIDDEN", "TYPES",
                                         "CLASS", "MACHINE", "RELAYED", "TITLE", "COMMAND"};
    const int N = 10;
    std::vector<std::vector<std::string>> rows;
    for (const App &a : apps) {
        std::string types;
        for (const std::string &t : a.types)
            types += (types.empty() ? "" : ",") + t;
        std::string cls = a.instance.empty() && a.cls.empty() ? "" : a.instance + "." + a.cls;
        std::vector<std::string> row = {a.selector, std::to_string(a.pid), std::to_string(a.windows),
                                        std::to_string(a.hidden), types, cls, a.machine,
                                        a.relayed ? "yes" : "no", a.title, a.command};
        for (std::string &f : row)
            f = printable(f);
        rows.push_back(row);
    }
    std::string head = "# attached: " + printable(attached);

    if (!isatty(1)) {
        // for programs: one tab between fields
        for (int i = 0; i < N; i++)
            printf("%s%s", i ? "\t" : "", header[i]);
        putchar('\n');
        if (!attached.empty())
            printf("%s\n", head.c_str());
        for (const auto &row : rows) {
            for (int i = 0; i < N; i++)
                printf("%s%s", i ? "\t" : "", row[i].c_str());
            putchar('\n');
        }
        fflush(stdout);
        return;
    }

    // for people: columns, long fields shortened, the command to the edge;
    // the selector never, as it is what --app= takes
    static const size_t most[] = {SIZE_MAX, 8, 7, 6, 16, 24, 16, 7, 32, 60};
    size_t w[N];
    for (int i = 0; i < N; i++) {
        w[i] = textWidth(header[i]);
        for (const auto &row : rows)
            w[i] = std::max(w[i], std::min(textWidth(row[i].empty() ? "-" : row[i]), most[i]));
    }
    struct winsize ws;
    if (ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        size_t used = 0;
        for (int i = 0; i < N - 1; i++)
            used += w[i] + 2;
        if (ws.ws_col > used + 10)
            w[N - 1] = std::min(w[N - 1], (size_t)ws.ws_col - used - 1);
    }
    auto line = [&](const std::vector<std::string> &fields) {
        std::string out;
        for (int i = 0; i < N; i++) {
            std::string f = shorten(fields[i].empty() ? "-" : fields[i], w[i]);
            out += f;
            if (i < N - 1)
                out += std::string(w[i] - textWidth(f) + 2, ' ');
        }
        while (!out.empty() && out.back() == ' ')
            out.pop_back();
        printf("%s\n", out.c_str());
    };
    line(std::vector<std::string>(header, header + N));
    if (!attached.empty())
        printf("%s\n", head.c_str());
    for (const auto &row : rows)
        line(row);
    fflush(stdout);
}

// The applications printed, unless the time is up: what was read is then
// not printed, as no answer came in time.  Reading it takes a moment, even
// for tens of thousands of windows; this is in case it ever does not.
void printInTime(const std::vector<App> &apps, const std::string &attached, const std::string &target,
                 int &status)
{
    if (timedOut || nowMs() >= deadline) {
        complain("%s answered, but reading its answer took past the %d seconds allowed", target.c_str(), allowed);
        status = 1;
        return;
    }
    print(apps, attached);
    status = 0;
}

// The server's answer: true when it is over, with the exit status.
bool answer(const XwValue *p, const std::string &target, int &status)
{
    const XwValue *type = xwItem(p, 0);
    status = 1;
    if (xwIsStr(type, "disconnect")) {
        std::string why;
        for (const XwValue *v = type->next; v; v = v->next)
            why += (why.empty() ? "" : " ") + str(v);
        complain("%s refused: %s", target.c_str(), why.empty() ? "no reason given" : printable(why).c_str());
        return true;
    }
    if (xwIsStr(type, "challenge")) {
        complain("%s asks for a password, which xpra-view does not give", target.c_str());
        return true;
    }
    if (!xwIsStr(type, "hello"))
        return false;           // nothing else is an answer: wait for one

    const XwValue *caps = xwItem(p, 1);
    if (!caps || caps->type != XW_DICT) {
        complain("%s answered with something other than a dictionary", target.c_str());
        return true;
    }
    if (const XwValue *e = xwGet(caps, "error")) {
        complain("%s says: %s", target.c_str(), str(e).empty() ? "an error" : printable(str(e)).c_str());
        return true;
    }
    const XwValue *apps = xwGet(caps, "applications");
    if (apps && apps->type == XW_LIST) {
        printInTime(appsFromServer(apps), str(xwGet(caps, "tightvnc.attached")), target, status);
        return true;
    }
    if (xwGet(caps, "tightvnc")) {
        complain("this TightVNC server cannot list its applications: it is older than application support "
                 "(it is %s)", printable(str(xwGet(caps, "tightvnc"))).c_str());
        return true;
    }
    const XwValue *windows = xwGet(caps, "windows");
    if (windows && windows->type == XW_DICT) {
        printInTime(stockApps(caps), stockAttached(caps), target, status);
        return true;
    }
    complain("the answer of %s has neither applications nor windows: not an Xpra server xpra-view knows",
             target.c_str());
    return true;
}

} // namespace

// Whatever way this returns, the connection is closed on the way out (the
// Conn goes), and with it the ssh it runs, if any (see Conn::close).
int listApplications(const std::string &target, const std::string &sshCommand, const std::string &remoteCommand,
                     int seconds)
{
    allowed = seconds > 0 ? seconds : throughSsh(target) ? LIST_WAIT_SSH : LIST_WAIT;
    if (pipe2(wakePipe, O_NONBLOCK | O_CLOEXEC) < 0) {
        complain("pipe: %s", strerror(errno));
        return 1;
    }
    // No restart after a signal: a wait it comes in ends with EINTR (and
    // the byte in the pipe ends one it comes just before).  A signal that
    // stops xpra-view (find-xpra's Cancel, Ctrl-C) stops the listing like
    // the time running out does, rather than leaving its ssh behind, maybe
    // at a password prompt.  One that was ignored when xpra-view started
    // stays ignored, by the ssh as well: under nohup (SIGHUP), or in a job
    // a script starts in the background (SIGINT), the listing goes on.
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = onAlarm;
    sigaction(SIGALRM, &sa, nullptr);
    sa.sa_handler = onStop;
    for (int sig : {SIGTERM, SIGINT, SIGHUP}) {
        struct sigaction was;
        if (sigaction(sig, nullptr, &was) == 0 && was.sa_handler == SIG_IGN)
            continue;
        sigaction(sig, &sa, nullptr);
    }
    signal(SIGPIPE, SIG_IGN);
    deadline = nowMs() + allowed * 1000LL;
    alarm((unsigned)allowed);

    Conn conn;
    // a TCP connection that is not answered is given up at either
    conn.waitFd = wakePipe[0];
    conn.whileWaiting = [] {
        drainWakes();
        return !timedOut && !stopped;
    };
    std::string err;
    if (!conn.open(target, sshCommand, remoteCommand, err)) {
        if (stopped)
            stoppedNow(target);
        else if (timedOut)
            noAnswer(target, conn);
        else
            complain("%s", err.c_str());
        return 1;
    }
    sendRequest(conn);
    for (;;) {
        if (!conn.flush(err)) {
            complain("%s: %s", target.c_str(), err.c_str());
            return 1;
        }
        long long left = deadline - nowMs();
        if (stopped) {
            stoppedNow(target);
            return 1;
        }
        if (timedOut || left <= 0) {
            noAnswer(target, conn);
            return 1;
        }
        struct pollfd fds[2];
        fds[0].fd = conn.readFd();
        fds[0].events = (short)(POLLIN | (conn.wantWrite() ? POLLOUT : 0));
        fds[0].revents = 0;
        fds[1].fd = wakePipe[0];
        fds[1].events = POLLIN;
        fds[1].revents = 0;
        int rc = poll(fds, 2, (int)std::min(left, (long long)INT_MAX));
        if (rc < 0 && errno != EINTR) {
            complain("poll: %s", strerror(errno));
            return 1;
        }
        if (rc > 0 && fds[1].revents)
            drainWakes();
        if (rc <= 0 || !fds[0].revents)
            continue;
        // what came before the connection closed is looked at first
        conn.readSome();
        bool open = !conn.peerClosed;
        if (!open)
            err = !conn.endErr.empty() ? conn.endErr : "the server closed the connection";
        for (;;) {
            bool bad = false;
            std::string why;
            XwValue *p = conn.nextPacket(bad, why);
            if (bad) {
                complain("%s: %s", target.c_str(), why.c_str());
                return 1;
            }
            if (!p)
                break;
            int status;
            if (answer(p, target, status))
                return status;
        }
        if (!open) {
            complain("%s closed the connection without an answer (%s)", target.c_str(), err.c_str());
            return 1;
        }
    }
}
