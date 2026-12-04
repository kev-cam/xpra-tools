// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view: files lent by a program in the session (xpra-player), through
// a TightVNC relay that says "tightvnc.files" - to play a video that is
// there with a player here.
//
// Two ways (--files-via): chanfs mounts the program's tree (below), or,
// where there is no chanfs (Cygwin: no FUSE), xpra-view takes chanfs's
// part itself and serves the one file to play to the player by HTTP, at
// http://127.0.0.1:PORT/TOKEN/NAME, a range of it asked for (a seek) read
// from the program as chanfs would read it ("HTTP", further down).
//
// The program is a chanfs provider (the libfuse fork's chanfs/ and
// include/chanfs_proto.h).  Its messages come in "chanfs" packets on the
// Xpra connection, and are handed to a chanfs here, which mounts what it
// lends at FILES/NAME (FILES: --files-dir; NAME: the program's, as chanfs
// says in its NAME message), so that what reads it - a player that
// browses, plays and seeks - sees ordinary files.  The relay's side:
// Xvnc's xpra.c, "Files".
//
//   ["chanfs-open", N, PATH]  a program has lent channel N: a connection to
//                             chanfs is made for it, and PATH, once its
//                             tree is mounted, played
//   ["chanfs", N, bytes]      both ways, what passes between the two
//   ["chanfs-close", N]       both ways: the program has gone, or the
//                             player has ended (then the tree goes)

#include "xv.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <deque>

extern char **environ;

namespace {

const size_t READ_CHUNK = 256 * 1024;           // bytes in one "chanfs" packet
const size_t MAX_UNWRITTEN = 16u << 20;         // to chanfs, before the channel is closed
// include/chanfs_proto.h
const uint32_t CHANFS_HELLO = 1, CHANFS_STAT = 2, CHANFS_ATTR = 3, CHANFS_READ = 6, CHANFS_DATA = 7,
               CHANFS_ERROR = 8, CHANFS_OPEN = 9, CHANFS_CLOSE = 10, CHANFS_NAME = 12;
const size_t CHANFS_HEADER = 40;                 // struct chanfs_msg
const size_t CHANFS_ATTR_SIZE = 24;              // struct chanfs_attr
const uint32_t CHANFS_MAX_PAYLOAD = 4u << 20;
// HTTP: bytes asked of the program at a time, READs out at once for one
// request, and what may wait unwritten to the player before more is asked
const uint64_t HTTP_CHUNK = 1u << 20;
const int HTTP_INFLIGHT = 2;
const size_t HTTP_UNWRITTEN = 4u << 20;
const size_t HTTP_HEAD_MAX = 16384;

std::string findInPath(const std::string &name)
{
    if (name.find('/') != std::string::npos)
        return access(name.c_str(), X_OK) == 0 ? name : "";
    const char *path = getenv("PATH");
    std::string p = path ? path : "/usr/local/bin:/usr/bin:/bin";
    size_t at = 0;
    while (at <= p.size()) {
        size_t end = p.find(':', at);
        if (end == std::string::npos)
            end = p.size();
        std::string dir = p.substr(at, end - at);
        std::string f = (dir.empty() ? "." : dir) + "/" + name;
        struct stat st;
        if (stat(f.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(f.c_str(), X_OK) == 0)
            return f;
        at = end + 1;
    }
    return "";
}

// words split at blanks: a command line given as one string
std::vector<std::string> words(const std::string &s)
{
    std::vector<std::string> w;
    size_t at = 0;
    while (at < s.size()) {
        while (at < s.size() && (s[at] == ' ' || s[at] == '\t'))
            at++;
        size_t end = at;
        while (end < s.size() && s[end] != ' ' && s[end] != '\t')
            end++;
        if (end > at)
            w.push_back(s.substr(at, end - at));
        at = end;
    }
    return w;
}

// Run argv; quiet: its output to /dev/null.  0 if it could not be started.
pid_t spawn(const std::vector<std::string> &argv, bool quiet)
{
    std::vector<char *> a;
    for (const std::string &s : argv)
        a.push_back(const_cast<char *>(s.c_str()));
    a.push_back(nullptr);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    // Nothing of ours goes with it: chanfs stays after we end, and a
    // player can too, and either would keep the Xpra connection (and the
    // X one) open after us.
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    posix_spawn_file_actions_addclosefrom_np(&fa, 3);
#else
    for (int fd = 3; fd < 4096; fd++) {
        int fl = fcntl(fd, F_GETFD);
        if (fl >= 0 && !(fl & FD_CLOEXEC))
            fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
    }
#endif
    if (quiet) {
        posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
        posix_spawn_file_actions_adddup2(&fa, 1, 2);
    }
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    // not killed with us by a ^C at the terminal: a player plays on, and
    // ends when its file goes
#ifdef POSIX_SPAWN_SETSID
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSID | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
#else
    // (Cygwin has no POSIX_SPAWN_SETSID: there the player is in our session)
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
#endif
    sigset_t none, all;
    sigemptyset(&none);
    sigfillset(&all);
    posix_spawnattr_setsigmask(&at, &none);
    posix_spawnattr_setsigdefault(&at, &all);
    pid_t pid = 0;
    if (posix_spawnp(&pid, a[0], &fa, &at, a.data(), environ) != 0)
        pid = 0;
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&at);
    return pid;
}

// its exit status, or -1
int runWait(const std::vector<std::string> &argv, bool quiet)
{
    pid_t pid = spawn(argv, quiet);
    if (!pid)
        return -1;
    int status;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR)
            return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

int connectUnix(const std::string &path)
{
    struct sockaddr_un a;
    memset(&a, 0, sizeof(a));
    a.sun_family = AF_UNIX;
    if (path.size() >= sizeof(a.sun_path))
        return -1;
    memcpy(a.sun_path, path.c_str(), path.size());
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0)
        return -1;
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) < 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

// a path to play: absolute, and nothing in it that leaves the tree
bool safePath(const std::string &p)
{
    if (p.empty() || p[0] != '/' || p.find('\0') != std::string::npos)
        return false;
    size_t at = 0;
    while (at < p.size()) {
        size_t end = p.find('/', at);
        if (end == std::string::npos)
            end = p.size();
        if (p.compare(at, end - at, "..") == 0 && end - at == 2)
            return false;
        at = end + 1;
    }
    return true;
}

uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

uint64_t le64(const uint8_t *p)
{
    return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32;
}

void putLe(std::string &s, uint64_t v, int bytes)
{
    for (int i = 0; i < bytes; i++)
        s += (char)(v >> (8 * i) & 0xff);
}

// a URL's path segment: what is not plain, %XX
std::string urlEncode(const std::string &s)
{
    static const char *hex = "0123456789ABCDEF";
    std::string o;
    for (unsigned char ch : s)
        if (isalnum(ch) || ch == '-' || ch == '_' || ch == '.' || ch == '~')
            o += (char)ch;
        else {
            o += '%';
            o += hex[ch >> 4];
            o += hex[ch & 15];
        }
    return o;
}

// what the player is told the file is (it looks for itself too)
const char *contentType(const std::string &path)
{
    size_t dot = path.rfind('.');
    std::string e = dot == std::string::npos ? "" : path.substr(dot + 1);
    for (char &ch : e)
        ch = (char)tolower((unsigned char)ch);
    static const char *types[][2] = {
        {"mp4", "video/mp4"},        {"m4v", "video/mp4"},       {"mkv", "video/x-matroska"},
        {"webm", "video/webm"},      {"avi", "video/x-msvideo"}, {"mov", "video/quicktime"},
        {"ts", "video/mp2t"},        {"mpg", "video/mpeg"},      {"mpeg", "video/mpeg"},
        {"ogv", "video/ogg"},        {"mp3", "audio/mpeg"},      {"flac", "audio/flac"},
        {"ogg", "audio/ogg"},        {"wav", "audio/wav"},       {"m4a", "audio/mp4"},
    };
    for (auto &t : types)
        if (e == t[0])
            return t[1];
    return "application/octet-stream";
}

// "Range: bytes=A-B" (or A-, or -N) of a file of size bytes: [from, to)
// in from/to, 1; not one range of it: 0 (the whole file is sent); a range
// past its end: -1 (416)
int parseRange(const std::string &v, uint64_t size, uint64_t &from, uint64_t &to)
{
    size_t eq = v.find('=');
    if (eq == std::string::npos || v.compare(0, eq, "bytes") != 0 || v.find(',') != std::string::npos)
        return 0;
    std::string r = v.substr(eq + 1);
    size_t dash = r.find('-');
    if (dash == std::string::npos)
        return 0;
    std::string a = r.substr(0, dash), b = r.substr(dash + 1);
    auto num = [](const std::string &t, uint64_t &out) {
        if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos || t.size() > 19)
            return false;
        out = strtoull(t.c_str(), nullptr, 10);
        return true;
    };
    uint64_t x, y;
    if (a.empty()) {                    // the last N bytes
        if (!num(b, y) || y == 0)
            return 0;
        from = y >= size ? 0 : size - y;
        to = size;
    } else {
        if (!num(a, x))
            return 0;
        if (x >= size)
            return -1;
        from = x;
        to = size;
        if (!b.empty()) {
            if (!num(b, y) || y < x)
                return 0;
            to = std::min(size, y + 1);
        }
    }
    return 1;
}

} // namespace

struct Files::Chan {
    long long id = 0;
    int fd = -1;
    std::string play;               // the path to play; "" for none
    std::vector<uint8_t> out;       // to chanfs, from outPos
    size_t outPos = 0;
    // what chanfs says, looked at until its NAME has come
    std::vector<uint8_t> head;
    size_t skip = 0;                // payload bytes still to pass over
    std::string name;               // the tree's directory: FILES/name
    pid_t player = 0;
    bool started = false;           // the player was started (or could not be)
    // --files-via=http: xpra-view as chanfs; what the program says, parsed
    bool http = false;
    std::vector<uint8_t> in;
    std::string provName;
    bool statted = false;           // the file's ATTR has come: size
    uint64_t size = 0;
    int lfd = -1;                   // the HTTP socket, on 127.0.0.1
    std::string token, url;
    std::map<int, std::unique_ptr<HttpClient>> clients;
    int nextClient = 1;
    std::map<uint64_t, int> pending;    // READ req -> client
    uint64_t nextReq = 2;               // (1: the STAT)
    bool opened = false;                // OPEN sent: CLOSE goes when it ends
};

// one connection of the player's: one request, its answer, closed
struct Files::HttpClient {
    int fd = -1;
    std::string in;                 // the request, until its blank line
    bool answered = false;
    uint64_t asked = 0, end = 0;    // the next offset to READ, the range's end
    int inflight = 0;
    std::deque<uint64_t> order;     // READs out, in order
    std::map<uint64_t, std::string> ready;  // DATA come before an earlier one
    std::string out;
    size_t outPos = 0;
    bool done = false;              // nothing more to come: closed once written
};

Files::Files(Conn &c, std::function<void(const std::string &)> s) : conn(c), sayFn(std::move(s)) {}

void Files::say(const char *fmt, ...)
{
    char line[8192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    sayFn(line);
}

Files::~Files()
{
    endSession();
}

void Files::configure(bool off, const std::string &dir, const std::string &playerCmd, bool verbose_,
                      const std::string &via)
{
    verbose = verbose_;
    chanfs.clear();
    on = viaHttp = false;
    if (off)
        return;
    if (via != "http") {
        const char *env = getenv("XPRA_VIEW_CHANFS");
        chanfs = findInPath(env && *env ? env : "chanfs");
    }
    if (chanfs.empty() && via == "chanfs") {
        if (verbose)
            say("no chanfs here (the libfuse fork's): files lent in the session are not taken");
        return;
    }
    on = true;
    viaHttp = chanfs.empty();
    // Started from "su - USER" (or ssh, cron), there is no XDG_RUNTIME_DIR:
    // then the player cannot reach the user's sound server (PipeWire,
    // PulseAudio), which is found by it.  The user's own /run/user/UID,
    // private as systemd makes it, is that directory: it is put back, for
    // the player and chanfs (and the default --files-dir).
    // (XPRA_VIEW_TEST_RUN_USER: the tests' own in place of /run/user)
    const char *rt = getenv("XDG_RUNTIME_DIR");
    if (!rt || !*rt) {
        const char *base = getenv("XPRA_VIEW_TEST_RUN_USER");
        std::string run = std::string(base && *base ? base : "/run/user") + "/" + std::to_string(getuid());
        struct stat st;
        if (stat(run.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == getuid() &&
            (st.st_mode & 077) == 0) {
            setenv("XDG_RUNTIME_DIR", run.c_str(), 1);
            if (verbose)
                say("no XDG_RUNTIME_DIR: %s, so that the player has sound", run.c_str());
        }
    }
    filesDir = dir;
    if (filesDir.empty()) {
        const char *run = getenv("XDG_RUNTIME_DIR");
        filesDir = run && *run ? std::string(run) + "/xpra-view/files"
                               : "/tmp/xpra-view-" + std::to_string(getuid()) + "/files";
    }
    player = playerCmd;
    if (player.empty()) {
        const char *p = getenv("XPRA_VIEW_PLAYER");
        if (p && *p)
            player = p;
    }
    if (player.empty())
        for (const char *p : {"vlc", "mpv", "mplayer"})
            if (!findInPath(p).empty()) {
                player = p;
                break;
            }
#ifdef __CYGWIN__
    // Windows' VLC, where it installs (it plays the HTTP URL as it is)
    if (player.empty())
        for (const char *p : {"/cygdrive/c/Program Files/VideoLAN/VLC/vlc.exe",
                              "/cygdrive/c/Program Files (x86)/VideoLAN/VLC/vlc.exe"})
            if (access(p, X_OK) == 0) {
                player = std::string("\x01") + p;     // one word, blanks and all (startPlayer)
                break;
            }
#endif
    if (verbose) {
        std::string pl = !player.empty() && player[0] == '\x01' ? player.substr(1) : player;
        if (viaHttp)
            say("files lent in the session are served to the player by HTTP on 127.0.0.1 (no chanfs); "
                "played with %s", pl.empty() ? "nothing: no vlc, mpv or mplayer" : pl.c_str());
        else
            say("files lent in the session go under %s (%s); played with %s", filesDir.c_str(), chanfs.c_str(),
                pl.empty() ? "nothing: no vlc, mpv or mplayer" : pl.c_str());
    }
}

// chanfs's socket, chanfs started first if it is not there; -1 if it cannot be
int Files::connectChanfs(std::string &err)
{
    std::string sock = filesDir + ".sock";
    int fd = connectUnix(sock);
    if (fd >= 0)
        return fd;
    // a chanfs that has gone leaves its mount behind: "not connected"
    runWait({"fusermount3", "-u", "-z", filesDir}, true);
    std::string parent = filesDir.substr(0, filesDir.rfind('/'));
    for (size_t at = 1; at <= parent.size(); at++)
        if (at == parent.size() || parent[at] == '/')
            mkdir(parent.substr(0, at).c_str(), 0700);
    mkdir(filesDir.c_str(), 0700);
    // it returns once its socket and its mount are both there, and stays
    int rc = runWait({chanfs, filesDir}, !verbose);
    if (rc != 0) {
        err = chanfs + " " + filesDir + (rc < 0 ? ": could not be run" : ": exit status " + std::to_string(rc));
        return -1;
    }
    fd = connectUnix(sock);
    if (fd < 0)
        err = sock + ": " + strerror(errno);
    return fd;
}

// closed, and forgotten; a player still playing is waited for later
std::map<long long, std::unique_ptr<Files::Chan>>::iterator
Files::dropChan(std::map<long long, std::unique_ptr<Chan>>::iterator it, bool tell)
{
    closeChan(*it->second, tell);
    if (it->second->player)
        orphans.push_back(it->second->player);
    return chans.erase(it);
}

void Files::closeChan(Chan &c, bool tell)
{
    httpClose(c);
    if (tell && conn.isOpen()) {
        XwBuf *b = conn.begin("chanfs-close");
        xwPutInt(b, c.id);
        conn.send();
    }
    if (c.fd >= 0)
        ::close(c.fd);
    c.fd = -1;
}

bool Files::handle(const XwValue *p)
{
    const XwValue *type = xwItem(p, 0);
    if (xwIsStr(type, "chanfs")) {
        auto it = chans.find(xwInt(xwItem(p, 1), 0));
        const XwValue *v = xwItem(p, 2);
        if (it != chans.end() && v && (v->type == XW_BYTES || v->type == XW_STR) && it->second->http) {
            httpIn(*it->second, (const uint8_t *)v->s, v->n);
            if (it->second->fd == -2)           // what it said cannot be taken
                dropChan(it, true);
        } else if (it != chans.end() && v && (v->type == XW_BYTES || v->type == XW_STR)) {
            Chan &c = *it->second;
            if (c.out.size() - c.outPos + v->n > MAX_UNWRITTEN) {
                say("files channel %lld: chanfs does not read what it is sent", c.id);
                dropChan(it, true);
                return true;
            }
            c.out.insert(c.out.end(), v->s, v->s + v->n);
            writeChan(c);
        }
        return true;
    }
    if (xwIsStr(type, "chanfs-close")) {
        auto it = chans.find(xwInt(xwItem(p, 1), 0));
        if (it != chans.end()) {
            if (verbose)
                say("files channel %lld: the program in the session has ended", it->first);
            // its player, if any, plays on until it finds its file gone
            dropChan(it, false);
        }
        return true;
    }
    if (!xwIsStr(type, "chanfs-open"))
        return false;
    long long id = xwInt(xwItem(p, 1), 0);
    char path[4096];
    xwStr(xwItem(p, 2), path, sizeof(path));
    auto c = std::make_unique<Chan>();
    c->id = id;
    c->play = path;
    std::string err;
    bool ok = false;
    if (!on || chans.count(id)) {
        err = !on ? "files are not taken here" : "a channel of that number is open";
    } else if (!c->play.empty() && !safePath(c->play)) {
        err = "not a path to play: " + c->play;
    } else if (viaHttp && c->play.empty()) {
        err = "a tree lent to browse: that needs chanfs here (by HTTP only a file to play)";
    } else if (viaHttp) {
        // chanfs's part: HELLO; the program's HELLO is answered with its
        // NAME and a STAT of the file (httpMsg)
        c->http = true;
        ok = true;
        std::string me = "xpra-view";
        sendMsg(*c, CHANFS_HELLO, 0, 1, 0, me);
    } else {
        c->fd = connectChanfs(err);
        if (c->fd >= 0)
            fcntl(c->fd, F_SETFL, fcntl(c->fd, F_GETFL) | O_NONBLOCK);
        ok = c->fd >= 0;
    }
    if (!ok) {
        say("files channel %lld: %s", id, err.c_str());
        closeChan(*c, true);
        return true;
    }
    if (verbose)
        say("files channel %lld: %s%s%s", id, c->play.empty() ? "a tree lent" : "to play ", c->play.c_str(),
            c->http ? " (by HTTP)" : "");
    chans[id] = std::move(c);
    return true;
}

void Files::writeChan(Chan &c)
{
    while (c.fd >= 0 && c.outPos < c.out.size()) {
        ssize_t n = ::send(c.fd, c.out.data() + c.outPos, c.out.size() - c.outPos, MSG_NOSIGNAL);
        if (n > 0)
            c.outPos += (size_t)n;
        else if (n < 0 && errno == EINTR)
            continue;
        else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            break;
        else {
            c.out.clear();
            c.outPos = 0;
            ::close(c.fd);
            c.fd = -1;          // closeChan (via readable/poll) tells the server
            return;
        }
    }
    if (c.outPos >= c.out.size()) {
        c.out.clear();
        c.outPos = 0;
    } else if (c.outPos > (1u << 20)) {
        c.out.erase(c.out.begin(), c.out.begin() + (long)c.outPos);
        c.outPos = 0;
    }
}

// what chanfs said, looked at for its NAME: then the player starts
void Files::look(Chan &c, const uint8_t *p, size_t n)
{
    while (n > 0 && c.name.empty()) {
        if (c.skip) {
            size_t k = std::min(n, c.skip);
            c.skip -= k;
            p += k;
            n -= k;
            continue;
        }
        size_t need = CHANFS_HEADER - std::min(c.head.size(), CHANFS_HEADER);
        if (need) {
            size_t k = std::min(n, need);
            c.head.insert(c.head.end(), p, p + k);
            p += k;
            n -= k;
            continue;
        }
        uint32_t type = le32(c.head.data()), plen = le32(c.head.data() + 4);
        if (type != CHANFS_NAME) {
            c.skip = plen;
            c.head.clear();
            continue;
        }
        size_t k = std::min(n, CHANFS_HEADER + plen - c.head.size());
        c.head.insert(c.head.end(), p, p + k);
        p += k;
        n -= k;
        if (c.head.size() == CHANFS_HEADER + plen) {
            c.name.assign((const char *)c.head.data() + CHANFS_HEADER, plen);
            c.head.clear();
            if (c.name.empty() || c.name.find('/') != std::string::npos || c.name == "." || c.name == "..")
                c.name = "?";
            startPlayer(c);
        }
    }
}

void Files::startPlayer(Chan &c)
{
    c.started = true;
    std::string path = c.http ? c.url : filesDir + "/" + c.name + c.play;
    if (c.play.empty()) {
        say("files lent by the session: %s", (filesDir + "/" + c.name).c_str());
        return;
    }
    // (a player found where it installs, with blanks in its path: one word)
    std::vector<std::string> argv = !player.empty() && player[0] == '\x01'
                                        ? std::vector<std::string>{player.substr(1)}
                                        : words(player);
    if (argv.empty()) {
        say("no player for %s (--player, XPRA_VIEW_PLAYER; vlc, mpv or mplayer)", path.c_str());
        return;
    }
    argv.push_back(path);
    c.player = spawn(argv, !verbose);
    if (!c.player)
        say("%s: could not be run", argv[0].c_str());
    else
        say("playing %s with %s", path.c_str(), argv[0].c_str());
}

void Files::addPollFds(std::vector<struct pollfd> &fds)
{
    for (auto &e : chans) {
        Chan &c = *e.second;
        if (c.http) {
            if (c.lfd >= 0)
                fds.push_back({c.lfd, POLLIN, 0});
            for (auto &h : c.clients)
                if (h.second->fd >= 0)
                    fds.push_back({h.second->fd,
                                   (short)((h.second->answered ? 0 : POLLIN) |
                                           (h.second->outPos < h.second->out.size() ? POLLOUT : 0)),
                                   0});
            continue;
        }
        if (c.fd < 0)
            continue;
        struct pollfd f;
        f.fd = c.fd;
        f.events = POLLIN | (c.outPos < c.out.size() ? POLLOUT : 0);
        f.revents = 0;
        fds.push_back(f);
    }
}

void Files::afterPoll(const std::vector<struct pollfd> &fds)
{
    static uint8_t buf[READ_CHUNK];
    for (auto it = chans.begin(); it != chans.end();) {
        Chan &c = *it->second;
        if (c.http) {
            bool gone = !httpService(c, fds);
            if (!gone && c.player) {
                int status;
                if (waitpid(c.player, &status, WNOHANG) == c.player) {
                    if (verbose)
                        say("files channel %lld: the player has ended", c.id);
                    c.player = 0;
                    gone = true;
                }
            }
            it = gone ? dropChan(it, true) : std::next(it);
            continue;
        }
        bool gone = c.fd < 0;
        short rev = 0;
        for (const struct pollfd &f : fds)
            if (f.fd == c.fd && c.fd >= 0)
                rev = f.revents;
        if (!gone && (rev & POLLOUT))
            writeChan(c);
        if (!gone && c.fd >= 0 && (rev & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = recv(c.fd, buf, sizeof(buf), MSG_DONTWAIT);
            if (n > 0) {
                XwBuf *b = conn.begin("chanfs");
                xwPutInt(b, c.id);
                xwPutBytes(b, buf, (size_t)n);
                conn.send();
                look(c, buf, (size_t)n);
            } else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                gone = true;
            }
        }
        gone = gone || c.fd < 0;
        // the player has ended: the tree goes
        if (!gone && c.player) {
            int status;
            if (waitpid(c.player, &status, WNOHANG) == c.player) {
                if (verbose)
                    say("files channel %lld: the player has ended", c.id);
                c.player = 0;
                gone = true;
            }
        }
        if (gone) {
            if (c.fd < 0 && verbose)
                say("files channel %lld: chanfs closed it", c.id);
            it = dropChan(it, true);
        } else {
            ++it;
        }
    }
    reapPlayers();
}

// players whose channel has gone before them: not left as zombies
void Files::reapPlayers()
{
    for (auto it = orphans.begin(); it != orphans.end();) {
        int status;
        if (waitpid(*it, &status, WNOHANG) != 0)
            it = orphans.erase(it);
        else
            ++it;
    }
}

void Files::endSession()
{
    while (!chans.empty())
        dropChan(chans.begin(), false);
    reapPlayers();
}

// ---------------------------------------------------------------------------
// HTTP: xpra-view in chanfs's place (--files-via=http, or no chanfs here).
// To the program it is chanfs: it says HELLO, answers the program's HELLO
// with its NAME (xpra-player then knows it was taken), STATs the file to
// play, and READs it.  To the player it is a web server on 127.0.0.1 with
// the one file, at a path with a random token in it (other users here can
// connect to 127.0.0.1 too): each connection one GET (or HEAD), a range
// of it (a seek) or all of it, answered as READs of HTTP_CHUNK come back,
// no more than HTTP_INFLIGHT out and HTTP_UNWRITTEN unwritten at once (a
// player that pauses is not sent the rest of the film).

void Files::sendMsg(Chan &c, uint32_t type, uint64_t req, uint64_t a, uint64_t b, const std::string &payload)
{
    if (!conn.isOpen())
        return;
    std::string m;
    putLe(m, type, 4);
    putLe(m, payload.size(), 4);
    putLe(m, 0, 8);
    putLe(m, req, 8);
    putLe(m, a, 8);
    putLe(m, b, 8);
    m += payload;
    XwBuf *buf = conn.begin("chanfs");
    xwPutInt(buf, c.id);
    xwPutBytes(buf, (const uint8_t *)m.data(), m.size());
    conn.send();
}

// what the program said: whole messages handled, the rest kept
void Files::httpIn(Chan &c, const uint8_t *p, size_t n)
{
    c.in.insert(c.in.end(), p, p + n);
    size_t at = 0;
    while (c.in.size() - at >= CHANFS_HEADER) {
        const uint8_t *h = c.in.data() + at;
        uint32_t type = le32(h), plen = le32(h + 4);
        if (plen > CHANFS_MAX_PAYLOAD) {
            say("files channel %lld: a message of %u bytes from the program", c.id, plen);
            c.fd = -2;
            return;
        }
        if (c.in.size() - at < CHANFS_HEADER + plen)
            break;
        std::string payload((const char *)h + CHANFS_HEADER, plen);
        httpMsg(c, type, le64(h + 16), le64(h + 24), le64(h + 32), payload);
        at += CHANFS_HEADER + plen;
        if (c.fd == -2)
            return;
    }
    c.in.erase(c.in.begin(), c.in.begin() + (long)at);
}

void Files::httpMsg(Chan &c, uint32_t type, uint64_t req, uint64_t a, uint64_t, const std::string &payload)
{
    if (type == CHANFS_HELLO && c.provName.empty()) {
        c.provName = payload.empty() || payload.find('/') != std::string::npos ? "?" : payload;
        sendMsg(c, CHANFS_NAME, 0, 0, 0, c.provName);
        sendMsg(c, CHANFS_STAT, 1, 0, 0, c.play);
        return;
    }
    if (req == 1 && !c.statted && (type == CHANFS_ATTR || type == CHANFS_ERROR)) {
        if (type == CHANFS_ERROR || payload.size() < CHANFS_ATTR_SIZE ||
            !S_ISREG(le32((const uint8_t *)payload.data()))) {
            say("files channel %lld: %s: %s", c.id, c.play.c_str(),
                type == CHANFS_ERROR ? strerror((int)a) : "not a file");
            c.fd = -2;
            return;
        }
        c.statted = true;
        c.size = le64((const uint8_t *)payload.data() + 8);
        std::string err;
        if (!httpListen(c, err)) {
            say("files channel %lld: %s", c.id, err.c_str());
            c.fd = -2;
            return;
        }
        if (verbose)
            say("files channel %lld: %s (%llu bytes) served at %s", c.id, c.play.c_str(),
                (unsigned long long)c.size, c.url.c_str());
        startPlayer(c);
        return;
    }
    if (type != CHANFS_DATA && type != CHANFS_ERROR)
        return;
    auto pi = c.pending.find(req);
    if (pi == c.pending.end())
        return;                         // its connection has gone
    int cid = pi->second;
    c.pending.erase(pi);
    auto hi = c.clients.find(cid);
    if (hi == c.clients.end())
        return;
    HttpClient &h = *hi->second;
    h.inflight--;
    if (type == CHANFS_ERROR) {
        if (verbose)
            say("files channel %lld: reading %s: %s", c.id, c.play.c_str(), strerror((int)a));
        h.done = true;                  // what was sent stands; the player sees it cut short
        h.order.clear();
        h.ready.clear();
    } else {
        h.ready[req] = payload;
        // in order (one program answers in order; kept straight anyway)
        while (!h.order.empty() && h.ready.count(h.order.front())) {
            std::string &d = h.ready[h.order.front()];
            if (d.empty())
                h.done = true;          // the end of the file, before the range's
            h.out += d;
            h.ready.erase(h.order.front());
            h.order.pop_front();
        }
    }
    httpPump(c, h);
}

bool Files::httpListen(Chan &c, std::string &err)
{
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) {
        err = std::string("socket: ") + strerror(errno);
        return false;
    }
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    socklen_t al = sizeof(a);
    if (bind(fd, (struct sockaddr *)&a, sizeof(a)) < 0 || listen(fd, 8) < 0 ||
        getsockname(fd, (struct sockaddr *)&a, &al) < 0) {
        err = std::string("127.0.0.1: ") + strerror(errno);
        ::close(fd);
        return false;
    }
    unsigned char r[12];
    int u = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (u < 0 || read(u, r, sizeof(r)) != (ssize_t)sizeof(r)) {
        err = "/dev/urandom: cannot be read";
        if (u >= 0)
            ::close(u);
        ::close(fd);
        return false;
    }
    ::close(u);
    char tok[32];
    for (size_t i = 0; i < sizeof(r); i++)
        snprintf(tok + 2 * i, 3, "%02x", r[i]);
    c.token = tok;
    std::string base = c.play.substr(c.play.rfind('/') + 1);
    c.url = "http://127.0.0.1:" + std::to_string(ntohs(a.sin_port)) + "/" + c.token + "/" + urlEncode(base);
    c.lfd = fd;
    return true;
}

// the request read so far: once its blank line has come, the answer
void Files::httpRequest(Chan &c, HttpClient &h)
{
    size_t endHead = h.in.find("\r\n\r\n");
    if (endHead == std::string::npos) {
        if (h.in.size() > HTTP_HEAD_MAX) {
            h.out = "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
            h.answered = h.done = true;
        }
        return;
    }
    h.answered = true;
    std::string line = h.in.substr(0, h.in.find("\r\n"));
    std::string method = line.substr(0, line.find(' '));
    size_t sp = line.find(' ');
    std::string target = sp == std::string::npos ? "" : line.substr(sp + 1, line.find(' ', sp + 1) - sp - 1);
    std::string range;
    size_t at = h.in.find("\r\n") + 2;
    while (at < endHead) {
        size_t e = h.in.find("\r\n", at);
        std::string hl = h.in.substr(at, e - at);
        at = e + 2;
        size_t colon = hl.find(':');
        if (colon == std::string::npos)
            continue;
        std::string name = hl.substr(0, colon);
        for (char &ch : name)
            ch = (char)tolower((unsigned char)ch);
        if (name == "range") {
            size_t v = hl.find_first_not_of(" \t", colon + 1);
            range = v == std::string::npos ? "" : hl.substr(v);
        }
    }
    h.done = true;
    if (method != "GET" && method != "HEAD") {
        h.out = "HTTP/1.1 405 Method Not Allowed\r\nAllow: GET, HEAD\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
        return;
    }
    // the token's path, whatever name follows it (only the one file)
    std::string pre = "/" + c.token + "/";
    if (target.compare(0, pre.size(), pre) != 0) {
        h.out = "HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
        return;
    }
    uint64_t from = 0, to = c.size;
    int r = range.empty() ? 0 : parseRange(range, c.size, from, to);
    std::string head;
    if (r < 0) {
        h.out = "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */" + std::to_string(c.size) +
                "\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
        return;
    }
    if (r > 0)
        head = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes " + std::to_string(from) + "-" +
               std::to_string(to - 1) + "/" + std::to_string(c.size) + "\r\n";
    else
        head = "HTTP/1.1 200 OK\r\n";
    head += "Accept-Ranges: bytes\r\nContent-Type: " + std::string(contentType(c.play)) +
            "\r\nContent-Length: " + std::to_string(to - from) + "\r\nConnection: close\r\n\r\n";
    h.out = head;
    if (method == "GET" && to > from) {
        h.asked = from;
        h.end = to;
        h.done = false;
        if (!c.opened) {
            c.opened = true;
            sendMsg(c, CHANFS_OPEN, 0, 0, 0, c.play);
        }
    }
    httpPump(c, h);
}

// more READs, while few are out and little waits to be written
void Files::httpPump(Chan &c, HttpClient &h)
{
    if (h.done)
        return;
    int cid = -1;
    for (auto &e : c.clients)
        if (e.second.get() == &h)
            cid = e.first;
    while (h.asked < h.end && h.inflight < HTTP_INFLIGHT && h.out.size() - h.outPos < HTTP_UNWRITTEN) {
        uint64_t n = std::min(HTTP_CHUNK, h.end - h.asked);
        uint64_t req = c.nextReq++;
        c.pending[req] = cid;
        h.order.push_back(req);
        h.inflight++;
        sendMsg(c, CHANFS_READ, req, h.asked, n, c.play);
        h.asked += n;
    }
    if (h.asked >= h.end && h.inflight == 0 && h.order.empty())
        h.done = true;
}

// the HTTP sockets after poll; false when the channel is to go
bool Files::httpService(Chan &c, const std::vector<struct pollfd> &fds)
{
    if (c.fd == -2)
        return false;
    auto revents = [&](int fd) {
        short rev = 0;
        for (const struct pollfd &f : fds)
            if (f.fd == fd && fd >= 0)
                rev = f.revents;
        return rev;
    };
    if (c.lfd >= 0 && (revents(c.lfd) & POLLIN))
        for (;;) {
            int fd = accept4(c.lfd, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
            if (fd < 0)
                break;
            auto h = std::make_unique<HttpClient>();
            h->fd = fd;
            c.clients[c.nextClient++] = std::move(h);
        }
    static char buf[65536];
    for (auto it = c.clients.begin(); it != c.clients.end();) {
        HttpClient &h = *it->second;
        short rev = revents(h.fd);
        bool gone = false;
        if (!h.answered && (rev & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = recv(h.fd, buf, sizeof(buf), 0);
            if (n > 0) {
                h.in.append(buf, (size_t)n);
                httpRequest(c, h);
            } else if (n == 0 || (errno != EAGAIN && errno != EINTR)) {
                gone = true;
            }
        } else if (h.answered && (rev & (POLLHUP | POLLERR))) {
            gone = true;                // the player has let it go (a seek)
        }
        while (!gone && h.outPos < h.out.size()) {
            ssize_t n = ::send(h.fd, h.out.data() + h.outPos, h.out.size() - h.outPos, MSG_NOSIGNAL);
            if (n > 0)
                h.outPos += (size_t)n;
            else if (n < 0 && errno == EINTR)
                continue;
            else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
                break;
            else
                gone = true;
        }
        if (!gone && h.outPos >= h.out.size()) {
            h.out.clear();
            h.outPos = 0;
            if (h.done)
                gone = true;            // all of it written
            else
                httpPump(c, h);
        } else if (!gone && h.outPos > (1u << 20)) {
            h.out.erase(0, h.outPos);
            h.outPos = 0;
        }
        if (gone) {
            ::close(h.fd);
            for (auto pi = c.pending.begin(); pi != c.pending.end();)
                pi = pi->second == it->first ? c.pending.erase(pi) : std::next(pi);
            it = c.clients.erase(it);
        } else {
            ++it;
        }
    }
    return true;
}

// its sockets closed; the program told the file is no longer open
void Files::httpClose(Chan &c)
{
    if (!c.http)
        return;
    for (auto &h : c.clients)
        if (h.second->fd >= 0)
            ::close(h.second->fd);
    c.clients.clear();
    c.pending.clear();
    if (c.lfd >= 0)
        ::close(c.lfd);
    c.lfd = -1;
    if (c.opened)
        sendMsg(c, CHANFS_CLOSE, 0, 0, 0, c.play);
    c.opened = false;
}
