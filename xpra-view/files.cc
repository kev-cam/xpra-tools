// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view: files lent by a program in the session (xpra-player), through
// a TightVNC relay that says "tightvnc.files" - to play a video that is
// there with a player here.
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
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>

extern char **environ;

namespace {

const size_t READ_CHUNK = 256 * 1024;           // bytes in one "chanfs" packet
const size_t MAX_UNWRITTEN = 16u << 20;         // to chanfs, before the channel is closed
const uint32_t CHANFS_NAME = 12;                 // include/chanfs_proto.h
const size_t CHANFS_HEADER = 40;                 // struct chanfs_msg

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

void Files::configure(bool off, const std::string &dir, const std::string &playerCmd, bool verbose_)
{
    verbose = verbose_;
    chanfs.clear();
    if (off)
        return;
    const char *env = getenv("XPRA_VIEW_CHANFS");
    chanfs = findInPath(env && *env ? env : "chanfs");
    if (chanfs.empty()) {
        if (verbose)
            say("no chanfs here (the libfuse fork's): files lent in the session are not taken");
        return;
    }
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
    if (verbose)
        say("files lent in the session go under %s (%s); played with %s", filesDir.c_str(), chanfs.c_str(),
            player.empty() ? "nothing: no vlc, mpv or mplayer" : player.c_str());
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
        if (it != chans.end() && v && (v->type == XW_BYTES || v->type == XW_STR)) {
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
    if (chanfs.empty() || chans.count(id)) {
        err = chanfs.empty() ? "no chanfs here" : "a channel of that number is open";
    } else if (!c->play.empty() && !safePath(c->play)) {
        err = "not a path to play: " + c->play;
    } else {
        c->fd = connectChanfs(err);
        if (c->fd >= 0)
            fcntl(c->fd, F_SETFL, fcntl(c->fd, F_GETFL) | O_NONBLOCK);
    }
    if (c->fd < 0) {
        say("files channel %lld: %s", id, err.c_str());
        closeChan(*c, true);
        return true;
    }
    if (verbose)
        say("files channel %lld: %s%s", id, c->play.empty() ? "a tree lent" : "to play ", c->play.c_str());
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
    std::string path = filesDir + "/" + c.name + c.play;
    if (c.play.empty()) {
        say("files lent by the session: %s", (filesDir + "/" + c.name).c_str());
        return;
    }
    std::vector<std::string> argv = words(player);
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
