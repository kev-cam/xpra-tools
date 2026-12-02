// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view: the connection to the server (a TCP or unix socket, or a
// program such as ssh whose input and output are the connection) and the
// packets on it.  Nothing here blocks once the connection is made.

#include "xv.h"

#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <pwd.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>

#ifdef XV_BROTLI
#include <brotli/decode.h>
#endif

static const size_t MAX_PACKET = 256u * 1024 * 1024;
static const size_t MAX_PREAMBLE = 64 * 1024;       // an ssh banner, a motd
static const size_t READ_AT_ONCE = 8u * 1024 * 1024;
static const int LEVEL_BROTLI = 0x40;

// brotli: what a stock server compresses clipboard contents with, whatever
// the client says it takes.  False if it cannot be read (or this build
// has no brotli).
static bool brotliDecompress(const uint8_t *data, size_t len, std::vector<uint8_t> &out)
{
#ifdef XV_BROTLI
    BrotliDecoderState *st = BrotliDecoderCreateInstance(nullptr, nullptr, nullptr);
    if (!st)
        return false;
    out.resize(len * 4 + 4096);
    size_t availIn = len, total = 0;
    const uint8_t *nextIn = data;
    BrotliDecoderResult r;
    for (;;) {
        size_t availOut = out.size() - total;
        uint8_t *nextOut = out.data() + total;
        r = BrotliDecoderDecompressStream(st, &availIn, &nextIn, &availOut, &nextOut, &total);
        if (r != BROTLI_DECODER_RESULT_NEEDS_MORE_OUTPUT)
            break;
        if (out.size() >= MAX_PACKET) {
            r = BROTLI_DECODER_RESULT_ERROR;
            break;
        }
        out.resize(std::min(out.size() * 2, MAX_PACKET));
    }
    BrotliDecoderDestroyInstance(st);
    out.resize(total);
    return r == BROTLI_DECODER_RESULT_SUCCESS;
#else
    (void)data;
    (void)len;
    out.clear();
    return false;
#endif
}

Conn::Conn() : in_fd(-1), out_fd(-1), child(-1), in_pos(0), out_pos(0), arena(nullptr), nChunks(0)
{
    xwBufInit(&pkt);
    for (bool &h : haveChunk)
        h = false;
    for (bool &l : lostChunk)
        l = false;
}

Conn::~Conn()
{
    close();
    xwBufFree(&pkt);
    xwArenaFree(arena);
}

void Conn::close()
{
    if (in_fd >= 0)
        ::close(in_fd);
    if (out_fd >= 0 && out_fd != in_fd)
        ::close(out_fd);
    in_fd = out_fd = -1;
    if (child > 0) {
        // ssh ends when its input does, or is told to (it may be waiting
        // at a password prompt); do not leave it a zombie.  What is given
        // in its place (--ssh=) may not end on SIGTERM: it gets a second,
        // then SIGKILL.
        int status;
        if (waitpid(child, &status, WNOHANG) == 0) {
            kill(child, SIGTERM);
            pid_t got = 0;
            for (int i = 0; i < 20 && (got = waitpid(child, &status, WNOHANG)) == 0; i++)
                usleep(50 * 1000);
            if (got == 0) {
                kill(child, SIGKILL);
                waitpid(child, &status, 0);
            }
        }
        child = -1;
    }
    in.clear();
    out.clear();
    in_pos = out_pos = 0;
    peerClosed = false;
    endErr.clear();
    for (int i = 0; i < XW_MAX_CHUNKS; i++) {
        haveChunk[i] = false;
        chunk[i].clear();
    }
    nChunks = 0;
}

static bool setNonBlocking(int fd)
{
    int flags = fcntl(fd, F_GETFL, 0);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

static int connectUnix(const std::string &path, std::string &err)
{
    struct sockaddr_un addr;
    if (path.size() >= sizeof(addr.sun_path)) {
        err = path + ": too long for a socket's path";
        return -1;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strcpy(addr.sun_path, path.c_str());
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0 || connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        err = path + ": " + strerror(errno);
        if (fd >= 0)
            ::close(fd);
        return -1;
    }
    return fd;
}

// The end of a connection begun on a socket that does not block: 0 once it
// is made, else why not (an errno value; EINTR when it was given up).
static int awaitConnection(int fd, int waitFd, const std::function<bool()> &whileWaiting)
{
    for (;;) {
        struct pollfd fds[2];
        fds[0].fd = fd;
        fds[0].events = POLLOUT;
        fds[0].revents = 0;
        fds[1].fd = waitFd;
        fds[1].events = POLLIN;
        fds[1].revents = 0;
        int rc = poll(fds, waitFd >= 0 && whileWaiting ? 2 : 1, whileWaiting ? 100 : -1);
        if (rc < 0 && errno != EINTR)
            return errno;
        // a signal: --list's alarm, or one that is to end xpra-view
        if (rc < 0 && !whileWaiting)
            return EINTR;
        if (rc > 0 && fds[0].revents) {
            int soerr = 0;
            socklen_t len = sizeof(soerr);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &len) < 0)
                return errno;
            return soerr;
        }
        if (whileWaiting && !whileWaiting())
            return EINTR;
    }
}

static int connectTcp(const std::string &host, const std::string &port, int waitFd,
                      const std::function<bool()> &whileWaiting, std::string &err)
{
    struct addrinfo hints, *res = nullptr;
    memset(&hints, 0, sizeof(hints));
    hints.ai_socktype = SOCK_STREAM;
    int rc = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (rc != 0) {
        err = host + ":" + port + ": " + gai_strerror(rc);
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        // without blocking, so that the wait can be looked after (and cut
        // short) in the meantime
        fd = socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC | SOCK_NONBLOCK, ai->ai_protocol);
        if (fd < 0)
            continue;
        rc = connect(fd, ai->ai_addr, ai->ai_addrlen) == 0 ? 0 : errno;
        if (rc == EINPROGRESS)
            rc = awaitConnection(fd, waitFd, whileWaiting);
        if (rc == 0)
            break;
        err = host + ":" + port + ": " + strerror(rc);
        ::close(fd);
        fd = -1;
        if (rc == EINTR)
            break;              // given up: not the next address either
    }
    freeaddrinfo(res);
    if (fd >= 0) {
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    } else if (err.empty()) {
        err = host + ":" + port + ": cannot connect";
    }
    return fd;
}

// Where a server for this display has its socket: xpra's places, and the
// one Xvnc -xpra uses (~/.xpra/host-display).
static std::string findDisplaySocket(const std::string &display, std::string &err)
{
    char host[256] = "";
    gethostname(host, sizeof(host) - 1);
    const char *home = getenv("HOME");
    if (!home || !home[0]) {
        struct passwd *pw = getpwuid(getuid());
        home = pw ? pw->pw_dir : "";
    }
    std::vector<std::string> dirs;
    const char *xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && xdg[0])
        dirs.push_back(std::string(xdg) + "/xpra");
    dirs.push_back("/run/user/" + std::to_string(getuid()) + "/xpra");
    dirs.push_back(std::string(home) + "/.xpra");
    std::string tried;
    for (const std::string &dir : dirs) {
        for (const std::string &name : {dir + "/" + host + "-" + display, dir + "/" + display + "/socket"}) {
            struct stat st;
            if (stat(name.c_str(), &st) == 0 && S_ISSOCK(st.st_mode))
                return name;
            tried += (tried.empty() ? "" : ", ") + name;
        }
    }
    err = "no server socket for display :" + display + " (looked for " + tried + ")";
    return "";
}

static std::vector<std::string> splitWords(const std::string &s)
{
    std::vector<std::string> words;
    std::string cur;
    for (char c : s) {
        if (c == ' ' || c == '\t') {
            if (!cur.empty())
                words.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty())
        words.push_back(cur);
    return words;
}

static bool allDigits(const std::string &s)
{
    if (s.empty())
        return false;
    for (char c : s)
        if (c < '0' || c > '9')
            return false;
    return true;
}

bool Conn::open(const std::string &target, const std::string &ssh_command,
                const std::string &remote_command, std::string &err)
{
    close();
    err.clear();
    int fd = -1;

    if (target.compare(0, 6, "tcp://") == 0 || target.compare(0, 4, "tcp:") == 0) {
        std::string rest = target.substr(target.compare(0, 6, "tcp://") == 0 ? 6 : 4);
        size_t slash = rest.find('/');
        if (slash != std::string::npos)
            rest.erase(slash);
        size_t colon = rest.rfind(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 == rest.size()) {
            err = target + ": expected tcp://host:port/";
            return false;
        }
        std::string host = rest.substr(0, colon), port = rest.substr(colon + 1);
        if (host.size() > 2 && host.front() == '[' && host.back() == ']')
            host = host.substr(1, host.size() - 2);     // an IPv6 address
        fd = connectTcp(host, port, waitFd, whileWaiting, err);
    } else if (target.compare(0, 6, "ssh://") == 0 || target.compare(0, 4, "ssh:") == 0) {
        std::string rest = target.substr(target.compare(0, 6, "ssh://") == 0 ? 6 : 4);
        std::string display;
        size_t slash = rest.find('/');
        if (slash != std::string::npos) {
            display = rest.substr(slash + 1);
            rest.erase(slash);
        }
        if (!display.empty() && display[0] == ':')
            display.erase(0, 1);
        std::string port;
        size_t at = rest.rfind('@');
        size_t colon = rest.rfind(':');
        if (colon != std::string::npos && (at == std::string::npos || colon > at)) {
            port = rest.substr(colon + 1);
            rest.erase(colon);
        }
        if (rest.empty() || rest[0] == '-' || (!display.empty() && !allDigits(display)) ||
            (!port.empty() && !allDigits(port))) {
            err = target + ": expected ssh://[user@]host[:port]/display";
            return false;
        }
        std::vector<std::string> argv = splitWords(ssh_command.empty() ? "ssh" : ssh_command);
        argv.push_back("-T");
        if (!port.empty()) {
            argv.push_back("-p");
            argv.push_back(port);
        }
        argv.push_back(rest);
        // What runs at the far end has only to join its input and output
        // to the session's socket.  socat or nc do that at once and need
        // nothing else installed; "xpra _proxy" knows more places to look
        // and is what is left when neither is there, or no socket is found.
        // Besides the usual places, the display's sockets that the kernel
        // lists as listening (/proc/net/unix, which anyone can read: an
        // Xvnc -xpra started under another host name or HOME, or another
        // user's).  One found there that the login cannot reach (another
        // user's ~/.xpra) is said, with whose the display is, instead of
        // an xpra _proxy that cannot reach it either.
        // It is one word for the far end's shell, whichever that is: no
        // single quote inside, no exclamation mark.
        static const char *const relay =
            "sh -c 'd=%d; h=$(hostname); r=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}; f=; u=; "
            "for s in \"$r/xpra/$h-$d\" \"$HOME/.xpra/$h-$d\" \"$r/xpra/$d/socket\" "
            "$(grep -oE \"[^ ]+/[.]?xpra/([^/ ]+-$d|$d/socket)\\$\" /proc/net/unix 2>/dev/null | sort -u); do "
            "if [ -S \"$s\" ] && [ -w \"$s\" ]; then f=$s; "
            "if command -v socat >/dev/null 2>&1; then exec socat - \"UNIX-CONNECT:$s\"; fi; "
            "if command -v nc >/dev/null 2>&1 && nc -h 2>&1 | grep -q -e -U; then exec nc -U \"$s\"; fi; "
            "elif [ -z \"$u\" ] && grep -qF \" $s\" /proc/net/unix 2>/dev/null; then u=$s; fi; done; "
            "if [ -z \"$f\" ] && [ -n \"$u\" ]; then o=$(stat -c %U /tmp/.X11-unix/X$d 2>/dev/null); "
            "echo \"xpra-view: the Xpra socket of display :$d on $h is $u, which $(id -un) cannot reach: "
            "log in as ${o:-the user who started it}\" >&2; exit 1; fi; "
            "if command -v xpra >/dev/null 2>&1; then exec xpra _proxy :$d; fi; "
            "if [ -n \"$f\" ]; then echo \"xpra-view: $h has none of socat, nc -U, xpra to reach $f with\" >&2; "
            "else echo \"xpra-view: no Xpra session for display :$d on $h (no socket $HOME/.xpra/$h-$d)\" >&2; fi; "
            "exit 1'";
        std::string remote = !remote_command.empty() ? remote_command
                             : display.empty() ? "xpra _proxy"      // finds the one session there is
                                               : relay;
        for (size_t pos = 0; (pos = remote.find("%d", pos)) != std::string::npos; pos += display.size())
            remote.replace(pos, 2, display);
        argv.push_back(remote);

        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) < 0) {
            err = std::string("socketpair: ") + strerror(errno);
            return false;
        }
        pid_t pid = fork();
        if (pid < 0) {
            err = std::string("fork: ") + strerror(errno);
            ::close(sv[0]);
            ::close(sv[1]);
            return false;
        }
        if (pid == 0) {
            dup2(sv[1], 0);
            dup2(sv[1], 1);
            ::close(sv[0]);
            ::close(sv[1]);
            std::vector<char *> args;
            for (std::string &a : argv)
                args.push_back(&a[0]);
            args.push_back(nullptr);
            execvp(args[0], args.data());
            fprintf(stderr, "xpra-view: cannot run %s: %s\n", args[0], strerror(errno));
            _exit(127);
        }
        ::close(sv[1]);
        fcntl(sv[0], F_SETFD, FD_CLOEXEC);
        child = pid;
        fd = sv[0];
    } else {
        std::string path = target;
        if (path.compare(0, 9, "socket://") == 0)
            path = path.substr(9);
        else if (path.compare(0, 7, "socket:") == 0)
            path = path.substr(7);
        if (!path.empty() && path[0] == ':')
            path.erase(0, 1);
        if (allDigits(path)) {
            path = findDisplaySocket(path, err);
            if (path.empty())
                return false;
        }
        if (path.empty()) {
            err = "no server given";
            return false;
        }
        fd = connectUnix(path, err);
    }

    if (fd < 0)
        return false;
    if (!setNonBlocking(fd)) {
        err = std::string("fcntl: ") + strerror(errno);
        ::close(fd);
        return false;
    }
    in_fd = out_fd = fd;
    if (!arena)
        arena = xwArenaNew();
    bytesIn = bytesOut = 0;
    started = false;
    skipped = 0;
    return true;
}

void Conn::readSome()
{
    // nothing comes after the end; what came before it is still there
    if (peerClosed)
        return;
    size_t got = 0;
    // what has been taken is dropped before more is added
    if (in_pos > 0 && in_pos == in.size()) {
        in.clear();
        in_pos = 0;
    } else if (in_pos > (1u << 20)) {
        in.erase(in.begin(), in.begin() + in_pos);
        in_pos = 0;
    }
    while (got < READ_AT_ONCE) {
        size_t old = in.size();
        in.resize(old + 256 * 1024);
        ssize_t n = read(in_fd, in.data() + old, 256 * 1024);
        if (n > 0) {
            in.resize(old + n);
            got += n;
            bytesIn += n;
            if (n < 256 * 1024)
                break;
            continue;
        }
        in.resize(old);
        if (n == 0) {
            // Not the end yet: what was read with it is to be handled
            // first.  A server being upgraded sends its last draws, then
            // the disconnect packet that says so, then closes, and all of
            // it can come in one read.
            peerClosed = true;
            break;
        }
        if (errno == EINTR)
            continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK)
            break;
        // An end too, with what came before it still to be handled: a far
        // end that closes with what it was sent unread resets the
        // connection, and the packets before the reset can come in the
        // same call.
        peerClosed = true;
        endErr = std::string("read: ") + strerror(errno);
        break;
    }
}

bool Conn::flush(std::string &err)
{
    while (out_pos < out.size()) {
        ssize_t n = ::send(out_fd, out.data() + out_pos, out.size() - out_pos, MSG_NOSIGNAL);
        if (n > 0) {
            out_pos += n;
            bytesOut += n;
            continue;
        }
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            break;
        err = std::string("write: ") + (n < 0 ? strerror(errno) : "nothing written");
        return false;
    }
    if (out_pos == out.size()) {
        out.clear();
        out_pos = 0;
    }
    return true;
}

XwBuf *Conn::begin(const char *type)
{
    xwBufReset(&pkt);
    xwListOpen(&pkt);
    xwPutStr(&pkt, type);
    return &pkt;
}

void Conn::send()
{
    unsigned char header[XW_HEADER_SIZE];
    xwClose(&pkt);
    if (pkt.failed || in_fd < 0)
        return;
    xwPutHeader(header, XW_FLAG_RENCODEPLUS | XW_FLAG_FLUSH, 0, 0, (unsigned long)pkt.len);
    out.insert(out.end(), header, header + XW_HEADER_SIZE);
    out.insert(out.end(), pkt.data, pkt.data + pkt.len);
}

// Does a packet header start here?  Used to step over whatever a login
// shell printed before the first packet.
static bool plausibleHeader(const uint8_t *p)
{
    XwHeader h;
    if (xwParseHeader(p, &h) < 0)
        return false;
    if (h.size == 0 || h.size > 16u * 1024 * 1024)
        return false;
    if (h.flags & ~(XW_FLAG_RENCODEPLUS | XW_FLAG_FLUSH | XW_FLAG_CIPHER | XW_FLAG_YAML | XW_FLAG_RENCODE))
        return false;
    return h.level == 0 || (h.level & (XW_LEVEL_LZ4 | XW_LEVEL_BROTLI)) || (h.level & 0x0f);
}

bool Conn::waiting(const char *type) const
{
    // How rencodeplus starts a packet (see xpra_wire.c): a list, as
    // CHR_LIST (59) or LIST_FIXED_START (192) plus its length, whose first
    // item is the type, a short string: STR_FIXED_START (128) plus its length.
    const size_t n = strlen(type);
    if (!started || n == 0 || n >= 64)
        return false;
    size_t pos = in_pos;
    while (in.size() - pos >= XW_HEADER_SIZE) {
        XwHeader h;
        if (xwParseHeader(in.data() + pos, &h) < 0 || in.size() - pos - XW_HEADER_SIZE < h.size)
            return false;       // not a whole packet (yet)
        const uint8_t *d = in.data() + pos + XW_HEADER_SIZE;
        if (h.index == 0 && h.level == 0 && h.size >= n + 2 && (d[0] == 59 || d[0] >= 192) &&
            d[1] == 128 + n && memcmp(d + 2, type, n) == 0)
            return true;
        pos += XW_HEADER_SIZE + h.size;
    }
    return false;
}

XwValue *Conn::nextPacket(bool &bad, std::string &err)
{
    bad = false;
    for (;;) {
        size_t avail = in.size() - in_pos;
        if (avail < XW_HEADER_SIZE)
            return nullptr;
        const uint8_t *p = in.data() + in_pos;

        if (!started) {
            if (!plausibleHeader(p)) {
                // not a packet yet: text from the far side's shell, perhaps
                const uint8_t *next = (const uint8_t *)memchr(p + 1, 'P', avail - 1);
                size_t to = next ? (size_t)(next - in.data()) : in.size();
                skipped += to - in_pos;
                in_pos = to;
                if (skipped > MAX_PREAMBLE) {
                    bad = true;
                    err = "what the server sent is not an xpra packet";
                    return nullptr;
                }
                continue;
            }
            started = true;
        }

        XwHeader h;
        if (xwParseHeader(p, &h) < 0) {
            bad = true;
            err = "what the server sent is not an xpra packet";
            return nullptr;
        }
        if (h.flags & XW_FLAG_CIPHER) {
            bad = true;
            err = "the server encrypts, which this client does not do";
            return nullptr;
        }
        if (h.size > MAX_PACKET) {
            bad = true;
            err = "a packet of " + std::to_string(h.size) + " bytes: too large";
            return nullptr;
        }
        if (avail - XW_HEADER_SIZE < h.size)
            return nullptr;
        const uint8_t *data = p + XW_HEADER_SIZE;
        size_t len = h.size;
        in_pos += XW_HEADER_SIZE + len;

        if (h.level & XW_LEVEL_LZ4) {
            long size = xwLz4Size(data, len);
            if (size < 0 || (size_t)size > MAX_PACKET) {
                bad = true;
                err = "a compressed packet that cannot be read";
                return nullptr;
            }
            plain.resize((size_t)size + 1);
            if (xwLz4Decompress(data, len, plain.data(), (size_t)size) != size) {
                bad = true;
                err = "a compressed packet that cannot be read";
                return nullptr;
            }
            data = plain.data();
            len = (size_t)size;
        } else if (h.level & LEVEL_BROTLI) {
            if (!brotliDecompress(data, len, plain)) {
                if (h.index == 0) {
                    bad = true;
                    err = "a compressed packet that cannot be read (brotli)";
                    return nullptr;
                }
                // an item of the next packet (clipboard contents): that
                // item is lost, the connection is not
                if (h.index < XW_MAX_CHUNKS && !haveChunk[h.index]) {
                    chunk[h.index].clear();
                    lostChunk[h.index] = true;
                    haveChunk[h.index] = true;
                    nChunks++;
                }
                continue;
            }
            data = plain.data();
            len = plain.size();
        } else if (h.level != 0) {
            bad = true;
            err = "the server compresses with something other than lz4 or brotli";
            return nullptr;
        }

        if (h.index > 0) {
            if (haveChunk[h.index] || nChunks >= 8) {
                bad = true;
                err = "raw packets out of order";
                return nullptr;
            }
            chunk[h.index].assign(data, data + len);
            haveChunk[h.index] = true;
            lostChunk[h.index] = false;
            nChunks++;
            continue;
        }

        if (!(h.flags & XW_FLAG_RENCODEPLUS)) {
            bad = true;
            err = "the server does not speak rencodeplus";
            return nullptr;
        }
        xwArenaReset(arena);
        XwValue *v = xwDecode(arena, data, len);
        if (!v || v->type != XW_LIST || !v->first ||
            (v->first->type != XW_STR && v->first->type != XW_BYTES)) {
            bad = true;
            err = "a packet that cannot be decoded";
            return nullptr;
        }
        // the chunks stay where they are until the next packet replaces them
        for (int i = 1; i < XW_MAX_CHUNKS; i++) {
            if (!haveChunk[i])
                continue;
            XwValue *item = xwItem(v, i);
            if (item && lostChunk[i]) {
                item->type = XW_NONE;       // what it was could not be read
                item->first = nullptr;
            } else if (item) {
                item->type = XW_BYTES;
                item->s = chunk[i].data();
                item->n = chunk[i].size();
                item->first = nullptr;
            }
            haveChunk[i] = false;
            lostChunk[i] = false;
        }
        nChunks = 0;
        return v;
    }
}
