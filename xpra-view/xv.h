// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view: a small Xpra client for X11.  What the parts share.

#ifndef XV_H
#define XV_H

#include <stddef.h>
#include <stdint.h>
#include <string>
#include <vector>

extern "C" {
#include "xpra_wire.h"
}

// The version of xpra whose protocol this speaks.
#define XV_PROTOCOL_VERSION "6.5"

// ---------------------------------------------------------------------------
// conn.cc: the connection to the server and the packets on it

class Conn {
public:
    Conn();
    ~Conn();

    // tcp://host:port/, ssh://[user@]host[:port]/display, socket:///path,
    // a path, or a display (":7", "7"): its socket under ~/.xpra or
    // $XDG_RUNTIME_DIR/xpra.  ssh_command is what to run in place of
    // "ssh"; remote_command what the far side runs, with %d standing for
    // the display number.
    bool open(const std::string &target, const std::string &ssh_command,
              const std::string &remote_command, std::string &err);
    void close();
    bool isOpen() const { return in_fd >= 0; }

    int readFd() const { return in_fd; }
    int writeFd() const { return out_fd; }
    bool wantWrite() const { return out_pos < out.size(); }

    // Both return false when the connection is gone (err says why).
    bool readSome(std::string &err);
    bool flush(std::string &err);

    // The next whole packet as a list, or NULL when there is none yet.
    // The value lives until the next call.  bad is set, with err, when
    // what arrived is not a packet this client can take.
    XwValue *nextPacket(bool &bad, std::string &err);

    // Has a whole packet of this type been read and not yet taken?  Only
    // packets sent as they are, not compressed, are looked at: the small
    // ones (a clipboard-token is a few dozen bytes) always are.
    bool waiting(const char *type) const;

    // Finish the packet begun with begin() and queue it.
    XwBuf *begin(const char *type);
    void send();

    size_t bytesIn = 0, bytesOut = 0;

private:
    int in_fd, out_fd;
    int child;
    std::vector<uint8_t> in;
    size_t in_pos;
    std::vector<uint8_t> out;
    size_t out_pos;
    XwBuf pkt;
    XwArena *arena;
    std::vector<uint8_t> plain;
    std::vector<uint8_t> chunk[XW_MAX_CHUNKS];
    bool haveChunk[XW_MAX_CHUNKS];
    bool lostChunk[XW_MAX_CHUNKS];  // came compressed in a way we cannot read
    int nChunks;
    bool started = false;       // the first packet header has been seen
    size_t skipped = 0;         // bytes stepped over looking for it
};

// ---------------------------------------------------------------------------
// pixels.cc: what a draw packet carries, as rows of blue, green, red, alpha

struct Pixels {
    int w = 0, h = 0;
    std::vector<uint8_t> bgra;      // w * h * 4
};

// coding is "rgb24", "rgb32", "png" or "jpeg".  For the rgb codings the
// options say how the bytes are laid out ("rgb_format") and whether they
// are compressed ("lz4", "zlib").  False, with err, if it cannot be read.
bool decodePicture(const char *coding, const uint8_t *data, size_t len, int w, int h,
                   int rowstride, const XwValue *options, Pixels &out, std::string &err);

// A PNG file in memory, whatever its size.
bool decodePng(const uint8_t *data, size_t len, Pixels &out, std::string &err);

// The codings decodePicture knows, for the hello.
extern const char *const pictureCodings[];

#endif
