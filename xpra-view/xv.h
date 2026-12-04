// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view: a small Xpra client for X11.  What the parts share.

#ifndef XV_H
#define XV_H

#include <stddef.h>
#include <stdint.h>
#include <functional>
#include <map>
#include <memory>
#include <set>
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

    // What open() does while a TCP connection is being made, which can take
    // minutes when the far end does not answer: whileWaiting is called when
    // waitFd (if not -1) has something to read, and every tenth of a second
    // besides; when it returns false, open() gives up.  Without it, open()
    // waits, until a signal cuts the wait short.
    std::function<bool()> whileWaiting;
    int waitFd = -1;
    bool isOpen() const { return in_fd >= 0; }

    int readFd() const { return in_fd; }
    int writeFd() const { return out_fd; }
    bool wantWrite() const { return out_pos < out.size(); }

    // What has arrived, read.  The end of the connection, at end of file or
    // when a read fails (a reset), is not the end of what came before it:
    // readSome sets peerClosed, keeps that to be taken with nextPacket, and
    // reads no more.
    void readSome();
    bool peerClosed = false;        // the far end has closed the connection: false at open
    std::string endErr;             // why, when a read failed ("read: ..."); empty for end of file

    // False when the connection is gone (err says why).  What was queued
    // stays queued: discardOutput drops it.
    bool flush(std::string &err);
    void discardOutput() { out.clear(); out_pos = 0; }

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

// ---------------------------------------------------------------------------
// apps.cc: the applications of a session, and which of them are shown
//
// TightVNC's Xvnc -xpra numbers its applications (an application is an X
// connection there) and sends the list.  For other servers they are made
// here from the windows (groupWindows).  --app patterns choose among them.
// A pattern is tried on an application once, when it first appears: what
// is chosen or unchosen afterwards (by a chooser) the patterns never undo.

// What a window's metadata says about the window, as far as applications
// are concerned.
struct WinInfo {
    int wid = 0;
    bool popup = false;             // override-redirect: a menu, a tooltip
    bool tray = false;
    // Minimised in the session.  (A stock server's "shown" says only
    // whether a client has mapped the window: none has before the first
    // attaches, and a window not chosen here is unmapped.)
    bool iconic = false;
    long long pid = 0;              // 0 if not known
    int transientFor = 0;           // the window this one is a dialog of
    int parent = 0;                 // a popup's window (TightVNC), or the X parent (stock)
    int app = 0;                    // TightVNC's number of its application
    std::string title, instance, cls, machine, command;
    std::vector<std::string> types; // _NET_WM_WINDOW_TYPE, without the prefix

    // Takes what meta says, entry by entry: a new-window packet has all of
    // them, a window-metadata packet those that changed.
    void read(const XwValue *meta);
    bool hidden() const { return iconic; }
};

struct App {
    std::string key;                // what tells it from the others: "@5", "pid:123@host", ...
    // What --app= takes for this one and no other in its list ("" if
    // nothing does): "@5", or "pid:123", "class:xterm", "title:Inbox".  A
    // later application can match it as well, and a title changes.
    std::string selector;
    int id = 0;                     // TightVNC's number, 0 elsewhere
    long long pid = 0;
    std::string command, instance, cls, title, machine;
    int windows = 0;                // windows that are not popups, shown in the session
    int hidden = 0;                 // minimised, or on another workspace
    std::vector<std::string> types;
    bool relayed = false;           // being sent to the attached client (--list)
    long long first = 0;            // its first window (stock) or its number: the order

    std::string name() const;       // a short name
    std::string label() const;      // its selector and name, fit to print: "@3 xterm"
    bool desktop() const;           // all its windows are a desktop background or panels
};

// An --app pattern.
struct Pattern {
    enum Kind { ID, PID, CLASS, TITLE, CMD, WORD };
    Kind kind = WORD;
    std::string text;               // as given
    std::string arg;                // what is looked for, in lower case
    long long n = 0;                // ID, PID

    bool parse(const std::string &s, std::string &err);
    bool matches(const App &a) const;
    std::string explain() const;    // what it looks for, in words
};

class AppModel {
public:
    std::vector<Pattern> patterns;
    std::vector<App> apps;          // the latest list, in the order to show
    long generation = 0;            // changes whenever apps or the choice does

    // Only the applications chosen are shown (--app given): set before the
    // first connection, and for the whole run, though the patterns that
    // number applications may be dropped on the way.
    bool active = false;

    // A connection's hello came: numbered says whether the server numbers
    // its applications, instance tells one run of such a server from the
    // next.  When the numbers chosen so far mean nothing on this server,
    // they are forgotten, and --app=@N with them (message says so).  False
    // when a pattern needs numbers and this server has none.
    bool startSession(bool numbered, const std::string &instance, std::string &message);

    // The session's applications now.  complete says the list has all of
    // them (when they are made here, from windows announced one by one, it
    // has once the server says startup-complete): only then are the
    // patterns tried, on those not seen before.  True for the first
    // complete list since startSession found the numbers new: the time to
    // say which patterns match nothing.
    bool setList(const std::vector<App> &list, bool complete = true);

    bool isChosen(const std::string &key) const { return chosen.count(key) != 0; }
    void setChosen(const std::string &key, bool on);
    const App *find(const std::string &key) const;

    // For a server that numbers its applications: what select-applications
    // says now, whether it has to be sent, and that it was.
    std::vector<int> selection() const;
    bool mustSend() const;
    void sent(const std::vector<int> &ids);

    // A line for each pattern that matches nothing in the list, with the
    // session's applications as a hint.
    std::vector<std::string> unmatched() const;
    // "@1 xclock shown, @2 xmessage hidden (1 minimised)"
    std::string describe() const;

private:
    std::set<std::string> seen;     // the applications the patterns have been tried on
    std::set<std::string> chosen;
    std::map<std::string, size_t> index;    // where each key is in apps
    std::string identity;           // whose numbers the keys are
    bool listed = false;
    bool sentThisSession = false;
    std::vector<int> lastSent;
};

// Windows into applications, for a server that does not number them: by
// process (pid and machine), else by class; dialogs go with the window they
// are for, popups with theirs.  keyOf, if given, gets each window's
// application.  Tray windows are left out.  Each application's selector
// chooses it alone in the list, when one can.
std::vector<App> groupWindows(const std::vector<WinInfo> &wins, std::map<int, std::string> *keyOf = nullptr);

// The applications in a TightVNC server's list ("applications").
std::vector<App> appsFromServer(const XwValue *list);

// Desktop backgrounds and panels after the others, the rest as they are.
void desktopsLast(std::vector<App> &apps);

std::string lowerAscii(const std::string &s);

// Text from the server, fit to print: control characters (C0, C1, DEL)
// become spaces, so that none can split a line or steer a terminal, and
// what is not UTF-8 question marks.
std::string printable(const std::string &s);
// characters, not bytes (what a terminal shows, wide characters aside)
size_t textWidth(const std::string &s);
// at most this many characters, the last three "..." when it is cut
std::string shorten(const std::string &s, size_t most);

// A value, encoded again: what a packet carried, kept beyond the packet.
void putValue(XwBuf *b, const XwValue *v);

// A window's metadata as the server has sent it so far, each entry as it
// came and the later replacing the earlier.
struct Meta {
    std::map<std::string, std::string> entries;
    void merge(const XwValue *dict);
};

// A Meta decoded as one dictionary, valid while this lives.
class MetaDict {
public:
    explicit MetaDict(const Meta &m);
    ~MetaDict();
    MetaDict(const MetaDict &) = delete;
    MetaDict &operator=(const MetaDict &) = delete;
    const XwValue *get() const { return value; }

private:
    XwArena *arena;
    XwBuf buf;
    const XwValue *value;
};

// ---------------------------------------------------------------------------
// files.cc: files lent by a program in the session (xpra-player), through a
// TightVNC relay that says "tightvnc.files": a chanfs here mounts them, and
// a player plays the one the program asked for

struct pollfd;

class Files {
public:
    Files(Conn &conn, std::function<void(const std::string &)> say);
    ~Files();
    Files(const Files &) = delete;
    Files &operator=(const Files &) = delete;

    // off: --no-files.  dir: --files-dir ("": $XDG_RUNTIME_DIR/xpra-view/
    // files).  player: --player ("": $XPRA_VIEW_PLAYER, else vlc, mpv or
    // mplayer, the first there is; on Cygwin Windows' VLC too).  via:
    // --files-via, "chanfs" (mounted by chanfs: $XPRA_VIEW_CHANFS, else on
    // the PATH), "http" (served to the player at http://127.0.0.1, as
    // chanfs would ask for it), or "auto" (chanfs where there is one).
    void configure(bool off, const std::string &dir, const std::string &player, bool verbose,
                   const std::string &via = "auto");
    // "tightvnc.files" goes in the hello
    bool available() const { return on; }

    // A packet of the files' ("chanfs-open", "chanfs", "chanfs-close")?
    // Then it has been handled.
    bool handle(const XwValue *p);
    // the channels' sockets to chanfs, for the main poll; what poll said
    void addPollFds(std::vector<struct pollfd> &fds);
    void afterPoll(const std::vector<struct pollfd> &fds);
    // the connection has gone: every channel with it (players play on
    // until they find their files gone)
    void endSession();

private:
    struct Chan;
    struct HttpClient;
    int connectChanfs(std::string &err);
    // --files-via=http (files.cc, "HTTP"): xpra-view in chanfs's place
    void sendMsg(Chan &c, uint32_t type, uint64_t req, uint64_t a, uint64_t b, const std::string &payload);
    void httpIn(Chan &c, const uint8_t *p, size_t n);
    void httpMsg(Chan &c, uint32_t type, uint64_t req, uint64_t a, uint64_t b, const std::string &payload);
    bool httpListen(Chan &c, std::string &err);
    void httpRequest(Chan &c, HttpClient &h);
    void httpPump(Chan &c, HttpClient &h);
    bool httpService(Chan &c, const std::vector<struct pollfd> &fds);
    void httpClose(Chan &c);
    std::map<long long, std::unique_ptr<Chan>>::iterator
    dropChan(std::map<long long, std::unique_ptr<Chan>>::iterator it, bool tell);
    void closeChan(Chan &c, bool tell);
    void writeChan(Chan &c);
    void look(Chan &c, const uint8_t *p, size_t n);
    void startPlayer(Chan &c);
    void reapPlayers();

    void say(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

    Conn &conn;
    std::function<void(const std::string &)> sayFn;
    bool verbose = false;
    bool on = false;                // files are taken (not --no-files, and a way to)
    bool viaHttp = false;           // by HTTP, not chanfs
    std::string chanfs, filesDir, player;
    std::map<long long, std::unique_ptr<Chan>> chans;
    std::vector<int> orphans;
};

// ---------------------------------------------------------------------------
// list.cc: --list, the applications of a session printed, and no display

// How long --list waits for the answer, connecting included, unless
// --list-timeout says: through ssh long enough for a password or a
// passphrase to be typed, otherwise not long.
const int LIST_WAIT_SSH = 120, LIST_WAIT = 15;

// The exit status.  seconds: how long to wait, 0 for the above.
int listApplications(const std::string &target, const std::string &sshCommand,
                     const std::string &remoteCommand, int seconds);

// ---------------------------------------------------------------------------
// chooser.cc: --choose, a window with a check box for each application
//
// It draws on the display the windows are shown on, with Xlib alone.  A
// tick or an untick changes the model's choice; what is shown follows from
// that as it does for --app: xpra-view.cc tells a TightVNC server, or hides
// and shows the windows itself.

typedef struct _XDisplay Display;       // as Xlib has them
typedef union _XEvent XEvent;

class Chooser {
public:
    // How the connection stands: rows can be ticked while it is LIVE (the
    // session's first list has come), and are grey otherwise.
    enum State { CONNECTING, LIVE, RECONNECTING };

    Chooser();
    ~Chooser();
    Chooser(const Chooser &) = delete;
    Chooser &operator=(const Chooser &) = delete;

    // Its window, "xpra-view: applications of TARGET", on dpy.  False, with
    // err, when there is no font to draw with.  showDesktop: --show-desktop.
    bool open(Display *dpy, const std::string &target, bool showDesktop, std::string &err);
    bool isOpen() const;

    // An X event: false if it is not for one of the chooser's windows.
    // Ticks and unticks are made in model, and kept for changes().
    bool handle(XEvent &ev, AppModel &model);
    // the applications ticked or unticked since the last call, by key
    std::vector<std::string> changes();
    // Its size, for -v, once it is open and each time it is zoomed in or out
    // ("zoom 150%: 20 pixels, " and the font's name; the desktop's Xft.dpi
    // too as it opens, where the desktop says it); "" when nothing has
    // changed since the last call.
    std::string zoomed();
    // closed by the user: xpra-view is to end
    bool closed() const;

    // What it shows: model's applications and their ticks, and how the
    // connection stands; vnc says the session is a VNC desktop (what a
    // minimised window is said to be).  Called at every turn of the loop,
    // it does nothing when none of that has changed.
    void update(const AppModel &model, State state, bool vnc);

private:
    struct Impl;
    Impl *impl;
};

#endif
