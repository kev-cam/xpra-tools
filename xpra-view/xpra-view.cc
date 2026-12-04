// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view: a small Xpra client for X11.
//
// Every window of an Xpra session (a stock xpra server, or TightVNC's
// Xvnc -xpra) becomes a window on this display, or, with --app, those of
// the applications chosen.  One process, one thread, one loop over two
// file descriptors: the X connection and the server's.  A window here is an
// X window with a pixmap behind it that holds what the server has sent;
// exposures are answered from the pixmap.

#include "xv.h"
#include "build-id.h"   // XV_VERSION, XV_BUILD: written by the Makefile

#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <map>
#include <set>

#include <X11/Xatom.h>
#include <X11/XKBlib.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/Xrender.h>
#include <X11/keysym.h>

namespace {

struct Win {
    int wid = 0;
    Window xw = None;
    Pixmap backing = None;
    bool popup = false;         // override redirect: a menu, a tooltip
    int w = 0, h = 0;           // of the window and of the pixmap
    int x = 0, y = 0;           // of its inside on the root, as the server was told
    bool mapped = false;        // MapNotify has come
    bool told = false;          // the server knows it is shown, and where
    long long resizeCounter = 0; // of the server's last resize: sent back so it can tell stale sizes from ours
};

Display *dpy;
int screenNum;
Window root;
Visual *visual;
int depth;
GC gc;
bool haveRender;
Cursor cursor = None;

Atom aWmProtocols, aWmDeleteWindow, aNetWmName, aNetWmIconName, aUtf8String, aNetWmWindowType;
Atom aNetWmPid, aNetWmIcon, aWmClientMachine;

Conn conn;
std::map<int, Win> wins;
std::map<Window, int> byXid;

// Every window the server has announced, shown here or not: what it takes
// to show it later, as if it had never been hidden, and to tell which
// application it is of.
struct Rec {
    int x = 0, y = 0, w = 0, h = 0;     // as announced, and moved and resized since
    bool popup = false;
    bool late = false;                  // announced after startup-complete: made while attached
    bool decided = false;               // shown or hidden once already
    bool missed = false;                // pixels came for it while it was not shown here
    std::string refused;                // why it is never shown here, if it is not
    Meta meta;
    WinInfo info;
    std::string icon;                   // its last icon (PNG), which the server does not send again
    long long resizeCounter = 0;        // of the server's last resize
};
std::map<int, Rec> recs;

// the applications, with --app
AppModel appModel;
std::map<int, std::string> appOf;       // each window's application, when they are made here
bool serverApps = false;                // the server lists its applications and sends the chosen ones only
bool tightServer = false;               // it is a TightVNC Xvnc -xpra, of whatever release
bool listThisSession = false;           // its first list of this connection has come
bool startupDone = false;               // startup-complete has come: the windows there were are announced
bool sharingForced = false;             // a stock server that shares every window whatever we ask
bool usageExit = false;                 // the server's hello showed a mistake on the command line

// --choose: a window to tick the applications in
bool chooseWanted = false;
Chooser chooser;
bool everConnected = false;             // a session has got as far as the server's hello
// "server upgrade": the server is replacing its Xpra relay (TightVNC's Xvnc
// loading it again) or itself (xpra upgrade), and is back at once
bool upgradeSeen = false;               // this session ended with it
long long upgradeUntil = 0;             // nowMs() until which a connection that ends before its hello is tried again
long long upgradeWindow = 60000;        // how long that is after the upgrade, in ms (XPRA_VIEW_TEST_UPGRADE_MS)
bool vncSession = false;                // the server (the last one) shares a VNC desktop

bool verbose = false;
bool showPackets = false;
bool allowJpeg = false;         // --jpeg: lossy pictures are acceptable
bool showDesktop = false;       // --show-desktop: a session's desktop background is a window too
volatile sig_atomic_t quitRequested = 0;

// what the server said in its hello
bool newPointerPackets = false;
bool relativePointer = false;
bool helloDone = false;
std::string serverVersion;

int focusWid = 0;               // the window of ours with the keyboard focus
bool focusDirty = false;
unsigned focusState = 0;
int pointerSeq = 0;

// the last pointer motion, sent once per batch of events
bool motionPending = false;
int motionWid, motionRx, motionRy, motionXr, motionYr;
unsigned motionState;

long long lastPingSent = 0, lastEcho = 0;

void say(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("xpra-view: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

// files lent in the session (files.cc)
Files files(conn, [](const std::string &line) { say("%s", line.c_str()); });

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

Win *findWin(int wid)
{
    auto it = wins.find(wid);
    return it == wins.end() ? nullptr : &it->second;
}

Win *findXid(Window xw)
{
    auto it = byXid.find(xw);
    return it == byXid.end() ? nullptr : findWin(it->second);
}

// ---------------------------------------------------------------------------
// to the server

void putModifiers(XwBuf *b, unsigned state)
{
    static const struct { unsigned mask; const char *name; } names[] = {
        {ShiftMask, "shift"}, {LockMask, "lock"}, {ControlMask, "control"}, {Mod1Mask, "mod1"},
        {Mod2Mask, "mod2"}, {Mod3Mask, "mod3"}, {Mod4Mask, "mod4"}, {Mod5Mask, "mod5"},
    };
    xwListOpen(b);
    for (const auto &n : names)
        if (state & n.mask)
            xwPutStr(b, n.name);
    xwClose(b);
}

void putButtons(XwBuf *b, unsigned state)
{
    static const unsigned masks[] = {Button1Mask, Button2Mask, Button3Mask, Button4Mask, Button5Mask};
    xwListOpen(b);
    for (int i = 0; i < 5; i++)
        if (state & masks[i])
            xwPutInt(b, i + 1);
    xwClose(b);
}

// where the pointer is: on the screen, and in the window when the server
// can use that
void putPosition(XwBuf *b, int xr, int yr, int rx, int ry)
{
    xwListOpen(b);
    xwPutInt(b, xr);
    xwPutInt(b, yr);
    if (relativePointer) {
        xwPutInt(b, rx);
        xwPutInt(b, ry);
    }
    xwClose(b);
}

void putPointerProps(XwBuf *b, unsigned state)
{
    xwDictOpen(b);
    xwPutStr(b, "modifiers");
    putModifiers(b, state);
    xwPutStr(b, "buttons");
    putButtons(b, state);
    xwClose(b);
}

void sendPointer(int wid, int rx, int ry, int xr, int yr, unsigned state)
{
    if (!helloDone)
        return;
    if (newPointerPackets) {
        XwBuf *b = conn.begin("pointer");
        xwPutInt(b, 0);
        xwPutInt(b, ++pointerSeq);
        xwPutInt(b, wid);
        putPosition(b, xr, yr, rx, ry);
        putPointerProps(b, state);
    } else {
        XwBuf *b = conn.begin("pointer-position");
        xwPutInt(b, wid);
        putPosition(b, xr, yr, rx, ry);
        putModifiers(b, state);
        putButtons(b, state);
    }
    conn.send();
}

void flushMotion()
{
    if (!motionPending)
        return;
    motionPending = false;
    sendPointer(motionWid, motionRx, motionRy, motionXr, motionYr, motionState);
}

void sendButton(int wid, int button, bool pressed, int rx, int ry, int xr, int yr, unsigned state)
{
    if (!helloDone)
        return;
    flushMotion();
    if (newPointerPackets) {
        XwBuf *b = conn.begin("pointer-button");
        xwPutInt(b, 0);
        xwPutInt(b, ++pointerSeq);
        xwPutInt(b, wid);
        xwPutInt(b, button);
        xwPutBool(b, pressed);
        putPosition(b, xr, yr, rx, ry);
        putPointerProps(b, state);
    } else {
        XwBuf *b = conn.begin("button-action");
        xwPutInt(b, wid);
        xwPutInt(b, button);
        xwPutBool(b, pressed);
        putPosition(b, xr, yr, rx, ry);
        putModifiers(b, state);
        putButtons(b, state);
    }
    conn.send();
}

void sendFocus()
{
    if (!focusDirty || !helloDone)
        return;
    focusDirty = false;
    XwBuf *b = conn.begin("focus");
    xwPutInt(b, focusWid);
    putModifiers(b, focusState);
    conn.send();
}

// the place of a window's inside on the root window
void rootPosition(Win &w, int &x, int &y)
{
    Window child;
    x = y = 0;
    XTranslateCoordinates(dpy, w.xw, root, 0, 0, &x, &y, &child);
}

// map-window when it is first shown, configure-window after that
void tellGeometry(Win &w)
{
    if (w.popup || !w.mapped || !helloDone)
        return;
    int x, y;
    rootPosition(w, x, y);
    if (w.told && x == w.x && y == w.y)
        return;
    w.x = x;
    w.y = y;
    XwBuf *b = conn.begin(w.told ? "configure-window" : "map-window");
    xwPutInt(b, w.wid);
    xwPutInt(b, x);
    xwPutInt(b, y);
    xwPutInt(b, w.w);
    xwPutInt(b, w.h);
    xwDictOpen(b);              // client properties
    xwClose(b);
    if (w.told) {
        // the counter of the last size the server gave us: one of ours
        // that crossed a newer one of its own on the way is then ignored
        xwPutInt(b, w.resizeCounter);
        xwDictOpen(b);          // state
        xwClose(b);
        xwPutBool(b, 0);        // "skip geometry": no, this is the geometry
        // The packet may go on with where the pointer is.  It ends here:
        // a stock server (6.5) that is given an empty position there
        // throws the whole packet away, the geometry with it.
    } else {
        xwDictOpen(b);          // state
        xwClose(b);
    }
    conn.send();
    w.told = true;
}

// ---------------------------------------------------------------------------
// windows

void setText(Window xw, Atom prop, const std::string &text)
{
    XChangeProperty(dpy, xw, prop, aUtf8String, 8, PropModeReplace, (const unsigned char *)text.data(),
                    (int)text.size());
}

bool pair(const XwValue *v, int &a, int &b)
{
    if (!v || v->type != XW_LIST || v->n < 2)
        return false;
    a = (int)xwInt(xwItem(v, 0), 0);
    b = (int)xwInt(xwItem(v, 1), 0);
    return true;
}

// what the server says about a window, onto the X window: all of it when
// the window is made, the entries that changed afterwards
void applyMetadata(Win &w, const XwValue *meta, bool initial, int x, int y)
{
    if (!meta || meta->type != XW_DICT)
        return;
    if (const XwValue *v = xwGet(meta, "title")) {
        std::string title = str(v);
        setText(w.xw, aNetWmName, title);
        // the old property, for window managers that read no other: Latin-1
        // at best, so what is not ASCII becomes a question mark
        std::string plain;
        for (unsigned char c : title)
            if (c < 0x80)
                plain += (char)c;
            else if ((c & 0xc0) == 0xc0)
                plain += '?';
        XStoreName(dpy, w.xw, plain.c_str());
    }
    if (const XwValue *v = xwGet(meta, "icon-title")) {
        setText(w.xw, aNetWmIconName, str(v));
    }
    if (const XwValue *v = xwGet(meta, "class-instance")) {
        std::string inst = str(xwItem(v, 0)), cls = str(xwItem(v, 1));
        XClassHint hint;
        hint.res_name = (char *)inst.c_str();
        hint.res_class = (char *)cls.c_str();
        XSetClassHint(dpy, w.xw, &hint);
    }
    if (const XwValue *v = xwGet(meta, "transient-for")) {
        Win *parent = findWin((int)xwInt(v, 0));
        if (parent)
            XSetTransientForHint(dpy, w.xw, parent->xw);
    }
    if (const XwValue *v = xwGet(meta, "window-type")) {
        std::vector<Atom> types;
        for (const XwValue *t = v->type == XW_LIST ? v->first : nullptr; t; t = t->next) {
            std::string name = str(t);
            bool ok = !name.empty() && name.size() < 40;
            for (char c : name)
                ok = ok && ((c >= 'A' && c <= 'Z') || c == '_');
            // A session with a desktop of its own (a VNC desktop, say) has
            // a background window and panels.  Passed on as what they are,
            // they would become this desktop's background and sit on its
            // panels; here they are ordinary windows.
            if (name == "DESKTOP" || name == "DOCK")
                name = "NORMAL";
            if (ok)
                types.push_back(XInternAtom(dpy, ("_NET_WM_WINDOW_TYPE_" + name).c_str(), False));
        }
        if (!types.empty())
            XChangeProperty(dpy, w.xw, aNetWmWindowType, XA_ATOM, 32, PropModeReplace,
                            (unsigned char *)types.data(), (int)types.size());
    }
    const XwValue *sc = xwGet(meta, "size-constraints");
    if (sc || initial) {
        XSizeHints hints;
        memset(&hints, 0, sizeof(hints));
        int a, b;
        if (pair(xwGet(sc, "minimum-size"), a, b) && a >= 0 && b >= 0) {
            hints.flags |= PMinSize;
            hints.min_width = a;
            hints.min_height = b;
        }
        if (pair(xwGet(sc, "maximum-size"), a, b) && a > 0 && b > 0) {
            hints.flags |= PMaxSize;
            hints.max_width = a;
            hints.max_height = b;
        }
        if (pair(xwGet(sc, "base-size"), a, b) && a >= 0 && b >= 0) {
            hints.flags |= PBaseSize;
            hints.base_width = a;
            hints.base_height = b;
        }
        if (pair(xwGet(sc, "increment"), a, b) && a > 0 && b > 0) {
            hints.flags |= PResizeInc;
            hints.width_inc = a;
            hints.height_inc = b;
        }
        // where it goes is this desktop's business unless the application
        // asked for a place
        if (initial && xwBool(xwGet(meta, "set-initial-position"), 0)) {
            hints.flags |= USPosition;
            hints.x = x;
            hints.y = y;
        }
        XSetWMNormalHints(dpy, w.xw, &hints);
    }
}

void makeBacking(Win &w, int width, int height)
{
    Pixmap fresh = XCreatePixmap(dpy, w.xw, (unsigned)width, (unsigned)height, (unsigned)depth);
    XSetForeground(dpy, gc, BlackPixel(dpy, screenNum));
    XFillRectangle(dpy, fresh, gc, 0, 0, (unsigned)width, (unsigned)height);
    if (w.backing != None) {
        XCopyArea(dpy, w.backing, fresh, gc, 0, 0, (unsigned)(w.w < width ? w.w : width),
                  (unsigned)(w.h < height ? w.h : height), 0, 0);
        XFreePixmap(dpy, w.backing);
    }
    w.backing = fresh;
    w.w = width;
    w.h = height;
}

// The window here goes; the session's window, and its record, stay.
void destroyWin(int wid)
{
    Win *w = findWin(wid);
    if (!w)
        return;
    if (focusWid == wid) {
        focusWid = 0;
        focusDirty = true;
    }
    if (motionPending && motionWid == wid)
        motionPending = false;
    byXid.erase(w->xw);
    if (w->backing != None)
        XFreePixmap(dpy, w->backing);
    XDestroyWindow(dpy, w->xw);
    wins.erase(wid);
}

void destroyAll()
{
    while (!wins.empty())
        destroyWin(wins.begin()->first);
    recs.clear();
    appOf.clear();
}

// A window's icon from a PNG: false if it cannot be read, or is too large
// for one.
bool setIcon(Win &w, const std::string &png)
{
    Pixels pic;
    std::string err;
    if (!decodePng((const uint8_t *)png.data(), png.size(), pic, err) || pic.w > 256 || pic.h > 256)
        return false;
    // _NET_WM_ICON: width, height, then a pixel to a long, alpha on top
    std::vector<unsigned long> icon;
    icon.push_back((unsigned long)pic.w);
    icon.push_back((unsigned long)pic.h);
    for (size_t i = 0; i + 3 < pic.bgra.size(); i += 4)
        icon.push_back((unsigned long)pic.bgra[i] | ((unsigned long)pic.bgra[i + 1] << 8) |
                       ((unsigned long)pic.bgra[i + 2] << 16) | ((unsigned long)pic.bgra[i + 3] << 24));
    XChangeProperty(dpy, w.xw, aNetWmIcon, XA_CARDINAL, 32, PropModeReplace, (unsigned char *)icon.data(),
                    (int)icon.size());
    return true;
}

// A window of the session gets one here, as its record describes it; meta
// is all its metadata.
void showWin(int wid, const XwValue *meta)
{
    Rec &r = recs[wid];
    bool popup = r.popup;
    int x = r.x, y = r.y, width = r.w, height = r.h;
    if (x < -32768 || x > 32767 || y < -32768 || y > 32767)
        x = y = 0;

    XSetWindowAttributes attrs;
    attrs.background_pixmap = None;
    attrs.border_pixel = 0;
    attrs.bit_gravity = NorthWestGravity;
    attrs.override_redirect = popup ? True : False;
    attrs.colormap = DefaultColormap(dpy, screenNum);
    attrs.event_mask = ExposureMask | StructureNotifyMask | KeyPressMask | KeyReleaseMask |
                       ButtonPressMask | ButtonReleaseMask | PointerMotionMask | EnterWindowMask |
                       FocusChangeMask;
    Win w;
    w.wid = wid;
    w.popup = popup;
    w.x = x;
    w.y = y;
    w.resizeCounter = r.resizeCounter;
    w.xw = XCreateWindow(dpy, root, x, y, (unsigned)width, (unsigned)height, 0, depth, InputOutput, visual,
                         CWBackPixmap | CWBorderPixel | CWBitGravity | CWOverrideRedirect | CWColormap |
                             CWEventMask,
                         &attrs);
    makeBacking(w, width, height);

    Atom protocols[] = {aWmDeleteWindow};
    XSetWMProtocols(dpy, w.xw, protocols, 1);
    XWMHints wm;
    wm.flags = InputHint;
    wm.input = True;
    XSetWMHints(dpy, w.xw, &wm);
    unsigned long pid = (unsigned long)getpid();
    XChangeProperty(dpy, w.xw, aNetWmPid, XA_CARDINAL, 32, PropModeReplace, (unsigned char *)&pid, 1);
    char host[256] = "";
    gethostname(host, sizeof(host) - 1);
    XChangeProperty(dpy, w.xw, aWmClientMachine, XA_STRING, 8, PropModeReplace, (unsigned char *)host,
                    (int)strlen(host));
    if (cursor != None)
        XDefineCursor(dpy, w.xw, cursor);

    wins[wid] = w;
    byXid[w.xw] = wid;
    applyMetadata(wins[wid], meta, true, x, y);
    // the icon it had when it was hidden, or got since
    if (!r.icon.empty())
        setIcon(wins[wid], r.icon);
    if (popup)
        XMapRaised(dpy, w.xw);
    else
        XMapWindow(dpy, w.xw);
    if (verbose)
        say("window %d: %dx%d%s \"%s\"", wid, width, height, popup ? " (popup)" : "",
            str(xwGet(meta, "title")).c_str());
}

// The windows of the applications not chosen are hidden here when the
// server sends every window (a stock server, a TightVNC without application
// support): this side makes the applications, from the windows.
bool choosingHere()
{
    return appModel.active && !serverApps && helloDone;
}

std::string appLabel(const std::string &key)
{
    const App *a = appModel.find(key);
    return a ? a->label() : "its application";
}

// A window that is not shown here need not be shown in the session either:
// one that was shown here and is hidden now, and one a stock server mapped
// by itself because it was made while a client was attached, are unmapped
// ("iconified" false: true would mark the window so for every later
// client).  Never a popup (a stock server takes that for a mistake) and
// never on a server that shares every window with every client.
void unmapInSession(int wid, bool popup)
{
    if (popup || sharingForced || !helloDone)
        return;
    XwBuf *b = conn.begin("unmap-window");
    xwPutInt(b, wid);
    xwPutBool(b, 0);
    conn.send();
}

// What a popup shows, asked for again: one shown here after its pixels came
// and were not drawn, as a popup gets no map-window that asks for them.
void askPixels(int wid)
{
    if (!helloDone)
        return;
    XwBuf *b = conn.begin("buffer-refresh");
    xwPutInt(b, wid);
    xwPutInt(b, 0);
    xwPutInt(b, 100);
    xwDictOpen(b);
    xwClose(b);
    xwDictOpen(b);
    xwClose(b);
    conn.send();
}

// Shows the windows of the chosen applications and hides the others.  The
// applications are made again from the records each time: a window can
// change which one it is of (a popup whose window comes after it, a
// dialog given its window later).
//
// Not before startup-complete: until then the windows are not all there,
// and an application's first window can be a dialog, a popup or a
// minimised one, whose title is not the application's.  The windows wait,
// undecided (what is drawn in them is taken as drawn), and the patterns
// get the whole list, once: one grouping, too, not one for every window.
void applyChoice()
{
    if (!startupDone)
        return;
    std::vector<WinInfo> infos;
    for (auto &it : recs)
        infos.push_back(it.second.info);
    std::vector<App> list = groupWindows(infos, &appOf);
    std::string before = appModel.describe();
    bool first = appModel.setList(list, true);
    if (verbose && (first || appModel.describe() != before))
        say("applications: %s", appModel.describe().c_str());
    if (first)
        for (const std::string &line : appModel.unmatched())
            say("%s", line.c_str());

    for (auto &it : recs) {
        int wid = it.first;
        Rec &r = it.second;
        auto k = appOf.find(wid);
        std::string key = k == appOf.end() ? "" : k->second;
        bool want = r.refused.empty() && !key.empty() && appModel.isChosen(key);
        bool shown = findWin(wid) != nullptr;
        if (!r.decided) {
            r.decided = true;
            if (want) {
                MetaDict meta(r.meta);
                showWin(wid, meta.get());
                // a popup drawn while it waited for startup-complete
                if (r.popup && r.missed)
                    askPixels(wid);
            } else if (r.refused.empty()) {
                if (verbose)
                    say("window %d: %dx%d%s \"%s\": hidden, %s is not chosen", wid, r.w, r.h,
                        r.popup ? " (popup)" : "", printable(shorten(r.info.title, 80)).c_str(),
                        appLabel(key).c_str());
                // a TightVNC server sends a window's pixels only once it
                // has been mapped: nothing to undo there
                if (r.late && !tightServer)
                    unmapInSession(wid, r.popup);
            }
        } else if (want && !shown) {
            MetaDict meta(r.meta);
            showWin(wid, meta.get());
            if (verbose)
                say("window %d: shown, %s is chosen", wid, appLabel(key).c_str());
            if (r.popup)
                askPixels(wid);
        } else if (!want && shown && r.refused.empty()) {
            Win *w = findWin(wid);
            r.x = w->x > -100000 ? w->x : r.x;
            r.y = w->y > -100000 ? w->y : r.y;
            r.w = w->w;
            r.h = w->h;
            r.resizeCounter = w->resizeCounter;
            if (w->told)
                unmapInSession(wid, w->popup);
            destroyWin(wid);
            if (verbose)
                say("window %d: hidden, %s is not chosen", wid, appLabel(key).c_str());
        }
    }
}

// new-window and new-override-redirect: wid, x, y, w, h, metadata
void handleNewWindow(const XwValue *p, bool popup)
{
    int wid = (int)xwInt(xwItem(p, 1), 0);
    int x = (int)xwInt(xwItem(p, 2), 0), y = (int)xwInt(xwItem(p, 3), 0);
    int width = (int)xwInt(xwItem(p, 4), 0), height = (int)xwInt(xwItem(p, 5), 0);
    const XwValue *meta = xwItem(p, 6);

    if (wid <= 0 || recs.count(wid)) {
        say("the server announced window %d twice", wid);
        return;
    }
    Rec &r = recs[wid];
    r.x = x;
    r.y = y;
    r.w = width;
    r.h = height;
    r.popup = popup || xwBool(xwGet(meta, "override-redirect"), 0);
    r.late = startupDone;
    r.meta.merge(meta);
    r.info.wid = wid;
    r.info.read(meta);
    r.info.popup = r.popup;
    if (!showDesktop && !popup && xwListHas(xwGet(meta, "window-type"), "DESKTOP")) {
        // The session's desktop background: as large as its screen and of
        // no use here.  It is never mapped, so no server sends its pixels
        // but the first.
        r.refused = "desktop";
        if (verbose)
            say("window %d: %dx%d, the session's desktop background: not shown (--show-desktop shows it)",
                wid, width, height);
    } else if (width < 1 || height < 1 || width > 32767 || height > 32767) {
        r.refused = "size";
        say("window %d of %d by %d: not shown", wid, width, height);
    }
    if (choosingHere()) {
        applyChoice();
        return;
    }
    r.decided = true;
    if (r.refused.empty())
        showWin(wid, meta);
}

// lost-window: the session's window is gone, or is no longer sent to us (a
// TightVNC server stops sending those of an application not chosen)
void forgetWin(int wid)
{
    if (verbose && recs.count(wid))
        say("window %d: gone", wid);
    destroyWin(wid);
    if (recs.erase(wid) && choosingHere())
        applyChoice();
}

// the server wants a window at another size, or a popup somewhere else
void handleMoveResize(const XwValue *p, bool move)
{
    int wid = (int)xwInt(xwItem(p, 1), 0);
    Win *w = findWin(wid);
    auto r = recs.find(wid);
    if (!w && r == recs.end())
        return;
    int i = 2;
    int x = 0, y = 0;
    if (move) {
        x = (int)xwInt(xwItem(p, 2), 0);
        y = (int)xwInt(xwItem(p, 3), 0);
        i = 4;
    }
    int width = (int)xwInt(xwItem(p, i), 0), height = (int)xwInt(xwItem(p, i + 1), 0);
    if (width < 1 || height < 1 || width > 32767 || height > 32767)
        return;
    long long counter = xwInt(xwItem(p, i + 2), 0);
    if (!w) {
        // not shown here: kept for when it is
        r->second.w = width;
        r->second.h = height;
        if (move && r->second.popup) {
            r->second.x = x;
            r->second.y = y;
        }
        if (counter > r->second.resizeCounter)
            r->second.resizeCounter = counter;
        return;
    }
    if (counter > w->resizeCounter)
        w->resizeCounter = counter;
    // told even if the size is what we have: the server waits for it
    w->x = w->y = -100000;
    if (move && w->popup && x >= -32768 && x <= 32767 && y >= -32768 && y <= 32767)
        XMoveResizeWindow(dpy, w->xw, x, y, (unsigned)width, (unsigned)height);
    else
        XResizeWindow(dpy, w->xw, (unsigned)width, (unsigned)height);
}

// draw: wid, x, y, w, h, coding, data, sequence, rowstride, options
void handleDraw(const XwValue *p)
{
    int wid = (int)xwInt(xwItem(p, 1), 0);
    int x = (int)xwInt(xwItem(p, 2), 0), y = (int)xwInt(xwItem(p, 3), 0);
    int width = (int)xwInt(xwItem(p, 4), 0), height = (int)xwInt(xwItem(p, 5), 0);
    std::string coding = str(xwItem(p, 6));
    const XwValue *data = xwItem(p, 7);
    long long seq = xwInt(xwItem(p, 8), 0);
    int rowstride = (int)xwInt(xwItem(p, 9), 0);
    const XwValue *options = xwItem(p, 10);

    if (showPackets) {
        std::string opts;
        for (const XwValue *k = options && options->type == XW_DICT ? options->first : nullptr; k;
             k = k->next ? k->next->next : nullptr)
            opts += " " + str(k);
        say("  draw %d: %dx%d at %d,%d as %s, %zu bytes, options:%s", wid, width, height, x, y, coding.c_str(),
            data ? data->n : (size_t)0, opts.c_str());
    }
    long long t0 = nowMs();
    std::string err;
    Win *w = findWin(wid);
    bool ok = false;
    // A window not shown here (the session's desktop, one refused for its
    // size, one of an application not chosen, one not yet decided): taken
    // as drawn.  A failure would ask the server for the whole window again,
    // and again.
    auto rec = recs.find(wid);
    bool unseen = !w && rec != recs.end();
    if (unseen) {
        ok = true;
        rec->second.missed = true;
    } else if (!w) {
        err = "no such window";          // closed here while this was on its way
    } else if (!data || (data->type != XW_BYTES && data->type != XW_STR)) {
        err = "no pixels";
    } else {
        static Pixels pic;
        ok = decodePicture(coding.c_str(), data->s, data->n, width, height, rowstride, options, pic, err);
        if (ok) {
            XImage *img = XCreateImage(dpy, visual, (unsigned)depth, ZPixmap, 0, (char *)pic.bgra.data(),
                                       (unsigned)width, (unsigned)height, 32, width * 4);
            if (img) {
                img->byte_order = LSBFirst;
                XPutImage(dpy, w->backing, gc, img, 0, 0, x, y, (unsigned)width, (unsigned)height);
                img->data = nullptr;
                XDestroyImage(img);
                XCopyArea(dpy, w->backing, w->xw, gc, x, y, (unsigned)width, (unsigned)height, x, y);
            } else {
                ok = false;
                err = "XCreateImage failed";
            }
        }
    }
    if (!ok && w)
        say("window %d: %s", wid, err.c_str());

    // every draw is answered: the server paces itself by it, and a
    // negative time asks for the window again
    XwBuf *b = conn.begin("damage-sequence");
    xwPutInt(b, seq);
    xwPutInt(b, wid);
    xwPutInt(b, width);
    xwPutInt(b, height);
    xwPutInt(b, unseen ? 0 : ok ? (nowMs() - t0) * 1000 : -1);
    xwPutStr(b, ok ? "" : err.c_str());
    conn.send();
}

// A pointer shape from pixels: blue, green, red, alpha with the colours
// already multiplied by the alpha, which is what the X server wants too.
void setCursor(const Pixels &pic, int xhot, int yhot)
{
    if (!haveRender || pic.w < 1 || pic.h < 1 || pic.w > 512 || pic.h > 512)
        return;
    XRenderPictFormat *fmt = XRenderFindStandardFormat(dpy, PictStandardARGB32);
    if (!fmt)
        return;
    Pixmap pm = XCreatePixmap(dpy, root, (unsigned)pic.w, (unsigned)pic.h, 32);
    GC gc32 = XCreateGC(dpy, pm, 0, nullptr);
    XImage *img = XCreateImage(dpy, visual, 32, ZPixmap, 0, (char *)pic.bgra.data(), (unsigned)pic.w,
                               (unsigned)pic.h, 32, pic.w * 4);
    Cursor fresh = None;
    if (img) {
        img->byte_order = LSBFirst;
        XPutImage(dpy, pm, gc32, img, 0, 0, 0, 0, (unsigned)pic.w, (unsigned)pic.h);
        img->data = nullptr;
        XDestroyImage(img);
        Picture picture = XRenderCreatePicture(dpy, pm, fmt, 0, nullptr);
        if (xhot < 0 || xhot >= pic.w)
            xhot = 0;
        if (yhot < 0 || yhot >= pic.h)
            yhot = 0;
        fresh = XRenderCreateCursor(dpy, picture, (unsigned)xhot, (unsigned)yhot);
        XRenderFreePicture(dpy, picture);
    }
    XFreeGC(dpy, gc32);
    XFreePixmap(dpy, pm);
    if (fresh == None)
        return;
    for (auto &it : wins)
        XDefineCursor(dpy, it.second.xw, fresh);
    if (cursor != None)
        XFreeCursor(dpy, cursor);
    cursor = fresh;
}

// cursor: "" for the default one, or
// coding, x, y, w, h, xhot, yhot, serial, pixels, name
void handleCursor(const XwValue *p)
{
    if (p->n < 10) {
        for (auto &it : wins)
            XUndefineCursor(dpy, it.second.xw);
        if (cursor != None)
            XFreeCursor(dpy, cursor);
        cursor = None;
        return;
    }
    std::string coding = str(xwItem(p, 1));
    int width = (int)xwInt(xwItem(p, 4), 0), height = (int)xwInt(xwItem(p, 5), 0);
    int xhot = (int)xwInt(xwItem(p, 6), 0), yhot = (int)xwInt(xwItem(p, 7), 0);
    const XwValue *data = xwItem(p, 9);
    if (!data || (data->type != XW_BYTES && data->type != XW_STR))
        return;
    Pixels pic;
    std::string err;
    if (coding == "raw") {
        if (width < 1 || height < 1 || width > 512 || height > 512 ||
            data->n < (size_t)width * height * 4)
            return;
        pic.w = width;
        pic.h = height;
        pic.bgra.assign(data->s, data->s + (size_t)width * height * 4);
    } else if (coding == "png") {
        if (!decodePng(data->s, data->n, pic, err))
            return;
        for (size_t i = 0; i + 3 < pic.bgra.size(); i += 4) {
            unsigned a = pic.bgra[i + 3];
            pic.bgra[i] = (uint8_t)(pic.bgra[i] * a / 255);
            pic.bgra[i + 1] = (uint8_t)(pic.bgra[i + 1] * a / 255);
            pic.bgra[i + 2] = (uint8_t)(pic.bgra[i + 2] * a / 255);
        }
    } else {
        return;
    }
    setCursor(pic, xhot, yhot);
}

// window-icon: wid, w, h, coding, data.  Kept with the window's record,
// whether the window is shown here or not: a server sends an icon once, and
// a window hidden here now may be shown later (from the chooser).
void handleIcon(const XwValue *p)
{
    int wid = (int)xwInt(xwItem(p, 1), 0);
    auto r = recs.find(wid);
    const XwValue *data = xwItem(p, 5);
    if (r == recs.end() || !data || (data->type != XW_BYTES && data->type != XW_STR) ||
        str(xwItem(p, 4)) != "png" || data->n > 4 * 1024 * 1024)
        return;
    std::string png((const char *)data->s, data->n);
    Win *w = findWin(wid);
    if (w) {
        if (setIcon(*w, png))
            r->second.icon = png;
        return;
    }
    // not shown: read now all the same, so that one that cannot be read
    // does not take the place of the last good one
    Pixels pic;
    std::string err;
    if (decodePng(data->s, data->n, pic, err) && pic.w <= 256 && pic.h <= 256)
        r->second.icon = png;
}

// ---------------------------------------------------------------------------
// the clipboard: CLIPBOARD and PRIMARY, both ways, fetched when pasted
//
// When a program here takes a selection the server is sent a token and
// takes it at its end; when the server sends one, our selection window
// takes it here.  Contents travel only when someone pastes: a program
// here asking for a selection we hold gets what the server replies to a
// clipboard-request, and a clipboard-request from the server is answered
// with what the owner here gives our window.  Owners are looked at a few
// times a second (no XFixes needed).

const char *const selName[] = {"CLIPBOARD", "PRIMARY"};
const int NSEL = 2;
const long long CLIP_WAIT_MS = 5000;
const size_t CLIP_MAX = 16 * 1024 * 1024;

bool clipboardWanted = true;    // --no-clipboard turns it off
bool clipOn = false;            // both sides do it
Window selWin = None;
Atom selAtom[NSEL];
bool selWanted[NSEL];
Window selOwner[NSEL];          // as last seen
bool selOurs[NSEL];             // held for the server
std::vector<Atom> selTargets[NSEL];
Atom aTargets, aTimestamp, aIncr, aMultiple, aXvSel, aAtomPair;
long long lastOwnerLook = 0;

// a program here waiting for the server's contents
struct ClipWait {
    int sel;
    Window requestor;
    Atom property, target;
    Time time;
    long long deadline;
};
std::map<long long, ClipWait> clipWaits;
long long nextClipId = 1;

// the server waiting for what a program here has: one at a time
struct ClipFetch {
    long long id;
    int sel;
    Atom target;
    bool started = false, incr = false;
    Atom type = None;
    int format = 0;
    std::vector<uint8_t> data;  // as Xlib gives it: format 32 is longs
    long long deadline = 0;
};
std::vector<ClipFetch> clipFetches;

int selIndex(Atom a)
{
    for (int i = 0; i < NSEL; i++)
        if (selAtom[i] == a)
            return i;
    return -1;
}

int selByName(const XwValue *v)
{
    for (int i = 0; i < NSEL; i++)
        if (xwIsStr(v, selName[i]))
            return i;
    return -1;
}

void clipSetup()
{
    for (int i = 0; i < NSEL; i++) {
        selAtom[i] = XInternAtom(dpy, selName[i], False);
        selOwner[i] = None;
        selOurs[i] = false;
        selWanted[i] = false;
    }
    aTargets = XInternAtom(dpy, "TARGETS", False);
    aTimestamp = XInternAtom(dpy, "TIMESTAMP", False);
    aIncr = XInternAtom(dpy, "INCR", False);
    aMultiple = XInternAtom(dpy, "MULTIPLE", False);
    aAtomPair = XInternAtom(dpy, "ATOM_PAIR", False);
    aXvSel = XInternAtom(dpy, "_XPRA_VIEW_SELECTION", False);
    XSetWindowAttributes attrs;
    attrs.event_mask = PropertyChangeMask;
    attrs.override_redirect = True;
    selWin = XCreateWindow(dpy, root, -10, -10, 1, 1, 0, 0, InputOnly, CopyFromParent,
                           CWEventMask | CWOverrideRedirect, &attrs);
    XStoreName(dpy, selWin, "xpra-view selections");
}

// the most a property we set may hold
size_t clipMaxSet()
{
    long units = XExtendedMaxRequestSize(dpy);
    if (units <= 0)
        units = XMaxRequestSize(dpy);
    size_t bytes = (size_t)units * 4;
    return bytes > 1024 ? bytes - 1024 : 0;
}

void clipNotify(Window requestor, int sel, Atom target, Atom property, Time time)
{
    XEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.xselection.type = SelectionNotify;
    ev.xselection.display = dpy;
    ev.xselection.requestor = requestor;
    ev.xselection.selection = selAtom[sel];
    ev.xselection.target = target;
    ev.xselection.property = property;
    ev.xselection.time = time;
    XSendEvent(dpy, requestor, False, NoEventMask, &ev);
}

// put the answer on the requestor's window; false if it is too big
bool clipGive(Window requestor, Atom property, Atom type, int format, const void *data, int n)
{
    size_t unit = format == 32 ? sizeof(long) : (size_t)format / 8;
    if ((size_t)n * (format / 8) > clipMaxSet() || (size_t)n * unit > CLIP_MAX)
        return false;
    XChangeProperty(dpy, requestor, property, type, format, PropModeReplace, (const unsigned char *)data, n);
    return true;
}

void clipToken(int sel)
{
    if (!clipOn || !selWanted[sel] || !helloDone)
        return;
    XwBuf *b = conn.begin("clipboard-token");
    xwPutStr(b, selName[sel]);
    conn.send();
}

// who owns what here: a new owner that is not us is news for the server,
// and so is every owner when the session begins (clipAnnounce)
bool clipAnnounce = false;

void clipLookAtOwners()
{
    long long now = nowMs();
    if (!clipOn || (!clipAnnounce && now - lastOwnerLook < 200))
        return;
    bool force = clipAnnounce;
    clipAnnounce = false;
    lastOwnerLook = now;
    for (int i = 0; i < NSEL; i++) {
        if (!selWanted[i])
            continue;
        Window owner = XGetSelectionOwner(dpy, selAtom[i]);
        if (owner == selOwner[i] && !force)
            continue;
        selOwner[i] = owner;
        if (owner != None && owner != selWin) {
            selOurs[i] = false;
            selTargets[i].clear();
            clipToken(i);
        }
    }
}

// the server's token: take the selection here, for it
void clipClaim(int sel, const XwValue *targets)
{
    selTargets[sel].clear();
    for (const XwValue *t = targets && targets->type == XW_LIST ? targets->first : nullptr; t; t = t->next) {
        std::string name = str(t);
        if (!name.empty() && name.size() < 200 && selTargets[sel].size() < 64)
            selTargets[sel].push_back(XInternAtom(dpy, name.c_str(), False));
    }
    XSetSelectionOwner(dpy, selAtom[sel], selWin, CurrentTime);
    selOwner[sel] = XGetSelectionOwner(dpy, selAtom[sel]);
    selOurs[sel] = selOwner[sel] == selWin;
}

// a program here asks for a selection we hold for the server
void clipRequested(XSelectionRequestEvent &req)
{
    int sel = selIndex(req.selection);
    Atom property = req.property != None ? req.property : req.target;
    if (sel < 0 || !selOurs[sel] || !clipOn || !helloDone || req.target == aMultiple) {
        clipNotify(req.requestor, sel < 0 ? 0 : sel, req.target, None, req.time);
        return;
    }
    if (req.target == aTargets && !selTargets[sel].empty()) {
        std::vector<long> atoms = {(long)aTargets};
        for (Atom a : selTargets[sel])
            if (a != aTargets && a != aTimestamp)
                atoms.push_back((long)a);
        clipGive(req.requestor, property, XA_ATOM, 32, atoms.data(), (int)atoms.size());
        clipNotify(req.requestor, sel, req.target, property, req.time);
        return;
    }
    char *name = XGetAtomName(dpy, req.target);
    if (!name) {
        clipNotify(req.requestor, sel, req.target, None, req.time);
        return;
    }
    long long id = nextClipId++;
    clipWaits[id] = ClipWait{sel, req.requestor, property, req.target, req.time, nowMs() + CLIP_WAIT_MS};
    XwBuf *b = conn.begin("clipboard-request");
    xwPutInt(b, id);
    xwPutStr(b, selName[sel]);
    xwPutStr(b, name);
    conn.send();
    XFree(name);
}

// clipboard-contents: id, selection, type, format, encoding, data, truncated
void clipContents(const XwValue *p)
{
    auto it = clipWaits.find(xwInt(xwItem(p, 1), 0));
    if (it == clipWaits.end())
        return;                 // too late, or never asked
    ClipWait w = it->second;
    clipWaits.erase(it);
    std::string typeName = str(xwItem(p, 3));
    int format = (int)xwInt(xwItem(p, 4), 8);
    std::string encoding = str(xwItem(p, 5));
    const XwValue *data = xwItem(p, 6);
    bool ok = false;
    if (!typeName.empty() && typeName.size() < 200 && data) {
        Atom type = XInternAtom(dpy, typeName.c_str(), False);
        if (encoding == "bytes" && format == 8 && (data->type == XW_BYTES || data->type == XW_STR) &&
            data->n <= CLIP_MAX) {
            ok = clipGive(w.requestor, w.property, type, 8, data->s, (int)data->n);
        } else if ((encoding == "atoms" || encoding == "integers") && data->type == XW_LIST &&
                   (format == 8 || format == 16 || format == 32) && data->n <= CLIP_MAX / 8) {
            bool atoms = encoding == "atoms";
            std::vector<long> longs;
            std::vector<short> shorts;
            std::vector<char> chars;
            for (const XwValue *v = data->first; v; v = v->next) {
                long x;
                if (atoms) {
                    std::string name = str(v);
                    x = name.empty() || name.size() > 200 ? 0 : (long)XInternAtom(dpy, name.c_str(), False);
                } else {
                    x = (long)xwInt(v, 0);
                }
                longs.push_back(x);
                shorts.push_back((short)x);
                chars.push_back((char)x);
            }
            if (atoms || format == 32)
                ok = clipGive(w.requestor, w.property, atoms ? XA_ATOM : type, 32, longs.data(), (int)longs.size());
            else if (format == 16)
                ok = clipGive(w.requestor, w.property, type, 16, shorts.data(), (int)shorts.size());
            else
                ok = clipGive(w.requestor, w.property, type, 8, chars.data(), (int)chars.size());
            if (ok && atoms && w.target == aTargets) {
                selTargets[w.sel].clear();
                for (long a : longs)
                    if (a && selTargets[w.sel].size() < 64)
                        selTargets[w.sel].push_back((Atom)a);
            }
        }
    }
    clipNotify(w.requestor, w.sel, w.target, ok ? w.property : None, w.time);
}

void clipNoContents(long long id)
{
    auto it = clipWaits.find(id);
    if (it == clipWaits.end())
        return;
    clipNotify(it->second.requestor, it->second.sel, it->second.target, None, it->second.time);
    clipWaits.erase(it);
}

void clipStartFetch();

// the server's fetch at the front is over: what it got, or nothing
void clipFinish(bool ok, Atom type, int format, const uint8_t *data, size_t bytes)
{
    if (clipFetches.empty())
        return;
    ClipFetch f = std::move(clipFetches.front());
    clipFetches.erase(clipFetches.begin());
    char *typeName = ok && type != None ? XGetAtomName(dpy, type) : nullptr;
    if (!typeName || (format != 8 && format != 16 && format != 32)) {
        XwBuf *b = conn.begin("clipboard-contents-none");
        xwPutInt(b, f.id);
        xwPutStr(b, selName[f.sel]);
        conn.send();
    } else {
        XwBuf *b = conn.begin("clipboard-contents");
        xwPutInt(b, f.id);
        xwPutStr(b, selName[f.sel]);
        xwPutStr(b, typeName);
        xwPutInt(b, format);
        if (format == 32) {
            const long *v = (const long *)data;
            size_t n = bytes / sizeof(long);
            bool atoms = type == XA_ATOM || type == aAtomPair;
            xwPutStr(b, atoms ? "atoms" : "integers");
            xwListOpen(b);
            for (size_t i = 0; i < n; i++) {
                if (atoms) {
                    char *an = v[i] ? XGetAtomName(dpy, (Atom)v[i]) : nullptr;
                    xwPutStr(b, an ? an : "");
                    if (an)
                        XFree(an);
                } else {
                    xwPutInt(b, (long long)(unsigned long)v[i] & 0xffffffffLL);
                }
            }
            xwClose(b);
        } else if (format == 16) {
            const unsigned short *v = (const unsigned short *)data;
            xwPutStr(b, "integers");
            xwListOpen(b);
            for (size_t i = 0; i < bytes / sizeof(short); i++)
                xwPutInt(b, v[i]);
            xwClose(b);
        } else {
            xwPutStr(b, "bytes");
            xwPutBytes(b, data, bytes);
        }
        xwPutInt(b, 0);
        conn.send();
    }
    if (typeName)
        XFree(typeName);
    clipStartFetch();
}

void clipStartFetch()
{
    while (!clipFetches.empty() && !clipFetches.front().started) {
        ClipFetch &f = clipFetches.front();
        Window owner = XGetSelectionOwner(dpy, selAtom[f.sel]);
        if (owner == None || owner == selWin) {
            clipFinish(false, None, 8, nullptr, 0);
            return;
        }
        f.started = true;
        f.deadline = nowMs() + CLIP_WAIT_MS;
        XDeleteProperty(dpy, selWin, aXvSel);
        XConvertSelection(dpy, selAtom[f.sel], f.target, aXvSel, selWin, CurrentTime);
    }
}

// clipboard-request: id, selection, target
void clipRequest(const XwValue *p)
{
    long long id = xwInt(xwItem(p, 1), 0);
    int sel = selByName(xwItem(p, 2));
    std::string target = str(xwItem(p, 3));
    if (sel < 0)
        return;
    if (!selWanted[sel] || target.empty() || target.size() > 200) {
        XwBuf *b = conn.begin("clipboard-contents-none");
        xwPutInt(b, id);
        xwPutStr(b, selName[sel]);
        conn.send();
        return;
    }
    ClipFetch f;
    f.id = id;
    f.sel = sel;
    f.target = XInternAtom(dpy, target.c_str(), False);
    clipFetches.push_back(std::move(f));
    clipStartFetch();
}

// read our property, deleting it; false if there is none
bool clipReadProp(Atom &type, int &format, std::vector<uint8_t> &out)
{
    unsigned char *data = nullptr;
    unsigned long n = 0, after = 0;
    out.clear();
    if (XGetWindowProperty(dpy, selWin, aXvSel, 0, (long)(CLIP_MAX / 4), True, AnyPropertyType, &type, &format, &n,
                           &after, &data) != Success || type == None) {
        if (data)
            XFree(data);
        return false;
    }
    size_t unit = format == 32 ? sizeof(long) : (size_t)format / 8;
    if (data && unit)
        out.assign(data, data + n * unit);
    XFree(data);
    return true;
}

// the owner here says the contents are on our window, or that there are none
void clipNotified(XSelectionEvent &ev)
{
    if (clipFetches.empty())
        return;
    ClipFetch &f = clipFetches.front();
    if (!f.started || f.incr || ev.selection != selAtom[f.sel] || ev.target != f.target)
        return;
    Atom type;
    int format;
    std::vector<uint8_t> data;
    if (ev.property == None || !clipReadProp(type, format, data)) {
        clipFinish(false, None, 8, nullptr, 0);
        return;
    }
    if (type == aIncr) {
        // in parts, each put there once we have taken the one before
        f.incr = true;
        f.deadline = nowMs() + CLIP_WAIT_MS;
        return;
    }
    clipFinish(true, type, format, data.data(), data.size());
}

void clipPropertyNotify(XPropertyEvent &ev)
{
    if (ev.atom != aXvSel || ev.state != PropertyNewValue || clipFetches.empty() || !clipFetches.front().incr)
        return;
    ClipFetch &f = clipFetches.front();
    Atom type;
    int format;
    std::vector<uint8_t> part;
    if (!clipReadProp(type, format, part))
        return;
    if (part.empty()) {
        std::vector<uint8_t> all = std::move(f.data);
        clipFinish(f.format != 0, f.type, f.format ? f.format : 8, all.data(), all.size());
        return;
    }
    if (f.data.size() + part.size() > CLIP_MAX || (f.format && f.format != format)) {
        clipFinish(false, None, 8, nullptr, 0);
        return;
    }
    f.type = type;
    f.format = format;
    f.data.insert(f.data.end(), part.begin(), part.end());
    f.deadline = nowMs() + CLIP_WAIT_MS;
}

void clipEvent(XEvent &ev)
{
    switch (ev.type) {
    case SelectionRequest:
        clipRequested(ev.xselectionrequest);
        break;
    case SelectionNotify:
        clipNotified(ev.xselection);
        break;
    case SelectionClear: {
        int sel = selIndex(ev.xselectionclear.selection);
        if (sel >= 0)
            selOurs[sel] = false;   // the new owner is seen by clipLookAtOwners
        break;
    }
    case PropertyNotify:
        clipPropertyNotify(ev.xproperty);
        break;
    }
}

// nobody waits for ever
void clipExpire()
{
    long long now = nowMs();
    for (auto it = clipWaits.begin(); it != clipWaits.end();) {
        if (now >= it->second.deadline) {
            clipNotify(it->second.requestor, it->second.sel, it->second.target, None, it->second.time);
            it = clipWaits.erase(it);
        } else {
            ++it;
        }
    }
    if (!clipFetches.empty() && clipFetches.front().started && now >= clipFetches.front().deadline)
        clipFinish(false, None, 8, nullptr, 0);
}

// the server's hello: does it do clipboards, which ones
void clipHello(const XwValue *caps)
{
    const XwValue *c = xwGet(caps, "clipboard");
    clipOn = clipboardWanted && c &&
             ((c->type == XW_DICT && c->first && xwBool(xwGet(c, "enabled"), 1)) ||
              (c->type != XW_DICT && xwBool(c, 0)));
    std::string direction = c && c->type == XW_DICT ? str(xwGet(c, "direction")) : "";
    if (direction == "disabled")
        clipOn = false;
    const XwValue *sels = c && c->type == XW_DICT ? xwGet(c, "selections") : nullptr;
    for (int i = 0; i < NSEL; i++) {
        selWanted[i] = clipOn && (!sels || sels->type != XW_LIST || xwListHas(sels, selName[i]));
        selOwner[i] = None;
    }
    // What programs here hold now is news for the server too, but not
    // before the tokens it sent with its hello are handled (see session()):
    // a selection held on both sides then goes to the server's owner,
    // rather than each side taking it for the other.
    clipAnnounce = true;
}

// the session is over: what we held for the server is gone with it
void clipEnd()
{
    for (auto &it : clipWaits)
        clipNotify(it.second.requestor, it.second.sel, it.second.target, None, it.second.time);
    clipWaits.clear();
    clipFetches.clear();
    for (int i = 0; i < NSEL; i++) {
        if (selOurs[i] && XGetSelectionOwner(dpy, selAtom[i]) == selWin)
            XSetSelectionOwner(dpy, selAtom[i], None, CurrentTime);
        selOurs[i] = false;
        selTargets[i].clear();
        selWanted[i] = false;
    }
    clipOn = false;
}

// clipboard packets; false if it is not one
bool clipPacket(const XwValue *p)
{
    const XwValue *type = xwItem(p, 0);
    if (xwIsStr(type, "clipboard-token")) {
        int sel = selByName(xwItem(p, 1));
        const XwValue *claim = xwItem(p, 8);
        if (sel >= 0 && clipOn && selWanted[sel] && (!claim || xwBool(claim, 1)))
            clipClaim(sel, xwItem(p, 2));
    } else if (xwIsStr(type, "clipboard-request")) {
        clipRequest(p);
    } else if (xwIsStr(type, "clipboard-contents")) {
        clipContents(p);
    } else if (xwIsStr(type, "clipboard-contents-none")) {
        clipNoContents(xwInt(xwItem(p, 1), 0));
    } else if (xwIsStr(type, "clipboard-enable-selections")) {
        for (int i = 0; i < NSEL; i++)
            selWanted[i] = clipOn && xwListHas(xwItem(p, 1), selName[i]);
    } else if (xwIsStr(type, "set-clipboard-enabled")) {
        clipOn = clipboardWanted && xwBool(xwItem(p, 1), 0);
        for (int i = 0; i < NSEL; i++)
            selWanted[i] = clipOn;
    } else if (xwIsStr(type, "clipboard-pending-requests")) {
        // a progress report: nothing to do
    } else {
        return false;
    }
    return true;
}

void sendHello()
{
    char host[256] = "";
    gethostname(host, sizeof(host) - 1);
    const char *user = getenv("USER");
    char uuid[40];
    snprintf(uuid, sizeof(uuid), "%08lx%08lx%08lx%08lx", (unsigned long)getpid(), (unsigned long)time(nullptr),
             (unsigned long)nowMs() & 0xffffffffUL, (unsigned long)random() & 0xffffffffUL);

    XwBuf *b = conn.begin("hello");
    xwDictOpen(b);
    xwKeyStr(b, "version", XV_PROTOCOL_VERSION);
    xwKeyStr(b, "client_type", "xpra-view");
    xwKeyStr(b, "uuid", uuid);
    xwKeyStr(b, "username", user ? user : "");
    xwKeyStr(b, "hostname", host);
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
#ifdef XV_BROTLI
    xwKeyBool(b, "brotli", 1);
#endif
    xwPutStr(b, "lz4");
    xwDictOpen(b);
    xwKeyBool(b, "", 1);
    xwClose(b);
    xwKeyBool(b, "windows", 1);
    xwKeyBool(b, "keyboard", 1);
    xwKeyBool(b, "bell", 1);
    xwKeyBool(b, "cursors", haveRender);
    xwPutStr(b, "cursor");
    xwDictOpen(b);
    xwPutStr(b, "encodings");
    xwListOpen(b);
    xwPutStr(b, "raw");
    xwPutStr(b, "png");
    xwClose(b);
    xwClose(b);
    if (clipboardWanted) {
        xwPutStr(b, "clipboard");
        xwDictOpen(b);
        xwKeyBool(b, "enabled", 1);
        xwKeyBool(b, "notifications", 0);
        xwKeyBool(b, "greedy", 0);
        xwPutStr(b, "selections");
        xwListOpen(b);
        for (const char *n : selName)
            xwPutStr(b, n);
        xwClose(b);
        xwPutStr(b, "preferred-targets");
        xwListOpen(b);
        for (const char *t : {"UTF8_STRING", "TEXT", "STRING", "text/plain;charset=utf-8", "text/plain"})
            xwPutStr(b, t);
        xwClose(b);
        xwClose(b);
    } else {
        xwKeyBool(b, "clipboard", 0);
    }
    xwKeyBool(b, "notifications", 0);
    xwKeyBool(b, "share", 0);
    // Only the applications chosen: a TightVNC server that knows its
    // applications then sends their list, and the windows of those chosen
    // (none until select-applications says which).  Not otherwise: the
    // same server then sends every window, as to any client.
    if (appModel.active)
        xwKeyBool(b, "tightvnc.apps", 1);
    // files taken here (chanfs, or by HTTP): a TightVNC relay's can be lent
    // to us (files.cc)
    if (files.available())
        xwKeyInt(b, "tightvnc.files", 1);
    // A stock server builds its side of the connection from what the hello
    // asks for: without these it takes no pings, and drops every pointer
    // packet without a word.
    xwKeyBool(b, "ping", 1);
    xwKeyBool(b, "ping-echo-sourceid", 1);
    xwKeyBool(b, "mouse", 1);
    xwPutStr(b, "pointer");
    xwDictOpen(b);
    xwKeyBool(b, "relative", 1);
    xwClose(b);
    // with --jpeg: a lossy picture is followed by an exact one once the
    // window has been still for this many milliseconds
    if (allowJpeg)
        xwKeyInt(b, "auto_refresh_delay", 150);
    xwKeyPair(b, "desktop_size", DisplayWidth(dpy, screenNum), DisplayHeight(dpy, screenNum));
    // how pictures may arrive: which layouts of raw pixels, compressed
    // with lz4, and jpeg decoded to four bytes a pixel
    xwPutStr(b, "encoding");
    xwDictOpen(b);
    xwKeyBool(b, "rgb_lz4", 1);
    xwPutStr(b, "rgb_formats");
    xwListOpen(b);
    for (const char *f : {"BGRX", "BGRA", "RGBX", "RGBA", "RGB", "BGR"})
        xwPutStr(b, f);
    xwClose(b);
    if (allowJpeg) {
        xwPutStr(b, "full_csc_modes");
        xwDictOpen(b);
        xwPutStr(b, "jpeg");
        xwListOpen(b);
        xwPutStr(b, "BGRX");
        xwPutStr(b, "BGRA");
        xwClose(b);
        xwClose(b);
    }
    xwPutStr(b, "window-icon");
    xwListOpen(b);
    xwPutStr(b, "png");
    xwClose(b);
    xwClose(b);
    xwPutStr(b, "encodings");
    xwListOpen(b);
    // Exact pictures only, unless told otherwise: a stock server that may
    // send jpeg does so at any quality it likes, and what it calls good
    // enough it never follows with the exact picture.
    for (int i = 0; pictureCodings[i]; i++)
        if (allowJpeg || strcmp(pictureCodings[i], "jpeg") != 0)
            xwPutStr(b, pictureCodings[i]);
    xwClose(b);
    xwPutStr(b, "encodings.rgb_formats");
    xwListOpen(b);
    for (const char *f : {"BGRX", "BGRA", "RGBX", "RGBA", "RGB", "BGR"})
        xwPutStr(b, f);
    xwClose(b);
    // A stock server sends only these; "pid" (the process, from X-Resource)
    // and "command" are what applications are made of and chosen by, and
    // "iconic" which of their windows are minimised (an application's main
    // window is one that is not, as --list has it).
    xwPutStr(b, "metadata.supported");
    xwListOpen(b);
    for (const char *m : {"title", "icon-title", "size-constraints", "class-instance", "transient-for",
                          "window-type", "override-redirect", "set-initial-position", "client-machine",
                          "pid", "command", "parent", "relative-position", "iconic"})
        xwPutStr(b, m);
    xwClose(b);
    xwClose(b);
    conn.send();
}

// select-applications: which of a TightVNC server's applications to send,
// whenever that is not what it was last told on this connection.  Never
// before its first list (it starts with none), and never to another
// server: a stock server closes the connection on a packet it does not know.
void sendSelection()
{
    if (!appModel.active || !serverApps || !listThisSession || !helloDone || !appModel.mustSend())
        return;
    std::vector<int> ids = appModel.selection();
    XwBuf *b = conn.begin("select-applications");
    xwListOpen(b);
    for (int id : ids)
        xwPutInt(b, id);
    xwClose(b);
    conn.send();
    appModel.sent(ids);
    if (verbose) {
        std::string s;
        for (int id : ids)
            s += (s.empty() ? "@" : " @") + std::to_string(id);
        say("select-applications: %s", s.empty() ? "none" : s.c_str());
    }
}

// applications: the list a TightVNC server sends, first after
// startup-complete and again whenever it changes
void handleApplications(const XwValue *list)
{
    if (!appModel.active || !serverApps)
        return;
    listThisSession = true;
    bool first = appModel.setList(appsFromServer(list));
    if (verbose)
        say("applications: %s", appModel.describe().c_str());
    if (first)
        for (const std::string &line : appModel.unmatched())
            say("%s", line.c_str());
    sendSelection();
}

// The server's hello: what it does about applications.  False for an
// --app pattern this server cannot use.
bool appsHello(const XwValue *caps, std::string &why)
{
    serverApps = xwInt(xwGet(caps, "tightvnc.apps"), 0) >= 1;
    tightServer = xwGet(caps, "tightvnc") != nullptr;
    vncSession = tightServer;
    sharingForced = xwBool(xwGet(caps, "sharing"), 0) && !xwBool(xwGet(caps, "sharing-toggle"), 0);
    if (!appModel.active)
        return true;
    std::string message;
    bool ok = appModel.startSession(serverApps, str(xwGet(caps, "tightvnc.instance")), message);
    if (!ok) {
        why = message;
        return false;
    }
    if (!message.empty())
        say("%s", message.c_str());
    if (verbose && serverApps)
        say("the server lists its applications (tightvnc.apps %lld): it sends the windows of those chosen only",
            xwInt(xwGet(caps, "tightvnc.apps"), 0));
    else if (verbose)
        say("the server does not list its applications (no tightvnc.apps): the windows of those not chosen "
            "are hidden here");
    return true;
}

// returns false when the session is over; why says so
bool handlePacket(const XwValue *p, std::string &why)
{
    const XwValue *type = xwItem(p, 0);
    if (showPackets)
        say("< %s (%d items)", str(type).c_str(), (int)p->n);

    if (xwIsStr(type, "draw")) {
        handleDraw(p);
    } else if (files.handle(p)) {
        // lent files: chanfs-open, chanfs, chanfs-close
    } else if (xwIsStr(type, "hello")) {
        const XwValue *caps = xwItem(p, 1);
        helloDone = true;
        upgradeUntil = 0;       // back after an upgrade: what ends from now on ends as usual
        serverVersion = str(xwGet(caps, "version"));
        relativePointer = xwBool(xwGet(caps, "pointer.relative"), 0);
        newPointerPackets = xwListHas(xwGet(caps, "packet-types"), "pointer-button");
        clipHello(caps);
        std::string mode = str(xwGet(caps, "server.mode"));
        std::string name = str(xwGet(caps, "session_name"));
        std::string tight = str(xwGet(caps, "tightvnc"));     // its release and build
        // a TightVNC that can load its Xpra relay again: the relay's own
        // release and build, and how many times it has been loaded
        const XwValue *load = xwGet(caps, "tightvnc.relay.load");
        if (load)
            tight += (tight.empty() ? "relay " : ", relay ") + str(xwGet(caps, "tightvnc.relay")) + " load " +
                     std::to_string(xwInt(load, 0));
        say("connected to %s%s%s (%s%sprotocol %s)", mode.empty() ? "a server" : mode.c_str(),
            name.empty() ? "" : " ", name.c_str(), tight.c_str(), tight.empty() ? "" : ", ",
            serverVersion.c_str());
        if (!appsHello(caps, why)) {
            usageExit = true;
            return false;
        }
    } else if (xwIsStr(type, "new-window") || xwIsStr(type, "window-create")) {
        handleNewWindow(p, false);
    } else if (xwIsStr(type, "new-override-redirect")) {
        handleNewWindow(p, true);
    } else if (xwIsStr(type, "lost-window") || xwIsStr(type, "window-destroy")) {
        forgetWin((int)xwInt(xwItem(p, 1), 0));
    } else if (xwIsStr(type, "window-metadata")) {
        int wid = (int)xwInt(xwItem(p, 1), 0);
        const XwValue *meta = xwItem(p, 2);
        auto r = recs.find(wid);
        if (r != recs.end()) {
            r->second.meta.merge(meta);
            r->second.info.read(meta);
            r->second.info.popup = r->second.info.popup || r->second.popup;
        }
        Win *w = findWin(wid);
        if (w)
            applyMetadata(*w, meta, false, 0, 0);
        if (r != recs.end() && choosingHere())
            applyChoice();
    } else if (xwIsStr(type, "startup-complete")) {
        // the windows there were when we came are all announced: the
        // applications made of them are the first list
        startupDone = true;
        if (choosingHere())
            applyChoice();
    } else if (xwIsStr(type, "applications")) {
        handleApplications(xwItem(p, 1));
    } else if (xwIsStr(type, "window-resized")) {
        handleMoveResize(p, false);
    } else if (xwIsStr(type, "window-move-resize") || xwIsStr(type, "configure-override-redirect")) {
        handleMoveResize(p, true);
    } else if (xwIsStr(type, "raise-window") || xwIsStr(type, "window-raise")) {
        Win *w = findWin((int)xwInt(xwItem(p, 1), 0));
        if (w)
            XRaiseWindow(dpy, w->xw);
    } else if (xwIsStr(type, "cursor")) {
        handleCursor(p);
    } else if (xwIsStr(type, "window-icon")) {
        handleIcon(p);
    } else if (xwIsStr(type, "bell")) {
        XBell(dpy, 0);
    } else if (xwIsStr(type, "ping")) {
        XwBuf *b = conn.begin("ping_echo");
        xwPutInt(b, xwInt(xwItem(p, 1), 0));
        xwPutInt(b, 0);
        xwPutInt(b, 0);
        xwPutInt(b, 0);
        xwPutInt(b, -1);
        conn.send();
    } else if (xwIsStr(type, "ping_echo")) {
        lastEcho = nowMs();
    } else if (clipPacket(p)) {
        // done
    } else if (xwIsStr(type, "disconnect")) {
        // The reason compared whole, as stock xpra compares it: only this
        // one is followed at once by a connection again.  Every other ends
        // the run, or after "a new client has connected" two viewers would
        // take the session from each other for ever.
        if (type->next && xwIsStr(type->next, "server upgrade")) {
            upgradeSeen = true;
            why = "the server's Xpra relay is being replaced (server upgrade)";
            return false;
        }
        why = "the server disconnected:";
        for (const XwValue *v = type->next; v; v = v->next)
            why += " " + str(v);
        return false;
    }
    // the rest (encodings, setting-change, events) needs no answer
    return true;
}

// ---------------------------------------------------------------------------
// from the X server

void handleKey(Win &w, XKeyEvent &ev)
{
    char text[32];
    KeySym sym = NoSymbol;
    int n = XLookupString(&ev, text, sizeof(text) - 1, &sym, nullptr);
    if (n < 0)
        n = 0;
    text[n] = '\0';
    if (sym == NoSymbol)
        return;
    const char *name = XKeysymToString(sym);
    flushMotion();
    sendFocus();
    XwBuf *b = conn.begin("key-action");
    xwPutInt(b, w.wid);
    xwPutStr(b, name ? name : "");
    xwPutBool(b, ev.type == KeyPress);
    putModifiers(b, ev.state);
    xwPutInt(b, (long long)sym);
    // what the key types, as UTF-8 (XLookupString gives Latin-1)
    std::string utf8;
    for (int i = 0; i < n; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c < 0x80) {
            utf8 += (char)c;
        } else {
            utf8 += (char)(0xc0 | (c >> 6));
            utf8 += (char)(0x80 | (c & 0x3f));
        }
    }
    xwPutStrN(b, utf8.data(), utf8.size());
    xwPutInt(b, ev.keycode);
    xwPutInt(b, XkbGroupForCoreState(ev.state));
    conn.send();
}

void handleConfigure(Win &w, XConfigureEvent &ev)
{
    if (ev.width != w.w || ev.height != w.h) {
        makeBacking(w, ev.width, ev.height);
        // the server is told of the new size with the place
        w.x = w.y = -100000;
    }
    tellGeometry(w);
}

// How the connection stands, for the chooser: its rows can be ticked once
// the session's first list of applications has come (from a TightVNC
// server, or made here of the windows a server announced at the start).
Chooser::State chooserState()
{
    if (helloDone && (serverApps ? listThisSession : startupDone))
        return Chooser::LIVE;
    return everConnected ? Chooser::RECONNECTING : Chooser::CONNECTING;
}

// What was ticked or unticked in the chooser is shown or hidden: here, or
// by the server once sendSelection() has told it.  (And with -v, the size
// it is drawn at, as it opens and when it is zoomed.)
void chooserChanged()
{
    std::string zoom = chooser.zoomed();
    if (verbose && !zoom.empty())
        say("chooser: %s", zoom.c_str());
    std::vector<std::string> keys = chooser.changes();
    if (keys.empty())
        return;
    if (verbose)
        for (const std::string &key : keys)
            say("chooser: %s %s", appLabel(key).c_str(), appModel.isChosen(key) ? "ticked" : "unticked");
    if (choosingHere())
        applyChoice();
}

void handleXEvent(XEvent &ev)
{
    if (ev.xany.window == selWin && selWin != None) {
        clipEvent(ev);
        return;
    }
    if (chooser.handle(ev, appModel)) {
        chooserChanged();
        return;
    }
    Win *w = findXid(ev.xany.window);
    if (!w)
        return;
    switch (ev.type) {
    case Expose:
        XCopyArea(dpy, w->backing, w->xw, gc, ev.xexpose.x, ev.xexpose.y, (unsigned)ev.xexpose.width,
                  (unsigned)ev.xexpose.height, ev.xexpose.x, ev.xexpose.y);
        break;
    case MapNotify:
        w->mapped = true;
        tellGeometry(*w);
        break;
    case UnmapNotify:
        w->mapped = false;
        if (w->told && !w->popup && helloDone) {
            // iconified, or on another desktop: the server need not send it
            XwBuf *b = conn.begin("unmap-window");
            xwPutInt(b, w->wid);
            xwPutBool(b, 1);
            conn.send();
            w->told = false;
        }
        break;
    case ConfigureNotify:
        handleConfigure(*w, ev.xconfigure);
        break;
    case ReparentNotify:
        // a window manager has taken it: where it is comes with ConfigureNotify
        break;
    case ClientMessage:
        if (ev.xclient.message_type == aWmProtocols && (Atom)ev.xclient.data.l[0] == aWmDeleteWindow &&
            helloDone) {
            XwBuf *b = conn.begin("close-window");
            xwPutInt(b, w->wid);
            conn.send();
        }
        break;
    case FocusIn:
        if (ev.xfocus.mode == NotifyGrab || ev.xfocus.mode == NotifyUngrab || w->popup)
            break;
        if (focusWid != w->wid) {
            focusWid = w->wid;
            focusDirty = true;
        }
        break;
    case FocusOut:
        if (ev.xfocus.mode == NotifyGrab || ev.xfocus.mode == NotifyUngrab || w->popup)
            break;
        if (focusWid == w->wid) {
            focusWid = 0;
            focusDirty = true;
        }
        break;
    case KeyPress:
    case KeyRelease: {
        // keys go to the window with the focus; in a popup that is its owner
        Win *target = w->popup && focusWid ? findWin(focusWid) : w;
        handleKey(target ? *target : *w, ev.xkey);
        break;
    }
    case ButtonPress:
    case ButtonRelease:
        sendFocus();
        sendButton(w->wid, (int)ev.xbutton.button, ev.type == ButtonPress, ev.xbutton.x, ev.xbutton.y,
                   ev.xbutton.x_root, ev.xbutton.y_root, ev.xbutton.state);
        break;
    case MotionNotify:
        motionPending = true;
        motionWid = w->wid;
        motionRx = ev.xmotion.x;
        motionRy = ev.xmotion.y;
        motionXr = ev.xmotion.x_root;
        motionYr = ev.xmotion.y_root;
        motionState = ev.xmotion.state;
        break;
    case EnterNotify:
        motionPending = true;
        motionWid = w->wid;
        motionRx = ev.xcrossing.x;
        motionRy = ev.xcrossing.y;
        motionXr = ev.xcrossing.x_root;
        motionYr = ev.xcrossing.y_root;
        motionState = ev.xcrossing.state;
        break;
    }
}

int onXError(Display *, XErrorEvent *ev)
{
    // a window of ours can be gone by the time a request about it arrives
    if (verbose) {
        char text[128];
        XGetErrorText(dpy, ev->error_code, text, sizeof(text));
        say("X error: %s (request %d)", text, ev->request_code);
    }
    return 0;
}

void onSignal(int)
{
    quitRequested = 1;
}

bool displayGone = false;       // the X connection was found closed

// Whether xpra-view is to end: a signal, the chooser closed, or the
// display gone.
bool ending()
{
    return quitRequested || chooser.closed() || displayGone;
}

// The X events that have come, while there is no session to look after:
// while a connection is being made, and between two.  So the chooser is
// drawn, and closing it ends xpra-view, whatever the connection is doing.
// False when it is time to end.
bool idleX()
{
    if (ending())
        return false;
    struct pollfd fd;
    fd.fd = ConnectionNumber(dpy);
    fd.events = POLLIN;
    fd.revents = 0;
    if (poll(&fd, 1, 0) > 0 && (fd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        displayGone = true;
        return false;
    }
    while (XPending(dpy)) {
        XEvent ev;
        XNextEvent(dpy, &ev);
        handleXEvent(ev);
    }
    chooser.update(appModel, chooserState(), vncSession);
    XFlush(dpy);
    return !ending();
}

// A wait of ms milliseconds between two connections, the X events looked
// after meanwhile; false when it is cut short because it is time to end.
bool idleWait(int ms)
{
    long long end = nowMs() + ms;
    for (;;) {
        if (!idleX())
            return false;
        long long left = end - nowMs();
        if (left <= 0)
            return true;
        if (!XPending(dpy)) {
            struct pollfd fd;
            fd.fd = ConnectionNumber(dpy);
            fd.events = POLLIN;
            fd.revents = 0;
            poll(&fd, 1, (int)std::min(left, 100LL));
        }
    }
}

// One connection, from hello to the end of it.  Returns 0 when the user
// ended it, 1 when the server did, 2 when the connection was lost, 3 when
// the server's hello showed a mistake on the command line, 4 when the
// server is being upgraded.
int session(std::string &why)
{
    helloDone = false;
    focusWid = 0;
    focusDirty = false;
    motionPending = false;
    serverApps = tightServer = listThisSession = startupDone = sharingForced = usageExit = false;
    upgradeSeen = false;
    lastPingSent = lastEcho = nowMs();
    clipEnd();
    sendHello();

    int xfd = ConnectionNumber(dpy);
    bool drained = true;        // no whole packet read and left for later
    // A write that fails does not end the session at once either: what has
    // been read is handled first, as at the end of the connection.  Through
    // ssh the far end can go as soon as the server's side ends (xpra _proxy
    // does), with "server upgrade" among the packets read and the answers
    // to the draws before it still to be written.  Nothing is written after
    // the failure; what is queued is dropped.
    std::string writeErr;
    long long writeFailedAt = 0;
    auto flushOut = [&] {
        std::string err;
        if (writeErr.empty() && !conn.flush(err)) {
            writeErr = err;
            writeFailedAt = nowMs();
        }
        if (!writeErr.empty())
            conn.discardOutput();
    };
    for (;;) {
        std::string err;
        // what was asked of either side goes out before waiting
        flushMotion();
        sendFocus();
        flushOut();
        XFlush(dpy);

        if (quitRequested || chooser.closed()) {
            XwBuf *b = conn.begin("disconnect");
            xwPutStr(b, "client exit");
            conn.send();
            flushOut();
            why = quitRequested ? "interrupted" : "the chooser was closed";
            return 0;
        }

        long long now = nowMs();
        if (helloDone && now - lastPingSent >= 5000) {
            XwBuf *b = conn.begin("ping");
            xwPutInt(b, now);
            conn.send();
            lastPingSent = now;
            flushOut();
        }
        if (now - lastEcho > 60000 && now - lastPingSent < 60000 && helloDone) {
            why = "no answer from the server for a minute";
            return 2;
        }

        {
            std::vector<struct pollfd> fds(2);
            fds[0].fd = xfd;
            fds[0].events = POLLIN;
            fds[1].fd = conn.readFd();
            fds[1].events = POLLIN | (conn.wantWrite() ? POLLOUT : 0);
            // and the sockets to chanfs of the files lent
            files.addPollFds(fds);
            // packets read and left by the last slice wake nothing, nor do
            // X events queued already: with any, only look at what else
            // there is, without waiting
            int rc = poll(fds.data(), fds.size(), !drained || XPending(dpy) ? 0 : clipOn ? 200 : 1000);
            if (rc < 0 && errno != EINTR) {
                why = std::string("poll: ") + strerror(errno);
                return 2;
            }
            if (rc > 0 && (fds[0].revents & (POLLERR | POLLHUP | POLLNVAL))) {
                why = "the X display is gone";
                return 0;
            }
            if (rc < 0)
                fds.resize(2);
            files.afterPoll(fds);
        }

        while (XPending(dpy)) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            handleXEvent(ev);
        }

        conn.readSome();
        // a slice of what has arrived, so that neither side starves the other
        long long until = nowMs() + 30;
        drained = false;
        for (;;) {
            bool bad = false;
            XwValue *p = conn.nextPacket(bad, err);
            if (bad) {
                why = err;
                return 2;
            }
            if (!p) {
                drained = true;
                break;
            }
            lastEcho = nowMs();          // anything from the server shows it is alive
            if (!handlePacket(p, why)) {
                if (upgradeSeen)
                    return 4;
                if (!usageExit)
                    return 1;
                XwBuf *b = conn.begin("disconnect");
                xwPutStr(b, "client exit");
                conn.send();
                flushOut();
                return 3;
            }
            if (nowMs() > until)
                break;
        }
        // The end of the connection counts once every whole packet read
        // before it has been handled: a server that is being upgraded sends
        // its last draws and then the disconnect packet that says so, and
        // closes.  After a failed write the end is waited for too, but 2 s
        // at most: nothing reaches the server any more.
        if (drained && (conn.peerClosed || (!writeErr.empty() && nowMs() - writeFailedAt > 2000))) {
            why = !writeErr.empty() ? writeErr
                : !conn.endErr.empty() ? conn.endErr
                : "the server closed the connection";
            return 2;
        }
        // a choice made in the chooser since the server was last told
        sendSelection();
        chooser.update(appModel, chooserState(), vncSession);

        // The owners here are looked at, but not while a clipboard-token
        // from the server waits among the packets read: it is news the look
        // could not have had, and taking the selection for it supersedes
        // an owner change here that the look has yet to see.  Looking first
        // would announce that change after all, the two tokens would cross,
        // and each side would hold the selection for the other, with
        // nothing to give when something is pasted.
        if (helloDone) {
            if (!conn.waiting("clipboard-token"))
                clipLookAtOwners();
            clipExpire();
        }
    }
}

void usage()
{
    fputs("usage: xpra-view [options] SERVER\n"
          "\n"
          "Shows the windows of an Xpra session on this display.  SERVER is one of\n"
          "  :N or N                        a session on this machine, by display number\n"
          "  ssh://[user@]host[:port]/N     a session on another, reached through ssh\n"
          "  tcp://host:port/               a TCP port\n"
          "  socket:///path                 a unix socket\n"
          "\n"
          "  --list                   print the session's applications and exit\n"
          "  --list-timeout=SECONDS   how long --list waits for the answer (default: 120\n"
          "                           through ssh, time to type a password, else 15)\n"
          "  --app=PATTERN            show only the windows of the applications PATTERN\n"
          "                           chooses (repeatable): @N (its number on TightVNC),\n"
          "                           pid:N or N, class:NAME, title:TEXT, cmd:TEXT, or a\n"
          "                           name (instance, class or program)\n"
          "  --choose                 a window with a check box for each application: the\n"
          "                           windows of those ticked are shown (at first those\n"
          "                           --app chooses); closing it ends xpra-view\n"
          "  --ssh=COMMAND            the ssh to run (default: ssh)\n"
          "  --remote-command=COMMAND what ssh runs at the far end to reach the session's\n"
          "                           socket; %d is the display (default: socat or nc on\n"
          "                           the socket, or else xpra _proxy :%d)\n"
          "  --jpeg                   let the server send lossy pictures (for slow links)\n"
          "  --show-desktop           show the session's desktop background window too\n"
          "  --no-clipboard           do not share the clipboard (CLIPBOARD, PRIMARY)\n"
          "  --no-files               take no files lent in the session (xpra-player)\n"
          "  --files-via=WAY          how a file lent is played: chanfs (mounted), http\n"
          "                           (served to the player on 127.0.0.1), or auto (the\n"
          "                           default: chanfs where there is one, else http)\n"
          "  --files-dir=DIR          where chanfs mounts files lent in the session\n"
          "                           (default: $XDG_RUNTIME_DIR/xpra-view/files)\n"
          "  --player=COMMAND         what plays a file lent (default: $XPRA_VIEW_PLAYER,\n"
          "                           else vlc, mpv or mplayer)\n"
          "  --no-reconnect           exit when the connection is lost or the server is\n"
          "                           upgraded\n"
          "  -v, --verbose            say what is going on\n"
          "  --packets                name every packet received\n"
          "  --version\n",
          stderr);
}

} // namespace

int main(int argc, char **argv)
{
    std::string target, sshCommand, remoteCommand;
    // files lent in the session (files.cc)
    std::string filesDir, playerCommand, filesVia = "auto";
    bool noFiles = false;
    bool reconnect = true, listOnly = false;
    int listWait = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-v" || a == "--verbose")
            verbose = true;
        else if (a == "--list")
            listOnly = true;
        else if (a.compare(0, 15, "--list-timeout=") == 0) {
            std::string n = a.substr(15);
            if (n.empty() || n.size() > 5 || n.find_first_not_of("0123456789") != std::string::npos ||
                (listWait = atoi(n.c_str())) < 1 || listWait > 86400) {
                fprintf(stderr, "xpra-view: --list-timeout takes a number of seconds, 1 to 86400\n");
                return 2;
            }
        }
        else if (a == "--choose")
            chooseWanted = true;
        else if (a == "--packets")
            showPackets = true;
        else if (a == "--no-reconnect")
            reconnect = false;
        else if (a == "--jpeg")
            allowJpeg = true;
        else if (a == "--show-desktop")
            showDesktop = true;
        else if (a == "--no-clipboard")
            clipboardWanted = false;
        else if (a == "--no-files")
            noFiles = true;
        else if (a == "--files-via=chanfs" || a == "--files-via=http" || a == "--files-via=auto")
            filesVia = a.substr(12);
        else if (a.compare(0, 12, "--files-dir=") == 0 && a.size() > 12)
            filesDir = a.substr(12);
        else if (a.compare(0, 9, "--player=") == 0)
            playerCommand = a.substr(9);
        else if (a.compare(0, 6, "--ssh=") == 0)
            sshCommand = a.substr(6);
        else if (a.compare(0, 17, "--remote-command=") == 0)
            remoteCommand = a.substr(17);
        else if (a.compare(0, 6, "--app=") == 0) {
            Pattern p;
            std::string err;
            if (!p.parse(a.substr(6), err)) {
                fprintf(stderr, "xpra-view: %s\n", err.c_str());
                return 2;
            }
            appModel.patterns.push_back(p);
        } else if (a == "--app") {
            fprintf(stderr, "xpra-view: --app takes its pattern after an equals sign: --app=PATTERN\n");
            return 2;
        } else if (a == "--version") {
#ifdef XV_BROTLI
            puts("xpra-view " XV_VERSION " (build " XV_BUILD "; xpra protocol " XV_PROTOCOL_VERSION "; brotli)");
#else
            puts("xpra-view " XV_VERSION " (build " XV_BUILD "; xpra protocol " XV_PROTOCOL_VERSION
                 "; no brotli: large pastes from stock servers fail)");
#endif
            return 0;
        } else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] == '-' && a.size() > 1 && (a[1] < '0' || a[1] > '9')) {
            fprintf(stderr, "xpra-view: unknown option %s\n", a.c_str());
            usage();
            return 2;
        } else if (target.empty())
            target = a;
        else {
            usage();
            return 2;
        }
    }
    if (target.empty()) {
        usage();
        return 2;
    }
    if (listWait && !listOnly) {
        fprintf(stderr, "xpra-view: --list-timeout is for --list\n");
        return 2;
    }
    if (listOnly) {
        // like --version: no display is opened
        if (!appModel.patterns.empty() || chooseWanted) {
            fprintf(stderr, "xpra-view: --list lists every application: it takes no --app or --choose\n");
            return 2;
        }
        return listApplications(target, sshCommand, remoteCommand, listWait);
    }
    // Before the first connection: the hello asks for a TightVNC server's
    // applications only when they are to be chosen among.
    appModel.active = !appModel.patterns.empty() || chooseWanted;
    // where chanfs and a player are: files lent in the session are taken
    files.configure(noFiles, filesDir, playerCommand, verbose, filesVia);

    dpy = XOpenDisplay(nullptr);
    if (!dpy) {
        say("cannot open the X display %s", XDisplayName(nullptr));
        return 1;
    }
    screenNum = DefaultScreen(dpy);
    root = RootWindow(dpy, screenNum);
    visual = DefaultVisual(dpy, screenNum);
    depth = DefaultDepth(dpy, screenNum);
    XPixmapFormatValues *formats;
    int nformats = 0, bpp = 0;
    formats = XListPixmapFormats(dpy, &nformats);
    for (int i = 0; formats && i < nformats; i++)
        if (formats[i].depth == depth)
            bpp = formats[i].bits_per_pixel;
    if (formats)
        XFree(formats);
    if (visual->c_class != TrueColor || (depth != 24 && depth != 32) || bpp != 32 ||
        visual->red_mask != 0xff0000 || visual->green_mask != 0xff00 || visual->blue_mask != 0xff) {
        say("this display's default visual is not 24 bit true colour (red, green, blue in that order): "
            "not supported");
        return 1;
    }
    gc = XCreateGC(dpy, root, 0, nullptr);
    XSetGraphicsExposures(dpy, gc, False);
    int ev, er;
    haveRender = XRenderQueryExtension(dpy, &ev, &er) && XRenderFindStandardFormat(dpy, PictStandardARGB32);
    // a held key comes as presses without releases in between
    Bool detectable = False;
    XkbSetDetectableAutoRepeat(dpy, True, &detectable);
    XSetErrorHandler(onXError);

    aWmProtocols = XInternAtom(dpy, "WM_PROTOCOLS", False);
    aWmDeleteWindow = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    aNetWmName = XInternAtom(dpy, "_NET_WM_NAME", False);
    aNetWmIconName = XInternAtom(dpy, "_NET_WM_ICON_NAME", False);
    aUtf8String = XInternAtom(dpy, "UTF8_STRING", False);
    aNetWmWindowType = XInternAtom(dpy, "_NET_WM_WINDOW_TYPE", False);
    aNetWmPid = XInternAtom(dpy, "_NET_WM_PID", False);
    aNetWmIcon = XInternAtom(dpy, "_NET_WM_ICON", False);
    aWmClientMachine = XInternAtom(dpy, "WM_CLIENT_MACHINE", False);
    clipSetup();
    if (chooseWanted) {
        // there from the start: closing it while the first connection is
        // being made ends xpra-view as well
        std::string err;
        if (!chooser.open(dpy, target, showDesktop, err)) {
            say("%s", err.c_str());
            return 1;
        }
        chooserChanged();               // (its size, for -v)
        chooser.update(appModel, Chooser::CONNECTING, false);
        XFlush(dpy);
    }
    // a TCP connection that takes its time does not stop the X events
    conn.waitFd = ConnectionNumber(dpy);
    conn.whileWaiting = idleX;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = onSignal;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);
    srandom((unsigned)(time(nullptr) ^ getpid()));

    // For the test suite only (tests/run-tests, "upgrade_fake_expiry"): a
    // shorter minute after "server upgrade", so that a test can see it end
    // without waiting for it.  It can only be shortened.
    if (const char *test = getenv("XPRA_VIEW_TEST_UPGRADE_MS")) {
        long ms = atol(test);
        if (ms > 0 && ms < upgradeWindow) {
            upgradeWindow = ms;
            say("XPRA_VIEW_TEST_UPGRADE_MS: connections that end before their hello are tried again for %ld ms "
                "after an upgrade", ms);
        }
    }

    for (;;) {
        std::string err;
        if (!conn.open(target, sshCommand, remoteCommand, err)) {
            // given up because it is time to end: a signal, the chooser closed
            if (ending())
                return 0;
            say("%s", err.c_str());
            if (!everConnected || !reconnect)
                return 1;
        } else {
            std::string why;
            int rc = session(why);
            bool was = helloDone;
            everConnected = everConnected || was;
            helloDone = false;          // nothing is sent until the next hello
            destroyAll();
            clipEnd();
            files.endSession();
            XFlush(dpy);
            conn.close();
            if (rc == 0)
                return 0;
            if (rc == 3) {
                say("%s", why.c_str());
                return 2;
            }
            if (rc == 4) {
                // The server is back at once, its applications with their
                // numbers: the same hello again has the choice sent again
                // (see AppModel::startSession), and the windows are made
                // anew.  For a minute a connection that ends before its
                // hello is tried again: through ssh one is made whether or
                // not the far end finds the session's socket.
                say("%s", why.c_str());
                if (!reconnect)
                    return 1;
                upgradeUntil = nowMs() + upgradeWindow;
                say("reconnecting");
                if (!idleWait(100))
                    return 0;
                continue;
            }
            if (was)
                say("%s", why.c_str());
            else
                say("no answer from an Xpra server at %s (%s)", target.c_str(), why.c_str());
            if (rc == 1 || !reconnect || (!was && nowMs() >= upgradeUntil))
                return 1;
        }
        // lost, not ended: try again until it works or we are told to stop
        // (the chooser, greyed, is drawn meanwhile and can be closed)
        say("trying again in 2 seconds");
        if (!idleWait(2000))
            return 0;
    }
}
