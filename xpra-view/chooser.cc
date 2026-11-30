// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view --choose: a window with a row for each application of the
// session, and a check box in each row.  What is ticked is shown; the rest
// of xpra-view sees to that, as it does for --app.  Plain Xlib: one font, a
// few colours, and a child window for each row, named after the
// application's selector (what --app= takes for it), so that a test can find
// a row and click it.
//
// The window has a line saying how things stand, the rows (which scroll
// once there are more than two thirds of the screen can hold), and a line
// saying what closing the window does.  Up, Down, Home, End, Page Up and
// Page Down move among the rows, Space ticks or unticks; no key closes it.

#include "xv.h"

#include <string.h>
#include <unistd.h>
#include <algorithm>

#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>

namespace {

// All of Unicode's first plane; failing that "fixed", which has ASCII and
// draws whatever else as question marks.
const char *const WIDE_FONT = "-misc-fixed-medium-r-semicondensed--13-120-75-75-c-60-iso10646-1";
const char *const FOOTER = "closing this window ends the relay; the programs keep running";
const size_t MAX_ROWS = 1000;           // the rest are left out, which the top line says
const int MARGIN = 8;                   // around what is drawn
const int BOX = 11;                     // the side of a check box
// the most the columns take, in characters
const size_t MOST_SEL = 16, MOST_CLASS = 20, MOST_TITLE = 48;

// The program a command runs: the base name of its first word.
std::string program(const std::string &command)
{
    std::string first = command.substr(0, command.find(' '));
    size_t slash = first.rfind('/');
    return slash == std::string::npos ? first : first.substr(slash + 1);
}

// For WM_NAME, which is Latin-1: ASCII as it is, any other character a
// question mark.
std::string latin(const std::string &s)
{
    std::string out;
    for (unsigned char c : s)
        if (c < 0x80)
            out += (char)c;
        else if ((c & 0xc0) != 0x80)
            out += '?';
    return out;
}

} // namespace

struct Chooser::Impl {
    struct Row {
        std::string key;                // the application's
        Window xw = None;
        int y = 0, w = 0;               // where its window is in the list, and how wide
        std::string name;               // the window's: the selector
        std::string sel, cls, title, note;      // what it shows, fit to print
        bool ticked = false;
        bool drawn = false;             // as it is now; if not, the end of update() draws it
    };

    Display *dpy = nullptr;
    Window top = None, view = None, list = None;
    XFontStruct *font = nullptr;
    bool wide = false;                  // a font of two bytes a character
    GC gc = nullptr;
    unsigned long black = 0, white = 0, grey = 0, band = 0, line = 0, highlight = 0;
    Atom aWmProtocols = None, aWmDeleteWindow = None;
    std::string target;
    bool showDesktop = false;
    bool gone = false;                  // destroyed, by someone else
    bool isClosed = false;

    int ascent = 0, descent = 0, charW = 1;
    int rowH = 0, headH = 0, footH = 0;
    int width = 0, height = 0;          // of the window, as last configured
    int maxW = 0, maxH = 0;
    int askedW = 0, askedH = 0;         // what it was last asked to be
    bool asking = false;                // and that has not been seen to happen yet
    bool fitting = true;                // sized to what it shows, until someone sizes it by hand

    std::vector<Row> rows;
    size_t leftOut = 0;                 // applications beyond MAX_ROWS
    size_t wSel = 0, wClass = 0, wTitle = 0, wNote = 0;     // the columns, in characters
    int scroll = 0;                     // how far the rows are moved up
    std::string cursor;                 // the key of the row the keys act on ("" before there is one)
    std::string pressed;                // the key of the row button 1 went down on

    long generation = -1;               // the model's, when last shown
    State state = CONNECTING;
    bool started = false;               // update() has been called
    bool vnc = false;
    std::string status;
    std::vector<std::string> changed;

    unsigned long colour(int r, int g, int b, unsigned long fallback)
    {
        XColor c;
        memset(&c, 0, sizeof(c));
        c.red = (unsigned short)(r * 257);
        c.green = (unsigned short)(g * 257);
        c.blue = (unsigned short)(b * 257);
        c.flags = DoRed | DoGreen | DoBlue;
        if (!XAllocColor(dpy, DefaultColormap(dpy, DefaultScreen(dpy)), &c))
            return fallback;
        return c.pixel;
    }

    // whether the font draws this character
    bool has(unsigned cp) const
    {
        unsigned b1 = cp >> 8, b2 = cp & 0xff;
        if (b1 < font->min_byte1 || b1 > font->max_byte1 || b2 < font->min_char_or_byte2 ||
            b2 > font->max_char_or_byte2)
            return false;
        if (!font->per_char)
            return true;            // all alike: all there
        unsigned cols = font->max_char_or_byte2 - font->min_char_or_byte2 + 1;
        const XCharStruct &m = font->per_char[(b1 - font->min_byte1) * cols + (b2 - font->min_char_or_byte2)];
        return m.width || m.lbearing || m.rbearing || m.ascent || m.descent;
    }

    // Text, UTF-8 as printable() leaves it, in the font's characters: what
    // the font lacks, and what lies beyond the first plane, as '?'.
    std::vector<XChar2b> wideChars(const std::string &s) const
    {
        std::vector<XChar2b> out;
        for (size_t i = 0; i < s.size();) {
            unsigned char c = (unsigned char)s[i];
            size_t n = c < 0x80                ? 1
                       : c >= 0xc0 && c < 0xe0 ? 2
                       : c >= 0xe0 && c < 0xf0 ? 3
                       : c >= 0xf0 && c < 0xf8 ? 4
                                               : 0;
            unsigned cp = n == 1 ? c : n == 2 ? c & 0x1f : n == 3 ? c & 0x0f : c & 0x07;
            bool ok = n > 0 && i + n <= s.size();
            for (size_t k = 1; ok && k < n; k++) {
                unsigned char d = (unsigned char)s[i + k];
                ok = (d & 0xc0) == 0x80;
                cp = cp << 6 | (d & 0x3f);
            }
            i += ok ? n : 1;
            if (!ok || cp > 0xffff || !has(cp))
                cp = '?';
            XChar2b ch;
            ch.byte1 = (unsigned char)(cp >> 8);
            ch.byte2 = (unsigned char)(cp & 0xff);
            out.push_back(ch);
        }
        return out;
    }

    // the same for a font of one byte a character: ASCII
    std::string narrowChars(const std::string &s) const
    {
        std::string out;
        for (unsigned char c : s)
            if (c < 0x80)
                out += has(c) ? (char)c : '?';
            else if ((c & 0xc0) != 0x80)
                out += '?';
        return out;
    }

    void text(Window w, int x, int y, const std::string &s, unsigned long fg)
    {
        if (s.empty())
            return;
        XSetForeground(dpy, gc, fg);
        if (wide) {
            std::vector<XChar2b> cs = wideChars(s);
            XDrawString16(dpy, w, gc, x, y, cs.data(), (int)cs.size());
        } else {
            std::string cs = narrowChars(s);
            XDrawString(dpy, w, gc, x, y, cs.data(), (int)cs.size());
        }
    }

    int pixels(const std::string &s) const
    {
        if (wide) {
            std::vector<XChar2b> cs = wideChars(s);
            return XTextWidth16(font, cs.data(), (int)cs.size());
        }
        std::string cs = narrowChars(s);
        return XTextWidth(font, cs.data(), (int)cs.size());
    }

    int viewHeight() const { return std::max(1, height - headH - footH); }

    int rowOf(Window w) const
    {
        for (size_t i = 0; i < rows.size(); i++)
            if (rows[i].xw == w)
                return (int)i;
        return -1;
    }

    int indexOf(const std::string &key) const
    {
        for (size_t i = 0; key.size() && i < rows.size(); i++)
            if (rows[i].key == key)
                return (int)i;
        return -1;
    }

    std::string note(const App &a) const
    {
        bool desktopOnly = !a.types.empty();
        for (const std::string &t : a.types)
            desktopOnly = desktopOnly && t == "DESKTOP";
        if (desktopOnly && !showDesktop)
            return "(desktop background: needs --show-desktop)";
        if (a.windows == 0 && a.hidden > 0)
            return vnc ? "(minimised in the VNC desktop)" : "(minimised in the session)";
        if (a.windows == 0)
            return "(no window now)";
        std::string s = std::to_string(a.windows) + (a.windows == 1 ? " window" : " windows");
        if (a.hidden > 0)
            s += ", " + std::to_string(a.hidden) + " minimised";
        return s;
    }

    std::string statusLine(const AppModel &model) const
    {
        if (state == CONNECTING)
            return "connecting to " + printable(target) + "...";
        if (state == RECONNECTING)
            return "reconnecting...";
        size_t n = model.apps.size();
        if (!n)
            return "no applications in the session yet";
        std::string s = std::to_string(n) + (n == 1 ? " application" : " applications") +
                        ": the windows of those ticked are shown";
        if (leftOut)
            s += " (" + std::to_string(leftOut) + " not listed here)";
        return s;
    }

    Window makeRow(int y)
    {
        XSetWindowAttributes attrs;
        attrs.background_pixel = white;
        attrs.event_mask = ExposureMask | ButtonPressMask | ButtonReleaseMask;
        Window w = XCreateWindow(dpy, list, 0, y, (unsigned)std::max(1, width), (unsigned)rowH, 0, CopyFromParent,
                                 InputOutput, CopyFromParent, CWBackPixel | CWEventMask, &attrs);
        XMapWindow(dpy, w);
        return w;
    }

    void drawRow(int i)
    {
        Row &r = rows[i];
        unsigned long fg = state == LIVE ? black : grey;
        XSetWindowBackground(dpy, r.xw, !cursor.empty() && r.key == cursor ? highlight : white);
        XClearWindow(dpy, r.xw);
        int by = (rowH - BOX) / 2;
        XSetForeground(dpy, gc, fg);
        XDrawRectangle(dpy, r.xw, gc, MARGIN, by, BOX - 1, BOX - 1);
        if (r.ticked) {
            XPoint mark[3] = {{(short)(MARGIN + 2), (short)(by + 5)}, {(short)(MARGIN + 4), (short)(by + 8)},
                              {(short)(MARGIN + 8), (short)(by + 2)}};
            XSetLineAttributes(dpy, gc, 2, LineSolid, CapButt, JoinMiter);
            XDrawLines(dpy, r.xw, gc, mark, 3, CoordModeOrigin);
            XSetLineAttributes(dpy, gc, 0, LineSolid, CapButt, JoinMiter);
        }
        int x = MARGIN + BOX + 8, y = (rowH - ascent - descent) / 2 + ascent;
        if (wSel) {
            text(r.xw, x, y, shorten(r.sel, wSel), grey);
            x += (int)(wSel + 2) * charW;
        }
        text(r.xw, x, y, shorten(r.cls, wClass), fg);
        x += (int)(wClass + 2) * charW;
        text(r.xw, x, y, shorten(r.title, wTitle), fg);
        x += (int)(wTitle + 2) * charW;
        text(r.xw, x, y, r.note, grey);
        r.drawn = true;
    }

    // the line above the rows and the one below
    void drawFrame()
    {
        XSetForeground(dpy, gc, band);
        XFillRectangle(dpy, top, gc, 0, 0, (unsigned)std::max(1, width), (unsigned)headH);
        XFillRectangle(dpy, top, gc, 0, height - footH, (unsigned)std::max(1, width), (unsigned)footH);
        XSetForeground(dpy, gc, line);
        XDrawLine(dpy, top, gc, 0, headH - 1, width, headH - 1);
        XDrawLine(dpy, top, gc, 0, height - footH, width, height - footH);
        int base = (headH - ascent - descent) / 2 + ascent;
        text(top, MARGIN, base, status, state == LIVE ? black : grey);
        text(top, MARGIN, height - footH + base, FOOTER, grey);
    }

    // The rows where they go, in the window as large as it is now.
    void layout()
    {
        int vh = viewHeight(), lh = std::max(1, (int)rows.size() * rowH);
        XMoveResizeWindow(dpy, view, 0, headH, (unsigned)std::max(1, width), (unsigned)vh);
        scroll = std::max(0, std::min(scroll, lh - vh));
        XMoveResizeWindow(dpy, list, 0, -scroll, (unsigned)std::max(1, width), (unsigned)lh);
        for (size_t i = 0; i < rows.size(); i++) {
            Row &r = rows[i];
            int y = (int)i * rowH;
            if (r.y != y || r.w != width)
                XMoveResizeWindow(dpy, r.xw, 0, y, (unsigned)std::max(1, width), (unsigned)rowH);
            r.y = y;
            r.w = width;
        }
    }

    // As large as what it shows, up to two thirds of the screen high; it
    // grows wider, never narrower.  Not once it has been sized by hand.
    void fit()
    {
        if (!fitting)
            return;
        int cols = (int)((wSel ? wSel + 2 : 0) + wClass + 2 + wTitle + 2 + wNote);
        int w = std::max({MARGIN + BOX + 8 + cols * charW + MARGIN, 2 * MARGIN + pixels(FOOTER),
                          2 * MARGIN + pixels(status), width});
        w = std::min(w, maxW);
        int h = std::min(headH + std::max(1, (int)rows.size()) * rowH + footH, maxH);
        if ((w == askedW && h == askedH) || (w == width && h == height && !asking))
            return;
        askedW = w;
        askedH = h;
        asking = true;
        XResizeWindow(dpy, top, (unsigned)w, (unsigned)h);
    }

    void configured(int w, int h)
    {
        if (asking && w == askedW && h == askedH)
            asking = false;
        else if (!asking && (w != width || h != height))
            fitting = false;            // someone sized it: it stays so
        if (w == width && h == height)
            return;
        width = w;
        height = h;
        layout();                       // (and the whole window is exposed)
    }

    void scrollTo(int px)
    {
        px = std::max(0, std::min(px, (int)rows.size() * rowH - viewHeight()));
        if (px == scroll)
            return;
        scroll = px;
        XMoveWindow(dpy, list, 0, -scroll);
    }

    void showRow(int i)
    {
        if (i * rowH < scroll)
            scrollTo(i * rowH);
        else if ((i + 1) * rowH > scroll + viewHeight())
            scrollTo((i + 1) * rowH - viewHeight());
    }

    void setCursor(int i, bool show = true)
    {
        if (rows.empty())
            return;
        i = std::max(0, std::min(i, (int)rows.size() - 1));
        int was = indexOf(cursor);
        cursor = rows[i].key;
        if (was >= 0 && was != i)
            drawRow(was);
        drawRow(i);
        if (show)
            showRow(i);
    }

    void toggle(int i, AppModel &model)
    {
        if (state != LIVE || i < 0 || i >= (int)rows.size())
            return;             // grey: what it shows may be out of date
        Row &r = rows[i];
        bool on = !model.isChosen(r.key);
        model.setChosen(r.key, on);
        changed.push_back(r.key);
        r.ticked = on;
        drawRow(i);
    }

    void key(XKeyEvent &ev, AppModel &model)
    {
        int n = (int)rows.size(), cur = indexOf(cursor);
        int page = std::max(1, viewHeight() / rowH - 1);
        if (!n)
            return;
        switch (XLookupKeysym(&ev, 0)) {
        case XK_Up:
        case XK_KP_Up:
            setCursor(cur < 0 ? 0 : cur - 1);
            break;
        case XK_Down:
        case XK_KP_Down:
            setCursor(cur < 0 ? 0 : cur + 1);
            break;
        case XK_Home:
        case XK_KP_Home:
            setCursor(0);
            break;
        case XK_End:
        case XK_KP_End:
            setCursor(n - 1);
            break;
        case XK_Page_Up:
        case XK_KP_Page_Up:
            scrollTo(scroll - page * rowH);
            if (cur >= 0)
                setCursor(cur - page);
            break;
        case XK_Page_Down:
        case XK_KP_Page_Down:
            scrollTo(scroll + page * rowH);
            if (cur >= 0)
                setCursor(cur + page);
            break;
        case XK_space:
        case XK_KP_Space:
            if (cur < 0)
                setCursor(0);
            else
                toggle(cur, model);
            break;
        }
    }

    // The rows again, for the model as it is now: a row's window stays as
    // long as its application does, and is drawn again only if what it
    // shows has changed.
    void rebuild(const AppModel &model)
    {
        std::map<std::string, Row> old;
        for (const Row &r : rows)
            old.emplace(r.key, r);
        std::vector<Row> fresh;
        for (const App &a : model.apps) {
            if (fresh.size() >= MAX_ROWS)
                break;
            Row r;
            auto it = old.find(a.key);
            if (it != old.end()) {
                r = it->second;
                old.erase(it);
            } else {
                r.key = a.key;
                r.y = (int)fresh.size() * rowH;
                r.w = width;
                r.xw = makeRow(r.y);
            }
            Row was = r;
            r.sel = printable(a.selector);
            r.cls = printable(!a.cls.empty() ? a.cls : !program(a.command).empty() ? program(a.command)
                                                   : !a.instance.empty() ? a.instance : "?");
            r.title = printable(a.title);
            r.note = note(a);
            r.ticked = model.isChosen(a.key);
            std::string name = latin(printable(a.selector.empty() ? a.key : a.selector));
            if (name != r.name) {
                r.name = name;
                XStoreName(dpy, r.xw, name.c_str());
            }
            if (r.sel != was.sel || r.cls != was.cls || r.title != was.title || r.note != was.note ||
                r.ticked != was.ticked)
                r.drawn = false;
            fresh.push_back(r);
        }
        leftOut = model.apps.size() - fresh.size();
        for (auto &it : old)
            XDestroyWindow(dpy, it.second.xw);
        rows.swap(fresh);

        size_t s = 0, c = 0, t = 0, n = 0;
        for (const Row &r : rows) {
            s = std::max(s, textWidth(r.sel));
            c = std::max(c, textWidth(r.cls));
            t = std::max(t, textWidth(r.title));
            n = std::max(n, textWidth(r.note));
        }
        s = std::min(s, MOST_SEL);
        c = std::min(c, MOST_CLASS);
        t = std::min(t, MOST_TITLE);
        if (s != wSel || c != wClass || t != wTitle || n != wNote) {
            wSel = s;
            wClass = c;
            wTitle = t;
            wNote = n;
            for (Row &r : rows)
                r.drawn = false;
        }
        if (indexOf(cursor) < 0)
            cursor.clear();
        if (indexOf(pressed) < 0)
            pressed.clear();
        layout();
        fit();
    }
};

Chooser::Chooser() : impl(new Impl) {}

// Nothing is asked of the display here: this runs as the program ends, and
// the X server takes the windows away with the connection.
Chooser::~Chooser()
{
    delete impl;
}

bool Chooser::open(Display *dpy, const std::string &target, bool showDesktop, std::string &err)
{
    Impl &c = *impl;
    XFontStruct *font = XLoadQueryFont(dpy, WIDE_FONT);
    if (!font)
        font = XLoadQueryFont(dpy, "fixed");
    if (!font) {
        err = std::string("--choose: no font to draw with, neither ") + WIDE_FONT +
              " nor \"fixed\" (Debian has them in xfonts-base)";
        return false;
    }
    c.dpy = dpy;
    c.font = font;
    c.wide = font->max_byte1 > 0;
    c.target = target;
    c.showDesktop = showDesktop;
    int screen = DefaultScreen(dpy);
    Window root = RootWindow(dpy, screen);
    c.black = BlackPixel(dpy, screen);
    c.white = WhitePixel(dpy, screen);
    c.grey = c.colour(0x70, 0x70, 0x70, c.black);
    c.band = c.colour(0xee, 0xee, 0xee, c.white);
    c.line = c.colour(0xc0, 0xc0, 0xc0, c.black);
    c.highlight = c.colour(0xd6, 0xe4, 0xff, c.white);
    c.aWmProtocols = XInternAtom(dpy, "WM_PROTOCOLS", False);
    c.aWmDeleteWindow = XInternAtom(dpy, "WM_DELETE_WINDOW", False);

    c.ascent = font->ascent;
    c.descent = font->descent;
    c.charW = std::max(1, (int)font->max_bounds.width);
    c.rowH = c.ascent + c.descent + 8;
    c.headH = c.footH = c.ascent + c.descent + 12;
    c.maxW = std::max(320, DisplayWidth(dpy, screen) * 9 / 10);
    c.maxH = std::max(c.headH + c.rowH + c.footH, DisplayHeight(dpy, screen) * 2 / 3);
    c.width = std::min(c.maxW, std::max(320, 2 * MARGIN + c.pixels(FOOTER)));
    c.height = c.headH + c.rowH + c.footH;
    c.askedW = c.width;
    c.askedH = c.height;

    XSetWindowAttributes attrs;
    attrs.background_pixel = c.white;
    attrs.border_pixel = 0;
    attrs.event_mask = ExposureMask | KeyPressMask | ButtonPressMask | ButtonReleaseMask | StructureNotifyMask;
    c.top = XCreateWindow(dpy, root, 0, 0, (unsigned)c.width, (unsigned)c.height, 0, CopyFromParent, InputOutput,
                          CopyFromParent, CWBackPixel | CWBorderPixel | CWEventMask, &attrs);
    // what happens in these two (a click between rows, the wheel) goes to
    // the window above
    XSetWindowAttributes plain;
    plain.background_pixel = c.white;
    c.view = XCreateWindow(dpy, c.top, 0, c.headH, (unsigned)c.width, (unsigned)c.viewHeight(), 0, CopyFromParent,
                           InputOutput, CopyFromParent, CWBackPixel, &plain);
    c.list = XCreateWindow(dpy, c.view, 0, 0, (unsigned)c.width, 1, 0, CopyFromParent, InputOutput, CopyFromParent,
                           CWBackPixel, &plain);
    XMapWindow(dpy, c.list);
    XMapWindow(dpy, c.view);
    c.gc = XCreateGC(dpy, c.top, 0, nullptr);
    XSetFont(dpy, c.gc, font->fid);

    std::string title = "xpra-view: applications of " + target;
    XStoreName(dpy, c.top, latin(title).c_str());
    std::string utf8 = printable(title);
    XChangeProperty(dpy, c.top, XInternAtom(dpy, "_NET_WM_NAME", False), XInternAtom(dpy, "UTF8_STRING", False), 8,
                    PropModeReplace, (const unsigned char *)utf8.data(), (int)utf8.size());
    XClassHint hint;
    hint.res_name = (char *)"xpra-view";
    hint.res_class = (char *)"XpraView";
    XSetClassHint(dpy, c.top, &hint);
    Atom protocols[] = {c.aWmDeleteWindow};
    XSetWMProtocols(dpy, c.top, protocols, 1);
    XWMHints wm;
    wm.flags = InputHint;
    wm.input = True;
    XSetWMHints(dpy, c.top, &wm);
    XSizeHints size;
    memset(&size, 0, sizeof(size));
    size.flags = PMinSize;
    size.min_width = 200;
    size.min_height = c.headH + c.rowH + c.footH;
    XSetWMNormalHints(dpy, c.top, &size);
    unsigned long pid = (unsigned long)getpid();
    XChangeProperty(dpy, c.top, XInternAtom(dpy, "_NET_WM_PID", False), XA_CARDINAL, 32, PropModeReplace,
                    (unsigned char *)&pid, 1);
    char host[256] = "";
    gethostname(host, sizeof(host) - 1);
    XChangeProperty(dpy, c.top, XInternAtom(dpy, "WM_CLIENT_MACHINE", False), XA_STRING, 8, PropModeReplace,
                    (unsigned char *)host, (int)strlen(host));
    XMapWindow(dpy, c.top);
    return true;
}

bool Chooser::isOpen() const
{
    return impl->dpy && !impl->gone;
}

bool Chooser::closed() const
{
    return impl->isClosed;
}

std::vector<std::string> Chooser::changes()
{
    std::vector<std::string> keys;
    keys.swap(impl->changed);
    return keys;
}

bool Chooser::handle(XEvent &ev, AppModel &model)
{
    Impl &c = *impl;
    Window w = ev.xany.window;
    if (!c.dpy || c.gone || w == None)
        return false;
    int row = c.rowOf(w);
    if (w != c.top && w != c.view && w != c.list && row < 0)
        return false;
    switch (ev.type) {
    case Expose:
        if (ev.xexpose.count == 0 && w == c.top)
            c.drawFrame();
        else if (ev.xexpose.count == 0 && row >= 0)
            c.drawRow(row);
        break;
    case ConfigureNotify:
        if (w == c.top)
            c.configured(ev.xconfigure.width, ev.xconfigure.height);
        break;
    case DestroyNotify:
        if (ev.xdestroywindow.window == c.top)
            c.gone = c.isClosed = true;
        break;
    case ClientMessage:
        if (w == c.top && ev.xclient.message_type == c.aWmProtocols &&
            (Atom)ev.xclient.data.l[0] == c.aWmDeleteWindow)
            c.isClosed = true;
        break;
    case ButtonPress:
        if (ev.xbutton.button == Button4) {
            c.scrollTo(c.scroll - 3 * c.rowH);
        } else if (ev.xbutton.button == Button5) {
            c.scrollTo(c.scroll + 3 * c.rowH);
        } else if (ev.xbutton.button == Button1 && row >= 0) {
            // the row stays where it is under the pointer until the button is let go
            c.pressed = c.rows[row].key;
            c.setCursor(row, false);
        }
        break;
    case ButtonRelease:
        // ticked when let go where it was pressed
        if (ev.xbutton.button == Button1 && row >= 0 && c.rows[row].key == c.pressed && ev.xbutton.x >= 0 &&
            ev.xbutton.y >= 0 && ev.xbutton.x < c.width && ev.xbutton.y < c.rowH)
            c.toggle(row, model);
        if (ev.xbutton.button == Button1)
            c.pressed.clear();
        break;
    case KeyPress:
        c.key(ev.xkey, model);
        break;
    }
    return true;
}

void Chooser::update(const AppModel &model, State state, bool vnc)
{
    Impl &c = *impl;
    if (!c.dpy || c.gone)
        return;
    bool restyle = !c.started || state != c.state || vnc != c.vnc;
    if (!restyle && model.generation == c.generation)
        return;
    c.started = true;
    c.state = state;
    c.vnc = vnc;
    c.generation = model.generation;
    if (restyle)
        for (Impl::Row &r : c.rows)
            r.drawn = false;
    c.rebuild(model);
    std::string status = c.statusLine(model);
    if (restyle || status != c.status) {
        c.status = status;
        c.fit();
        c.drawFrame();
    }
    for (size_t i = 0; i < c.rows.size(); i++)
        if (!c.rows[i].drawn)
            c.drawRow((int)i);
}
