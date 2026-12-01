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
// saying what closing the window does, with two buttons at its right ("zoom
// out" and "zoom in", their windows' names) that draw it all smaller and
// larger, its size between them, each grey when there is no size further
// that way.  Up, Down, Home, End, Page Up and Page Down move among the rows,
// Space ticks or unticks; + and - (with Ctrl or without, on the keypad
// too: the characters typed, whatever the layout) and Ctrl with the wheel
// do what the buttons do, and 0 (Ctrl or not) makes it 100% again; no key
// closes it.
//
// 100% is a font of 13 pixels on a desktop of 96 dots an inch, and larger
// on one that says it draws its text larger (Xft.dpi, which GTK, Qt and Tk
// follow: 192 on a desktop set to twice the size).  The fonts are the misc
// fixed ones, Unicode's first plane: at a size the X server has as it is (a
// bitmap) if it has one there, else as the server scales one to it.  The
// size last chosen is kept, in percent, in $XDG_CONFIG_HOME/xpra-view/chooser
// (~/.config/xpra-view/chooser), for the next chooser of the same user.

#include "xv.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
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
const int WIDE_PIXELS = 13;             // its size: 100% on a desktop of 96 dots an inch
// The sizes it can be drawn at, in percent: zooming in or out goes to the
// next whose font draws larger (or smaller) than now.
const int ZOOMS[] = {50, 67, 75, 80, 90, 100, 110, 125, 150, 175, 200, 250, 300};
const int NZOOMS = (int)(sizeof(ZOOMS) / sizeof(ZOOMS[0]));
const int MIN_PIXELS = 6, MAX_PIXELS = 100;     // a font's size, whatever the percentage
const char *const FOOTER = "closing this window ends the relay; the programs keep running";
const char *const WIDEST_ZOOM = "300%";        // the room the size between the buttons has
const size_t MAX_ROWS = 1000;           // the rest are left out, which the top line says
// What is drawn around the text, for a font of WIDE_PIXELS: it grows and
// shrinks with the font.
const int MARGIN = 8;                   // around what is drawn
const int BOX = 11;                     // the side of a check box
const int GAP = 8;                      // after a check box, and beside the zoom buttons
const int ROW_PAD = 8;                  // a row is as high as its text and this
const int BAND_PAD = 12;                // and the top line and the bottom one so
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

// The desktop's Xft.dpi, 0 if it says none (or one past belief).
double desktopDpi(Display *dpy)
{
    const char *v = XGetDefault(dpy, "Xft", "dpi");
    if (!v)
        return 0;
    char *end = nullptr;
    double dpi = strtod(v, &end);
    return end != v && dpi >= 48 && dpi <= 960 ? dpi : 0;
}

// The misc fixed fonts of Unicode's first plane that the X server has as
// they are (bitmaps), by size in pixels, each with the name to ask for it
// by: the semicondensed one (WIDE_FONT's width) where there is one, else
// the first normal one.  Not the scalable ones, whose sizes are 0, nor what
// the server lists as made from them, whose average widths are.
std::map<int, std::string> nativeFonts(Display *dpy)
{
    std::map<int, std::string> found;
    std::map<int, bool> semi;
    int n = 0;
    char **names = XListFonts(dpy, "-misc-fixed-medium-r-*--*-*-*-*-c-*-iso10646-1", 2000, &n);
    for (int i = 0; names && i < n; i++) {
        // "", foundry, family, weight, slant, set width, style, pixels,
        // points, x and y resolutions, spacing, average width, registry,
        // encoding
        std::vector<std::string> f;
        std::string name = names[i];
        for (size_t at = 0;;) {
            size_t dash = name.find('-', at);
            f.push_back(name.substr(at, dash == std::string::npos ? std::string::npos : dash - at));
            if (dash == std::string::npos)
                break;
            at = dash + 1;
        }
        if (f.size() != 15)
            continue;
        int px = atoi(f[7].c_str()), avg = atoi(f[12].c_str());
        bool isSemi = !strcasecmp(f[5].c_str(), "semicondensed");
        if (px <= 0 || avg <= 0 || (!isSemi && strcasecmp(f[5].c_str(), "normal")))
            continue;
        if (!found.count(px) || (isSemi && !semi[px])) {
            found[px] = name;
            semi[px] = isSemi;
        }
    }
    if (names)
        XFreeFontNames(names);
    return found;
}

// Where the size last chosen is kept: $XDG_CONFIG_HOME/xpra-view/chooser,
// else ~/.config/xpra-view/chooser; "" where there is no home to keep it in.
std::string zoomPath()
{
    const char *config = getenv("XDG_CONFIG_HOME");
    if (config && config[0] == '/')
        return std::string(config) + "/xpra-view/chooser";
    const char *home = getenv("HOME");
    if (home && home[0] == '/')
        return std::string(home) + "/.config/xpra-view/chooser";
    return "";
}

// What is kept there: its line "zoom=PERCENT", 0 if it has none.
int readZoom(const std::string &path)
{
    FILE *f = path.empty() ? nullptr : fopen(path.c_str(), "r");
    if (!f)
        return 0;
    int zoom = 0;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        int z = 0;
        char end = 0;
        if (sscanf(line, "zoom=%d%c", &z, &end) >= 1 && z > 0 && (end == 0 || end == '\n'))
            zoom = z;
    }
    fclose(f);
    return zoom;
}

// Keep a size there: written beside it, then put in its place whole.  Not
// if it cannot be (a home that cannot be written to, say): it is only kept
// for the next time.
void writeZoom(const std::string &path, int zoom)
{
    if (path.empty())
        return;
    // the directories it goes in, those missing made (what is there stays)
    std::string dir = path.substr(0, path.rfind('/'));
    for (size_t at = dir.find('/', 1); at != std::string::npos; at = dir.find('/', at + 1))
        mkdir(dir.substr(0, at).c_str(), 0700);
    if (mkdir(dir.c_str(), 0700) && errno != EEXIST)
        return;
    std::string tmp = path + "." + std::to_string(getpid());
    FILE *f = fopen(tmp.c_str(), "w");
    if (!f)
        return;
    bool ok = fprintf(f, "zoom=%d\n", zoom) > 0;
    ok = fclose(f) == 0 && ok;
    if (!ok || rename(tmp.c_str(), path.c_str()))
        unlink(tmp.c_str());
}

// The size of ZOOMS nearest to a percentage.
int nearestZoom(int percent)
{
    int best = ZOOMS[0];
    for (int z : ZOOMS)
        if (abs(z - percent) < abs(best - percent))
            best = z;
    return best;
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
    Window zoomOut = None, zoomIn = None;       // the buttons
    XFontStruct *font = nullptr;
    bool wide = false;                  // a font of two bytes a character
    GC gc = nullptr;
    unsigned long black = 0, white = 0, grey = 0, band = 0, line = 0, highlight = 0;
    Atom aWmProtocols = None, aWmDeleteWindow = None;
    std::string target;
    bool showDesktop = false;
    bool gone = false;                  // destroyed, by someone else
    bool isClosed = false;

    // its size
    double dpi = 0;                     // the desktop's Xft.dpi, 0 if it says none
    double scale = 1;                   // and what 100% is, in WIDE_PIXELS: dpi / 96
    int zoom = 100;                     // the size, of ZOOMS
    int px = WIDE_PIXELS;               // the font's size, in pixels, as asked for
    std::map<int, std::string> native;  // the fonts the server has as they are (nativeFonts)
    std::string zoomFile;               // where the size is kept (zoomPath)
    std::string zoomNote;               // what zoomed() says next
    bool canIn = false, canOut = false; // whether there is a size each way (nextZoom), as the buttons show
    XFontStruct *cover = nullptr;       // WIDE_FONT: the characters of a font the server scales (has())

    int ascent = 0, descent = 0, charW = 1;
    int margin = MARGIN, box = BOX, gap = GAP;  // what is drawn around the text, for this font
    int button = 0, zoomW = 0;          // a zoom button's side; the room for the size between them
    int rowH = 0, headH = 0, footH = 0;
    int width = 0, height = 0;          // of the window, as last configured
    int maxW = 0, maxH = 0;
    // the sizes it has asked to be and has not been seen to be yet, the
    // oldest first (zooming quickly asks for several in a row)
    std::vector<std::pair<int, int>> asked;
    bool fitting = true;                // sized to what it shows, until someone sizes it by hand

    std::vector<Row> rows;
    size_t leftOut = 0;                 // applications beyond MAX_ROWS
    size_t wSel = 0, wClass = 0, wTitle = 0, wNote = 0;     // the columns, in characters
    int scroll = 0;                     // how far the rows are moved up
    std::string cursor;                 // the key of the row the keys act on ("" before there is one)
    std::string pressed;                // the key of the row button 1 went down on
    Window pressedButton = None;        // the zoom button it went down on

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

    // Whether the font draws this character.  A size the server scales
    // comes with no table of its characters (and would draw what it lacks
    // as a box): then as WIDE_FONT, a bitmap of the kind the sizes the
    // server scales are made from, draws it.
    bool has(unsigned cp) const
    {
        const XFontStruct *f = font->per_char || !cover ? font : cover;
        unsigned b1 = cp >> 8, b2 = cp & 0xff;
        if (b1 < f->min_byte1 || b1 > f->max_byte1 || b2 < f->min_char_or_byte2 || b2 > f->max_char_or_byte2)
            return false;
        if (!f->per_char)
            return true;            // all alike: all there
        unsigned cols = f->max_char_or_byte2 - f->min_char_or_byte2 + 1;
        const XCharStruct &m = f->per_char[(b1 - f->min_byte1) * cols + (b2 - f->min_char_or_byte2)];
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

    // --- its size

    // the font's size at a percentage
    int pixelsAt(int percent) const
    {
        long p = lround(WIDE_PIXELS * scale * percent / 100.0);
        return (int)std::max((long)MIN_PIXELS, std::min((long)MAX_PIXELS, p));
    }

    // The font for a size in pixels: WIDE_FONT at its own; else the one the
    // server has as it is at that size; else one it scales to it, as it
    // would from a font that has every size; else the one it has nearest
    // to it.  nullptr if there is none of those.
    XFontStruct *fontFor(int size) const
    {
        if (size == WIDE_PIXELS)
            if (XFontStruct *f = XLoadQueryFont(dpy, WIDE_FONT))
                return f;
        auto it = native.find(size);
        if (it != native.end())
            if (XFontStruct *f = XLoadQueryFont(dpy, it->second.c_str()))
                return f;
        for (const char *width : {"semicondensed", "normal"}) {
            std::string pattern = std::string("-misc-fixed-medium-r-") + width + "--" + std::to_string(size) +
                                  "-*-*-*-c-*-iso10646-1";
            if (XFontStruct *f = XLoadQueryFont(dpy, pattern.c_str()))
                return f;
        }
        const std::string *nearest = nullptr;
        int by = 0;
        for (const auto &n : native)
            if (!nearest || abs(n.first - size) < by) {
                nearest = &n.second;
                by = abs(n.first - size);
            }
        return nearest ? XLoadQueryFont(dpy, nearest->c_str()) : nullptr;
    }

    // The font's name as the server has it (its FONT property), "" if it
    // does not say.
    std::string fontName() const
    {
        unsigned long atom = 0;
        if (!font || !XGetFontProperty(font, XA_FONT, &atom) || !atom)
            return "";
        char *name = XGetAtomName(dpy, (Atom)atom);
        std::string s = name ? name : "";
        if (name)
            XFree(name);
        return s;
    }

    // What zoomed() says of the size now.
    void noteZoom(bool first)
    {
        zoomNote = "zoom " + std::to_string(zoom) + "%: " + std::to_string(px) + " pixels";
        if (font->ascent + font->descent != px)     // (the nearest size a server that scales nothing has)
            zoomNote += ", a font " + std::to_string(font->ascent + font->descent) + " high";
        if (first && dpi > 0)
            zoomNote += ", Xft.dpi " + std::to_string((int)lround(dpi));
        std::string name = fontName();
        if (!name.empty())
            zoomNote += ", " + name;
    }

    // Draw with font f (the one drawn with until now goes), and what is
    // drawn around the text in proportion, as at WIDE_PIXELS.
    void setFont(XFontStruct *f)
    {
        if (font && font != f)
            XFreeFont(dpy, font);
        font = f;
        wide = f->max_byte1 > 0;
        ascent = f->ascent;
        descent = f->descent;
        charW = std::max(1, (int)f->max_bounds.width);
        double k = (ascent + descent) / (double)WIDE_PIXELS;
        margin = std::max(3, (int)lround(MARGIN * k));
        box = std::max(7, (int)lround(BOX * k));
        gap = std::max(3, (int)lround(GAP * k));
        rowH = ascent + descent + std::max(3, (int)lround(ROW_PAD * k));
        headH = footH = ascent + descent + std::max(4, (int)lround(BAND_PAD * k));
        button = std::max(7, footH - std::max(4, (int)lround(6 * k)));
        if (gc)
            XSetFont(dpy, gc, f->fid);
        zoomW = pixels(WIDEST_ZOOM);
    }

    // where its index in ZOOMS is
    int zoomIndex() const
    {
        for (int i = 0; i < NZOOMS; i++)
            if (ZOOMS[i] == zoom)
                return i;
        return 0;
    }

    // The next size of ZOOMS, larger (dir 1) or smaller (-1), whose font
    // draws larger text and no narrower, or smaller and no wider: a size
    // the server does not have can come out as one it has, or as wider
    // than the next (a normal width beside semicondensed).  Its index, and
    // its font in *f if f is given (else the font is let go); -1 if there
    // is none.
    int nextZoom(int dir, XFontStruct **f) const
    {
        int h0 = font->ascent + font->descent, w0 = font->max_bounds.width;
        for (int i = zoomIndex() + dir; i >= 0 && i < NZOOMS; i += dir) {
            int size = pixelsAt(ZOOMS[i]);
            if (size == px)
                continue;
            XFontStruct *g = fontFor(size);
            if (!g)
                continue;
            int h = g->ascent + g->descent, w = g->max_bounds.width;
            if (dir > 0 ? h > h0 && w >= w0 : h < h0 && w <= w0) {
                if (f)
                    *f = g;
                else
                    XFreeFont(dpy, g);
                return i;
            }
            XFreeFont(dpy, g);
        }
        return -1;
    }

    // whether there is a size each way, for the buttons: asked once for
    // each size, not at each drawing
    void recheck()
    {
        canIn = nextZoom(1, nullptr) >= 0;
        canOut = nextZoom(-1, nullptr) >= 0;
    }

    bool canZoom(int dir) const { return dir > 0 ? canIn : canOut; }

    // one step larger (dir 1) or smaller (-1), if there is one
    void zoomBy(int dir)
    {
        XFontStruct *f = nullptr;
        int i = nextZoom(dir, &f);
        if (i >= 0)
            rezoom(ZOOMS[i], pixelsAt(ZOOMS[i]), f);
    }

    // 100% again
    void zoomHome()
    {
        if (zoom == 100)
            return;
        int size = pixelsAt(100);
        if (XFontStruct *f = fontFor(size))
            rezoom(100, size, f);
    }

    // Draw it all at a new size, with font f: as large as what it shows
    // (narrower too) unless sized by hand, the same row at the top of the
    // part that shows rows, and the cursor's row in it.  The size is kept
    // for the next time.
    void rezoom(int percent, int size, XFontStruct *f)
    {
        int oldRowH = rowH;
        setFont(f);
        zoom = percent;
        px = size;
        recheck();
        noteZoom(false);
        writeZoom(zoomFile, zoom);
        sizeHints();
        maxH = std::max(headH + rowH + footH, DisplayHeight(dpy, DefaultScreen(dpy)) * 2 / 3);
        scroll = oldRowH > 0 ? scroll / oldRowH * rowH : 0;
        for (Row &r : rows)
            r.y = -1;           // (so that layout() gives each its new height)
        generation = -1;        // (and the next update() lists as many as fit at this height)
        layout();
        int cur = indexOf(cursor);
        if (cur >= 0)
            showRow(cur);
        fit(true);
        // what is drawn now is drawn again: each window is cleared, so that
        // its new size, or the old one, is exposed, and drawn
        XClearArea(dpy, top, 0, 0, 0, 0, True);
        for (Row &r : rows)
            XClearArea(dpy, r.xw, 0, 0, 0, 0, True);
        XClearArea(dpy, zoomOut, 0, 0, 0, 0, True);
        XClearArea(dpy, zoomIn, 0, 0, 0, 0, True);
    }

    // what the window manager is told: no smaller than a row and the lines
    // above and below it, nor narrower than the zoom buttons
    void sizeHints()
    {
        XSizeHints hints;
        memset(&hints, 0, sizeof(hints));
        hints.flags = PMinSize;
        hints.min_width = std::max(200, 2 * margin + buttonsWidth());
        hints.min_height = headH + rowH + footH;
        XSetWMNormalHints(dpy, top, &hints);
    }

    // where the buttons go across: at the right of the bottom line, the one
    // that makes it smaller, then the size, then the one that makes it larger
    void buttonsAt(int &xOut, int &xIn) const
    {
        xIn = std::max(0, width - margin - button);
        xOut = std::max(0, xIn - gap - zoomW - gap - button);
    }

    void placeButtons()
    {
        int y = height - footH + (footH - button) / 2, xOut, xIn;
        buttonsAt(xOut, xIn);
        XMoveResizeWindow(dpy, zoomOut, xOut, y, (unsigned)button, (unsigned)button);
        XMoveResizeWindow(dpy, zoomIn, xIn, y, (unsigned)button, (unsigned)button);
    }

    // a button: a square with a minus in it, or a plus; grey at its end
    void drawButton(Window w)
    {
        bool in = w == zoomIn;
        XClearWindow(dpy, w);
        XSetForeground(dpy, gc, line);
        XDrawRectangle(dpy, w, gc, 0, 0, (unsigned)(button - 1), (unsigned)(button - 1));
        XSetForeground(dpy, gc, canZoom(in ? 1 : -1) ? black : grey);
        int t = std::max(1, (int)lround(button / 10.0));       // the strokes: how thick
        int len = std::max(3, button * 5 / 9);                 // and how long
        if ((button - t) % 2)
            t++;            // (so that the strokes are in the middle)
        if ((button - len) % 2)
            len++;
        int at = (button - len) / 2, mid = (button - t) / 2;
        XFillRectangle(dpy, w, gc, at, mid, (unsigned)len, (unsigned)t);
        if (in)
            XFillRectangle(dpy, w, gc, mid, at, (unsigned)t, (unsigned)len);
    }

    // --- the rest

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
        int by = (rowH - box) / 2;
        XSetForeground(dpy, gc, fg);
        XDrawRectangle(dpy, r.xw, gc, margin, by, (unsigned)(box - 1), (unsigned)(box - 1));
        if (r.ticked) {
            // the mark, as in a box of 11 pixels: (2,5) (4,8) (8,2)
            auto at = [&](int x, int y) {
                XPoint p;
                p.x = (short)(margin + lround(x * box / (double)BOX));
                p.y = (short)(by + lround(y * box / (double)BOX));
                return p;
            };
            XPoint mark[3] = {at(2, 5), at(4, 8), at(8, 2)};
            XSetLineAttributes(dpy, gc, std::max(2, (int)lround(2.0 * box / BOX)), LineSolid, CapButt, JoinMiter);
            XDrawLines(dpy, r.xw, gc, mark, 3, CoordModeOrigin);
            XSetLineAttributes(dpy, gc, 0, LineSolid, CapButt, JoinMiter);
        }
        int x = margin + box + gap, y = (rowH - ascent - descent) / 2 + ascent;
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

    // the line above the rows and the one below, with the size between the
    // zoom buttons
    void drawFrame()
    {
        XSetForeground(dpy, gc, band);
        XFillRectangle(dpy, top, gc, 0, 0, (unsigned)std::max(1, width), (unsigned)headH);
        XFillRectangle(dpy, top, gc, 0, height - footH, (unsigned)std::max(1, width), (unsigned)footH);
        XSetForeground(dpy, gc, line);
        XDrawLine(dpy, top, gc, 0, headH - 1, width, headH - 1);
        XDrawLine(dpy, top, gc, 0, height - footH, width, height - footH);
        int base = (headH - ascent - descent) / 2 + ascent, xOut, xIn;
        text(top, margin, base, status, state == LIVE ? black : grey);
        // the bottom line as far as the buttons leave room for (all of it,
        // at the width it is fitted to), in characters: the font's are all
        // as wide
        buttonsAt(xOut, xIn);
        size_t room = (size_t)(std::max(0, xOut - gap - margin) / charW);
        text(top, margin, height - footH + base, shorten(FOOTER, room), grey);
        std::string size = std::to_string(zoom) + "%";
        text(top, xOut + button + gap + (zoomW - pixels(size)) / 2, height - footH + base, size, grey);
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
        placeButtons();
    }

    // the room the zoom buttons and the size between them take
    int buttonsWidth() const { return gap + button + gap + zoomW + gap + button; }

    // As large as what it shows, up to two thirds of the screen high; it
    // grows wider, never narrower than it is, or is about to be (but for a
    // new size: narrower).  Not once it has been sized by hand.
    void fit(bool narrower = false)
    {
        if (!fitting)
            return;
        int cols = (int)((wSel ? wSel + 2 : 0) + wClass + 2 + wTitle + 2 + wNote);
        int now = asked.empty() ? width : asked.back().first;
        int w = std::max({margin + box + gap + cols * charW + margin, 2 * margin + pixels(FOOTER) + buttonsWidth(),
                          2 * margin + pixels(status), narrower ? 0 : now});
        w = std::min(w, maxW);
        int h = std::min(headH + std::max(1, (int)rows.size()) * rowH + footH, maxH);
        std::pair<int, int> size(w, h);
        if (asked.empty() ? w == width && h == height : size == asked.back())
            return;
        if (asked.size() >= 16)
            asked.erase(asked.begin());     // (asked of a window manager that never gave it)
        asked.push_back(size);
        XResizeWindow(dpy, top, (unsigned)w, (unsigned)h);
    }

    // The window is now w by h: a size it asked for (that request, and any
    // made before it, have been answered), or one it was given.
    void configured(int w, int h)
    {
        auto it = std::find(asked.begin(), asked.end(), std::make_pair(w, h));
        if (it != asked.end())
            asked.erase(asked.begin(), it + 1);
        else if (asked.empty() && (w != width || h != height))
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
        // The size, with rows or without: by the character the key types,
        // with Shift and the layout (+ is = shifted on some keyboards, 0 is
        // shifted on others), Ctrl or not.
        KeySym typed = NoSymbol;
        char buf[8];
        XLookupString(&ev, buf, (int)sizeof(buf), &typed, nullptr);
        switch (typed) {
        case XK_plus:
        case XK_equal:
        case XK_KP_Add:
            zoomBy(1);
            return;
        case XK_minus:
        case XK_KP_Subtract:
            zoomBy(-1);
            return;
        case XK_0:
        case XK_KP_0:
            zoomHome();
            return;
        }
        // the rows: by the key, whatever it types
        KeySym sym = XLookupKeysym(&ev, 0);
        int n = (int)rows.size(), cur = indexOf(cursor);
        int page = std::max(1, viewHeight() / rowH - 1);
        if (!n)
            return;
        switch (sym) {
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
        // no more than X's 16-bit coordinates can place, at this size
        size_t most = std::min(MAX_ROWS, (size_t)(32767 / std::max(1, rowH)));
        for (const App &a : model.apps) {
            if (fresh.size() >= most)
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
    c.dpy = dpy;
    // its size: the one kept from the last time, where it can be drawn,
    // else 100%
    c.dpi = desktopDpi(dpy);
    c.scale = c.dpi > 0 ? c.dpi / 96 : 1;
    c.native = nativeFonts(dpy);
    c.zoomFile = zoomPath();
    int kept = readZoom(c.zoomFile);
    c.zoom = kept ? nearestZoom(kept) : 100;
    c.px = c.pixelsAt(c.zoom);
    XFontStruct *font = c.fontFor(c.px);
    if (!font && c.zoom != 100) {
        c.zoom = 100;
        c.px = c.pixelsAt(100);
        font = c.fontFor(c.px);
    }
    if (!font) {
        font = XLoadQueryFont(dpy, WIDE_FONT);
        if (!font)
            font = XLoadQueryFont(dpy, "fixed");
        c.zoom = 100;
        c.px = WIDE_PIXELS;
    }
    if (!font) {
        c.dpy = nullptr;
        err = std::string("--choose: no font to draw with, neither ") + WIDE_FONT +
              " nor \"fixed\" (Debian has them in xfonts-base)";
        return false;
    }
    c.cover = XLoadQueryFont(dpy, WIDE_FONT);
    c.setFont(font);
    c.recheck();
    c.noteZoom(true);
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

    c.maxW = std::max(320, DisplayWidth(dpy, screen) * 9 / 10);
    c.maxH = std::max(c.headH + c.rowH + c.footH, DisplayHeight(dpy, screen) * 2 / 3);
    c.width = std::min(c.maxW, std::max(320, 2 * c.margin + c.pixels(FOOTER) + c.buttonsWidth()));
    c.height = c.headH + c.rowH + c.footH;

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
    // the zoom buttons, named for what they do
    XSetWindowAttributes press;
    press.background_pixel = c.white;
    press.event_mask = ExposureMask | ButtonPressMask | ButtonReleaseMask;
    for (Window *b : {&c.zoomOut, &c.zoomIn}) {
        *b = XCreateWindow(dpy, c.top, 0, 0, 1, 1, 0, CopyFromParent, InputOutput, CopyFromParent,
                           CWBackPixel | CWEventMask, &press);
        XStoreName(dpy, *b, b == &c.zoomIn ? "zoom in" : "zoom out");
    }
    c.placeButtons();
    XMapWindow(dpy, c.zoomOut);
    XMapWindow(dpy, c.zoomIn);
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
    c.sizeHints();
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

std::string Chooser::zoomed()
{
    std::string note;
    note.swap(impl->zoomNote);
    return note;
}

bool Chooser::handle(XEvent &ev, AppModel &model)
{
    Impl &c = *impl;
    Window w = ev.xany.window;
    if (!c.dpy || c.gone || w == None)
        return false;
    int row = c.rowOf(w);
    bool button = w == c.zoomOut || w == c.zoomIn;
    if (w != c.top && w != c.view && w != c.list && row < 0 && !button)
        return false;
    switch (ev.type) {
    case Expose:
        if (ev.xexpose.count == 0 && w == c.top)
            c.drawFrame();
        else if (ev.xexpose.count == 0 && row >= 0)
            c.drawRow(row);
        else if (ev.xexpose.count == 0 && button)
            c.drawButton(w);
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
        if ((ev.xbutton.button == Button4 || ev.xbutton.button == Button5) && (ev.xbutton.state & ControlMask)) {
            c.zoomBy(ev.xbutton.button == Button4 ? 1 : -1);
        } else if (ev.xbutton.button == Button4) {
            c.scrollTo(c.scroll - 3 * c.rowH);
        } else if (ev.xbutton.button == Button5) {
            c.scrollTo(c.scroll + 3 * c.rowH);
        } else if (ev.xbutton.button == Button1 && button) {
            c.pressedButton = w;
        } else if (ev.xbutton.button == Button1 && row >= 0) {
            // the row stays where it is under the pointer until the button is let go
            c.pressed = c.rows[row].key;
            c.setCursor(row, false);
        }
        break;
    case ButtonRelease:
        // ticked, or zoomed, when let go where it was pressed
        if (ev.xbutton.button == Button1 && row >= 0 && c.rows[row].key == c.pressed && ev.xbutton.x >= 0 &&
            ev.xbutton.y >= 0 && ev.xbutton.x < c.width && ev.xbutton.y < c.rowH)
            c.toggle(row, model);
        if (ev.xbutton.button == Button1 && button && w == c.pressedButton && ev.xbutton.x >= 0 &&
            ev.xbutton.y >= 0 && ev.xbutton.x < c.button && ev.xbutton.y < c.button)
            c.zoomBy(w == c.zoomIn ? 1 : -1);
        if (ev.xbutton.button == Button1) {
            c.pressed.clear();
            c.pressedButton = None;
        }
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
