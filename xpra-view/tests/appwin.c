/*
 * appwin NAME [options] - an application for the tests of relaying chosen
 * applications.  From one X connection it shows a main window and, when
 * told to by a signal, a dialog (transient for the main window) and a popup
 * (override-redirect, as menus and tooltips are), so that a test can see
 * what belongs to whom.  The same file is in TightVNC's tests and in
 * xpra-view's: keep the two identical.
 *
 *   --wm-pid N        put N in _NET_WM_PID (by default there is none, as
 *                     with an Xt program)
 *   --connections 2   also a second connection from the same process, with
 *                     a window of its own ("NAME second")
 *   --at X,Y          where the main window goes (40,40)
 *   --size WxH        the main window's size (300x200)
 *   --popup-at X,Y    where the popup goes (10,10 into the main window)
 *
 *   SIGUSR1           show the dialog, "NAME dialog"
 *   SIGUSR2           show the popup, "NAME popup"
 *
 * Every window has WM_CLASS NAME, "Appwin".
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 * SPDX-FileCopyrightText: 2026 D. Kevin Cameron
 */
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/select.h>
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>

typedef struct {
    Display *dpy;
    Window w;
    int width, height;
    GC gc;
} Win;

static volatile sig_atomic_t wantDialog, wantPopup;

static void
onUsr1(int sig)
{
    (void)sig;
    wantDialog = 1;
}

static void
onUsr2(int sig)
{
    (void)sig;
    wantPopup = 1;
}

static void
usage(void)
{
    fprintf(stderr, "usage: appwin NAME [--wm-pid N] [--connections 2] [--at X,Y] [--size WxH] "
	    "[--popup-at X,Y] (with DISPLAY set)\n");
    exit(2);
}

static void
draw(Win *win)
{
    /* something to look at: a frame and two diagonals */
    XClearWindow(win->dpy, win->w);
    XDrawRectangle(win->dpy, win->w, win->gc, 4, 4, (unsigned)win->width - 9, (unsigned)win->height - 9);
    XDrawLine(win->dpy, win->w, win->gc, 4, 4, win->width - 5, win->height - 5);
    XDrawLine(win->dpy, win->w, win->gc, win->width - 5, 4, 4, win->height - 5);
}

static void
makeWin(Win *win, Display *dpy, const char *name, const char *title, int x, int y, int width, int height,
	Bool popup, Window transientFor, long wmPid)
{
    int screen = DefaultScreen(dpy);
    XSetWindowAttributes attr;
    XClassHint hint;
    XSizeHints size;
    XTextProperty machine;
    char host[256], *hostp = host;

    attr.override_redirect = popup;
    attr.background_pixel = WhitePixel(dpy, screen);
    attr.border_pixel = BlackPixel(dpy, screen);
    attr.event_mask = ExposureMask;
    win->dpy = dpy;
    win->width = width;
    win->height = height;
    win->w = XCreateWindow(dpy, RootWindow(dpy, screen), x, y, (unsigned)width, (unsigned)height, 0,
			   CopyFromParent, InputOutput, CopyFromParent,
			   CWOverrideRedirect | CWBackPixel | CWBorderPixel | CWEventMask, &attr);
    XStoreName(dpy, win->w, title);
    hint.res_name = (char *)name;
    hint.res_class = (char *)"Appwin";
    XSetClassHint(dpy, win->w, &hint);
    host[0] = '\0';
    gethostname(host, sizeof(host) - 1);
    host[sizeof(host) - 1] = '\0';
    if (XStringListToTextProperty(&hostp, 1, &machine)) {
	XSetWMClientMachine(dpy, win->w, &machine);
	XFree(machine.value);
    }
    if (!popup) {
	/* where it is put is asked for, so that a window manager keeps it */
	memset(&size, 0, sizeof(size));
	size.flags = USPosition | USSize;
	size.x = x;
	size.y = y;
	size.width = width;
	size.height = height;
	XSetWMNormalHints(dpy, win->w, &size);
    }
    if (transientFor)
	XSetTransientForHint(dpy, win->w, transientFor);
    if (wmPid >= 0) {
	unsigned long pid = (unsigned long)wmPid;

	XChangeProperty(dpy, win->w, XInternAtom(dpy, "_NET_WM_PID", False), XA_CARDINAL, 32,
			PropModeReplace, (unsigned char *)&pid, 1);
    }
    win->gc = XCreateGC(dpy, win->w, 0, NULL);
    XMapRaised(dpy, win->w);
}

/* the window of these an event is for */
static Win *
which(Win **wins, int n, Display *dpy, Window w)
{
    int i;

    for (i = 0; i < n; i++) {
	if (wins[i] && wins[i]->dpy == dpy && wins[i]->w == w)
	    return wins[i];
    }
    return NULL;
}

int
main(int argc, char **argv)
{
    const char *name;
    long wmPid = -1;
    int connections = 1, x = 40, y = 40, width = 300, height = 200, px = -1, py = -1, i;
    Display *dpy, *dpy2 = NULL;
    Win mainWin, secondWin, dialogWin, popupWin;
    Win *wins[4] = { NULL, NULL, NULL, NULL };
    char title[300];
    struct sigaction sa;

    if (argc < 2 || argv[1][0] == '-' || strlen(argv[1]) > 200)
	usage();
    name = argv[1];
    for (i = 2; i < argc; i++) {
	if (strcmp(argv[i], "--wm-pid") == 0 && i + 1 < argc)
	    wmPid = atol(argv[++i]);
	else if (strcmp(argv[i], "--connections") == 0 && i + 1 < argc)
	    connections = atoi(argv[++i]);
	else if (strcmp(argv[i], "--at") == 0 && i + 1 < argc && sscanf(argv[i + 1], "%d,%d", &x, &y) == 2)
	    i++;
	else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc &&
		 sscanf(argv[i + 1], "%dx%d", &width, &height) == 2 && width >= 20 && height >= 20)
	    i++;
	else if (strcmp(argv[i], "--popup-at") == 0 && i + 1 < argc &&
		 sscanf(argv[i + 1], "%d,%d", &px, &py) == 2)
	    i++;
	else
	    usage();
    }

    /* before anything shows: a test may signal as soon as it sees a window */
    memset(&sa, 0, sizeof(sa));
    sigemptyset(&sa.sa_mask);
    sa.sa_handler = onUsr1;
    sigaction(SIGUSR1, &sa, NULL);
    sa.sa_handler = onUsr2;
    sigaction(SIGUSR2, &sa, NULL);

    if (!(dpy = XOpenDisplay(NULL)) || (connections > 1 && !(dpy2 = XOpenDisplay(NULL)))) {
	fprintf(stderr, "appwin: cannot open the display\n");
	return 1;
    }
    if (px < 0 || py < 0) {
	px = x + 10;
	py = y + 10;
    }

    makeWin(&mainWin, dpy, name, name, x, y, width, height, False, None, wmPid);
    wins[0] = &mainWin;
    if (dpy2) {
	snprintf(title, sizeof(title), "%s second", name);
	makeWin(&secondWin, dpy2, name, title, x, y + height + 40, width, height, False, None, wmPid);
	wins[1] = &secondWin;
	XFlush(dpy2);
    }
    XFlush(dpy);

    for (;;) {
	fd_set fds;
	struct timeval tv;
	Display *dpys[2];
	int d, maxfd = ConnectionNumber(dpy);

	dpys[0] = dpy;
	dpys[1] = dpy2;
	FD_ZERO(&fds);
	FD_SET(ConnectionNumber(dpy), &fds);
	if (dpy2) {
	    FD_SET(ConnectionNumber(dpy2), &fds);
	    if (ConnectionNumber(dpy2) > maxfd)
		maxfd = ConnectionNumber(dpy2);
	}
	tv.tv_sec = 0;
	tv.tv_usec = 100000;
	if (select(maxfd + 1, &fds, NULL, NULL, &tv) < 0 && errno != EINTR) {
	    perror("appwin: select");
	    return 1;
	}

	if (wantDialog) {
	    wantDialog = 0;
	    if (!wins[2]) {
		snprintf(title, sizeof(title), "%s dialog", name);
		makeWin(&dialogWin, dpy, name, title, x + 30, y + 30, 200, 100, False, mainWin.w, wmPid);
		wins[2] = &dialogWin;
	    }
	}
	if (wantPopup) {
	    wantPopup = 0;
	    if (!wins[3]) {
		snprintf(title, sizeof(title), "%s popup", name);
		makeWin(&popupWin, dpy, name, title, px, py, 120, 60, True, None, wmPid);
		wins[3] = &popupWin;
	    }
	}

	for (d = 0; d < 2; d++) {
	    if (!dpys[d])
		continue;
	    while (XPending(dpys[d])) {
		XEvent ev;
		Win *win;

		XNextEvent(dpys[d], &ev);
		if (ev.type == Expose && ev.xexpose.count == 0 &&
		    (win = which(wins, 4, dpys[d], ev.xexpose.window)))
		    draw(win);
	    }
	    XFlush(dpys[d]);
	}
    }
}
