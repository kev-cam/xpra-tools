/*
 * typedwin TYPE TITLE [WIDTHxHEIGHT] - a window that says, before it is
 * shown, that it is a DESKTOP, a DOCK, ... (_NET_WM_WINDOW_TYPE), the way a
 * desktop's background and its panels do.  For the tests of xpra-view.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 * SPDX-FileCopyrightText: 2026 D. Kevin Cameron
 */
#include <stdio.h>
#include <stdlib.h>
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>

int
main(int argc, char **argv)
{
    Display *dpy;
    Window w;
    Atom type;
    char name[80];
    int width = 300, height = 200, screen;
    GC gc;

    if (argc < 3 || !(dpy = XOpenDisplay(NULL))) {
	fprintf(stderr, "usage: typedwin TYPE TITLE [WIDTHxHEIGHT] (with DISPLAY set)\n");
	return 2;
    }
    if (argc > 3)
	sscanf(argv[3], "%dx%d", &width, &height);
    screen = DefaultScreen(dpy);
    w = XCreateSimpleWindow(dpy, RootWindow(dpy, screen), 40, 40, (unsigned)width, (unsigned)height, 0,
			    BlackPixel(dpy, screen), WhitePixel(dpy, screen));
    snprintf(name, sizeof(name), "_NET_WM_WINDOW_TYPE_%s", argv[1]);
    type = XInternAtom(dpy, name, False);
    XChangeProperty(dpy, w, XInternAtom(dpy, "_NET_WM_WINDOW_TYPE", False), XA_ATOM, 32, PropModeReplace,
		    (unsigned char *)&type, 1);
    XStoreName(dpy, w, argv[2]);
    XSelectInput(dpy, w, ExposureMask);
    XMapWindow(dpy, w);
    gc = XCreateGC(dpy, w, 0, NULL);
    for (;;) {
	XEvent ev;

	XNextEvent(dpy, &ev);
	if (ev.type == Expose && ev.xexpose.count == 0) {
	    /* something to look at: a frame and two diagonals */
	    XClearWindow(dpy, w);
	    XDrawRectangle(dpy, w, gc, 4, 4, (unsigned)width - 9, (unsigned)height - 9);
	    XDrawLine(dpy, w, gc, 4, 4, width - 5, height - 5);
	    XDrawLine(dpy, w, gc, width - 5, 4, 4, height - 5);
	}
    }
}
