/*
 * wmdelete WINDOW-ID - ask a window to close, the way a window manager's
 * close button does (WM_DELETE_WINDOW).  For the tests of xpra-view.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 * SPDX-FileCopyrightText: 2026 D. Kevin Cameron
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <X11/Xlib.h>

int
main(int argc, char **argv)
{
    Display *dpy;
    XEvent ev;

    if (argc != 2 || !(dpy = XOpenDisplay(NULL))) {
	fprintf(stderr, "usage: wmdelete WINDOW-ID (with DISPLAY set)\n");
	return 2;
    }
    memset(&ev, 0, sizeof(ev));
    ev.xclient.type = ClientMessage;
    ev.xclient.window = (Window)strtoul(argv[1], NULL, 0);
    ev.xclient.message_type = XInternAtom(dpy, "WM_PROTOCOLS", False);
    ev.xclient.format = 32;
    ev.xclient.data.l[0] = (long)XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    ev.xclient.data.l[1] = CurrentTime;
    XSendEvent(dpy, ev.xclient.window, False, NoEventMask, &ev);
    XSync(dpy, False);
    XCloseDisplay(dpy);
    return 0;
}
