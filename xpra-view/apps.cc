// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view: the applications of a session, and the --app patterns that
// choose among them.  Nothing here knows about X: the same model serves
// --list, the hiding of windows done here for servers that cannot do it
// themselves, and the selection a TightVNC server is sent.

#include "xv.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <functional>

std::string lowerAscii(const std::string &s)
{
    std::string r = s;
    for (char &c : r)
        if (c >= 'A' && c <= 'Z')
            c = (char)(c - 'A' + 'a');
    return r;
}

std::string printable(const std::string &s)
{
    std::string out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == 0x7f) {
            out += ' ';
            i++;
            continue;
        }
        if (c < 0x80) {
            out += (char)c;
            i++;
            continue;
        }
        size_t n = c >= 0xc2 && c <= 0xdf ? 2 : c >= 0xe0 && c <= 0xef ? 3 : c >= 0xf0 && c <= 0xf4 ? 4 : 0;
        bool ok = n > 0 && i + n <= s.size();
        for (size_t k = 1; ok && k < n; k++)
            ok = ((unsigned char)s[i + k] & 0xc0) == 0x80;
        unsigned char c1 = ok ? (unsigned char)s[i + 1] : 0;
        // overlong forms and surrogates are not UTF-8 either
        if (ok && ((c == 0xe0 && c1 < 0xa0) || (c == 0xed && c1 >= 0xa0) || (c == 0xf0 && c1 < 0x90) ||
                   (c == 0xf4 && c1 >= 0x90)))
            ok = false;
        if (!ok) {
            out += '?';
            i++;
        } else if (n == 2 && c == 0xc2 && c1 < 0xa0) {
            out += ' ';         // U+0080 to U+009F
            i += 2;
        } else {
            out.append(s, i, n);
            i += n;
        }
    }
    return out;
}

size_t textWidth(const std::string &s)
{
    size_t n = 0;
    for (unsigned char c : s)
        n += (c & 0xc0) != 0x80;
    return n;
}

std::string shorten(const std::string &s, size_t most)
{
    if (textWidth(s) <= most)
        return s;
    size_t keep = most > 3 ? most - 3 : most, chars = 0, i = 0;
    for (; i < s.size(); i++) {
        if (((unsigned char)s[i] & 0xc0) != 0x80 && chars++ == keep)
            break;
    }
    return s.substr(0, i) + (most > 3 ? "..." : "");
}

static std::string text(const XwValue *v)
{
    if (!v || (v->type != XW_STR && v->type != XW_BYTES))
        return "";
    return std::string((const char *)v->s, v->n);
}

static bool allDigits(const std::string &s)
{
    if (s.empty() || s.size() > 18)
        return false;
    for (char c : s)
        if (c < '0' || c > '9')
            return false;
    return true;
}

// A command line.  A stock server sends WM_COMMAND as it is, its words
// separated by NULs; a list of words would do as well.
static std::string commandLine(const XwValue *v)
{
    std::string s;
    if (v && v->type == XW_LIST) {
        for (const XwValue *w = v->first; w; w = w->next)
            s += (s.empty() ? "" : " ") + text(w);
    } else {
        s = text(v);
    }
    for (char &c : s)
        if (c == '\0')
            c = ' ';
    while (!s.empty() && s.back() == ' ')
        s.pop_back();
    return s;
}

// The program a command runs: the base name of its first word.
static std::string program(const std::string &command)
{
    std::string first = command.substr(0, command.find(' '));
    size_t slash = first.rfind('/');
    return slash == std::string::npos ? first : first.substr(slash + 1);
}

// A window type as a name: capitals and underscores, as the protocol has them.
static bool typeName(const std::string &name)
{
    if (name.empty() || name.size() >= 40)
        return false;
    for (char c : name)
        if (!((c >= 'A' && c <= 'Z') || c == '_'))
            return false;
    return true;
}

static std::vector<std::string> typeList(const XwValue *v)
{
    std::vector<std::string> types;
    if (v && v->type == XW_LIST) {
        for (const XwValue *t = v->first; t && types.size() < 16; t = t->next)
            if (typeName(text(t)) && std::find(types.begin(), types.end(), text(t)) == types.end())
                types.push_back(text(t));
    } else if (typeName(text(v))) {
        types.push_back(text(v));
    }
    return types;
}

// ---------------------------------------------------------------------------
// windows

void WinInfo::read(const XwValue *meta)
{
    if (!meta || meta->type != XW_DICT)
        return;
    const XwValue *v;
    if ((v = xwGet(meta, "title")))
        title = text(v);
    if ((v = xwGet(meta, "class-instance"))) {
        instance = text(xwItem(v, 0));
        cls = text(xwItem(v, 1));
    }
    if ((v = xwGet(meta, "pid")))
        pid = std::max(0LL, xwInt(v, 0));      // stock says -1 or 0 for none
    if ((v = xwGet(meta, "client-machine")))
        machine = text(v);
    if ((v = xwGet(meta, "command")))
        command = commandLine(v);
    if ((v = xwGet(meta, "transient-for")))
        transientFor = (int)std::max(0LL, std::min(xwInt(v, 0), (long long)INT_MAX));
    if ((v = xwGet(meta, "parent")))
        parent = (int)std::max(0LL, std::min(xwInt(v, 0), (long long)INT_MAX));
    if ((v = xwGet(meta, "override-redirect")))
        popup = xwBool(v, 0);
    if ((v = xwGet(meta, "tray")))
        tray = xwBool(v, 0);
    if ((v = xwGet(meta, "iconic")))
        iconic = xwBool(v, 0);
    if ((v = xwGet(meta, "tightvnc.app")))
        app = (int)std::max(0LL, std::min(xwInt(v, 0), (long long)INT_MAX));
    if ((v = xwGet(meta, "window-type")))
        types = typeList(v);
}

std::string App::name() const
{
    if (!instance.empty())
        return instance;
    if (!program(command).empty())
        return program(command);
    if (!cls.empty())
        return cls;
    if (!title.empty())
        return title;
    return "?";
}

std::string App::label() const
{
    return printable(shorten(selector.empty() ? key : selector, 60) + " " + shorten(name(), 40));
}

bool App::desktop() const
{
    for (const std::string &t : types)
        if (t != "DESKTOP" && t != "DOCK")
            return false;
    return !types.empty();
}

void desktopsLast(std::vector<App> &apps)
{
    std::stable_partition(apps.begin(), apps.end(), [](const App &a) { return !a.desktop(); });
}

// The most window types an application made here keeps, as a TightVNC
// server lists them: a server that gives every window types of its own
// does not make grouping slow.
static const size_t MOST_TYPES = 16;

// How many title: selectors one list may look for.  Each look is at every
// title, so a list of thousands of applications with neither process nor
// class gets that many (and the rest none) rather than taking minutes.
static const size_t MOST_TITLE_LOOKS = 256;

// Whether a selector prints as it is: --list shows it, find-xpra and people
// pass it back as --app=, and what printing changes would match nothing.
static bool printsAsItIs(const std::string &s)
{
    return printable(s) == s;
}

// Each application's selector: what --app= takes to choose it and no other
// application in the list.  Its process (pid:N) when its key is that and no
// other application has the pid; else its instance or its class
// (class:NAME) when no other has that name for either; else its title
// (title:TEXT) when no other title has it in it; else none.  It is exact
// for this list only: an application that comes later can match it as
// well, and a title: selector goes by a title that can change.
static void exactSelectors(std::vector<App> &apps)
{
    std::map<long long, size_t> pids;
    std::map<std::string, size_t> names;        // instances and classes, in lower case
    for (const App &a : apps) {
        if (a.pid > 0)
            pids[a.pid]++;
        std::string inst = lowerAscii(a.instance), cls = lowerAscii(a.cls);
        if (!inst.empty())
            names[inst]++;
        if (!cls.empty() && cls != inst)
            names[cls]++;
    }
    std::vector<std::string> titles;            // in lower case, made at the first look
    size_t looks = 0;
    auto titleAlone = [&](const App &a) {
        if (looks >= MOST_TITLE_LOOKS)
            return false;
        looks++;
        if (titles.empty())
            for (const App &b : apps)
                titles.push_back(lowerAscii(b.title));
        std::string t = lowerAscii(a.title);
        size_t n = 0;
        for (const std::string &u : titles)
            if (u.find(t) != std::string::npos && ++n > 1)
                return false;
        return n == 1;
    };
    auto nameAlone = [&](const std::string &name) {
        return !name.empty() && names[lowerAscii(name)] == 1 && printsAsItIs(name);
    };
    for (App &a : apps) {
        if (a.key.compare(0, 4, "pid:") == 0 && a.pid > 0 && pids[a.pid] == 1)
            a.selector = "pid:" + std::to_string(a.pid);
        else if (nameAlone(a.instance))
            a.selector = "class:" + a.instance;
        else if (nameAlone(a.cls))
            a.selector = "class:" + a.cls;
        else if (!a.title.empty() && printsAsItIs(a.title) && titleAlone(a))
            a.selector = "title:" + a.title;
        else
            a.selector.clear();
    }
}

// The application a window belongs to, as a key: for a dialog, its
// window's; for a popup whose process is not known, the application whose
// windows have the popup's class, or else the window the server placed it
// against (an old TightVNC names one, by where the popup is); otherwise its
// process (pid and machine), else its class, else the window alone.
//
// A stock server knows every window's process (X-Resource), so a window,
// its dialogs and popups share one there.  An old TightVNC knows only what
// _NET_WM_PID says, which Xt programs leave out: those go by class.  Their
// menus have a class of their own (the menu's name, the program's class),
// which is why a popup goes with the window it was placed against when no
// window has its class.
std::vector<App> groupWindows(const std::vector<WinInfo> &wins, std::map<int, std::string> *keyOf)
{
    std::map<int, const WinInfo *> byWid;
    for (const WinInfo &w : wins)
        if (!w.tray && w.wid > 0)
            byWid[w.wid] = &w;
    std::map<std::string, int> byClass;         // the first window, not a popup, of each class
    for (const auto &it : byWid) {
        const WinInfo &w = *it.second;
        if (!w.popup && !(w.instance.empty() && w.cls.empty()))
            byClass.emplace(w.instance + '\n' + w.cls, w.wid);
    }

    std::function<std::string(const WinInfo &, int)> keyFor = [&](const WinInfo &w, int depth) -> std::string {
        auto follow = [&](int other) -> const WinInfo * {
            if (other == w.wid || depth >= 8)
                return nullptr;
            auto it = byWid.find(other);
            return it == byWid.end() ? nullptr : it->second;
        };
        const WinInfo *to = nullptr;
        if (!w.popup) {
            if (w.transientFor)
                to = follow(w.transientFor);
        } else if (w.pid <= 0) {
            auto c = w.instance.empty() && w.cls.empty() ? byClass.end() : byClass.find(w.instance + '\n' + w.cls);
            if (c != byClass.end())
                to = follow(c->second);
            if (!to && w.transientFor)
                to = follow(w.transientFor);
            if (!to && w.parent)
                to = follow(w.parent);
        }
        if (to)
            return keyFor(*to, depth + 1);
        if (w.pid > 0)
            return "pid:" + std::to_string(w.pid) + "@" + w.machine;
        if (!w.instance.empty() || !w.cls.empty())
            return "class:" + w.instance + "\n" + w.cls;
        return "wid:" + std::to_string(w.wid);
    };

    std::map<int, std::string> keys;
    std::map<std::string, App> groups;
    std::map<std::string, std::pair<int, const WinInfo *>> mainOf;  // rank, window
    std::vector<std::string> order;
    for (const auto &it : byWid) {
        const WinInfo &w = *it.second;
        std::string key = keys[w.wid] = keyFor(w, 0);
        auto g = groups.find(key);
        if (g == groups.end()) {
            g = groups.emplace(key, App()).first;
            g->second.key = key;
            g->second.first = w.wid;
            order.push_back(key);
        }
        App &a = g->second;
        if (a.instance.empty() && a.cls.empty()) {
            a.instance = w.instance;
            a.cls = w.cls;
        }
        if (!w.popup) {
            if (w.hidden())
                a.hidden++;
            else
                a.windows++;
            std::vector<std::string> types = w.types;
            if (types.empty())
                types.push_back(w.transientFor ? "DIALOG" : "NORMAL");
            for (const std::string &t : types)
                if (a.types.size() < MOST_TYPES && std::find(a.types.begin(), a.types.end(), t) == a.types.end())
                    a.types.push_back(t);
        }
        // its main window: the first that is shown and is not a popup nor
        // a dialog; else the first shown; else the first
        int rank = !w.hidden() && !w.popup && !w.transientFor ? 0 : !w.hidden() ? 1 : 2;
        auto m = mainOf.find(key);
        if (m == mainOf.end() || rank < m->second.first)
            mainOf[key] = std::make_pair(rank, &w);
    }

    // What an application says is what its main window says, and what that
    // leaves out, what the first of its windows that says it does: one pass
    // over the windows, not one for each application.
    for (auto &g : groups) {
        App &a = g.second;
        const WinInfo &main = *mainOf[g.first].second;
        a.title = main.title;
        a.pid = main.pid;
        a.command = main.command;
        a.machine = main.machine;
    }
    for (const auto &it : byWid) {
        const WinInfo &w = *it.second;
        App &a = groups[keys[w.wid]];
        if (a.pid <= 0)
            a.pid = w.pid;
        if (a.command.empty())
            a.command = w.command;
        if (a.machine.empty())
            a.machine = w.machine;
    }

    std::vector<App> apps;
    for (const std::string &key : order) {
        App a = std::move(groups[key]);
        // What the key says goes, so that the selector chooses this one: the
        // main window can be a dialog of another process, the first with a
        // class one of another class.
        if (key.compare(0, 4, "pid:") == 0) {
            a.pid = atoll(key.c_str() + 4);
        } else if (key.compare(0, 6, "class:") == 0) {
            size_t nl = key.find('\n');
            a.instance = key.substr(6, nl - 6);
            a.cls = key.substr(nl + 1);
        }
        apps.push_back(std::move(a));
    }
    exactSelectors(apps);
    if (keyOf)
        *keyOf = keys;
    desktopsLast(apps);
    return apps;
}

std::vector<App> appsFromServer(const XwValue *list)
{
    std::vector<App> apps;
    std::set<long long> ids;
    for (const XwValue *v = list && list->type == XW_LIST ? list->first : nullptr; v && apps.size() < 4096;
         v = v->next) {
        const XwValue *id = xwGet(v, "id");
        if (!id || id->type != XW_INT || id->i < 1 || id->i > INT_MAX || !ids.insert(id->i).second)
            continue;
        App a;
        a.id = (int)id->i;
        a.key = a.selector = "@" + std::to_string(a.id);
        a.first = a.id;
        a.pid = std::max(0LL, xwInt(xwGet(v, "pid"), 0));
        a.command = commandLine(xwGet(v, "command"));
        const XwValue *ci = xwGet(v, "class-instance");
        a.instance = text(xwItem(ci, 0));
        a.cls = text(xwItem(ci, 1));
        a.title = text(xwGet(v, "title"));
        a.windows = (int)std::max(0LL, std::min(xwInt(xwGet(v, "windows"), 0), 1000000LL));
        a.hidden = (int)std::max(0LL, std::min(xwInt(xwGet(v, "hidden"), 0), 1000000LL));
        a.types = typeList(xwGet(v, "window-types"));
        a.machine = text(xwGet(v, "client-machine"));
        a.relayed = xwBool(xwGet(v, "relayed"), 0);
        apps.push_back(a);
    }
    std::stable_sort(apps.begin(), apps.end(), [](const App &a, const App &b) { return a.id < b.id; });
    desktopsLast(apps);
    return apps;
}

// ---------------------------------------------------------------------------
// patterns

bool Pattern::parse(const std::string &s, std::string &err)
{
    text = s;
    auto number = [&](const std::string &digits, const char *what) {
        if (!allDigits(digits) || (n = atoll(digits.c_str())) < 1 || n > INT_MAX) {
            err = "--app=" + s + ": " + what;
            return false;
        }
        return true;
    };
    if (s.empty()) {
        err = "--app needs a pattern (see --list for what the session has)";
        return false;
    }
    if (s[0] == '@') {
        kind = ID;
        return number(s.substr(1), "@ takes the number of an application (as --list shows it)");
    }
    if (allDigits(s)) {
        kind = PID;
        return number(s, "a process id is a number from 1 up");
    }
    size_t colon = s.find(':');
    std::string prefix = lowerAscii(s.substr(0, colon == std::string::npos ? 0 : colon));
    std::string rest = colon == std::string::npos ? "" : s.substr(colon + 1);
    if (prefix == "pid") {
        kind = PID;
        return number(rest, "pid: takes a process id, a number from 1 up");
    }
    if (prefix == "class" || prefix == "title" || prefix == "cmd") {
        kind = prefix == "class" ? CLASS : prefix == "title" ? TITLE : CMD;
        arg = lowerAscii(rest);
        if (arg.empty()) {
            err = "--app=" + s + ": " + prefix + ": needs something to look for";
            return false;
        }
        return true;
    }
    // anything else, a colon in it or not, is a name
    kind = WORD;
    arg = lowerAscii(s);
    return true;
}

bool Pattern::matches(const App &a) const
{
    switch (kind) {
    case ID:
        return a.id > 0 && a.id == n;
    case PID:
        return a.pid > 0 && a.pid == n;
    case CLASS:
        return lowerAscii(a.instance) == arg || lowerAscii(a.cls) == arg;
    case TITLE:
        return lowerAscii(a.title).find(arg) != std::string::npos;
    case CMD:
        return lowerAscii(a.command).find(arg) != std::string::npos;
    case WORD:
        return lowerAscii(a.instance) == arg || lowerAscii(a.cls) == arg || lowerAscii(program(a.command)) == arg;
    }
    return false;
}

std::string Pattern::explain() const
{
    switch (kind) {
    case ID:
        return "application @" + std::to_string(n);
    case PID:
        return "pid " + std::to_string(n);
    case CLASS:
        return "class or instance " + text.substr(text.find(':') + 1);
    case TITLE:
        return "a title with " + text.substr(text.find(':') + 1) + " in it";
    case CMD:
        return "a command with " + text.substr(text.find(':') + 1) + " in it";
    case WORD:
        break;
    }
    return "instance, class or program " + text;
}

// ---------------------------------------------------------------------------
// the model

static bool same(const App &a, const App &b)
{
    return a.key == b.key && a.selector == b.selector && a.pid == b.pid && a.command == b.command &&
           a.instance == b.instance && a.cls == b.cls && a.title == b.title && a.machine == b.machine &&
           a.windows == b.windows && a.hidden == b.hidden && a.types == b.types && a.relayed == b.relayed;
}

bool AppModel::startSession(bool numbered, const std::string &instance, std::string &message)
{
    message.clear();
    sentThisSession = false;
    lastSent.clear();
    std::string id = numbered ? "numbers of " + instance : "windows";
    if (!identity.empty() && id != identity) {
        // What was chosen was chosen among other applications: on a server
        // run anew they have new numbers, and a pid or class means nothing
        // to a numbered list (nor the reverse).
        bool hadNumbers = identity != "windows";
        std::string dropped;
        for (auto it = patterns.begin(); hadNumbers && it != patterns.end();) {
            if (it->kind == Pattern::ID) {
                dropped += " --app=" + it->text;
                it = patterns.erase(it);
            } else {
                ++it;
            }
        }
        chosen.clear();
        seen.clear();
        listed = false;
        generation++;
        message = hadNumbers && numbered ? "the server was started again (its tightvnc.instance changed): the "
                                           "applications chosen by their numbers are forgotten"
                                         : "the server is not of the kind it was: the applications chosen are forgotten";
        if (!dropped.empty())
            message += ", and" + dropped + " with them";
        message += "; the other patterns are tried again on every application";
    }
    identity = id;
    if (!numbered) {
        for (const Pattern &p : patterns) {
            if (p.kind == Pattern::ID) {
                message = "--app=" + p.text + ": this server does not number its applications (only a TightVNC "
                          "with application support does); use pid:, class:, title:, cmd: or a name";
                return false;
            }
        }
    }
    return true;
}

bool AppModel::setList(const std::vector<App> &list, bool complete)
{
    bool first = complete && !listed;
    listed = listed || complete;
    bool changed = list.size() != apps.size();
    for (size_t i = 0; !changed && i < list.size(); i++)
        changed = !same(list[i], apps[i]);
    // The only time a pattern can choose an application: when it is first
    // in a list that has them all.  Not in one that has only some of the
    // windows yet, where an application's title can be its dialog's.
    for (size_t i = 0; complete && i < list.size(); i++) {
        const App &a = list[i];
        if (!seen.insert(a.key).second)
            continue;
        for (const Pattern &p : patterns) {
            if (p.matches(a)) {
                chosen.insert(a.key);
                changed = true;
                break;
            }
        }
    }
    apps = list;
    index.clear();
    for (size_t i = 0; i < apps.size(); i++)
        index.emplace(apps[i].key, i);
    if (changed)
        generation++;
    return first;
}

void AppModel::setChosen(const std::string &key, bool on)
{
    bool was = isChosen(key);
    if (on)
        chosen.insert(key);
    else
        chosen.erase(key);
    if (was != on)
        generation++;
}

const App *AppModel::find(const std::string &key) const
{
    auto it = index.find(key);
    return it == index.end() || it->second >= apps.size() || apps[it->second].key != key ? nullptr
                                                                                          : &apps[it->second];
}

std::vector<int> AppModel::selection() const
{
    std::vector<int> ids;
    for (const App &a : apps)
        if (a.id > 0 && isChosen(a.key))
            ids.push_back(a.id);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool AppModel::mustSend() const
{
    return !sentThisSession || selection() != lastSent;
}

void AppModel::sent(const std::vector<int> &ids)
{
    sentThisSession = true;
    lastSent = ids;
}

std::vector<std::string> AppModel::unmatched() const
{
    std::vector<std::string> lines;
    for (const Pattern &p : patterns) {
        bool any = false;
        for (const App &a : apps)
            any = any || p.matches(a);
        if (any)
            continue;
        std::string line = "--app=" + p.text + " matches nothing (" + p.explain() + "); ";
        if (apps.empty()) {
            line += "the session has no applications yet";
        } else {
            line += "the session has ";
            for (size_t i = 0; i < apps.size() && i < 12; i++)
                line += (i ? ", " : "") + apps[i].label();
            if (apps.size() > 12)
                line += ", ...";
        }
        // what was perhaps meant
        std::string guess;
        for (const App &a : apps) {
            if (p.kind == Pattern::PID && a.id == p.n)
                guess = a.selector;
            else if (p.kind == Pattern::ID && a.pid == p.n)
                guess = "pid:" + std::to_string(p.n);
            else if ((p.kind == Pattern::WORD || p.kind == Pattern::CLASS) &&
                     (lowerAscii(a.instance).find(p.arg) != std::string::npos ||
                      lowerAscii(a.cls).find(p.arg) != std::string::npos ||
                      lowerAscii(program(a.command)).find(p.arg) != std::string::npos ||
                      lowerAscii(a.title).find(p.arg) != std::string::npos))
                guess = a.selector;
            if (!guess.empty())
                break;
        }
        if (!guess.empty())
            line += ": did you mean " + printable(shorten(guess, 60)) + "?";
        lines.push_back(line);
    }
    return lines;
}

std::string AppModel::describe() const
{
    std::string s;
    for (const App &a : apps) {
        s += (s.empty() ? "" : ", ") + a.label() + (isChosen(a.key) ? " shown" : " hidden");
        if (a.hidden > 0)
            s += " (" + std::to_string(a.hidden) + " minimised)";
    }
    return s.empty() ? "none" : s;
}

// ---------------------------------------------------------------------------
// values kept beyond their packet

void putValue(XwBuf *b, const XwValue *v)
{
    static const unsigned char none = 69;      // rencodeplus's None
    if (!v) {
        xwBufAppend(b, &none, 1);
        return;
    }
    switch (v->type) {
    case XW_BOOL:
        xwPutBool(b, v->i != 0);
        break;
    case XW_INT:
        xwPutInt(b, v->i);
        break;
    case XW_FLOAT: {
        // 44, then the double, big endian
        unsigned char d[9];
        uint64_t bits;
        memcpy(&bits, &v->f, sizeof(bits));
        d[0] = 44;
        for (int i = 0; i < 8; i++)
            d[1 + i] = (unsigned char)(bits >> (8 * (7 - i)));
        xwBufAppend(b, d, sizeof(d));
        break;
    }
    case XW_STR:
        xwPutStrN(b, (const char *)v->s, v->n);
        break;
    case XW_BYTES:
        xwPutBytes(b, v->s, v->n);
        break;
    case XW_LIST:
    case XW_DICT:
        if (v->type == XW_LIST)
            xwListOpen(b);
        else
            xwDictOpen(b);
        for (const XwValue *c = v->first; c; c = c->next)
            putValue(b, c);
        xwClose(b);
        break;
    default:
        xwBufAppend(b, &none, 1);
    }
}

void Meta::merge(const XwValue *dict)
{
    if (!dict || dict->type != XW_DICT)
        return;
    XwBuf b;
    xwBufInit(&b);
    for (const XwValue *k = dict->first; k && k->next; k = k->next->next) {
        if (k->type != XW_STR && k->type != XW_BYTES)
            continue;
        xwBufReset(&b);
        putValue(&b, k->next);
        if (!b.failed)
            entries[std::string((const char *)k->s, k->n)] = std::string((const char *)b.data, b.len);
    }
    xwBufFree(&b);
}

MetaDict::MetaDict(const Meta &m) : arena(xwArenaNew()), value(nullptr)
{
    xwBufInit(&buf);
    xwDictOpen(&buf);
    for (const auto &e : m.entries) {
        xwPutStrN(&buf, e.first.data(), e.first.size());
        xwBufAppend(&buf, e.second.data(), e.second.size());
    }
    xwClose(&buf);
    // the strings in the value point into buf, which stays until the end
    if (arena && !buf.failed)
        value = xwDecode(arena, buf.data, buf.len);
}

MetaDict::~MetaDict()
{
    xwArenaFree(arena);
    xwBufFree(&buf);
}
