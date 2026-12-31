#!/usr/bin/perl
# SPDX-License-Identifier: GPL-2.0-or-later
# SPDX-FileCopyrightText: 2026 D. Kevin Cameron
#
# units.pl FIND-XPRA - find-xpra's helpers for the relay of chosen
# applications, run alone: each sub is taken out of find-xpra's source
# (from "sub NAME {" to the "}" that ends it at the start of a line) and
# evaluated here, where the file-level variables it reads are stand-ins
# set by each case.  find-xpra itself cannot be loaded: it runs its
# discovery as it loads.  Prints "ok"/"FAIL" per check; exits 1 on a FAIL.

use strict;
use warnings;

# Names of _project_to's cases; any other name is looked up as always.
my %NAMES = ('two.test' => [ '192.0.2.1', '192.0.2.2' ], 'one.test' => [ '192.0.2.1' ]);
BEGIN {
    *CORE::GLOBAL::gethostbyname = sub (_) {
        my ($n) = @_;
        my $a = $NAMES{$n} or return CORE::gethostbyname($n);
        return ($n, '', 2, 4, map { pack 'C4', split /\./ } @$a);
    };
}

my $src_path = shift or die "usage: units.pl FIND-XPRA\n";
open my $fh, '<', $src_path or die "units.pl: $src_path: $!\n";
my $src = do { local $/; <$fh> };
close $fh;

my @SUBS = qw(_xvnc_xpra_flag _mark_xpra_vnc _kind_label _viewer_of
              _adopt_match _parse_app_list _ui_text _app_windows_text
              _argv0_basename ssh_opts ssh_target _sess_target
              _host_login_user _local_user _name_cut _relay_target _sh_word
              _xpra_vnc_attach_cmd _dpi_for _xpra_bin _xpra_view_bin
              _xpra_view_has _row_actions _last_action_key
              _remembered_action _bump_usage _row_pids _row_forget
              _row_start _relay_running _row_viewers _disconnect_pids
              _drop_session_ui _ip4_int _parse_nets _on_local_net _pick_ssh_ip
              _machine_ip _host_xpra_forced _apply_xpra_setting
              _extra_entries _extra_entry_for _owner_login _ver_cmp _xpra_ssh
              _version_verdict _read_host_file _host_ssh_port _attach_cmd _export_text
              _key_files _key_opts _mira_ps _miracast_open _add_mira _mira_text _project_to
              _project_things _jump_opts _container_hosts);

# The stand-ins for find-xpra's file-level variables these subs read.
my ($SETTINGS, $ssh_to, $ssh_key, $ssh_user, $no_prompt) = ({}, 3);
my @sessions;                   # (the sessions listed)
our %XPRA_VIEW_HELP;
our $XPRA_BIN;
our $XPRA_SSH;
our (@FILE_HOSTS, %FILE_SSH_PORT, %HOST_JUMP);   # (hosts from host files, and net-mgr)
our $REPO_URL = 'https://github.com/kev-cam/xpra-tools';
$ENV{XPRA} = 'xpra';            # (what _xpra_bin runs: the stock client)
sub _dbg { }
sub _save_settings { }
sub _ssh_config_user { }
# Display :N's owner here, as its socket says (find-xpra's _display_owner,
# tried alone further down as _display_owner_real).
our %DISPLAY_OWNER;
sub _display_owner { return $DISPLAY_OWNER{ $_[0] } }
# spawn_attach: no process, a made-up pid; what it was asked is kept.  As
# the real one, it says in $sess->{_remmina} whether remmina shows it
# (here: a command "remmina-net-vnc").
our (@SPAWNED, $NEXT_PID);
$NEXT_PID = 1000;
sub spawn_attach {
    my ($sess, $label, @cmd) = @_;
    push @SPAWNED, [$label, @cmd];
    $sess->{_remmina} = (@cmd && $cmd[0] eq 'remmina-net-vnc') ? 1 : 0;
    return ++$NEXT_PID;
}
# A widget: destroy() and Tk::Exists() are all the subs here ask of one.
{
    package FakeWidget;
    sub new { my ($class, $name) = @_; return bless { name => $name, destroyed => 0 }, $class }
    sub destroy { $_[0]{destroyed}++ }
    package Tk;
    sub Exists { my ($w) = @_; return ($w && !$w->{destroyed}) ? 1 : 0 }
}
use IO::Select;
use IO::Socket::INET;
use Time::HiRes ();
use POSIX ();
use File::Temp qw(tempdir);

my $code = '';
for my $name (@SUBS) {
    $src =~ /^(sub \Q$name\E \{\n.*?^\}\n)/ms
        or die "units.pl: no sub $name in $src_path\n";
    $code .= $1;
}
# _display_owner itself, under another name (the stand-in above takes its
# place in what calls it).
$src =~ /^sub _display_owner (\{\n.*?^\}\n)/ms
    or die "units.pl: no sub _display_owner in $src_path\n";
$code .= "sub _display_owner_real $1";
eval "$code; 1" or die "units.pl: the subs do not compile here: $@";

my ($passed, $failed) = (0, 0);
sub check {
    my ($what, $got, $want) = @_;
    $got  //= '(undef)';
    $want //= '(undef)';
    if ($got eq $want) {
        $passed++;
    } else {
        $failed++;
        print "FAIL $what\n     got:  $got\n     want: $want\n";
    }
}
sub dump_app {
    my ($app) = @_;
    return join('|', map { my $v = $app->{$_}; ref $v ? join(',', @$v) : $v }
                     qw(sel pid windows hidden types class machine relayed
                        title command desktop));
}

# --- the 6th field of a __psvnc__ record ---------------------------------
for my $c (
    ['Xvnc :1 -desktop X -auth /h/.Xauthority -geometry 1024x768 -depth 24 '
     . '-rfbwait 120000 -rfbauth /h/.vnc/passwd -rfbport 5901 '
     . '-fp /usr/share/fonts/X11/misc/ -co /etc/X11/rgb -xpra',     1],
    ['/usr/bin/Xtightvnc :4 -xpra -geometry 3200x2000',             1],
    ['/tmp/b/Xvnc-bb3213f :731 -auth /tmp/a -xpra -fp /f/',         1],
    ['Xvnc :1 -xpra -xpraport 14501',                               1],
    ['Xvnc :1 -xpra -xprasocket /tmp/s',                            0],
    ['Xvnc :1 -xprasocket /tmp/s',                                  0],
    ['Xvnc :1 -xpraport 14501',                                     0],
    ['Xvnc :1 -geometry 800x600',                                   0],
    ['Xvnc :1 -xprafoo',                                            0],
    ['x11vnc -display :0 -xpra',                                    0],
    ['Xtigervnc :1 -xpra',                                          0],
    ['sh -c Xvnc :1 -xpra',                                         0],
    ['/usr/bin/perl /usr/bin/tightvncserver -xpra :4',              0],
) {
    check("_xvnc_xpra_flag($c->[0])", _xvnc_xpra_flag($c->[0]), $c->[1]);
}

# --- a session marked as an Xvnc -xpra desktop, and its kind --------------
{
    my $s = { kind => 'xpra', xpra_listed => 1, user => 'claude' };
    _mark_xpra_vnc($s, { user => 'wdkc', xpra => 1 });
    check('_mark_xpra_vnc kind',      $s->{kind}, 'vnc');
    check('_mark_xpra_vnc xpra_sock', $s->{xpra_sock}, 1);
    check('_mark_xpra_vnc xpra_user', $s->{xpra_user}, 'wdkc');
    check('_mark_xpra_vnc xpra_listed', exists $s->{xpra_listed} ? 1 : 0, 0);
    check('_kind_label vnc+xpra', _kind_label($s), 'vnc+xpra');
    check('_kind_label vnc',  _kind_label({ kind => 'vnc' }), 'vnc');
    check('_kind_label xpra', _kind_label({ kind => 'xpra', xpra_sock => 1 }), 'xpra');
    # The owner of the display's socket, as the probe's stat printed it,
    # by the whole name, wins over ps (busybox's cuts it to 8, no "+").
    my $bb = { kind => 'vnc', user => 'kevincam' };
    _mark_xpra_vnc($bb, { user => 'kevincam', xpra => 1 }, 'kevincameron');
    check('_mark_xpra_vnc: the socket\'s owner wins over ps', $bb->{xpra_user}, 'kevincameron');
    check('_mark_xpra_vnc: user stays as ps shows it', $bb->{user}, 'kevincam');
    my $np = { kind => 'vnc' };
    _mark_xpra_vnc($np, { user => 'kevinca+', xpra => 1 }, '');
    check('_mark_xpra_vnc: no socket owner, ps', $np->{xpra_user}, 'kevinca+');
}

# --- the viewers _scan_attached recognises --------------------------------
for my $c (
    ['xpra-view --app=@1 --choose :731',                 'relay local 731'],
    ['/usr/local/bin/xpra-view --app=@1 --app=pid:42 --choose '
     . '--ssh=ssh -o ConnectTimeout=3 -o HostName=192.168.1.3 '
     . 'ssh://claude@nas3/4',                            'relay nas3 4'],
    ['xpra-view --app=@2 ssh://wdkc@localhost/12',       'relay localhost 12'],
    ['xpra-view ssh://nas3:2222/5 -v',                   'relay nas3 5'],
    ['xpra-view ssh://nas3/:6',                          'relay nas3 6'],
    ['xpra-view --list :731',                            'none'],
    ['xpra-view --list --ssh=ssh -o X=1 ssh://u@h/4',    'none'],
    ['bash -c xpra-view :731',                           'none'],
    ['xpra-view-old --app=@1 :731',                      'none'],
    ['xpra-view :731',                                   'relay local 731'],
    ['xpra-view --ssh=ssh -o ConnectTimeout=3 ssh://wdkc@localhost/731',
                                                         'relay localhost 731'],
    ['/usr/bin/python3 /usr/bin/xpra attach ssh://nas3/20', 'xpra nas3 20'],
    ['xpra attach :20',                                  'xpra local 20'],
    ['/usr/bin/xpra attach --dpi=96 :731',               'xpra local 731'],
    ['xpra attach --ssh=ssh -o ConnectTimeout=3 -i /k/x ssh://wdkc@localhost/731',
                                                         'xpra localhost 731'],
    ["xpra attach --ssh=ssh -i '/home/x/my key' -o HostName=192.168.15.3 "
     . '--dpi=144 ssh://claude@nas3/4',                  'xpra nas3 4'],
    ['vncviewer localhost:5',                            'vnc local 5'],
    ['vncviewer localhost::15904',                       'vnc - 4'],
) {
    my $v = _viewer_of($c->[0]);
    my $got = $v ? join(' ', $v->{type}, ($v->{local} ? 'local' : $v->{host} // '-'),
                        $v->{disp_n}) : 'none';
    check("_viewer_of($c->[0])", $got, $c->[1]);
}

# --- which row a viewer found running holds --------------------------------
{
    my %own  = (kind => 'vnc', xpra_sock => 1, host => 'localhost', local => 1,
                disp_n => 731);
    my %nas3 = (kind => 'vnc', xpra_sock => 1, host => 'nas3', ip => '192.168.15.3',
                local => 0, disp_n => 4);
    my %vnc  = (kind => 'vnc', host => 'localhost', local => 1, disp_n => 731);
    my %xp   = (kind => 'xpra', host => 'localhost', local => 1, disp_n => 731);
    for my $c (
        [\%own,  'xpra attach :731',                                       1],
        [\%own,  '/usr/bin/xpra attach --dpi=96 :731',                     1],
        [\%own,  'xpra attach --ssh=ssh -o X=1 ssh://wdkc@localhost/731',  1],
        [\%nas3, 'xpra attach --ssh=ssh -o HostName=192.168.15.3 ssh://claude@nas3/4', 1],
        [\%nas3, 'xpra attach --ssh=ssh ssh://claude@192.168.15.3/4',      1],
        [\%nas3, 'xpra attach --ssh=ssh ssh://claude@localhost/4',         0],
        [\%nas3, 'xpra attach :4',                                         0],
        [\%vnc,  'xpra attach :731',                                       0],
        [\%xp,   'xpra attach :731',                                       1],
        [\%own,  'xpra-view :731',                                         1],
        [\%own,  'xpra-view --ssh=ssh -o X=1 ssh://wdkc@localhost/731',    1],
        [\%nas3, 'xpra-view --ssh=ssh ssh://claude@192.168.15.3/4',        1],
        [\%xp,   'xpra-view :731',                                         0],
        [{ %own, disp_n => 5 }, 'vncviewer localhost:5',                   1],
    ) {
        my ($s, $cmd, $want) = @$c;
        my $f = _viewer_of($cmd);
        check("_adopt_match($s->{kind}" . ($s->{xpra_sock} ? '+xpra' : '')
              . " $s->{host}, $cmd)", ($f ? _adopt_match($s, $f) : 'none'), $want);
    }
}

# --- reading xpra-view --list ----------------------------------------------
{
    my $out = join('',
        "#SELECTOR\tPID\tWINDOWS\tHIDDEN\tTYPES\tCLASS\tMACHINE\tRELAYED\tTITLE\tCOMMAND\n",
        "# attached: xpra-view 0.4 on clevo-lx\n",
        "\@2\t4100\t1\t0\tDESKTOP\tcaja.Caja\tclevo-lx\tno\tx-caja-desktop\tcaja -n\n",
        "\@1\t4242\t1\t0\tNORMAL\txclock.XClock\tclevo-lx\tno\txclock\txclock -geometry 200x200\n",
        "\@3\t4250\t2\t0\tNORMAL,DIALOG\tappwin-a.Appwin\tclevo-lx\tyes\tappwin-a\t/tmp/appwin appwin-a\n",
        "\@4\t0\t0\t1\tnormal\t\t\tno\tTitle  with spaces\t\n",
        "\@5\t4300\t1\t0\tDOCK\tmate-panel.Mate-panel\tclevo-lx\tno\tTop Panel\tmate-panel\n",
        "garbage without tabs\n",
        "\@6\t77\t1\t0\tNORMAL\tx.X\th\tYES\t\xc3\xa9t\xc3\xa9\n");    # 9 fields
    my $l = _parse_app_list($out);
    check('list: header', $l->{header}, 1);
    check('list: attached', $l->{attached}, 'xpra-view 0.4 on clevo-lx');
    check('list: order', join(' ', map { $_->{sel} } @{ $l->{apps} }), '@1 @3 @4 @6 @2 @5');
    check('list: bad', join('|', @{ $l->{bad} }), 'garbage without tabs');
    my %a = map { $_->{sel} => $_ } @{ $l->{apps} };
    check('list: @1', dump_app($a{'@1'}),
          '@1|4242|1|0|NORMAL|xclock.XClock|clevo-lx|0|xclock|xclock -geometry 200x200|0');
    check('list: @3', dump_app($a{'@3'}),
          '@3|4250|2|0|NORMAL,DIALOG|appwin-a.Appwin|clevo-lx|1|appwin-a|/tmp/appwin appwin-a|0');
    check('list: @4 (empty fields, lower case type)', dump_app($a{'@4'}),
          '@4|0|0|1|NORMAL|||0|Title  with spaces||0');
    check('list: @2 desktop', dump_app($a{'@2'}),
          '@2|4100|1|0|DESKTOP|caja.Caja|clevo-lx|0|x-caja-desktop|caja -n|1');
    check('list: @5 panel', $a{'@5'}{desktop}, 1);
    check('list: @6 no COMMAND, YES', dump_app($a{'@6'}),
          "\@6|77|1|0|NORMAL|x.X|h|1|\xc3\xa9t\xc3\xa9||0");

    my $stock = "#SELECTOR\tPID\tWINDOWS\tHIDDEN\tTYPES\tCLASS\tMACHINE\tRELAYED\tTITLE\tCOMMAND\r\n"
              . "pid:1234\t1234\t2\t0\tNORMAL\tgedit.Gedit\tclevo-lx\tno\tdoc.txt\tgedit doc.txt\r\n"
              . "class:xterm\t0\t1\t0\tNORMAL\txterm.XTerm\t\tno\tterm\t\r\n";
    $l = _parse_app_list($stock);
    check('stock: selectors', join(' ', map { $_->{sel} } @{ $l->{apps} }), 'pid:1234 class:xterm');
    check('stock: CRLF title', $l->{apps}[0]{title}, 'doc.txt');
    check('stock: no attached', $l->{attached}, undef);

    $l = _parse_app_list("#SELECTOR\tPID\n# attached: \n");
    check('only a header: apps', scalar @{ $l->{apps} }, 0);
    check('only a header: header', $l->{header}, 1);
    check('empty attached name', $l->{attached}, undef);
    $l = _parse_app_list('');
    check('nothing: header', $l->{header}, undef);
    check('nothing: apps', scalar @{ $l->{apps} }, 0);
    $l = _parse_app_list("\tno selector\t1\t0\tNORMAL\tx.X\th\tno\tt\tc\n");
    check('empty selector is bad', scalar @{ $l->{bad} }, 1);
}

# --- what the dialog shows -------------------------------------------------
{
    check('_ui_text controls', _ui_text("a\tb\x01c\x7fd"), 'a b c d');
    check('_ui_text C1 after decoding', _ui_text("x\xc2\x85y"), 'x y');
    check('_ui_text cut', _ui_text('abcdefghij', 8), 'abcde...');
    check('_ui_text lines', _ui_text("l1\n\tl2\x02", -1), "l1\n\tl2 ");
    check('_ui_text bad UTF-8', _ui_text("a\xffb"), "a\x{fffd}b");
    my $app = sub { my %a = (types => ['NORMAL'], windows => 1, hidden => 0, desktop => 0, @_); \%a };
    check('windows: 1', _app_windows_text($app->()), '1 window');
    check('windows: 2+1', _app_windows_text($app->(windows => 2, hidden => 1)), '2 windows, 1 hidden');
    check('windows: 0+2', _app_windows_text($app->(windows => 0, hidden => 2)), '0 windows, 2 hidden');
    check('windows: desktop', _app_windows_text($app->(types => ['DESKTOP'], desktop => 1)),
          'desktop background: not shown');
    check('windows: panel', _app_windows_text($app->(types => ['DOCK'], desktop => 1)), 'panel');
}

# --- the relay's login, URL and --ssh= ---------------------------------------
{
    my $me = _local_user();
    my $T = sub {
        my $t = _relay_target({ @_ });
        return defined $t->{error} ? "error: $t->{error}"
             : join(' | ', $t->{url}, $t->{ssh} // '-');
    };
    my $base = 'ssh -o ConnectTimeout=3 -o StrictHostKeyChecking=accept-new '
             . '-o ServerAliveInterval=3 -o ServerAliveCountMax=2';
    my %own   = (host => 'localhost', disp => ':731', disp_n => 731, local => 1);
    my %nas3  = (host => 'nas3', ip => '192.168.15.3', disp => ':4', disp_n => 4,
                 local => 0, user => 'claude', xpra_user => 'claude');

    check('relay: own desktop here', $T->(%own, user => $me, xpra_user => $me), ':731 | -');
    check('relay: own, owner unknown', $T->(%own), ':731 | -');
    check('relay: another user here', $T->(%own, user => 'wdkc', xpra_user => 'wdkc'),
          "ssh://wdkc\@localhost/731 | $base");
    $SETTINGS = { _user_keys => { wdkc => '/k/wdkc_ed25519', claude => '/k/claude' } };
    check('relay: another user here, with a key', $T->(%own, xpra_user => 'wdkc'),
          "ssh://wdkc\@localhost/731 | $base -i /k/wdkc_ed25519");
    $SETTINGS = {};
    $ssh_user = 'dkc';          # --ssh-user: not who logs in to the socket's owner
    check('relay: remote, the owner logs in', $T->(%nas3),
          "ssh://claude\@nas3/4 | $base -o HostName=192.168.15.3");
    check('relay: xpra_user wins over user', $T->(%nas3, user => 'dkc'),
          "ssh://claude\@nas3/4 | $base -o HostName=192.168.15.3");
    # A host's SSH user is for its desktops whose owner is not known: the
    # owner reaches the socket, another user does not (root aside).
    $SETTINGS = { nas3 => { ssh_user => 'wdkc', ssh_port => 2222 } };
    check('relay: the owner wins over the per-host ssh user (the port stays)', $T->(%nas3),
          "ssh://claude\@nas3/4 | $base -o HostName=192.168.15.3 -p 2222");
    check('relay: per-host ssh user, the owner not known',
          $T->(%nas3, user => '', xpra_user => undef),
          "ssh://wdkc\@nas3/4 | $base -o HostName=192.168.15.3 -p 2222");
    $SETTINGS = { nas3 => { ssh_user => 'root' } };
    check('relay: a per-host root wins over the owner', $T->(%nas3),
          "ssh://root\@nas3/4 | $base -o HostName=192.168.15.3");
    $SETTINGS = { _extra_hosts => [ { name => 'nas3', ip => '192.168.15.3', user => 'kc' } ] };
    check('relay: the owner wins over the Add-host user', $T->(%nas3),
          "ssh://claude\@nas3/4 | $base -o HostName=192.168.15.3");
    check('relay: Add-host user, the owner not known', $T->(%nas3, user => '', xpra_user => undef),
          "ssh://kc\@nas3/4 | $base -o HostName=192.168.15.3");
    $SETTINGS = { _ssh_extra_args => '-C  -Y' };
    $ssh_key = '/k/explicit';
    $no_prompt = 1;             # interactive: no BatchMode even so
    check('relay: --ssh-key, extra args, no BatchMode', $T->(%nas3),
          "ssh://claude\@nas3/4 | $base -i /k/explicit -C -Y -o HostName=192.168.15.3");
    ($ssh_key, $no_prompt) = (undef, undef);
    $SETTINGS = { _user_keys => { claude => '/home/x/my key' } };
    check('relay: a blank in an ssh argument', $T->(%nas3),
          "error: the ssh argument \"/home/x/my key\" has a blank in it, "
          . "and xpra-view's --ssh= cannot quote it");
    $SETTINGS = {};
    check('relay: an added host by its address',
          $T->(%nas3, host => 'vm1', ip => '10.0.0.5', _extra => 1),
          "ssh://claude\@10.0.0.5/4 | $base");
    check('relay: owner unknown', $T->(%nas3, user => '', xpra_user => undef),
          'error: who started its Xvnc is not known');
    check('relay: no display number', $T->(%nas3, disp_n => undef),
          'error: it has no display number');
    $ssh_user = undef;

    # A long user name, which ps cuts short ("kevinca+"): here the owner of
    # the display's socket logs in, whole; elsewhere it is refused, unless
    # the host's SSH user says who.
    my $cut = 'error: ps on nas3 shows the name of the user who started its Xvnc '
            . 'cut short ("kevinca+"): set that user as the SSH user in the '
            . "host's Settings";
    %DISPLAY_OWNER = (731 => $me);
    check('relay: own desktop here, ps cut the name',
          $T->(%own, user => 'kevinca+', xpra_user => 'kevinca+'), ':731 | -');
    %DISPLAY_OWNER = (731 => 'kevincameron');
    check('relay: another user here, ps cut the name',
          $T->(%own, user => 'kevinca+', xpra_user => 'kevinca+'),
          "ssh://kevincameron\@localhost/731 | $base");
    check('relay: the socket\'s owner wins over ps',
          $T->(%own, user => 'wdkc', xpra_user => 'wdkc'),
          "ssh://kevincameron\@localhost/731 | $base");
    %DISPLAY_OWNER = ();
    check('relay: here, no socket, ps cut the name',
          $T->(%own, user => 'kevinca+', xpra_user => 'kevinca+'),
          'error: ps here shows the name of the user who started its Xvnc '
          . 'cut short ("kevinca+"): set that user as the SSH user in the '
          . "host's Settings");
    check('relay: remote, ps cut the name',
          $T->(%nas3, user => 'kevinca+', xpra_user => 'kevinca+'), $cut);
    my $cut32 = ('k' x 31) . '+';
    check('relay: remote, cut at 32',
          $T->(%nas3, user => $cut32, xpra_user => $cut32) =~ /cut short/ ? 1 : 0, 1);
    $SETTINGS = { nas3 => { ssh_user => 'kevincameron' } };
    check('relay: remote, ps cut the name, the host\'s SSH user set',
          $T->(%nas3, user => 'kevinca+', xpra_user => 'kevinca+'),
          "ssh://kevincameron\@nas3/4 | $base -o HostName=192.168.15.3");
    $SETTINGS = {};
    for my $c (['kevinca+', 1], ['systemd+', 1], ['claude', 0], ['kevincameron', 0],
               ['abcdefgh', 0], ['a+', 0], [$cut32, 1], ['k' x 32, 0], [undef, 0]) {
        check('_name_cut(' . ($c->[0] // 'undef') . ')', _name_cut($c->[0]), $c->[1]);
    }
    my $X = _xpra_vnc_attach_cmd({ %nas3, user => 'kevinca+', xpra_user => 'kevinca+' });
    check('xpra attach: remote, ps cut the name', "error: $X->{error}", $cut);
}

# --- display :N's owner, as its socket in /tmp/.X11-unix says ----------------
{
    my ($sock) = grep { -S $_ || -e $_ } glob('/tmp/.X11-unix/X*');
    if ($sock && $sock =~ /X(\d+)\z/) {
        my $n = $1;
        check("_display_owner($n)", _display_owner_real($n), scalar getpwuid((stat $sock)[4]));
    } else {
        print "skip _display_owner on a display: /tmp/.X11-unix has none\n";
    }
    my $none = 0;
    $none++ while -e "/tmp/.X11-unix/X" . (98765 + $none);
    check('_display_owner of no display', _display_owner_real(98765 + $none), undef);
}

# --- shell words, as xpra's shlex.split takes them back ----------------------
{
    check('_sh_word plain', _sh_word('-oHostName=192.168.1.3'), '-oHostName=192.168.1.3');
    check('_sh_word path',  _sh_word('/home/u/.ssh/id_ed25519'), '/home/u/.ssh/id_ed25519');
    check('_sh_word blank', _sh_word('/home/x/my key'), "'/home/x/my key'");
    check('_sh_word quote', _sh_word("it's"), q{'it'\''s'});
    check('_sh_word empty', _sh_word(''), "''");
    check('_sh_word $ " \\', _sh_word('a$b"c\\d'), q{'a$b"c\\d'});
}

# --- Xpra attach on a vnc+xpra row: the stock client's command ---------------
{
    my $me = _local_user();
    my $X = sub {
        my $x = _xpra_vnc_attach_cmd({ @_ });
        return defined $x->{error} ? "error: $x->{error}"
             : join(' ', @{ $x->{cmd} }) . " | ssh $x->{ssh}";
    };
    my $base = 'ssh -o ConnectTimeout=3 -o StrictHostKeyChecking=accept-new '
             . '-o ServerAliveInterval=3 -o ServerAliveCountMax=2';
    my %own  = (host => 'localhost', disp => ':731', disp_n => 731, local => 1,
                kind => 'vnc', xpra_sock => 1);
    my %nas3 = (host => 'nas3', ip => '192.168.15.3', disp => ':4', disp_n => 4,
                local => 0, kind => 'vnc', xpra_sock => 1, user => 'claude',
                xpra_user => 'claude');

    $SETTINGS = {};
    check('xpra attach: own desktop here', $X->(%own, user => $me, xpra_user => $me),
          'xpra attach :731 | ssh 0');
    $SETTINGS = { '*' => { dpi => 96 } };
    check('xpra attach: --dpi', $X->(%own), 'xpra attach --dpi=96 :731 | ssh 0');
    $SETTINGS = { '*' => { dpi => 96 }, localhost => { dpi => 120 } };
    check('xpra attach: the host\'s --dpi', $X->(%own), 'xpra attach --dpi=120 :731 | ssh 0');
    $SETTINGS = { _user_keys => { wdkc => '/k/wdkc' } };
    check('xpra attach: another user here',
          $X->(%own, user => 'wdkc', xpra_user => 'wdkc'),
          "xpra attach --ssh=$base -i /k/wdkc ssh://wdkc\@localhost/731 | ssh 1");
    $SETTINGS = {};
    $ssh_user = 'dkc';          # --ssh-user: not who logs in to the socket's owner
    check('xpra attach: remote, the owner logs in', $X->(%nas3),
          "xpra attach --ssh=$base -o HostName=192.168.15.3 ssh://claude\@nas3/4 | ssh 1");
    $SETTINGS = { nas3 => { ssh_user => 'wdkc', ssh_port => 2222, dpi => 144 } };
    check('xpra attach: per-host port and dpi; the owner, not the per-host user', $X->(%nas3),
          "xpra attach --ssh=$base -o HostName=192.168.15.3 -p 2222 --dpi=144 "
          . "ssh://claude\@nas3/4 | ssh 1");
    my $key = "/home/x/my key's";
    $SETTINGS = { _user_keys => { claude => $key } };
    my $x = _xpra_vnc_attach_cmd({ %nas3 });
    my $want = "$base -i '/home/x/my key'\\''s' -o HostName=192.168.15.3";
    check('xpra attach: a blank in an ssh argument is quoted', $X->(%nas3),
          "xpra attach --ssh=$want ssh://claude\@nas3/4 | ssh 1");
    # ... as xpra splits it again (Python's shlex.split, as xpra does).
    my ($ssh_arg) = grep { /^--ssh=/ } @{ $x->{cmd} || [] };
    $ssh_arg //= '';
    $ssh_arg =~ s/^--ssh=//;
    my @words = ('ssh', ssh_opts(interactive => 1, key_user => 'claude'),
                 '-o', 'HostName=192.168.15.3');
    if (open my $py, '-|', 'python3', '-c',
            'import shlex, sys; print("\0".join(shlex.split(sys.argv[1])), end="")',
            $ssh_arg) {
        my $split = do { local $/; <$py> };
        close $py;
        check('xpra attach: shlex.split gives the words back',
              join('|', split /\0/, $split // ''), join('|', @words));
    } else {
        print "skip shlex.split check: cannot run python3\n";
    }
    $SETTINGS = {};
    check('xpra attach: an added host by its address',
          $X->(%nas3, host => 'vm1', ip => '10.0.0.5', _extra => 1),
          "xpra attach --ssh=$base ssh://claude\@10.0.0.5/4 | ssh 1");
    check('xpra attach: owner unknown', $X->(%nas3, user => '', xpra_user => undef),
          'error: who started its Xvnc is not known');
    $ssh_user = undef;
}

# --- the rows' menus ----------------------------------------------------------
{
    my $menu = sub { my ($d, $a, $def) = _row_actions({ @_ }); [join(', ', @$d), join(', ', @$a), $def] };
    my $m = $menu->(kind => 'vnc', xpra_sock => 1, host => 'localhost', disp_n => 731);
    check('menu: vnc+xpra, detached', $m->[0],
          'Attach, Xpra attach, Secure VNC, Insecure VNC, X11-VNC, Kill x11vnc, ---, '
          . 'SSH, Apps, Settings, ---, Edit, Export, Hide, Probe, Show last log');
    check('menu: vnc+xpra, attached', $m->[1],
          'Disconnect, Force kill, KILL, Relay apps..., Secure VNC, Insecure VNC, X11-VNC, '
          . 'Kill x11vnc, ---, SSH, Apps, Settings, ---, Edit, Export, Hide, Probe, Show last log');
    check('menu: vnc+xpra, attached default', $m->[2], 'Disconnect');
    $m = $menu->(kind => 'vnc', host => 'localhost', disp_n => 5);
    check('menu: vnc, detached', $m->[0],
          'Attach, Secure VNC, Insecure VNC, X11-VNC, Kill x11vnc, ---, '
          . 'SSH, Apps, Settings, ---, Edit, Export, Hide, Probe, Show last log');
    check('menu: vnc, attached', $m->[1],
          'Disconnect, Force kill, KILL, Secure VNC, Insecure VNC, X11-VNC, '
          . 'Kill x11vnc, ---, SSH, Apps, Settings, ---, Edit, Export, Hide, Probe, Show last log');
    $m = $menu->(kind => 'vnc', xpra_sock => 1, _remmina => 1, _extra => 1, host => 'h');
    check('menu: remmina, added host', join(' | ', @$m[1, 2]),
          'Force kill, KILL, Relay apps..., Secure VNC, Insecure VNC, X11-VNC, Kill x11vnc, '
          . '---, SSH, Apps, Settings, ---, Edit, Export, Hide, Remove, Probe, Show last log | Secure VNC');
    $m = $menu->(kind => 'xpra', xpra_sock => 1, host => 'h');
    check('menu: xpra (no Xpra attach, no Relay apps)',
          (grep { /Xpra attach|Relay apps/ } split /, /, "$m->[0], $m->[1]") ? 'has' : 'none', 'none');
}

# --- the action a row runs by default (its remembered one) ----------------------
{
    my %xv  = (kind => 'vnc', xpra_sock => 1, host => 'localhost', disp_n => 731);
    my %vnc = (kind => 'vnc', host => 'localhost', disp_n => 5);
    my %x   = (kind => 'X', host => 'localhost', disp_n => 0);
    my $def = sub { my %s = @_; my ($d) = _row_actions(\%s); _remembered_action(\%s, $d) };
    check('key: vnc+xpra', _last_action_key(\%xv), "localhost\t731");
    check('key: vnc', _last_action_key(\%vnc), 'localhost');
    $SETTINGS = {};
    check('default: vnc+xpra, nothing remembered', $def->(%xv), 'Attach');
    check('default: X, nothing remembered', $def->(%x), 'Secure VNC');
    # The VNC viewer, picked on another desktop of the host (another user's
    # plain VNC desktop): that desktop's default, never the vnc+xpra one's.
    $SETTINGS = { _last_action => { localhost => 'Secure VNC' } };
    check('default: vnc, the host remembers Secure VNC', $def->(%vnc), 'Secure VNC');
    check('default: vnc+xpra, the host remembers Secure VNC', $def->(%xv), 'Attach');
    $SETTINGS = { _last_action => { localhost => 'Xpra attach', "localhost\t5" => 'X11-VNC' } };
    check('default: vnc+xpra, the host remembers Xpra attach', $def->(%xv), 'Attach');
    check('default: vnc, another display remembers', $def->(%vnc), 'Attach');
    # Its own remembered action, if its menu has it.
    $SETTINGS = { _last_action => { "localhost\t731" => 'Xpra attach' } };
    check('default: vnc+xpra, its own Xpra attach', $def->(%xv), 'Xpra attach');
    $SETTINGS = { _last_action => { "localhost\t731" => 'Relay apps...' } };
    check('default: vnc+xpra, its own, not in its menu', $def->(%xv), 'Attach');
    $SETTINGS = { _last_action => { "localhost\t731" => 'Secure VNC' } };
    check('default: vnc+xpra, its own Secure VNC', $def->(%xv), 'Secure VNC');
    # Where an action is remembered.
    $SETTINGS = {};
    _bump_usage({ %xv }, 'Attach');
    _bump_usage({ %vnc }, 'Insecure VNC');
    check('remembered: per display and per host',
          join(' | ', map { "$_=$SETTINGS->{_last_action}{$_}" } sort keys %{ $SETTINGS->{_last_action} }),
          "localhost=Insecure VNC | localhost\t731=Attach");
    check('remembered: usage counts the host', $SETTINGS->{_usage}{localhost}, 2);
    check('default: vnc+xpra after the plain desktop\'s action', $def->(%xv), 'Attach');
    $SETTINGS = {};
}

# --- what a row holds: everything it starts, until it has gone ---------------
{
    my $s = { kind => 'vnc', xpra_sock => 1, host => 'localhost', disp => ':731', disp_n => 731 };
    my $sets = 0;
    my $default = 'Attach';
    $s->{_set_actions}      = sub { $sets++ };
    $s->{_actions_attached} = ['Disconnect'];
    $s->{_attached_default} = \do { my $d = 'Disconnect' };
    $s->{_detached_default} = \$default;
    my $gone = { %$s, host => 'gone' };
    @sessions = ($s);
    @SPAWNED = ();

    check('start: a session no longer listed', _row_start($gone, 'Attach', 'Relay apps', 'relay', 'xpra-view', ':731'), undef);
    check('start: ... starts nothing', scalar @SPAWNED, 0);
    check('start: ... remembers nothing', exists $SETTINGS->{_last_action} ? 'yes' : 'no', 'no');

    my $r1 = _row_start($s, 'Attach', 'Relay apps', 'relay', 'xpra-view', '--app=@1', ':731');
    check('start: the relay is shown', $s->{pid}, $r1);
    check('start: a relay', _relay_running($s), 'relay');
    check('start: the row shows its attached actions', $sets, 1);
    check('start: remembered as Attach', $SETTINGS->{_last_action}{"localhost\t731"} . " $default", 'Attach Attach');
    my $v1 = _row_start($s, 'Secure VNC', 'Secure VNC', undef, 'net-vnc', 'localhost:731');
    check('start: a VNC viewer beside the relay', join(' ', _row_pids($s)), "$v1 $r1");
    check('start: the relay is still held', _relay_running($s), 'relay');
    check('start: the viewer is a viewer', join(' ', _row_viewers($s)), $v1);
    check('start: remembered', $default, 'Secure VNC');
    my $v2 = _row_start($s, 'Attach', 'Whole desktop (VNC)', undef, 'net-vnc', 'localhost:731');
    check('start: another viewer', join(' ', _row_pids($s)), "$v2 $r1 $v1");
    check('start: what was run', join(' | ', map { join(' ', @$_) } @SPAWNED),
          'Relay apps xpra-view --app=@1 :731 | Secure VNC net-vnc localhost:731 | '
          . 'Whole desktop (VNC) net-vnc localhost:731');

    # The relay is stopped (_stop_relay_then): the viewers stay.
    _row_forget($s, $r1);
    check('forget: the relay', join(' ', _row_pids($s)), "$v2 $v1");
    check('forget: no relay held', _relay_running($s), '');
    # The viewer shown goes: the other takes its place.
    _row_forget($s, $v2);
    check('forget: the one shown', $s->{pid} . ' ' . join(' ', @{ $s->{_others} || [] }), "$v1 ");
    my $x1 = _row_start($s, 'Xpra attach', 'Xpra attach', 'xpra', 'xpra', 'attach', ':731');
    check('start: the stock client', _relay_running($s), 'xpra');
    my $r2 = _row_start($s, 'Attach', 'Relay apps', 'relay', 'xpra-view', ':731');
    check('start: a relay after the stock client', _relay_running($s) . ' ' . ($s->{_xpra_pid} // '-'), 'relay -');
    check('disconnect: all of them', join(' ', sort { $a <=> $b } _disconnect_pids($s)),
          join(' ', sort { $a <=> $b } $v1, $x1, $r2));
    _row_forget($s, $_) for $x1, $r2, $v1;
    check('forget: all', join(' ', _row_pids($s)) . '|' . (exists $s->{_others} ? 'others' : '')
                         . '|' . ($s->{pid} // 'none'), '||none');

    # Viewers that remmina shows (the one process of every remmina
    # connection), one or more, when the row holds nothing else:
    # Disconnect stops them, as it always did.
    my $rv = _row_start($s, 'Secure VNC', 'Secure VNC', undef, 'remmina-net-vnc', 'localhost:731');
    check('disconnect: remmina alone', join(' ', _disconnect_pids($s)), $rv);
    my $rv2 = _row_start($s, 'Secure VNC', 'Secure VNC', undef, 'remmina-net-vnc', 'localhost:731');
    check('disconnect: remmina viewers alone', join(' ', sort { $a <=> $b } _disconnect_pids($s)),
          join(' ', sort { $a <=> $b } $rv, $rv2));
    _row_forget($s, $rv2);
    # Beside something else, Disconnect leaves it; it goes from the row as
    # any other.
    my $r3 = _row_start($s, 'Attach', 'Relay apps', 'relay', 'xpra-view', ':731');
    check('disconnect: not remmina', join(' ', _disconnect_pids($s)), $r3);
    check('disconnect: Force kill and KILL take it', join(' ', _row_pids($s)), "$r3 $rv");
    _row_forget($s, $r3);
    check('disconnect: remmina alone again', join(' ', _disconnect_pids($s)), $rv);
    _row_forget($s, $rv);
    check('forget: remmina', exists $s->{_remmina_pids} ? 'kept' : 'gone', 'gone');
    check('disconnect: nothing held', scalar(() = _disconnect_pids($s)), 0);
    @sessions = ();
}

# --- a session that leaves the list: its widgets and its dialog go -------------
{
    my @w = map { FakeWidget->new($_) } qw(menu run host);
    my $dialog = FakeWidget->new('dialog');
    my $s = { _widgets => [@w], _relay_dialog => $dialog };
    _drop_session_ui($s);
    check('drop: widgets destroyed', join(' ', map { $_->{destroyed} } @w), '1 1 1');
    check('drop: dialog destroyed', $dialog->{destroyed}, 1);
    check('drop: forgotten', join(' ', sort keys %$s), '');
    my $closed = FakeWidget->new('closed dialog');
    $closed->destroy;
    _drop_session_ui({ _relay_dialog => $closed });
    check('drop: a dialog already closed is left alone', $closed->{destroyed}, 1);
    _drop_session_ui({});
    check('drop: nothing to drop', 1, 1);
}

# --- what the xpra-view here can do (its --help) ------------------------------
{
    my $dir = tempdir(CLEANUP => 1);
    my $script = sub {
        my ($name, $body) = @_;
        open my $fh, '>', "$dir/$name" or die "units.pl: $dir/$name: $!\n";
        print $fh "#!/bin/sh\n$body\n";
        close $fh;
        chmod 0755, "$dir/$name";
        return "$dir/$name";
    };
    local $ENV{XPRA_VIEW} = $script->('new', q{echo '  --list   print' >&2; echo '  --choose   a window' >&2});
    check('has --list',    _xpra_view_has('--list'), 1);
    check('has --choose',  _xpra_view_has('--choose'), 1);
    check('no --chooser',  _xpra_view_has('--chooser'), 0);
    check('no --app',      _xpra_view_has('--app'), 0);
    $ENV{XPRA_VIEW} = $script->('old', q{echo 'usage: xpra-view [options] SERVER' >&2; echo '  --ssh=COMMAND' >&2});
    check('old: no --list', _xpra_view_has('--list'), 0);
    $ENV{XPRA_VIEW} = "$dir/missing";
    check('cannot run: unknown', _xpra_view_has('--list'), undef);
    $ENV{XPRA_VIEW} = $script->('hangs', q{exec sleep 60});
    my $t0 = time;
    check('hangs: unknown', _xpra_view_has('--list'), undef);
    check('hangs: given up within 7 s', (time - $t0 <= 7 ? 1 : 0), 1);
    check('hangs: killed', (`pgrep -f '^sleep 60\$' -P $$` eq '' ? 1 : 0), 1);
}

# --- the address a host is reached at (net-mgr lists several) -----------------
{
    check('ip4: an address', _ip4_int('192.168.223.117'), 0xc0a8df75);
    check('ip4: not one', _ip4_int('192.168.300.1'), undef);
    my $nets = _parse_nets(
        "1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever\n",
        "2: enp4s0    inet 192.168.223.117/24 brd 192.168.223.255 scope global enp4s0\n",
        "3: wlo1    inet 192.168.15.135/24 brd 192.168.15.255 scope global dynamic wlo1\n");
    check('nets: ip -o -4 addr, loopback left out', scalar(@$nets), 2);
    check('nets: 192.168.223.0/24', join(',', @{ $nets->[0] }), join(',', 0xc0a8df00, 0xffffff00));
    my $bsd = _parse_nets("\tinet 10.1.2.3 netmask 0xffff0000 broadcast 10.1.255.255\n",
                          "        inet 172.16.5.4  netmask 255.255.255.0  broadcast 172.16.5.255\n",
                          "          inet addr:10.9.8.7  Bcast:10.9.8.255  Mask:255.255.255.0\n");
    check('nets: ifconfig, three ways', join(' ', map { sprintf '%08x/%08x', @$_ } @$bsd),
          '0a010000/ffff0000 ac100500/ffffff00 0a090800/ffffff00');
    check('on a local net', _on_local_net('192.168.15.104', $nets), 1);
    check('not on a local net', _on_local_net('192.168.0.99', $nets), 0);
    # nas3 as net-mgr lists it, seen from clevo-lx: its first interface
    # has 192.168.0.99 (which does not answer from there) besides
    # 192.168.223.221.
    my $nas3 = [['192.168.0.99', '192.168.223.221'], ['192.168.223.220'], ['192.168.15.104']];
    check('pick: the first address on a local net', _pick_ssh_ip($nas3, $nets), '192.168.223.221');
    check('pick: none on a local net: as before', _pick_ssh_ip($nas3, []), '192.168.0.99');
    check('pick: an interface without addresses passed over',
          _pick_ssh_ip([[], ['10.0.0.5', '10.0.0.7']], []), '10.0.0.5');
    check('pick: no address', _pick_ssh_ip([[], []], $nets), undef);
    # clevo-lx as net-mgr lists it: an address it no longer has first.
    my $clevo = [['192.168.223.128'], ['192.168.223.250'], ['192.168.223.117'], ['192.168.15.230']];
    check('machine: this one, by an address of ours',
          join(' ', _machine_ip($clevo, { '192.168.223.117' => 1, '192.168.15.135' => 1 }, $nets)),
          '192.168.223.117 1');
    check('machine: another, at an address it can be reached at',
          join(' ', _machine_ip($nas3, { '192.168.223.117' => 1 }, $nets)), '192.168.223.221 0');
}

{
    # A host whose VNC desktops the user said serve Xpra (Add/Edit host,
    # Settings): _extra_hosts entry with xpra, by name or address.
    $SETTINGS = { _extra_hosts => [ { name => 'nas3', ip => '192.168.223.221', xpra => 1, disp => 4 },
                                    { name => 'lenny', ip => 'lenny' } ] };
    check('xpra setting: by name', join(' ', map { $_ // '-' } _host_xpra_forced('nas3', undef)), '1 4');
    check('xpra setting: by address', join(' ', map { $_ // '-' } _host_xpra_forced('x', '192.168.223.221')), '1 4');
    check('xpra setting: a host without it', join(' ', map { $_ // '-' } _host_xpra_forced('lenny', 'lenny')), '0 -');
    check('xpra setting: no such host', join(' ', map { $_ // '-' } _host_xpra_forced('other', undef)), '0 -');
    my $vnc = { host => 'nas3', disp => ':2', disp_n => 2, kind => 'vnc', vnc_port => 5902 };
    _apply_xpra_setting($vnc);
    check('xpra setting: a VNC desktop is vnc+xpra', _kind_label($vnc), 'vnc+xpra');
    my $pinned = { host => 'nas3', disp => ':4', disp_n => 4, kind => 'X', apps => '(root display)' };
    _apply_xpra_setting($pinned);
    check('xpra setting: the pinned display, taken for plain X, is vnc+xpra',
          join(' ', _kind_label($pinned), $pinned->{vnc_port}, $pinned->{apps}), 'vnc+xpra 5904 (vnc)');
    my $x0 = { host => 'nas3', disp => ':0', disp_n => 0, kind => 'X' };
    _apply_xpra_setting($x0);
    check('xpra setting: another plain X display stays X', _kind_label($x0), 'X');
    my $xp = { host => 'nas3', disp => ':20', disp_n => 20, kind => 'xpra' };
    _apply_xpra_setting($xp);
    check('xpra setting: an xpra session stays xpra', _kind_label($xp), 'xpra');
    my $other = { host => 'lenny', disp => ':2', disp_n => 2, kind => 'vnc' };
    _apply_xpra_setting($other);
    check('xpra setting: not on a host without it', _kind_label($other), 'vnc');
    my $menu = join ',', @{ (_row_actions($pinned))[0] };
    check('xpra setting: its menu has Attach and Xpra attach', $menu =~ /^Attach,Xpra attach,/ ? 1 : 0, 1);
    # taken away: back as they were
    $SETTINGS->{_extra_hosts}[0]{xpra} = 0;
    _apply_xpra_setting($_) for $vnc, $pinned;
    check('xpra setting taken away: the VNC desktop is vnc again', _kind_label($vnc), 'vnc');
    check('xpra setting taken away: the pinned display is X again, as it was',
          join(' ', _kind_label($pinned), $pinned->{apps}), 'X (root display)');
    # a row found to be vnc+xpra by the probe is left so
    my $found = { host => 'lenny', disp => ':3', disp_n => 3, kind => 'vnc', xpra_sock => 1 };
    _apply_xpra_setting($found);
    check('xpra setting: what the probe found stays', _kind_label($found), 'vnc+xpra');
}

# --- a host added by hand for two displays, each with its user ----------------
{
    my $save = $SETTINGS;
    $SETTINGS = { _extra_hosts => [
        { name => 'nas3', ip => 'nas3', disp => 2, user => 'wdkc', xpra => 1 },
        { name => 'nas3', ip => 'nas3', disp => 4, user => 'claude', inner_disp => 7 },
    ] };
    check('per display: :2 logs in as its user', _host_login_user('nas3', 'nas3', 2), 'wdkc');
    check('per display: :4 logs in as its user', _host_login_user('nas3', 'nas3', 4), 'claude');
    check('per display: :3 has none (no other display\'s user)',
          _host_login_user('nas3', 'nas3', 3) // 'undef', 'undef');
    check('per display: the entry of :4', _extra_entry_for('nas3', undef, 4)->{inner_disp}, 7);
    check('per display: two entries', scalar(my @e = _extra_entries('nas3', 'nas3')), 2);
    # the Settings override is for the host: a display's own user wins over it
    $SETTINGS->{nas3} = { ssh_user => 'dkc' };
    check('per display: its own user wins over Settings', _host_login_user('nas3', 'nas3', 4), 'claude');
    check('per display: Settings for the rest', _host_login_user('nas3', 'nas3', 3), 'dkc');
    delete $SETTINGS->{nas3};
    # an entry for the whole host speaks for the displays with none of their own
    push @{ $SETTINGS->{_extra_hosts} }, { name => 'nas3', ip => 'nas3', user => 'kc' };
    check('per display: the whole host\'s user for :3', _host_login_user('nas3', 'nas3', 3), 'kc');
    check('per display: :2 still its own', _host_login_user('nas3', 'nas3', 2), 'wdkc');
    check('per display: no display asked: the whole host\'s', _host_login_user('nas3', 'nas3'), 'kc');
    pop @{ $SETTINGS->{_extra_hosts} };
    # the Xpra setting of :2's entry: forced for the host, pinned as asked
    check('per display: xpra forced, pin of :2', join(',', map { $_ // 'undef' } _host_xpra_forced('nas3', 'nas3', 2)), '1,2');
    check('per display: xpra forced, :4 asked: :2\'s pin', join(',', map { $_ // 'undef' } _host_xpra_forced('nas3', 'nas3', 4)), '1,2');
    # a desktop with no entry of its own: its owner logs in
    my $r = { host => 'nas3', ip => 'nas3', disp_n => 5, user => 'kc', local => 0 };
    _owner_login($r);
    check('per display: a desktop with no entry: its owner', $r->{_attach_as} // 'undef', 'kc');
    my $l = { host => 'lenny', ip => 'lenny', disp_n => 5, user => 'kc', local => 0 };
    _owner_login($l);
    check('per display: not on a host without pinned entries', $l->{_attach_as} // 'undef', 'undef');
    $SETTINGS = $save;
}

# --- the ssh the stock xpra runs (--ssh=) ------------------------------------
{
    my ($save_bin, $save_path) = ($XPRA_BIN, $ENV{PATH});
    $XPRA_SSH = undef;
    check('xpra ssh: here, plain ssh', _xpra_ssh(), 'ssh');
    my $rt = _relay_target({ host => 'nas3', ip => '192.168.15.3', disp => ':4', disp_n => 4,
                             local => 0, user => 'claude', xpra_user => 'claude' }, quote => 1);
    check('xpra ssh: the relay\'s --ssh= starts with it', ($rt->{ssh} // '') =~ /^ssh -o / ? 1 : 0, 1);
    # Cygwin with Windows' Xpra: Cygwin's ssh, by its Windows path
    my $dir = tempdir(CLEANUP => 1);
    for (['cygpath', "#!/bin/sh\necho C:/cygwin64/bin/ssh.exe\n"], ['ssh', "#!/bin/sh\n"]) {
        open my $f, '>', "$dir/$_->[0]" or die; print $f $_->[1]; close $f; chmod 0755, "$dir/$_->[0]";
    }
    {
        local $^O = 'cygwin';
        local $ENV{PATH} = "$dir:$save_path";
        $XPRA_BIN = '/cygdrive/c/Program Files/Xpra-x86_64_7.0.1-r0/Xpra_cmd.exe';
        $XPRA_SSH = undef;
        check('xpra ssh: Cygwin, Windows Xpra: Cygwin\'s ssh', _xpra_ssh(), 'C:/cygwin64/bin/ssh.exe');
        $rt = _relay_target({ host => 'nas3', ip => '192.168.15.3', disp => ':4', disp_n => 4,
                              local => 0, user => 'claude', xpra_user => 'claude' }, quote => 1);
        check('xpra ssh: the relay\'s --ssh= for it', ($rt->{ssh} // '') =~ m{^C:/cygwin64/bin/ssh\.exe -o } ? 1 : 0, 1);
        $rt = _relay_target({ host => 'nas3', ip => '192.168.15.3', disp => ':4', disp_n => 4,
                              local => 0, user => 'claude', xpra_user => 'claude' });
        check('xpra ssh: xpra-view\'s --ssh= keeps plain ssh', ($rt->{ssh} // '') =~ /^ssh -o / ? 1 : 0, 1);
        $XPRA_BIN = '/usr/bin/xpra';
        $XPRA_SSH = undef;
        check('xpra ssh: Cygwin\'s own xpra: plain ssh', _xpra_ssh(), 'ssh');
    }
    ($XPRA_BIN, $XPRA_SSH) = ($save_bin, undef);
}

# --- host files: Xpra session files and find-xpra's own form ------------------
{
    my $dir = tempdir(CLEANUP => 1);
    my $put = sub { my ($n, $t) = @_; open my $f, '>', "$dir/$n" or die; print $f $t; close $f; "$dir/$n" };
    my $H = sub { my ($h, $e) = _read_host_file(@_);
                  $h ? join(',', map { "$_=$h->{$_}" } grep { $_ ne '_file' } sort keys %$h) : "ERR $e" };
    check('host file: an Xpra session file',
          $H->($put->('mailhub-thunderbird.xpra', "# comment\r\nmode=ssh\r\nhost=127.0.0.1\r\nssh-port=2222\r\n"
                      . "username=tb\r\nssh=C:\\cygwin64\\bin\\ssh.exe\r\nautoconnect=no\r\n")),
          'ip=127.0.0.1,name=mailhub-thunderbird,ssh_port=2222,user=tb');
    check('host file: Xpra\'s port is the display in ssh mode, _ in keys',
          $H->($put->('x.xpra', "mode=ssh\nhost=nas3\nssh_port=22\nport=4\n")), 'disp=4,ip=nas3,name=x');
    check('host file: find-xpra\'s own keys',
          $H->($put->('h.host', "name = lenny\nip=192.168.15.9\nuser='kc'\ndisplay=:4\ninner-display=0\nxpra=yes\n")),
          'disp=4,inner_disp=0,ip=192.168.15.9,name=lenny,user=kc,xpra=1');
    check('host file: not ssh', $H->($put->('t.xpra', "mode=tcp\nhost=a\n")), 'ERR mode=tcp: only ssh hosts can be added');
    check('host file: no host', $H->($put->('n.xpra', "mode=ssh\nusername=x\n")), 'ERR no host= (or ip=) in it');
    check('host file: bad port', $H->($put->('p.xpra', "host=a\nssh-port=70000\n")), 'ERR ssh-port=70000 is not a port');
    check('host file: bad host', $H->($put->('b.xpra', "host=a;rm -rf\n")), 'ERR host=a;rm -rf is not a host name or address');
    check('host file: missing', ($H->("$dir/none.xpra") =~ /^ERR cannot read it/) ? 1 : 0, 1);

    # its ssh port: in ssh's -p and in Xpra's URL; Settings win over the file
    my $save = $SETTINGS;
    $SETTINGS = {};
    %FILE_SSH_PORT = ('mailhub' => 2222);
    @FILE_HOSTS = ({ name => 'mailhub', ip => '127.0.0.1', user => 'tb', ssh_port => 2222, _file => 'x' });
    check('host file: port', _host_ssh_port('mailhub', '127.0.0.1'), 2222);
    check('host file: no port for another name at the address', _host_ssh_port('other', '127.0.0.1') // 'undef', 'undef');
    check('host file: ssh -p', join(' ', ssh_target({ name => 'mailhub', ip => '127.0.0.1', _extra => 1, ssh_user => 'tb' })),
          '-p 2222 tb@127.0.0.1');
    check('host file: its user', _host_login_user('mailhub', '127.0.0.1', 100), 'tb');
    my @a = _attach_cmd({ host => 'mailhub', ip => '127.0.0.1', disp => ':100', _extra => 1, _attach_as => 'tb' });
    check('host file: Xpra attach URL with the port', $a[-1], 'ssh://tb@127.0.0.1:2222/100');
    $SETTINGS = { mailhub => { ssh_port => 2223 } };
    check('host file: Settings\' port wins', _host_ssh_port('mailhub', '127.0.0.1'), 2223);
    $SETTINGS = { nas3 => { ssh_port => 22 } };
    @a = _attach_cmd({ host => 'nas3', ip => 'nas3', disp => ':2', _extra => 1, _attach_as => 'wdkc' });
    check('attach: port 22 is left out', $a[-1], 'ssh://wdkc@nas3/2');

    # Export: a row as a host file, which reads back as the same host
    $SETTINGS = {};
    %FILE_SSH_PORT = ('zmc2' => 2222);
    @FILE_HOSTS = ({ name => 'zmc2', ip => '192.168.223.201', user => 'tb', ssh_port => 2222, _file => 'x' });
    my $E = sub { my ($t) = @_; my @l = grep { !/^#/ } split /\n/, $t; join(' ', @l) };
    my $t = _export_text({ host => 'zmc2', ip => '192.168.223.201', disp => ':100', _extra => 1 }, 'here');
    check('export: an added host', $E->($t),
          'name=zmc2 mode=ssh host=192.168.223.201 ssh-port=2222 username=tb port=100');
    check('export: says how to load it', ($t =~ /^# .*Load file.*\n# as ~\/\.config\/find-xpra\/hosts\.d\/zmc2\.xpra/m) ? 1 : 0, 1);
    check('export: reads back', $H->($put->('zmc2.xpra', $t)),
          'disp=100,ip=192.168.223.201,name=zmc2,ssh_port=2222,user=tb');
    @FILE_HOSTS = (); %FILE_SSH_PORT = ();
    $t = _export_text({ host => 'localhost', ip => undef, disp => ':7', local => 1, user => 'kc' }, 'p620a');
    check('export: a local row is this machine by name', $E->($t), 'name=p620a mode=ssh host=p620a username=kc port=7');
    check('export: and says so', ($t =~ /^# It is on p620a itself/m) ? 1 : 0, 1);
    $ssh_user = 'claude';
    $t = _export_text({ host => 'nas3', ip => '192.168.15.3', disp => ':4' }, 'here');
    check('export: a found host, the login used here', $E->($t), 'name=nas3 mode=ssh host=192.168.15.3 username=claude port=4');
    $ssh_user = undef;
    $t = _export_text({ host => 'odd name', ip => '10.0.0.5', disp => 'x', xpra_user => 'bob;x' }, 'here');
    check('export: no odd name, user or display', $E->($t), 'name=odd-name mode=ssh host=10.0.0.5');
    ($SETTINGS, @FILE_HOSTS, %FILE_SSH_PORT) = ($save);
}

# --- the key files of the Keys button: -i for every ssh, Attach's too ---------
{
    my $save = $SETTINGS;
    my $dir = File::Temp::tempdir(CLEANUP => 1);
    my $usb = "$dir/USB DRIVE";
    mkdir $usb or die "units.pl: $usb: $!\n";
    for my $f ("$dir/id_a", "$usb/id_b") { open my $k, '>', $f or die; close $k }
    local $ENV{HOME} = $dir;
    $ssh_user = undef;
    $ssh_key  = undef;
    $SETTINGS = { _key_files => ['~/id_a', "$dir/gone/id_x", "$usb/id_b", '', '~/id_a'] };
    check('keys: those there, ~ as HOME, the one not there passed over',
          join('|', _key_files()), "$dir/id_a|$usb/id_b|$dir/id_a");
    check('keys: ssh -i each once', join('|', _key_opts()),
          "-i|$dir/id_a|-i|$usb/id_b");
    $ssh_key = '/k/cli';
    $SETTINGS->{_user_keys} = { wdkc => '/k/wdkc' };
    check('keys: --ssh-key first', join('|', _key_opts()),
          "-i|/k/cli|-i|$dir/id_a|-i|$usb/id_b");
    check('keys: a login\'s own key, --ssh-key, then the list',
          join('|', _key_opts(key_user => 'wdkc')),
          "-i|/k/wdkc|-i|/k/cli|-i|$dir/id_a|-i|$usb/id_b");
    $ssh_key = undef;
    my $o = join('|', ssh_opts());
    check('keys: in ssh_opts', ($o =~ /\Q-i|$dir\/id_a|-i|$usb\/id_b\E/) ? 1 : 0, 1);
    my @a = _attach_cmd({ host => 'nas3', ip => '192.168.15.104', disp => ':2' });
    my ($sa) = grep { /^--ssh=/ } @a;
    check('keys: in Attach\'s --ssh=, a blank quoted', $sa,
          "--ssh=ssh -o HostName=192.168.15.104 -i $dir/id_a -i '$usb/id_b'");
    $SETTINGS = { _key_files => ["$dir/gone/id_x"] };
    @a = _attach_cmd({ host => 'nas3', ip => 'nas3', disp => ':2', _extra => 1 });
    check('keys: none there, no --ssh= at all', scalar(grep { /^--ssh=/ } @a), 0);
    $SETTINGS = { _key_files => 'not a list' };
    check('keys: a _key_files that is no list is none', scalar(my @n = _key_files()), 0);
    $SETTINGS = $save;
}

# --- About's Check version ---------------------------------------------------
{
    my $main = '871b6e68d3e847d3f9f487bf2e965658f078a55a';
    my $old  = 'c3edace0000000000000000000000000000000000';
    my $V = sub { my ($st, $t) = _version_verdict(@_); "$st: $t" };
    check('version: up to date', $V->('871b6e6', $main, $main, '/src/xt'),
          'current: Up to date: main on GitHub is 871b6e6, as this is.');
    check('version: TAG-N-gSHA, up to date', ($V->('v1-3-g871b6e6', $main, undef, '/s') =~ /^current/) ? 1 : 0, 1);
    check('version: -dirty, up to date', ($V->('871b6e6-dirty', $main, undef, '/s') =~ /^current/) ? 1 : 0, 1);
    check('version: behind, the checkout has it', $V->('c3edace', $main, $main, '/src/xt'),
          "behind: Newer on GitHub: main is 871b6e6, this is c3edace.\nThe checkout /src/xt has it: make && make install there.");
    check('version: behind, the checkout too', $V->('c3edace', $main, $old, '/src/xt'),
          "behind: Newer on GitHub: main is 871b6e6, this is c3edace.\nUpdate: cd /src/xt && git pull && make && make install");
    check('version: behind, no checkout', ($V->('c3edace', $main, undef, '/gone') =~ /^behind: .*\nUpdate: git pull in a checkout of https/s) ? 1 : 0, 1);
    check('version: GitHub not reached', $V->('871b6e6', undef, $main, '/s'),
          'unknown: Could not reach https://github.com/kev-cam/xpra-tools (git ls-remote): this is 871b6e6.');
    check('version: "unknown" is no commit', ($V->('unknown', $main, undef, '/s') =~ /^unknown: This version \(unknown\) is not a commit/) ? 1 : 0, 1);
}

# --- Miracast receivers ---------------------------------------------------
for my $c (
    ['/usr/bin/python3 /home/pvr/.local/bin/net-mira --size 1920x1080 --player vlc', 'receiver'],
    ['python3 -B /usr/local/bin/net-mira',                       'receiver'],
    ['/usr/local/bin/net-mira --name TV',                        'receiver'],
    ['/usr/bin/python3 /usr/local/bin/net-mira advertise --host mediapc', ''],
    ['sg netdev -c exec /h/.local/bin/net-mira advertise --host tv',     ''],
    ['vi /usr/local/src/net-mgr/bin/net-mira',                   ''],
    ['journalctl -u net-mira -f',                                ''],
    ['avahi-publish -s tv _display._tcp 7250 container_id={x}',  ''],
    ['python3 /usr/local/bin/net-mirage',                        ''],
    ['/usr/bin/vlc --quiet --zoom=1 --meta-title net-mira: AMF-Laptop -', 'shows AMF-Laptop'],
    ['mpv --cache=no --title=net-mira: Kevin Cameron -',         'shows Kevin Cameron'],
    ['vlc /films/net-mira: the film.mkv',                        ''],
) {
    check("_mira_ps($c->[0])", join(' ', _mira_ps($c->[0])), $c->[1]);
}
{
    my $rows = [ ['tv', ':0', 11, 'pvr', 'caja'], ['tv', ':3', 12, 'pvr', 'python3 net-mira'] ];
    my %by = ("tv\t:3" => { host => 'tv', disp => ':3', kind => 'vnc', user => 'pvr' });
    _add_mira(\%by, [ { host => 'tv', user => 'pvr', pid => 12 }, { host => 'tv', user => 'pvr', pid => 12 },
                      { host => 'den', user => 'vpn', pid => 5 } ],
              { tv => { 'B pc' => 1, 'A pc' => 1 } }, { tv => '10.0.0.1', win => '10.0.0.2' }, $rows);
    check('_add_mira: the rows', join(' ', map { s/\t//r } sort keys %by), 'den:0 tv:3 win:0');
    check('_add_mira: kinds', join(' ', map { _kind_label($by{$_}) } sort keys %by), 'X+mira vnc+mira miracast');
    check('_add_mira: user', $by{"den\t:0"}{user}, 'vpn');
    check('_add_mira: where the port answered', $by{"tv\t:3"}{mira_ip}, '10.0.0.1');
    my ($d, $a) = _row_actions($by{"win\t:0"});
    check('Project: first on a receiver\'s row', $d->[0], 'Project');
    check('Project: its default', _remembered_action($by{"win\t:0"}, $d), 'Project');
    check('Project: while it holds something', join(',', @$a[0 .. 3]), 'Disconnect,Force kill,KILL,Project');
    ($d) = _row_actions($by{"tv\t:3"});
    check('Project: a VNC desktop\'s second', join(',', @$d[0, 1]), 'Attach,Project');
    check('Project: its default stays Attach', _remembered_action($by{"tv\t:3"}, $d), 'Attach');
    ($d) = _row_actions({ kind => 'X' });
    check('Project: receivers only', (grep { $_ eq 'Project' } @$d) ? 1 : 0, 0);
    local $ENV{USER} = 'me';
    my @s = ({ local => 1, disp => ':1', disp_n => 1, user => 'me', apps => 'us' },
             { local => 1, disp => ':20', disp_n => 20, user => 'me', apps => 'gimp' },
             { local => 1, disp => ':21', disp_n => 21, user => 'you', apps => 'vi' },
             { local => 0, disp => ':22', disp_n => 22, user => 'me', apps => 'xterm' });
    my $say = sub { join(' / ', map { $_ ? join('|', @$_) : '--' } _project_things(@_)) };
    check('_project_things', $say->("screen\tWhole screen (800x600)\nwindow:0x5\t" . 'x' x 70 . "\n", ':1.0', \@s),
          'Whole screen (800x600)|screen|--display|:1.0 / -- / ' . 'x' x 57 . '...|window:0x5|--display|:1.0'
          . ' / -- / Session :20  gimp|screen|--display|:20');
    check('_project_things: Windows', $say->("screen\tThis PC's screen\n", '', []), "This PC's screen|screen");
    check('_project_things: nothing', $say->('', ':1', []), '');
    check('_project_to: by name, to choose among addresses', _project_to('two.test', '192.0.2.2'), 'two.test');
    check('_project_to: the name is of others', _project_to('two.test', '192.0.2.9'), '192.0.2.9');
    check('_project_to: one address', _project_to('one.test', '192.0.2.1'), '192.0.2.1');
    check('_mira_text: showing', _mira_text($by{"tv\t:3"}), '(showing A pc, B pc)');
    check('_mira_text: idle', _mira_text($by{"den\t:0"}), '(nothing cast now)');
    check('_mira_text: another', _mira_text($by{"win\t:0"}), '(may not be net-mira)');
}
{
    my $srv = IO::Socket::INET->new(LocalAddr => '127.0.0.1', LocalPort => 0, Listen => 5) or die "listen: $!";
    my $port = $srv->sockport;
    my $t0 = Time::HiRes::time();
    # (127.0.0.2: refused; 192.0.2.1, a documentation address: no answer)
    my @f = _miracast_open([ ['tv', '192.0.2.1', '127.0.0.1'], ['pc', '127.0.0.2'], ['gone', '192.0.2.1'], ['none', undef] ],
                           1, $port);
    check('_miracast_open: found', join(' ', map { @$_ } @f), 'tv 127.0.0.1');
    check('_miracast_open: gives up in time', Time::HiRes::time() - $t0 < 2 ? 1 : 0, 1);
}

# The pod-mail desktops in net-mgr's containers table
{
    no warnings 'redefine';
    local *main::_ssh_config_user = sub { return $_[0] eq 'zmc2' ? 'kc' : undef };
    $SETTINGS = {}; @FILE_HOSTS = (); %FILE_SSH_PORT = (); %HOST_JUMP = ();
    my $row = sub { return { host => 'here', hub => 'mailhub', name => 'mailhub-desktop', role => 'desktop', state => 'running',
                             ssh_addr => '127.0.0.1', ssh_port => 2222, ssh_user => 'tb', display => 100, @_ } };
    my @c = ({ name => 'here', ip => undef, local => 1 }, { name => 'zmc2', ip => '192.0.2.7' });
    my $C = sub { my ($r, @have) = @_;
                  join(' | ', map { my $h = $_; join ',', map { "$_=$h->{$_}" } grep { $_ ne '_file' } sort keys %$h }
                       _container_hosts($r, \@c, 'here', \@have)) };
    check('containers: the hub here', $C->([ $row->() ]), 'disp=100,ip=127.0.0.1,name=mailhub-here,ssh_port=2222,user=tb');
    check('containers: one a host file is already',
          $C->([ $row->() ], { name => 'mailhub', ip => '127.0.0.1', ssh_port => 2222 }), '');
    check('containers: on the network, at every address of its machine', $C->([ $row->(host => 'zmc2', ssh_addr => '0.0.0.0') ]),
          'disp=100,ip=192.0.2.7,name=mailhub-zmc2,ssh_port=2222,user=tb');
    check('containers: on its machine\'s loopback, through the machine (not taken for the one here)',
          $C->([ $row->(host => 'zmc2') ], { name => 'mailhub', ip => '127.0.0.1', ssh_port => 2222 }),
          'disp=100,ip=127.0.0.1,jump=kc@192.0.2.7,name=mailhub-zmc2,ssh_port=2222,user=tb');
    check('containers: a machine not found', $C->([ $row->(host => 'gone') ]), '');
    check('containers: stopped, or not a desktop', $C->([ $row->(state => 'stopped'), $row->(role => 'store') ]), '');
    check('containers: nothing odd reaches ssh', $C->([ $row->(hub => '-oProxyCommand=x'), $row->(ssh_user => '-l'),
          $row->(ssh_addr => 'a;b'), $row->(ssh_port => '22x'), $row->(host => "a\nb") ]), '');
    $HOST_JUMP{'mailhub-zmc2'} = 'kc@192.0.2.7'; $FILE_SSH_PORT{'mailhub-zmc2'} = 2222;
    check('containers: ssh -J', join(' ', ssh_target({ name => 'mailhub-zmc2', ip => '127.0.0.1', _extra => 1, ssh_user => 'tb' })),
          '-p 2222 -J kc@192.0.2.7 tb@127.0.0.1');
    my @a = _attach_cmd({ host => 'mailhub-zmc2', ip => '127.0.0.1', disp => ':100', _extra => 1, _attach_as => 'tb' });
    check('containers: Xpra attach with -J', join(' ', @a) =~ /--ssh=ssh\b.*-J kc\@192\.0\.2\.7.* ssh:\/\/tb\@127\.0\.0\.1:2222\/100\z/ ? 1 : 0, 1);
    check('containers: other hosts have no -J', join(' ', _jump_opts('nas3')), '');
}

printf "%d passed, %d failed\n", $passed, $failed;
exit($failed ? 1 : 0);
