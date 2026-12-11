"""Start the clone voice server FIRST, then JARVIS (2026-12-11).

WHY
---
The owner's words: "make the voice server start first, then start him." The
clone voice server takes ~30-40 s to load, and JARVIS greets at ~17 s into
its own boot, so when JARVIS started the server itself (bobert_companion.
_clone_server_kick, on a daemon) his first lines came out in the Kokoro
fallback voice. JARVIS does NOT hold his speech for the server; instead the
launcher runs this tool and waits for it BEFORE it spawns JARVIS, so the
server is up and speaking the right voice by the time he says a word.

WHAT IT DOES (one status line, exit code 0 always: JARVIS must still start)
  * loads the settings the way JARVIS does (core.config, which applies
    data/user_settings.json at import);
  * does nothing unless the clone voice server is selected
    (VOICE_CLONE_ENABLED and VOICE_CLONE_MODEL 'chatterbox_turbo_server',
    the monolith's _clone_server_selected), never in the test harness or a
    staging instance (_clone_server_may_start), and never when
    VOICE_SERVER_FIRST_WAIT_S is 0;
  * the consent gate holds: the active profile must be a consented one, and
    its reference.wav is what the server is started with
    (CloneVoiceClient._profile_ref, build_command);
  * a server already answering ready in that voice: returns at once (a
    restart reuses it). One loading (503): waits for it, spawns nothing.
    One in ANOTHER voice: left alone (it is not ours), JARVIS's own consent
    check decides. Nothing answering: spawns VOICE_CLONE_SERVER_CMD
    DETACHED (hidden console, its own process group, broken away from the
    caller's job where Windows allows it) so it outlives this tool and the
    launcher, then polls /health until it is ready, at most
    VOICE_SERVER_FIRST_WAIT_S;
  * a server it spawned that exits, or comes up in the wrong voice, ends
    the wait at once (the wrong-voice one is asked to stop, as the client
    does). A server still loading when the cap runs out is LEFT loading:
    JARVIS's own client sees its 503 and waits for it.

MODES
    python tools/voice_server_first.py              start it, wait, exit 0
    python tools/voice_server_first.py --staging    no-op (staging launch)
    python tools/voice_server_first.py --stop       ask it to stop (POST
                                                    /shutdown), for a stop
                                                    script run while JARVIS
                                                    is not able to do it
    python tools/voice_server_first.py --then <cmd...>
        start it, wait, THEN spawn <cmd...> detached (JARVIS's self-restart
        uses this when the server is not up, so the successor's first words
        are in the clone voice too). The command is spawned whatever happens
        to the server.

LIFECYCLE (who starts and stops the server)
  * _boot_jarvis.ps1 (manual / watchdog / handoff boots): runs this tool and
    waits for it, then spawns JARVIS, which finds the server "already
    running". See tools/boot_snippet_voice_first.ps1.
  * self-restart (voice / tray "restart", core.actions._act_restart): the
    server is NOT stopped; a server that is up is reused by the successor;
    one that is not is pre-started through --then.
  * crash / watchdog resurrection / blue-green hand-off: the server is left
    running and the next JARVIS reuses it.
  * an intentional stop (voice / tray "shut down", the peer stand-down,
    Ctrl-C): JARVIS asks the server it uses to stop
    (bobert_companion._clone_server_stop_on_exit), so ~3 GB of RAM and the
    3090's VRAM are freed for games.
  * a JARVIS ended from outside (Task Manager, a stop script) cannot do that:
    the server is no longer JARVIS's child, so a stop script that kills
    JARVIS must also run this tool with --stop.
  * nothing pre-started it (an older launcher, a direct python launch):
    JARVIS's in-process _clone_server_kick still starts it, as before.

Tests: tests/test_voice_server_first.py (fake clock, fake HTTP, fake Popen).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

from core import clone_voice_client as _cvc  # noqa: E402

DEFAULT_WAIT_S = 90.0
MAX_WAIT_S = 600.0
POLL_S = _cvc.BOOT_POLL_S
STOP_WAIT_S = 10.0
SETTING_KEYS = ("VOICE_CLONE_ENABLED", "VOICE_CLONE_MODEL",
                "VOICE_CLONE_PROFILE", "VOICE_CLONE_SERVER_URL",
                "VOICE_CLONE_SERVER_CMD", "VOICE_SERVER_FIRST_WAIT_S")
TAG = "[voice-first]"

# Windows creation flags (literal values so the module imports anywhere).
CREATE_NEW_PROCESS_GROUP = 0x00000200
DETACHED_PROCESS = 0x00000008
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
CREATE_NO_WINDOW = 0x08000000


def load_settings() -> dict:
    """The clone settings as JARVIS boots with them: core.config with
    data/user_settings.json applied (its import does that)."""
    from core import config as cfg
    return {k: getattr(cfg, k, None) for k in SETTING_KEYS}


def selected(settings: dict) -> bool:
    """The monolith's _clone_server_selected. Never raises."""
    try:
        return (bool(settings.get("VOICE_CLONE_ENABLED"))
                and _cvc.is_server_model(settings.get("VOICE_CLONE_MODEL")))
    except Exception:
        return False


def may_start(argv=None, env=None) -> bool:
    """The monolith's _clone_server_may_start: never from the test harness
    or a staging instance."""
    argv = sys.argv if argv is None else argv
    env = os.environ if env is None else env
    return not (str(env.get("JARVIS_STAGING", "")).strip() == "1"
                or str(env.get("JARVIS_TEST_MODE", "")).strip() == "1"
                or "--staging" in argv)


def wait_cap_s(settings: dict) -> float:
    """VOICE_SERVER_FIRST_WAIT_S, clamped to [0, MAX_WAIT_S]; a bad value is
    the default."""
    try:
        v = float(settings.get("VOICE_SERVER_FIRST_WAIT_S", DEFAULT_WAIT_S))
    except Exception:
        return DEFAULT_WAIT_S
    if v != v:
        return DEFAULT_WAIT_S
    return max(0.0, min(MAX_WAIT_S, v))


def server_log_path() -> str:
    """The same file JARVIS's own spawn writes (LOGS_DIR/clone_voice)."""
    return os.path.join(PROJ, "logs", "clone_voice", "server.log")


def server_creation_flags(breakaway: bool = True) -> int:
    """A hidden console (not DETACHED_PROCESS: the venv launcher's child
    would then open a VISIBLE console of its own - the client's ghost-window
    lesson), its own process group (no Ctrl-C from the caller's console),
    and out of the caller's job when allowed (a job that kills its processes
    when the launcher's shell closes must not take the server with it)."""
    flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    if breakaway:
        flags |= CREATE_BREAKAWAY_FROM_JOB
    return flags


def spawn_server(argv, log_path, *, popen=None, os_name=None):
    """Spawn the server so it outlives this process. Returns the Popen.
    Raises when it cannot be spawned."""
    popen = popen or subprocess.Popen
    os_name = os_name or os.name
    env = {k: v for k, v in os.environ.items() if k not in _cvc._STRIP_ENV}
    kw = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT,
          "close_fds": True, "env": env}
    logf = None
    try:
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            logf = open(log_path, "wb")
            kw["stdout"] = logf
        else:
            kw["stdout"] = subprocess.DEVNULL
        if os_name != "nt":
            return popen(argv, start_new_session=True, **kw)
        try:
            return popen(argv, creationflags=server_creation_flags(True), **kw)
        except OSError:
            # The caller's job forbids breaking away (ERROR_ACCESS_DENIED):
            # spawn inside it. A process outlives its parent on Windows
            # anyway; only a kill-on-close job would end it.
            return popen(argv, creationflags=server_creation_flags(False),
                         **kw)
    finally:
        if logf is not None:
            try:
                logf.close()
            except Exception:
                pass


def spawn_then(argv, *, popen=None, os_name=None):
    """Spawn JARVIS (``--then``) the way core.actions._act_restart does:
    detached, windowless, its own process group."""
    popen = popen or subprocess.Popen
    os_name = os_name or os.name
    if os_name == "nt":
        return popen(list(argv), close_fds=True,
                     creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP)
    return popen(list(argv), close_fds=True, start_new_session=True)


def _make_client(url_hp, clock, sleep):
    c = _cvc.CloneVoiceClient(log=lambda _m: None, clock=clock, sleep=sleep)
    with c._mu:
        c._host, c._port = url_hp
    return c


def ensure(settings: dict, *, client=None, popen=None, clock=None,
           sleep=None, argv=None, env=None, log=print, os_name=None,
           log_path=None) -> str:
    """Make sure the clone voice server is up in the active consented
    profile's voice, bounded by VOICE_SERVER_FIRST_WAIT_S. Returns an
    outcome word; logs ONE line. Never raises.

    Outcomes: 'not-selected' 'skipped' 'disabled' (no wait), 'bad-url'
    'no-profile' 'no-command' 'foreign' 'other-voice' (nothing to do),
    'running' (already up in the right voice), 'started' / 'loaded' (it came
    up), 'exited' 'wrong-voice' (it failed: stopped early), 'timeout' (the
    cap ran out; left loading), 'error'."""
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    t0 = clock()

    def say(outcome: str, msg: str) -> str:
        try:
            log(f"{TAG} {msg} ({clock() - t0:.1f} s)")
        except Exception:
            pass
        return outcome

    try:
        if not selected(settings):
            return say("not-selected", "the clone voice server is not "
                       "selected; nothing to start")
        if not may_start(argv, env):
            return say("skipped", "test or staging run; the clone voice "
                       "server is not touched")
        cap = wait_cap_s(settings)
        if cap <= 0:
            return say("disabled", "VOICE_SERVER_FIRST_WAIT_S is 0; JARVIS "
                       "starts the server itself")
        url = str(settings.get("VOICE_CLONE_SERVER_URL") or _cvc.DEFAULT_URL)
        hp = _cvc.parse_url(url)
        if hp is None:
            return say("bad-url", f"VOICE_CLONE_SERVER_URL {url!r} is not a "
                       f"loopback http://host:port address")
        c = client or _make_client(hp, clock, sleep)
        profile = str(settings.get("VOICE_CLONE_PROFILE") or "")
        ref = c._profile_ref(profile)
        if ref is None:
            return say("no-profile", f"there is no consented voice profile "
                       f"'{profile}'; nothing started")
        ref_path, want = ref
        code, h = c._health()
        if code == 200 and h.get("ok"):
            if str(h.get("ref_sha256") or "") == want:
                return say("running", f"the clone voice server is already "
                           f"running (pid {h.get('pid')})")
            return say("other-voice", "a clone voice server in another voice "
                       "is running; left alone")
        if code is not None and code not in (200, 503):
            return say("foreign", f"something else answers at {url} "
                       f"(HTTP {code})")
        proc = None
        if code is None:
            cmd_argv = _cvc.build_command(
                settings.get("VOICE_CLONE_SERVER_CMD") or "", ref_path, hp[1])
            if cmd_argv is None:
                return say("no-command", "no server is running and "
                           "VOICE_CLONE_SERVER_CMD is empty")
            proc = spawn_server(cmd_argv,
                                server_log_path() if log_path is None
                                else log_path,
                                popen=popen, os_name=os_name)
        how = "started" if proc is not None else "loaded"
        deadline = t0 + cap
        while clock() < deadline:
            if proc is not None and proc.poll() is not None:
                code, h = c._health()
                if code not in (200, 503):
                    return say("exited", f"the clone voice server exited "
                               f"with code {proc.poll()} while loading; "
                               f"JARVIS starts without it")
                proc = None          # another instance holds the port
            sleep(POLL_S)
            code, h = c._health()
            if code == 200 and h.get("ok"):
                if str(h.get("ref_sha256") or "") != want:
                    stopped = ""
                    if how == "started" and c.stop_server():
                        stopped = "; asked it to stop"
                    return say("wrong-voice", f"the clone voice server came "
                               f"up in another voice{stopped}")
                return say(how, f"the clone voice server is ready (pid "
                           f"{h.get('pid')}); starting JARVIS")
            if code is not None and code not in (200, 503):
                return say("foreign", f"something else answers at {url} "
                           f"(HTTP {code})")
        return say("timeout", f"the clone voice server is not ready after "
                   f"{cap:.0f} s; left loading, JARVIS waits for it")
    except Exception as e:
        return say("error", f"could not start the clone voice server "
                   f"({type(e).__name__}: {e}); JARVIS starts it itself")


def stop(settings: dict, *, client=None, clock=None, sleep=None,
         log=print) -> str:
    """Ask the clone voice server at VOICE_CLONE_SERVER_URL to stop (POST
    /shutdown) and wait, at most STOP_WAIT_S, for it to go. For stop scripts
    that kill JARVIS from outside (it can no longer stop the server itself).
    Returns 'none' / 'stopped' / 'still-running' / 'bad-url'. Never
    raises."""
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    try:
        url = str(settings.get("VOICE_CLONE_SERVER_URL") or _cvc.DEFAULT_URL)
        hp = _cvc.parse_url(url)
        if hp is None:
            log(f"{TAG} VOICE_CLONE_SERVER_URL {url!r} is not a loopback "
                f"address; nothing stopped")
            return "bad-url"
        c = client or _make_client(hp, clock, sleep)
        code, _h = c._health()
        if code is None:
            log(f"{TAG} no clone voice server is running")
            return "none"
        c.stop_server()
        deadline = clock() + STOP_WAIT_S
        while clock() < deadline:
            sleep(POLL_S)
            if c._health()[0] is None:
                log(f"{TAG} the clone voice server stopped")
                return "stopped"
        log(f"{TAG} the clone voice server still answers after "
            f"{STOP_WAIT_S:.0f} s")
        return "still-running"
    except Exception as e:
        log(f"{TAG} stop failed ({type(e).__name__}: {e})")
        return "error"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    then = None
    if "--then" in argv:
        i = argv.index("--then")
        then, argv = argv[i + 1:], argv[:i]
    try:
        if "--staging" in argv:
            print(f"{TAG} staging launch; the clone voice server is not "
                  f"touched")
        else:
            try:
                settings = load_settings()
            except Exception as e:
                settings = {}
                print(f"{TAG} settings unreadable ({type(e).__name__}: {e})")
            if "--stop" in argv:
                stop(settings)
            elif settings:
                ensure(settings, argv=[a for a in argv])
    finally:
        if then:
            try:
                p = spawn_then(then)
                print(f"{TAG} launched pid {p.pid}")
            except Exception as e:
                print(f"{TAG} launch failed ({type(e).__name__}: {e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
