# Voice server first (2026-12-11): the lines to add to the LOCAL, untracked
# _boot_jarvis.ps1 (apply by hand after review; this file is not run itself).
#
# The owner: "make the voice server start first, then start him." The clone
# voice server takes ~30-40 s to load and JARVIS greets ~17 s into his boot,
# so his first lines came out in the Kokoro fallback voice. JARVIS does not
# hold his speech; the launcher waits for the server BEFORE it spawns him.
#
# WHERE: in _boot_jarvis.ps1, immediately BEFORE step 5's
#     $p = Start-Process -FilePath $exe ...
# i.e. after the stale instance is killed (step 1: Stop-Process on the
# bobert_companion process only, so a running clone server survives and is
# reused), after $python / $exe are set (step 3) and after the env setup
# (step 4, which also sets JARVIS_STAGING).
#
# WHAT: runs tools/voice_server_first.py and waits for it. The tool returns
# at once when the server is already up in the right voice, when the clone
# voice server is not selected, or when VOICE_SERVER_FIRST_WAIT_S is 0;
# otherwise it starts the server DETACHED (it outlives this launcher) and
# waits up to VOICE_SERVER_FIRST_WAIT_S (default 90 s) for /health ready. It
# always exits 0; JARVIS is spawned whatever happens. Skipped for -Staging
# (a staging instance never touches the GPU) and -Headless (smoke boots are
# muted: no voice to wait for, and tools/stability_smoke_test.py gives the
# launcher only 60 s).
#
# The hard ceiling below bounds the launcher even if the tool hangs (a wedged
# import, say): after it JARVIS is spawned anyway and the tool is left to
# finish on its own. Callers that wait on this launcher must allow for it:
# tools/jarvis_watchdog.py (300 s) and .claude/skills/run-jarvis/driver.py
# (240 s) were raised for this; tools/handoff_resume.ps1 does not wait.

# ---- BEGIN voice-server-first (paste before step 5) ----
if (-not $Staging -and -not $Headless) {
    $vfTool = Join-Path 'C:\JARVIS' 'tools\voice_server_first.py'
    $vfPy   = if (Test-Path $python) { $python } else { $exe }
    if (Test-Path $vfTool) {
        Write-Host 'Starting the clone voice server first...'
        try {
            $vf = Start-Process -FilePath $vfPy `
                -ArgumentList @("`"$vfTool`"") `
                -WorkingDirectory 'C:\JARVIS' `
                -NoNewWindow -PassThru -ErrorAction Stop
            # Ceiling: the tool's own cap (VOICE_SERVER_FIRST_WAIT_S, max 600)
            # plus its start-up; 180 s covers the 90 s default with room.
            if (-not $vf.WaitForExit(180000)) {
                Write-Host '  voice-first: still waiting after 180 s; starting JARVIS anyway' -ForegroundColor Yellow
            }
        } catch {
            Write-Host ('  voice-first: could not run (' + $_ + '); JARVIS starts the server himself') -ForegroundColor Yellow
        }
    }
}
# ---- END voice-server-first ----

# A STOP script that kills JARVIS from outside (Stop-Process / taskkill on
# bobert_companion) must also stop the clone voice server, which is no longer
# JARVIS's child. Add after the kill:
#
#     & $python 'C:\JARVIS\tools\voice_server_first.py' --stop
#
# (JARVIS's own voice / tray "shut down" and Ctrl-C already stop it; a
# restart keeps it for reuse.)
