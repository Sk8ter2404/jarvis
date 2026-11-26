# JARVIS power broker (v3.0.28) - the ONLY privileged part of skills/battery.py.
#
# Writing a Dell BIOS attribute (the battery charge mode) needs administrator
# rights, and JARVIS runs unelevated. This script runs as SYSTEM from the
# scheduled task JARVIS-PowerBroker, which has NO trigger: JARVIS writes one
# request file and starts the task (`schtasks /run`), the script answers that
# one request and exits.
#
# Installed by tools/power_broker_setup.ps1 (run ONCE, elevated, by a person)
# into %ProgramFiles%\JARVIS\power_broker\ - a place an unelevated user can
# neither pre-create nor link elsewhere, with a protected ACL where only SYSTEM
# and Administrators can change anything. Layout (all beside this script):
#   power_broker.ps1        this script (SYSTEM + Administrators write; user read)
#   request\request.json    {id, ts, mode, start, stop} - the user may write it
#   result\<id>.json        {id, ok, status, before, after, error} - written
#                           here, the user may only read it (one file per
#                           request: nothing is ever replaced under a reader)
#   broker.log              one line per request
#
# ONE request = the WHOLE target, applied in ONE run, so a change never
# depends on back-to-back task starts. What it will do, and nothing else (a
# HARD-CODED whitelist; skills/battery.py carries the same values and
# tests/skills/test_battery.py pins the two):
#   * PrimaryBattChargeCfg -> Adaptive | Standard | Express | PrimAcUse | Custom
#     (and only a value this BIOS itself offers);
#   * for Custom only: CustomChargeStart / CustomChargeStop -> whole numbers
#     inside the bounds the BIOS reports live, with start <= stop - 5. They are
#     written BEFORE the mode switches to Custom, in the order that keeps every
#     intermediate pair valid; every write is read back before the next.
# It refuses: a request older than 60 s (or from the future), a request file
# that is a link or larger than 4 KB, any field it does not know, anything off
# the whitelist, a folder of its own that has become a link, and EVERYTHING
# while a BIOS Admin or System password is set. The request is parsed as JSON
# data only: no Invoke-Expression, no script blocks, and no request text ever
# reaches a command line. SetAttribute is called with its parameters as a
# hashtable, never a built command string.
#
# Exit code 0 = the change was made (or was already so), 1 = refused / failed.

[CmdletBinding()]
param()

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$Root        = $PSScriptRoot
$RequestDir  = Join-Path $Root 'request'
$RequestPath = Join-Path $RequestDir 'request.json'
$ResultDir   = Join-Path $Root 'result'
$LogPath     = Join-Path $Root 'broker.log'

# ── the whitelist ────────────────────────────────────────────────────────────
$EnumAttribute     = 'PrimaryBattChargeCfg'
$AllowedModes      = @('Adaptive', 'Standard', 'Express', 'PrimAcUse', 'Custom')
$IntegerAttributes = @('CustomChargeStart', 'CustomChargeStop')
$MaxAgeSeconds     = 60
$MinGap            = 5
$MaxRequestBytes   = 4096
$AllowedFields     = @('id', 'ts', 'mode', 'start', 'stop')
$KeepResultsHours  = 1

$BiosNs     = 'root\dcim\sysman\biosattributes'
$SecurityNs = 'root\dcim\sysman\wmisecurity'

function Write-BrokerLog([string] $Line) {
    try {
        if ((Test-Path -LiteralPath $LogPath) -and
                ((Get-Item -LiteralPath $LogPath -Force).Length -gt 262144)) {
            Move-Item -LiteralPath $LogPath -Destination ($LogPath + '.1') -Force
        }
        $stamp = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
        Add-Content -LiteralPath $LogPath -Value "$stamp $Line" -Encoding UTF8
    } catch {}
}

function Test-IsLink([string] $Path) {
    $i = Get-Item -LiteralPath $Path -Force
    return [bool]($i.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
}

function Write-BrokerResult([hashtable] $Result) {
    # A NEW file named by the validated id: nothing is replaced, so a reader
    # holding an older result open can never make this fail.
    $json = $Result | ConvertTo-Json -Compress -Depth 4
    $tmp = Join-Path $ResultDir ('r.' + [guid]::NewGuid().ToString('N') + '.tmp')
    $dst = Join-Path $ResultDir ($Result.id + '.json')
    [System.IO.File]::WriteAllText($tmp, $json, (New-Object System.Text.UTF8Encoding($false)))
    for ($try = 1; $try -le 5; $try++) {
        try { Move-Item -LiteralPath $tmp -Destination $dst -Force; return }
        catch { if ($try -eq 5) { throw }; Start-Sleep -Milliseconds 100 }
    }
}

function Clear-OldResults {
    try {
        $cut = [DateTime]::UtcNow.AddHours(-$KeepResultsHours)
        foreach ($f in @(Get-ChildItem -LiteralPath $ResultDir -File -Force)) {
            if ($f.LastWriteTimeUtc -lt $cut) { Remove-Item -LiteralPath $f.FullName -Force }
        }
    } catch {}
}

function Get-Field($Object, [string] $Name) {
    $p = $Object.PSObject.Properties[$Name]
    if ($null -eq $p) { return $null }
    return $p.Value
}

function Test-WholeNumber($Value) {
    return ($Value -is [int] -or $Value -is [long])
}

function Read-ChargeState {
    # Constants only in every filter below: nothing from the request.
    $s = @{}
    $e = @(Get-CimInstance -Namespace $BiosNs -ClassName EnumerationAttribute `
            -Filter "AttributeName='PrimaryBattChargeCfg'")
    if ($e.Count -lt 1) { throw 'the charge mode is not readable' }
    $s['mode'] = [string](@($e[0].CurrentValue)[0])
    $s['modes'] = @($e[0].PossibleValue | ForEach-Object { [string]$_ })
    foreach ($n in $IntegerAttributes) {
        $i = @(Get-CimInstance -Namespace $BiosNs -ClassName IntegerAttribute `
                -Filter "AttributeName='$n'")
        if ($i.Count -lt 1) { throw "$n is not readable" }
        $s[$n] = @{ value = [int]$i[0].CurrentValue; lower = [int]$i[0].LowerBound;
                    upper = [int]$i[0].UpperBound }
    }
    return $s
}

function Get-StateSummary($State) {
    return @{ mode = [string]$State['mode']
              start = [int]$State['CustomChargeStart'].value
              stop = [int]$State['CustomChargeStop'].value }
}

function Get-StateValue($State, [string] $Attribute) {
    if ($Attribute -ceq $EnumAttribute) { return [string]$State['mode'] }
    return [string]$State[$Attribute].value
}

function Set-BiosAttribute([string] $Name, [string] $Value) {
    $iface = @(Get-CimInstance -Namespace $BiosNs -ClassName BIOSAttributeInterface)
    if ($iface.Count -lt 1) { throw 'the BIOS attribute interface is missing' }
    $methodArgs = @{
        AttributeName  = [string]$Name
        AttributeValue = [string]$Value
        SecHandle      = [byte[]]@()
        SecHndCount    = [uint32]0
        SecType        = [uint32]0
    }
    $r = Invoke-CimMethod -InputObject $iface[0] -MethodName SetAttribute `
            -Arguments $methodArgs
    return [int]$r.Status
}

$result = @{ id = ''; ok = $false; status = -1; attribute = ''; before = $null;
             after = $null; error = '' }
$exitCode = 1
$haveRequest = $false
try {
    # Its own folders must still be real folders (setup made them; a link
    # here would point SYSTEM's reads and writes somewhere else).
    foreach ($d in @($Root, $RequestDir, $ResultDir)) {
        if (-not (Test-Path -LiteralPath $d -PathType Container)) { throw "missing $d" }
        if (Test-IsLink $d) { throw 'a broker folder is a link; refusing' }
    }
    if (-not (Test-Path -LiteralPath $RequestPath -PathType Leaf)) {
        throw 'no request'
    }
    $haveRequest = $true
    $item = Get-Item -LiteralPath $RequestPath -Force
    $isLink = [bool]($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
    $tooBig = $item.Length -gt $MaxRequestBytes
    $text = $null
    if (-not $isLink -and -not $tooBig) {
        $text = [System.IO.File]::ReadAllText($RequestPath)
    }
    # Consumed either way: a request is answered at most once.
    Remove-Item -LiteralPath $RequestPath -Force
    if ($isLink) { throw 'the request file is a link' }
    if ($tooBig) { throw 'the request file is too large' }

    try { $req = $text | ConvertFrom-Json } catch { throw 'the request is not JSON' }
    if ($null -eq $req -or $req -isnot [System.Management.Automation.PSCustomObject]) {
        throw 'the request is not a JSON object'
    }
    foreach ($p in $req.PSObject.Properties) {
        if (-not ($AllowedFields -ccontains $p.Name)) { throw 'the request has an unknown field' }
    }

    $id = Get-Field $req 'id'
    if (-not ($id -is [string]) -or $id -cnotmatch '^[0-9a-f]{32}$') { throw 'bad id' }
    $result.id = $id

    $ts = Get-Field $req 'ts'
    if (-not ($ts -is [double] -or $ts -is [int] -or $ts -is [long] -or $ts -is [decimal])) {
        throw 'no timestamp'
    }
    $now = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    $age = $now - [double]$ts
    if ($age -gt $MaxAgeSeconds -or $age -lt -5) { throw 'the request is stale' }

    $reqMode = Get-Field $req 'mode'
    if (-not ($reqMode -is [string])) { throw 'the mode must be a string' }
    # From here on only the WHITELIST's own strings are used.
    $mode = $null
    foreach ($m in $AllowedModes) { if ($reqMode -ceq $m) { $mode = $m } }
    if ($null -eq $mode) { throw 'mode not on the whitelist' }
    $result.attribute = $EnumAttribute

    $reqStart = Get-Field $req 'start'
    $reqStop = Get-Field $req 'stop'
    if ($mode -ceq 'Custom') {
        if (-not (Test-WholeNumber $reqStart) -or -not (Test-WholeNumber $reqStop)) {
            throw 'Custom needs a whole-number start and stop'
        }
        $start = [int]$reqStart
        $stop = [int]$reqStop
        if ($start -gt ($stop - $MinGap)) { throw 'the start must be 5 below the stop' }
    } else {
        if ($null -ne $reqStart -or $null -ne $reqStop) {
            throw 'a start and stop only go with Custom'
        }
    }

    $pw = @(Get-CimInstance -Namespace $SecurityNs -ClassName PasswordObject)
    if (@($pw | Where-Object { $_.IsPasswordSet -eq 1 }).Count -gt 0) {
        throw 'a BIOS password is set; refusing'
    }

    $state = Read-ChargeState
    $result.before = Get-StateSummary $state
    $result.after = $result.before
    if (-not ($state['modes'] -ccontains $mode)) { throw 'this BIOS does not offer that mode' }

    # The ordered writes (constant attribute names only).
    $writes = @()
    if ($mode -ceq 'Custom') {
        $sb = $state['CustomChargeStart']; $tb = $state['CustomChargeStop']
        if ($start -lt $sb.lower -or $start -gt $sb.upper) { throw 'the start is outside the BIOS bounds' }
        if ($stop -lt $tb.lower -or $stop -gt $tb.upper) { throw 'the stop is outside the BIOS bounds' }
        $pair = @()
        if ($start -ne $sb.value) { $pair += , @('CustomChargeStart', [string]$start) }
        if ($stop -ne $tb.value) { $pair += , @('CustomChargeStop', [string]$stop) }
        if ($pair.Count -eq 2 -and $start -gt ($tb.value - $MinGap)) {
            $pair = @($pair[1], $pair[0])          # widen the stop first
        }
        $writes += $pair
    }
    if ($state['mode'] -cne $mode) { $writes += , @($EnumAttribute, $mode) }

    $result.status = 0
    $failed = $false
    foreach ($w in $writes) {
        $result.attribute = $w[0]
        $st = Set-BiosAttribute $w[0] $w[1]
        $state = Read-ChargeState
        $result.after = Get-StateSummary $state
        if ($st -ne 0) {
            $result.status = $st; $result.error = 'SetAttribute status ' + $st
            $failed = $true; break
        }
        if ((Get-StateValue $state $w[0]) -cne $w[1]) {
            $result.error = 'accepted, but the value did not change'
            $failed = $true; break
        }
    }
    if (-not $failed) { $result.ok = $true; $exitCode = 0 }
} catch {
    $msg = [string]$_.Exception.Message
    if ($msg.Length -gt 120) { $msg = $msg.Substring(0, 120) }
    $result.error = $msg
}

# No request at all (an extra start): nothing to answer, nothing to write.
if ($haveRequest -and $result.id) {
    try { Write-BrokerResult $result } catch { Write-BrokerLog ('result write failed: ' + $_.Exception.GetType().Name) }
}
Clear-OldResults
Write-BrokerLog ("id=" + $result.id + " ok=" + $result.ok + " status=" + $result.status +
                 " attr=" + $result.attribute + " before=" + ($result.before | ConvertTo-Json -Compress) +
                 " after=" + ($result.after | ConvertTo-Json -Compress) + " error=" + $result.error)
exit $exitCode
