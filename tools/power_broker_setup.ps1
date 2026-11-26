# One-time setup for the JARVIS power broker (v3.0.28; see tools/power_broker.ps1).
#
# Run ONCE from an ELEVATED PowerShell, by a person, after reading
# power_broker.ps1. JARVIS never runs this and never elevates.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\power_broker_setup.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\power_broker_setup.ps1 -UserSid S-1-5-21-...
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\power_broker_setup.ps1 -Uninstall
#
# WHERE: %ProgramFiles%\JARVIS\power_broker\ - NOT ProgramData. Any user may
# create folders (and NTFS junctions) in ProgramData before this runs, and a
# folder the user made stays the user's to retarget; nobody but an
# administrator can create anything in Program Files. Even so, every path
# component that already exists is checked first, and setup REFUSES to touch
# one that is a link (reparse point) or is owned by anyone but SYSTEM,
# Administrators or TrustedInstaller - it never follows, re-ACLs or copies
# into such a thing. The same check runs again after the ACLs are applied.
#
# What it does (idempotent - running it again re-applies the same state):
#   1. %ProgramFiles%\JARVIS and ...\power_broker are owned by Administrators
#      with a PROTECTED ACL: SYSTEM + Administrators full control, the JARVIS
#      user read + execute. The user must never be able to change, rename or
#      replace anything SYSTEM runs.
#   2. power_broker.ps1 is copied there fresh (any old copy is deleted first,
#      never written through), owned by Administrators, user read only.
#   3. request\ : the user may create, write and delete files in it (only
#      files: no subfolders, and not the folder itself). result\ : the user
#      may only read.
#   4. The scheduled task JARVIS-PowerBroker runs that copy as SYSTEM
#      (highest run level), with NO trigger, a 2-minute limit, Queue for
#      overlapping starts (a start that lands while the last run is still
#      exiting waits its turn instead of being dropped), and allowed on
#      battery (a task's default is not to start on battery - this one exists
#      for a laptop).
#   5. The task's security descriptor gains (A;;GRGX;;;<user SID>) so the
#      unelevated user may READ and START it (schtasks /run) - nothing else.
#   The user SID comes from -UserSid, or is resolved from the console session.
#
# -Uninstall removes the task and the power_broker folder. It never recurses
# through a link: a reparse point is removed as the link itself.

[CmdletBinding()]
param(
    [string] $UserSid = '',
    [string] $TaskName = 'JARVIS-PowerBroker',
    [switch] $Uninstall
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$principal = New-Object Security.Principal.WindowsPrincipal(
    [Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host 'Run this from an elevated PowerShell (Run as administrator).'
    exit 1
}
if ($TaskName -notmatch '^[A-Za-z0-9 _.\-]{1,64}$') {
    Write-Host 'The task name may only use letters, digits, space, dot, dash and underscore.'
    exit 1
}

# The 64-bit Program Files, also from a 32-bit PowerShell.
$ProgramFilesDir = $env:ProgramW6432
if (-not $ProgramFilesDir) { $ProgramFilesDir = $env:ProgramFiles }
$Parent  = Join-Path $ProgramFilesDir 'JARVIS'
$Root    = Join-Path $Parent 'power_broker'
$Request = Join-Path $Root 'request'
$Result  = Join-Path $Root 'result'
$Source  = Join-Path $PSScriptRoot 'power_broker.ps1'
$Script  = Join-Path $Root 'power_broker.ps1'

$SystemSid = New-Object Security.Principal.SecurityIdentifier('S-1-5-18')
$AdminsSid = New-Object Security.Principal.SecurityIdentifier('S-1-5-32-544')
$TrustedOwners = @('S-1-5-18', 'S-1-5-32-544',
                   'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')

function Test-IsLink([string] $Path) {
    $i = Get-Item -LiteralPath $Path -Force
    return [bool]($i.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
}

function Get-OwnerSid([string] $Path) {
    return (Get-Acl -LiteralPath $Path).GetOwner([Security.Principal.SecurityIdentifier]).Value
}

function Assert-SafeItem([string] $Path) {
    # Refuse a link or a foreign-owned object. Never follows anything.
    if (-not (Test-Path -LiteralPath $Path)) { return }
    if (Test-IsLink $Path) {
        throw "$Path is a link (reparse point). Remove it by hand after checking where it points; setup will not touch it."
    }
    $owner = Get-OwnerSid $Path
    if (-not ($TrustedOwners -contains $owner)) {
        throw "$Path is owned by $owner, not SYSTEM or Administrators. Check it and remove it by hand; setup will not touch it."
    }
}

function Remove-Safely([string] $Path) {
    # Delete a tree WITHOUT following links: a reparse point goes as itself.
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $item = Get-Item -LiteralPath $Path -Force
    $isLink = [bool]($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
    if ($item.PSIsContainer) {
        if (-not $isLink) {
            foreach ($c in @(Get-ChildItem -LiteralPath $Path -Force)) { Remove-Safely $c.FullName }
        }
        [System.IO.Directory]::Delete($Path, $false)
    } else {
        [System.IO.File]::Delete($Path)
    }
}

if ($Uninstall) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed the scheduled task $TaskName."
    }
    if (Test-Path -LiteralPath $Root) {
        Remove-Safely $Root
        Write-Host "Removed $Root."
    }
    if ((Test-Path -LiteralPath $Parent) -and -not (Test-IsLink $Parent) -and
            @(Get-ChildItem -LiteralPath $Parent -Force).Count -eq 0) {
        [System.IO.Directory]::Delete($Parent, $false)
    }
    exit 0
}

if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
    Write-Host "power_broker.ps1 was not found next to this script ($Source)."
    exit 1
}

# ── whose JARVIS is this ─────────────────────────────────────────────────────
if (-not $UserSid) {
    $console = (Get-CimInstance Win32_ComputerSystem).UserName
    if (-not $console) {
        Write-Host 'Nobody is signed in at the console; pass -UserSid.'
        exit 1
    }
    $UserSid = (New-Object Security.Principal.NTAccount($console)).Translate(
        [Security.Principal.SecurityIdentifier]).Value
}
if ($UserSid -notmatch '^S-1-(5-21|12-1)(-\d+)+$') {
    Write-Host 'Expected a user SID (S-1-5-21-... or S-1-12-1-...).'
    exit 1
}
$User = New-Object Security.Principal.SecurityIdentifier($UserSid)

function New-Rule($Sid, [string] $Rights, [string] $Inherit, [string] $Propagate) {
    New-Object Security.AccessControl.FileSystemAccessRule(
        $Sid, [Security.AccessControl.FileSystemRights]$Rights,
        [Security.AccessControl.InheritanceFlags]$Inherit,
        [Security.AccessControl.PropagationFlags]$Propagate, 'Allow')
}

function Set-LockedAcl([string] $Path, [bool] $IsFolder, $UserRules) {
    if ($IsFolder) {
        $acl = New-Object Security.AccessControl.DirectorySecurity
        $inherit = 'ContainerInherit, ObjectInherit'
    } else {
        $acl = New-Object Security.AccessControl.FileSecurity
        $inherit = 'None'
    }
    $acl.SetAccessRuleProtection($true, $false)   # nothing inherited from above
    $acl.SetOwner($AdminsSid)
    $acl.AddAccessRule((New-Rule $SystemSid 'FullControl' $inherit 'None'))
    $acl.AddAccessRule((New-Rule $AdminsSid 'FullControl' $inherit 'None'))
    foreach ($r in $UserRules) { $acl.AddAccessRule($r) }
    Set-Acl -LiteralPath $Path -AclObject $acl
}

function Use-LockedFolder([string] $Path, $UserRules) {
    # Create (if needed) and lock ONE level before the next level is made
    # inside it, so nothing below a locked folder can be planted by the user.
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
    if (Test-IsLink $Path) { throw "$Path is a link (reparse point); setup will not touch it." }
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { throw "$Path is not a folder." }
    Set-LockedAcl $Path $true $UserRules
}

$Paths = @($ProgramFilesDir, $Parent, $Root, $Request, $Result, $Script)
try {
    # 1. Before anything is created, changed or copied.
    foreach ($p in $Paths) { Assert-SafeItem $p }

    $userRead = New-Rule $User 'ReadAndExecute' 'ContainerInherit, ObjectInherit' 'None'
    Use-LockedFolder $Parent @($userRead)
    Use-LockedFolder $Root @($userRead)
    # request\: create files in the folder itself; full use of the files in it.
    Use-LockedFolder $Request @(
        (New-Rule $User 'ReadAndExecute, CreateFiles' 'None' 'None'),
        (New-Rule $User 'Modify' 'ObjectInherit' 'InheritOnly'))
    Use-LockedFolder $Result @($userRead)

    # Never write THROUGH an old copy (it could be a hard link): delete, copy.
    if (Test-Path -LiteralPath $Script) { [System.IO.File]::Delete($Script) }
    Copy-Item -LiteralPath $Source -Destination $Script
    Set-LockedAcl $Script $false @((New-Rule $User 'ReadAndExecute' 'None' 'None'))
    foreach ($f in @(Get-ChildItem -LiteralPath $Request -Force)) {
        Remove-Safely $f.FullName                      # no stale request survives
    }

    # 2. Again, now that it is ours: owned by Administrators, no links.
    foreach ($p in @($Parent, $Root, $Request, $Result, $Script)) {
        Assert-SafeItem $p
        if ((Get-OwnerSid $p) -ne $AdminsSid.Value) { throw "$p is not owned by Administrators" }
    }
} catch {
    Write-Host ('Setup stopped: ' + $_.Exception.Message)
    exit 1
}

# ── the task ────────────────────────────────────────────────────────────────
$ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$action = New-ScheduledTaskAction -Execute $ps `
    -Argument ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + $Script + '"')
$taskPrincipal = New-ScheduledTaskPrincipal -UserId 'S-1-5-18' -LogonType ServiceAccount `
    -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 2) `
    -MultipleInstances Queue -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $TaskName -TaskPath '\' -Action $action `
    -Principal $taskPrincipal -Settings $settings -Force `
    -Description 'JARVIS power broker: applies whitelisted Dell battery charge settings on request. No trigger.' |
    Out-Null

# Let the JARVIS user read and start (only) this task.
$svc = New-Object -ComObject 'Schedule.Service'
$svc.Connect()
$task = $svc.GetFolder('\').GetTask($TaskName)
$sddl = $task.GetSecurityDescriptor(4)            # DACL_SECURITY_INFORMATION
$ace = "(A;;GRGX;;;$UserSid)"
if ($sddl -notlike "*$ace*") {
    $task.SetSecurityDescriptor($sddl + $ace, 0)
}

$hashSrc = (Get-FileHash -LiteralPath $Source -Algorithm SHA256).Hash
$hashDst = (Get-FileHash -LiteralPath $Script -Algorithm SHA256).Hash
Write-Host "Power broker installed for $UserSid."
Write-Host "  script : $Script (SHA256 $hashDst$(if ($hashSrc -ne $hashDst) { ' - DIFFERS from the source!' }))"
Write-Host "  owner  : $((Get-Acl -LiteralPath $Script).Owner)"
Write-Host "  task   : \$TaskName (SYSTEM, no trigger)"
Write-Host "  remove : powershell -NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Uninstall"
exit 0
