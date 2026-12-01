# Open (or reuse) a multiplexed SSH master connection to Caltech HPC.
#
# Run this once and authenticate (password + Duo). The control socket then
# persists for 12 hours, so non-interactive `ssh` calls reuse it without
# re-authenticating -- which is what lets Claude Code submit and poll Slurm
# jobs on its own.
#
# Usage:   .\connect_hpc.ps1
# Check:   ssh -O check -o ControlPath=~/.ssh/cm/hpc rkang@login3.hpc.caltech.edu
# Drop it: ssh -O exit  -o ControlPath=~/.ssh/cm/hpc rkang@login3.hpc.caltech.edu

$ssh = 'C:\Program Files\Git\usr\bin\ssh.exe'
$sockDir = Join-Path $env:USERPROFILE '.ssh\cm'
if (-not (Test-Path $sockDir)) { New-Item -ItemType Directory -Force $sockDir | Out-Null }

Write-Host 'Opening multiplexed SSH master to login3.hpc.caltech.edu ...'
Write-Host 'Authenticate with your password, then approve the Duo push.'
Write-Host 'Leave this tab open. Ctrl-D or `exit` closes the shell but the'
Write-Host 'master socket stays alive for 12h (ControlPersist).'
Write-Host ''

& $ssh `
    -o ControlMaster=auto `
    -o ControlPath=~/.ssh/cm/hpc `
    -o ControlPersist=12h `
    -o ServerAliveInterval=60 `
    -o ServerAliveCountMax=10 `
    rkang@login3.hpc.caltech.edu
