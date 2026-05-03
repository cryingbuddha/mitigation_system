param(
  [string]$InstallDir = "tools/c2patool",
  [string]$Version = "latest"
)

$ErrorActionPreference = "Stop"

$repo = "contentauth/c2pa-rs"

if ($Version -eq "latest") {
  $releaseUrl = "https://api.github.com/repos/$repo/releases/latest"
} else {
  $releaseUrl = "https://api.github.com/repos/$repo/releases/tags/$Version"
}

Write-Host "[c2patool-install] Fetching release metadata from $releaseUrl"
$release = Invoke-RestMethod -Uri $releaseUrl

$asset = $release.assets |
  Where-Object { $_.name -match "c2patool-v.*-x86_64-pc-windows-msvc.zip" } |
  Select-Object -First 1

if (-not $asset) {
  throw "Could not find Windows c2patool asset in release $($release.tag_name)."
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$targetDir = Join-Path $projectRoot $InstallDir
$downloadDir = Join-Path $projectRoot "tools/.downloads"
$tempExtract = Join-Path $downloadDir "c2patool_extract"
$zipPath = Join-Path $downloadDir $asset.name

New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
New-Item -ItemType Directory -Path $downloadDir -Force | Out-Null

Write-Host "[c2patool-install] Downloading $($asset.browser_download_url)"
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath

if (Test-Path $tempExtract) {
  Remove-Item -Recurse -Force $tempExtract
}

Expand-Archive -Path $zipPath -DestinationPath $tempExtract -Force

$exe = Get-ChildItem -Path $tempExtract -Filter "c2patool.exe" -Recurse | Select-Object -First 1
if (-not $exe) {
  throw "c2patool.exe was not found after extraction."
}

$destExe = Join-Path $targetDir "c2patool.exe"
Copy-Item -Path $exe.FullName -Destination $destExe -Force

Write-Host "[c2patool-install] Installed to $destExe"
Write-Host "[c2patool-install] To use this binary globally, add $targetDir to PATH."
