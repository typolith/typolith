$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Spec = Get-Content (Join-Path $RootDir "packaging\build_spec.json") -Raw | ConvertFrom-Json
$AppName = $Spec.app_name
$Version = $Spec.version
$DistDir = Join-Path $RootDir "dist"
$BuildDir = Join-Path $RootDir "build"

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

Write-Host "[typolith] Verifying bundled SIL OFL fonts before packaging..."
$env:PYTHONPATH = Join-Path $RootDir "src"
python -m typolith.cli fonts --verify
if ($LASTEXITCODE -ne 0) {
    throw "Bundled font verification failed."
}

Write-Host "[typolith] Building Windows bundle via PyInstaller..."
pyinstaller `
    --noconfirm `
    --clean `
    --name $AppName `
    --onedir `
    --paths (Join-Path $RootDir "src") `
    --add-data "$($RootDir)\src\typolith\static;typolith\static" `
    --add-data "$($RootDir)\src\typolith\fonts;typolith\fonts" `
    --add-data "$($RootDir)\src\typolith\assets;typolith\assets" `
    --distpath $DistDir `
    --workpath $BuildDir `
    (Join-Path $RootDir "src\typolith\cli.py")

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

$TargetExe = Join-Path $DistDir "$AppName\$AppName.exe"
if ($env:WIN_SIGNTOOL_CERT_SHA1 -and (Test-Path $TargetExe)) {
    $TsUrl = if ($env:WIN_TIMESTAMP_URL) { $env:WIN_TIMESTAMP_URL } else { "http://timestamp.digicert.com" }
    Write-Host "[typolith] Signing $TargetExe..."
    signtool.exe sign /sha1 $env:WIN_SIGNTOOL_CERT_SHA1 /fd SHA256 /tr $TsUrl /td SHA256 $TargetExe
}

$InstallerOut = Join-Path $DistDir "$AppName-$Version-win64-setup.exe"
if ((Get-Command "ISCC.exe" -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $PSScriptRoot "windows_installer.iss"))) {
    Write-Host "[typolith] Compiling Inno Setup installer..."
    ISCC.exe "/DMyAppVersion=$Version" (Join-Path $PSScriptRoot "windows_installer.iss")
    if ($env:WIN_SIGNTOOL_CERT_SHA1 -and (Test-Path $InstallerOut)) {
        $TsUrl = if ($env:WIN_TIMESTAMP_URL) { $env:WIN_TIMESTAMP_URL } else { "http://timestamp.digicert.com" }
        signtool.exe sign /sha1 $env:WIN_SIGNTOOL_CERT_SHA1 /fd SHA256 /tr $TsUrl /td SHA256 $InstallerOut
    }
} else {
    Write-Host "[typolith] Standalone portable folder ready in $DistDir\$AppName"
}
