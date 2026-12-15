$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Spec = Get-Content (Join-Path $RootDir "packaging\build_spec.json") -Raw | ConvertFrom-Json
$AppName = $Spec.app_name
$Version = $Spec.version
$DistDir = Join-Path $RootDir "dist"
$BuildDir = Join-Path $RootDir "build"
$SpecFile = Join-Path $RootDir "packaging\typolith.spec"

$VenvPython = Join-Path $RootDir ".venv\Scripts\python.exe"
$PythonBin = if (Test-Path $VenvPython) { $VenvPython } else { "python" }
$VenvPyInstaller = Join-Path $RootDir ".venv\Scripts\pyinstaller.exe"
$PyInstallerBin = if (Test-Path $VenvPyInstaller) { $VenvPyInstaller } else { "pyinstaller" }

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

Write-Host "[typolith] Verifying bundled SIL OFL fonts before packaging..."
$env:PYTHONPATH = Join-Path $RootDir "src"
& $PythonBin -m typolith.cli fonts --verify
if ($LASTEXITCODE -ne 0) {
    throw "Bundled font verification failed."
}

Write-Host "[typolith] Building Windows bundle via PyInstaller ($SpecFile)..."
& $PyInstallerBin `
    --noconfirm `
    --clean `
    --distpath $DistDir `
    --workpath $BuildDir `
    $SpecFile
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

$BundleDir = Join-Path $DistDir $AppName
$TargetExe = Join-Path $BundleDir "$AppName.exe"
$CliExe = Join-Path $BundleDir "typolith-cli.exe"
if (-not (Test-Path $TargetExe)) {
    throw "Expected GUI executable not found at $TargetExe"
}
if (Test-Path $CliExe) {
    Write-Host "[typolith] Verifying frozen CLI entrypoint..."
    & $CliExe fonts --verify
    if ($LASTEXITCODE -ne 0) {
        throw "Frozen CLI smoke check failed."
    }
}

if ($env:WIN_SIGNTOOL_CERT_SHA1) {
    $TsUrl = if ($env:WIN_TIMESTAMP_URL) { $env:WIN_TIMESTAMP_URL } else { "http://timestamp.digicert.com" }
    foreach ($Bin in @($TargetExe, $CliExe)) {
        if (Test-Path $Bin) {
            Write-Host "[typolith] Signing $Bin..."
            signtool.exe sign /sha1 $env:WIN_SIGNTOOL_CERT_SHA1 /fd SHA256 /tr $TsUrl /td SHA256 $Bin
        }
    }
}

$PortableZip = Join-Path $DistDir "$AppName-$Version-win64-portable.zip"
if (Test-Path $PortableZip) {
    Remove-Item $PortableZip -Force
}
Write-Host "[typolith] Creating portable archive $PortableZip..."
Compress-Archive -Path "$BundleDir\*" -DestinationPath $PortableZip -CompressionLevel Optimal
$ZipHash = (Get-FileHash -Algorithm SHA256 $PortableZip).Hash.ToLowerInvariant()
"$ZipHash  $(Split-Path $PortableZip -Leaf)" | Out-File -FilePath "$PortableZip.sha256" -Encoding ascii

$InstallerOut = Join-Path $DistDir "$AppName-$Version-win64-setup.exe"
$IsccCmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
if (-not $IsccCmd) {
    $DefaultIscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    if (Test-Path $DefaultIscc) {
        $IsccCmd = Get-Item $DefaultIscc
    }
}
if ($IsccCmd -and (Test-Path (Join-Path $PSScriptRoot "windows_installer.iss"))) {
    Write-Host "[typolith] Compiling Inno Setup installer..."
    & $IsccCmd "/DMyAppVersion=$Version" (Join-Path $PSScriptRoot "windows_installer.iss")
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup compilation failed."
    }
    if ($env:WIN_SIGNTOOL_CERT_SHA1 -and (Test-Path $InstallerOut)) {
        $TsUrl = if ($env:WIN_TIMESTAMP_URL) { $env:WIN_TIMESTAMP_URL } else { "http://timestamp.digicert.com" }
        signtool.exe sign /sha1 $env:WIN_SIGNTOOL_CERT_SHA1 /fd SHA256 /tr $TsUrl /td SHA256 $InstallerOut
    }
    $ExeHash = (Get-FileHash -Algorithm SHA256 $InstallerOut).Hash.ToLowerInvariant()
    "$ExeHash  $(Split-Path $InstallerOut -Leaf)" | Out-File -FilePath "$InstallerOut.sha256" -Encoding ascii
    Write-Host "[typolith] Done: $InstallerOut"
} else {
    Write-Host "[typolith] Inno Setup (ISCC.exe) not found; portable zip ready at $PortableZip"
}
