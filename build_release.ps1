# GitHub Releases 配布用 Windows (.exe + ZIP) ビルドスクリプト
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw ".venv\Scripts\python.exe が見つかりません。"
}

$DistAppDir = Join-Path $RootDir "dist\DirectionSignTool"
$ZipPath = Join-Path $RootDir "dist\DirectionSignTool-win64.zip"

Write-Host "[1/4] PyInstaller でビルドしています..."
& $PythonExe -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --name DirectionSignTool `
    --add-data "static;static" `
    --hidden-import uvicorn.logging `
    --hidden-import uvicorn.loops `
    --hidden-import uvicorn.loops.auto `
    --hidden-import uvicorn.protocols `
    --hidden-import uvicorn.protocols.http `
    --hidden-import uvicorn.protocols.http.auto `
    --hidden-import uvicorn.protocols.http.h11_impl `
    --hidden-import uvicorn.protocols.http.httptools_impl `
    --hidden-import uvicorn.protocols.websockets `
    --hidden-import uvicorn.protocols.websockets.auto `
    --hidden-import uvicorn.lifespan `
    --hidden-import uvicorn.lifespan.on `
    --collect-all vtracer `
    launcher.py

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller ビルドに失敗しました (終了コード: $LASTEXITCODE)"
}

Write-Host "[2/4] 配布用 README.txt を配置しています..."
Copy-Item -Path (Join-Path $RootDir "RELEASE_README.txt") -Destination (Join-Path $DistAppDir "README.txt") -Force

Write-Host "[3/4] 個人データ（parts / output）の混入を除外しています..."
foreach ($dirName in @("parts", "output")) {
    $candidate = Join-Path $DistAppDir $dirName
    if (Test-Path $candidate) {
        Remove-Item -Path $candidate -Recurse -Force
    }
}

Write-Host "[4/4] 配布用 ZIP を作成しています..."
if (Test-Path $ZipPath) {
    Remove-Item -Path $ZipPath -Force
}
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $DistAppDir,
    $ZipPath,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $true
)

$zipInfo = Get-Item $ZipPath
$sizeMb = [Math]::Round($zipInfo.Length / 1MB, 2)
Write-Host "完了: $ZipPath ($sizeMb MB)"
