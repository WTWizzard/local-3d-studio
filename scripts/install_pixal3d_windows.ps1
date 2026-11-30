param([switch] $Login)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$runtime = Join-Path $env:LOCALAPPDATA 'Local3DStudio\Pixal3D'
$python = Join-Path $runtime 'venv\Scripts\python.exe'
$marker = Join-Path $runtime 'windows-installed'
$env:PYTHONUTF8 = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PIP_NO_INPUT = '1'
$env:HF_HOME = Join-Path $runtime 'huggingface'

function Invoke-Checked([string] $Program, [string[]] $Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Program $($Arguments -join ' ')"
    }
}

function Find-Python312 {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $path = & $launcher.Source -3.12 -c 'import sys; print(sys.executable)'
        if ($LASTEXITCODE -eq 0 -and $path) { return "$path".Trim() }
    }
    $uv = Get-Command uv.exe -ErrorAction SilentlyContinue
    if ($uv) {
        Invoke-Checked $uv.Source @('python', 'install', '3.12') | Out-Host
        $path = & $uv.Source python find --managed-python 3.12
        if ($LASTEXITCODE -eq 0 -and $path) { return "$path".Trim() }
    }
    throw 'Install Python 3.12 x64 from python.org or install Astral uv, then run this installer again.'
}

try {
    $windows = Get-CimInstance Win32_OperatingSystem
    if (-not [Environment]::Is64BitOperatingSystem -or [int]$windows.BuildNumber -lt 22000) {
        throw 'This installer targets Windows 11 x64.'
    }
    $check = "import platform, struct, sys; sys.exit(not (sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8 and platform.machine().upper() in ('AMD64', 'X86_64')))"
    if (-not (Test-Path -LiteralPath $python)) {
        $base = Find-Python312
        Invoke-Checked $base @('-c', $check)
        Invoke-Checked $base @('-m', 'venv', (Join-Path $runtime 'venv'))
    }
    Invoke-Checked $python @('-c', $check)
    if (Test-Path -LiteralPath $marker) { Remove-Item -LiteralPath $marker }
    Invoke-Checked $python @('-m', 'pip', 'install', '--only-binary=:all:', 'pip==26.2.2', 'huggingface-hub==0.36.0')
    if ($Login) {
        $hf = Join-Path $runtime 'venv\Scripts\hf.exe'
        Invoke-Checked $hf @('auth', 'login')
    }
    Invoke-Checked $python @('-m', 'scripts.bootstrap_pixal', '--check-access')

    Write-Host 'Installing pinned NVIDIA CUDA 12.8 packages and Windows extensions...'
    Invoke-Checked $python @(
        '-m', 'pip', 'install', '--only-binary=:all:', '--index-url', 'https://download.pytorch.org/whl/cu128',
        'torch==2.8.0+cu128', 'torchvision==0.23.0+cu128'
    )
    Invoke-Checked $python @('-m', 'pip', 'install', '--only-binary=:all:', '-r', 'requirements-pixal.txt')
    Invoke-Checked $python @('-c', 'from src.diagnostics import check_cuda; check_cuda(exercise=True)')
    Invoke-Checked $python @('-m', 'scripts.bootstrap_pixal', '--windows-extensions')
    Invoke-Checked $python @('-m', 'pip', 'check')
    Invoke-Checked $python @('-m', 'scripts.bootstrap_pixal')
    Set-Content -LiteralPath $marker -Value 'Pixal3D Windows ready' -Encoding ascii
} catch {
    Write-Host ""
    Write-Host $_ -ForegroundColor Red
    Write-Host 'See docs\PIXAL3D_WINDOWS.md, then rerun install_pixal3d_windows.bat.'
    exit 1
}
