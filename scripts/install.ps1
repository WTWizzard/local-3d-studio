$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

function Invoke-Checked([string] $Program, [string[]] $Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Program $($Arguments -join ' ')"
    }
}

function Find-NvidiaSmi {
    $command = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $nvPath = Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe'
    if (Test-Path -LiteralPath $nvPath) { return $nvPath }
    throw 'NVIDIA driver unavailable. Install the current Windows 11 driver from nvidia.com and restart.'
}

function Find-Python {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $path = & $launcher.Source -3.10 -c 'import sys; print(sys.executable)'
        if ($LASTEXITCODE -eq 0 -and $path) { return "$path".Trim() }
    }
    $uv = Get-Command uv.exe -ErrorAction SilentlyContinue
    if ($uv) {
        Invoke-Checked $uv.Source @('python', 'install', '3.10') | Out-Host
        $path = & $uv.Source python find --managed-python 3.10
        if ($LASTEXITCODE -eq 0 -and $path) { return "$path".Trim() }
    }
    throw 'Python 3.10 x64 is required. Follow docs\INSTALLATION.md for the Python install steps, then rerun install.bat.'
}

try {
    $windows = Get-CimInstance Win32_OperatingSystem
    if (-not [Environment]::Is64BitOperatingSystem -or [int]$windows.BuildNumber -lt 22000) {
        throw '64-bit Windows 11 is required.'
    }
    $nvidia = Find-NvidiaSmi
    $gpuInfo = & $nvidia --query-gpu=name,driver_version,memory.total --format=csv,noheader
    if ($LASTEXITCODE -ne 0 -or -not $gpuInfo) { throw 'No NVIDIA GPU was detected. Check the NVIDIA driver.' }
    Write-Host $gpuInfo
    foreach ($gpu in $gpuInfo) {
        $driver = ($gpu -split ',')[1].Trim()
        if ([version]$driver -lt [version]'560.76') {
            Write-Warning 'For CUDA 12.6, update to a current NVIDIA driver. The CUDA tensor check will verify the installed driver.'
        }
    }
    $env:PYTHONUTF8 = '1'
    $env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
    $env:PIP_NO_INPUT = '1'
    $python = Join-Path $root '.venv\Scripts\python.exe'
    $check = "import platform, struct, sys; sys.exit(not (sys.version_info[:2] == (3, 10) and struct.calcsize('P') == 8 and platform.machine().upper() in ('AMD64', 'X86_64')))"
    if (-not (Test-Path -LiteralPath $python)) {
        $base = Find-Python
        Invoke-Checked $base @('-c', $check)
        Invoke-Checked $base @('-m', 'venv', '.venv')
    }
    Invoke-Checked $python @('-c', $check)
    $marker = Join-Path $root '.venv\studio-installed'
    if (Test-Path -LiteralPath $marker) { Remove-Item -LiteralPath $marker }
    Invoke-Checked $python @('-m', 'pip', 'install', '--only-binary=:all:', 'pip==26.2.2')

    Write-Host 'Installing official PyTorch 2.8.0 with CUDA 12.6...'
    Invoke-Checked $python @(
        '-m', 'pip', 'install', '--only-binary=:all:', '--index-url', 'https://download.pytorch.org/whl/cu126',
        'torch==2.8.0+cu126', 'torchvision==0.23.0+cu126'
    )
    Invoke-Checked $python @(
        '-m', 'pip', 'install', '--only-binary=:all:', '--index-url', 'https://pypi.org/simple',
        '-r', 'requirements.txt', '-r', 'requirements-inference.txt'
    )
    Invoke-Checked $python @('-m', 'pip', 'check')
    Invoke-Checked $python @('-m', 'scripts.bootstrap')
} catch {
    Write-Host ""
    Write-Host $_ -ForegroundColor Red
    Write-Host 'See docs\INSTALLATION.md and docs\TROUBLESHOOTING.md. You can rerun install.bat.'
    exit 1
}
