[CmdletBinding()]
param(
    [string]$SourcePackage = (Join-Path $PSScriptRoot '..\voice-changer\dist\windows-cuda\MMVCServerSIO'),
    [switch]$HalfPrecision,
    [string[]]$AppArguments = @()
)

$ErrorActionPreference = 'Stop'
if ($AppArguments -contains '--backend') {
    throw 'The NVIDIA launcher sets --backend cuda.'
}
$SourcePackage = (Resolve-Path -LiteralPath $SourcePackage).Path
$executable = Join-Path $PSScriptRoot 'target\release\vc-rust.exe'
if (!(Test-Path -LiteralPath $executable -PathType Leaf)) {
    $executable = Join-Path $PSScriptRoot 'vc-rust.exe'
}
$runtime = Join-Path $SourcePackage '_internal\onnxruntime\capi\onnxruntime.dll'
$cudaLibraries = Join-Path $SourcePackage '_internal\torch\lib'
$suffix = if ($HalfPrecision) { '.fp16.onnx' } else { '.onnx' }
$contentVec = Join-Path $SourcePackage "pretrain\content_vec_500$suffix"
$pitch = Join-Path $SourcePackage "pretrain\rmvpe$suffix"

if (!(Test-Path -LiteralPath $executable -PathType Leaf)) {
    throw 'Build the Windows executable with cargo build --release --locked.'
}
foreach ($file in @($runtime, $contentVec, $pitch)) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Missing CUDA package file: $file"
    }
}
if (!(Test-Path -LiteralPath $cudaLibraries -PathType Container)) {
    throw "Missing CUDA library directory: $cudaLibraries"
}

$previous = @{}
$variables = @{
    ORT_DYLIB_PATH = $runtime
    VC_CONTENTVEC_PATH = $contentVec
    VC_PITCH_PATH = $pitch
    VC_RMVPE_PATH = $pitch
    PATH = "$cudaLibraries;$env:PATH"
}
try {
    foreach ($key in $variables.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $variables[$key])
    }
    Push-Location -LiteralPath $PSScriptRoot
    try {
        & $executable --backend cuda @AppArguments | Out-Host
        $status = $LASTEXITCODE
    } finally {
        Pop-Location
    }
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key])
    }
}
exit $status
