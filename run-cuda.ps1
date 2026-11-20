[CmdletBinding()]
param(
    [string]$SourcePackage = (Join-Path $PSScriptRoot '..\voice-changer\dist\windows-cuda\MMVCServerSIO'),
    [ValidateSet('FCPE', 'RMVPE')]
    [string]$PitchDetector = 'RMVPE',
    [switch]$HalfPrecision,
    [switch]$UseCpal,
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
$rmvpe = Join-Path $SourcePackage "pretrain\rmvpe$suffix"
$fcpe = if ($env:VC_FCPE_PATH) { $env:VC_FCPE_PATH } else { Join-Path $SourcePackage 'pretrain\fcpe.onnx' }
$fcpeAvailable = Test-Path -LiteralPath $fcpe -PathType Leaf
if ($fcpeAvailable) {
    $fcpe = (Resolve-Path -LiteralPath $fcpe).Path
}
if (!$PSBoundParameters.ContainsKey('PitchDetector') -and !(Test-Path -LiteralPath $rmvpe -PathType Leaf) -and $fcpeAvailable) {
    $PitchDetector = 'FCPE'
}
$pitch = if ($PitchDetector -eq 'FCPE') { $fcpe } else { $rmvpe }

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
    VC_RMVPE_PATH = $rmvpe
    PATH = "$cudaLibraries;$env:PATH"
}
if ($fcpeAvailable) {
    $variables['VC_FCPE_PATH'] = $fcpe
}
$optionalAssets = @{
    VC_CREPE_TINY_PATH = (Join-Path $SourcePackage 'pretrain\crepe_onnx_tiny.onnx')
    VC_CREPE_FULL_PATH = (Join-Path $SourcePackage 'pretrain\crepe_onnx_full.onnx')
    VC_RMVPE_CHECKPOINT_PATH = (Join-Path $SourcePackage 'pretrain\rmvpe.pt')
    VC_FCPE_CHECKPOINT_PATH = (Join-Path $SourcePackage 'pretrain\fcpe.pt')
    VC_CREPE_TINY_CHECKPOINT_PATH = (Join-Path $SourcePackage 'pretrain\crepe_tiny.pth')
    VC_CREPE_FULL_CHECKPOINT_PATH = (Join-Path $SourcePackage 'pretrain\crepe_full.pth')
}
foreach ($entry in $optionalAssets.GetEnumerator()) {
    if ([string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable($entry.Key)) -and (Test-Path -LiteralPath $entry.Value -PathType Leaf)) {
        $variables[$entry.Key] = (Resolve-Path -LiteralPath $entry.Value).Path
    }
}
$portaudio = Join-Path $SourcePackage '_internal\_sounddevice_data\portaudio-binaries\libportaudio64bit-asio.dll'
if (!$UseCpal -and [string]::IsNullOrEmpty($env:VC_PORTAUDIO_PATH) -and (Test-Path -LiteralPath $portaudio -PathType Leaf)) {
    $variables['VC_PORTAUDIO_PATH'] = (Resolve-Path -LiteralPath $portaudio).Path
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
