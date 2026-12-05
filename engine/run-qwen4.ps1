param(
  [Parameter(Mandatory=$true)][string]$Model,
  [Parameter(Mandatory=$true)][string]$Engram,
  [string]$Bin,
  [string]$RocmPackages,
  [ValidateSet(0,1)][int]$Draft = 1,
  [switch]$FullDraftVocabulary,
  [switch]$MappedDraftExperts,
  [int]$Port = 18084
)
$ErrorActionPreference = 'Stop'
if (!$Bin) {
  $Bin = if (Test-Path "$PSScriptRoot/ie-serve.exe") { $PSScriptRoot } else { "$PSScriptRoot/build" }
}
if ($RocmPackages) {
  $env:PATH = "$RocmPackages/_rocm_sdk_core/bin;$RocmPackages/_rocm_sdk_libraries/bin;$env:PATH"
}
$env:IE_QWEN4_ENGRAM = (Resolve-Path -LiteralPath $Engram).Path
$env:IE_Q4_GRAPH = '1'
$env:IE_Q4_DRAFT_SHORTLIST = if ($FullDraftVocabulary) { '0' } else { '1' }
$env:IE_Q4_HOT_KV = '8192'
$env:IE_CACHE_EVERY = '1024'
$env:IE_Q4_HOST_HEAD = ''
$env:IE_Q4_MTP_HOST = if ($MappedDraftExperts) { '1' } else { '' }
& "$Bin/ie-serve.exe" (Resolve-Path -LiteralPath $Model).Path --backend gpu --hsaco "$Bin/qwen4.hsaco" --ctx 262144 --chunk 1024 --draft $Draft --host 127.0.0.1 --port $Port --name qwen4-35b-a3b
exit $LASTEXITCODE
