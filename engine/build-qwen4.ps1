param([string]$Sdk="$PSScriptRoot/../.rocm-venv/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin",[switch]$KernelsOnly)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory build -Force | Out-Null
& "$Sdk/amdclang.exe" -x c -std=c11 --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -nogpulib -O3 -c kernels/ie_qwen4.c -o build/q.o
if($LASTEXITCODE){throw 'AMD compilation failed'}
& "$Sdk/ld.lld.exe" -shared --no-undefined build/q.o -o build/qwen4.hsaco
if($LASTEXITCODE){throw 'AMD link failed'}
if($KernelsOnly){return}
$sets=@{}
foreach($line in Get-Content build-win.sh){
 if($line -match '^MK_(\w+)="([^"]+)"'){
  $key=$Matches[1];$value=$Matches[2]
  foreach($k in $sets.Keys){$value=$value.Replace('$MK_'+$k,$sets[$k])}
  $sets[$key]=$value
 }
}
$tables=foreach($k in 'DECODE','MTP','FLINT','FLINTL','INKLING','INKLING_VER'){"$k="+$sets[$k]}
python tools/mk_gen.py kernels/ie_mk.c build/ie_mk_gen.h @tables
if($LASTEXITCODE){throw 'Kernel table generation failed'}
gcc -std=c11 -O2 -march=native -mno-avx -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64 -Ibuild -o build/ie-serve.exe src/common.c src/gguf.c src/model.c src/plan.c src/cpu.c src/hip.c src/gen.c prof/sm_profiler.c src/tok.c src/json.c src/chat.c src/vision.c src/serve.c -lm -lws2_32 -lpthread -lole32 -lwindowscodecs -luuid -static
if($LASTEXITCODE){throw 'Server build failed'}
