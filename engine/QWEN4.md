# Qwen4-35B-A3B on gfx1201

This native HIP text path uses ie-serve's GGUF reader, HTTP server, tokenizer, sampling and prefix cache. It targets the qwen4exp 35B layout with IQ4_NL input embeddings and a separate Q8_0 Engram table.

## Windows build and launch

Run `./build-qwen4.ps1` in engine with MinGW GCC, Python and ROCm LLVM available. Pass `-Sdk` with the directory containing amdclang.exe and ld.lld.exe when needed. Put the ROCm core and libraries bin directories on PATH. Set IE_QWEN4_ENGRAM to the mapped table file, IE_Q4_GRAPH=1, IE_Q4_HOT_KV=8192 and IE_CACHE_EVERY=1024.

```
build\ie-serve.exe FIRST_UD_IQ2_M_SHARD.gguf --backend gpu --hsaco build\qwen4.hsaco --ctx 262144 --chunk 256 --draft 1 --host 127.0.0.1 --port 18084 --name qwen4-35b-a3b
```

The window includes formatting, input and output. One conversation runs at a time. Text chat supports thinking on and off. Vision, adapters, external drafters and persistent disk checkpoints are unsupported. Tool formatting shares code with the previous Qwen family and remains unvalidated.

## Execution and memory

* The main 40 blocks, embedded prediction block and vocabulary projection run on the GPU. CPU workers read only the required embedding and Engram rows and prepare the next chunk during GPU execution. The operating system can reclaim mapped pages.
* `--draft 1` proposes one token with block 40. The target checks both positions. Sampling always consumes target logits. On rejection the engine restores the intermediate recurrent state. The short history rings retain enough entries for one rejected token. Saving a checkpoint first resolves outstanding speculation. Four host checkpoints preserve the residual, recurrent matrices, convolution and index histories and Engram token IDs. `--draft 0` disables the prediction block.
* K and V use four bits with a 32-channel Walsh transform. Each completed group of four tokens has an FP16 search key on the GPU. IE_Q4_HOT_KV keeps a prefix in VRAM. Beyond it, mapped RAM grows in 4096-token pages. The GPU stages selected groups once per layer and chunk, with a direct fallback if the staging buffer fills. Without this setting all KV stays in VRAM. IE_Q4_MTP_HOST=1 can place draft experts in mapped RAM at a speed cost.
* Dense prefill uses wave32 FP16 WMMA with FP32 accumulation, padded LDS tiles and 128-bit transfers. Narrow projections use a separate schedule. Routed experts share weights across up to 16 slots using integer WMMA and per-block scales. The kernels use explicit LDS waits and barriers. HIP graphs replay fixed shapes. The dense schedule adapts [AMD's RDNA GEMM guide](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html) to compressed weights. See also [AMD's RDNA 4 WMMA guide](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-1/).

## Short checks

Run `python tests/qwen4_smoke.py` for retrieval and prefix restoration. Run `python tests/qwen4_bench.py` for code or append `--mixed` for prose and sampling. Compare greedy hashes on fresh servers with the same chunk size and cache settings. Timing excludes cached input tokens.

Run `python tests/qwen4_kv.py build/qwen4.hsaco` for a synthetic single-layer boundary check. Set IE_HIP_DLL to the full ROCm runtime DLL path if necessary. This checks sparse addressing, ties and attention sums near 128K and 256K. It cannot establish full-model retrieval quality or throughput at those lengths.

## Reference run

The portable Windows launcher is `run-qwen4.ps1 -Model FIRST_SHARD -Engram TABLE -RocmPackages SITE_PACKAGES`. Use Ctrl+C to stop it. The optional -Bin argument selects the build directory. The reference measurements in [qwen4_baseline.json](tests/qwen4_baseline.json) include short greedy and sampled requests, cache reuse, retrieval across the mapped-memory boundary and synthetic attention tests. The last five code prompts reached median 2181 input and 169 generated tokens/s on an RX 9070 XT. See the [upstream credits](../README.md#credit-and-license).
