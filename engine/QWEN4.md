# Qwen4-35B-A3B on gfx1201

This native HIP text path uses ie-serve's GGUF reader, HTTP server, tokenizer, sampling and prefix cache. It targets the qwen4exp 35B layout with IQ4_NL input embeddings and a separate Q8_0 Engram table.

## v28 profile for the RX 9070 XT (16 GiB)

Build with the Windows command below. For a standalone server, run
`./run-qwen4.ps1 -Model FIRST_SHARD -Engram TABLE -MappedDraftExperts`.
This preset uses a 1024-token prefill chunk, an 8192-token hot KV cache,
one MTP draft token and full target verification. The draft expert weights
reside in mapped host RAM. Long prefill chunks use the fused Q6_K projection
and hyperconnection mix kernel.

For the Local Models widget, merge the Qwen entry from
[modelos.example.json](profiles/qwen4-gfx1201-v28/modelos.example.json) into
the widget's `modelos.json`. Replace the three directory placeholders with
absolute paths to your build, model and ROCm packages. The two SHA-256 values
identify the measured binaries. For a local rebuild, compute the hashes of
your executable and module and use those values. Start Qwen from the widget.

For OpenCode Desktop 2, merge the
[provider configuration](profiles/qwen4-gfx1201-v28/opencode.jsonc) into the
active project configuration. Point its key-file reference to the local file
used by your widget relay. Select **Local / Qwen4-35B-A3B**. The widget runs
the engine on loopback port 8090 and relays chat on 8091. The profile splits
262144 context tokens into 229376 input and 32768 output.

| Measurement | v28 with mapped draft experts |
| --- | ---: |
| Prefill, 16480 new tokens | 3318.6 tokens/s |
| Time to first text, same request | 4.968 s |
| Decode, median of six varied prompts | 147.0 tokens/s (114.5 to 159.1) |
| Byte-identical responses against the saved control | 15 of 15 |
| Draft tokens accepted across the 15 requests | 518 of 637 |

The performance run used the UD-IQ2_M GGUF and a Q8_0 Engram on Windows.
The 256K window is configured capacity. The longest request in this run
processed 16496 fresh tokens. A separate OpenCode Desktop chat completed
through the relay with a requested output limit of 32768 tokens.

## Windows build and launch

Run `./build-qwen4.ps1` in engine with MinGW GCC, Python and ROCm LLVM available. Pass `-Sdk` with the directory containing amdclang.exe and ld.lld.exe when needed. Put the ROCm core and libraries bin directories on PATH. Set IE_QWEN4_ENGRAM to the mapped table file, IE_Q4_GRAPH=1, IE_Q4_DRAFT_SHORTLIST=1, IE_Q4_HOT_KV=8192 and IE_CACHE_EVERY=1024.

```
build\ie-serve.exe FIRST_UD_IQ2_M_SHARD.gguf --backend gpu --hsaco build\qwen4.hsaco --ctx 262144 --chunk 1024 --draft 1 --host 127.0.0.1 --port 18084 --name qwen4-35b-a3b
```

The window includes formatting, input and output. One conversation runs at a time. Text chat supports thinking on and off. Vision, adapters, external drafters and persistent disk checkpoints are unsupported. Tool formatting shares code with the previous Qwen family and remains unvalidated.

## Execution and memory

* The main 40 blocks, embedded prediction block and vocabulary projection run on the GPU. CPU workers read only the required embedding and Engram rows and prepare the next chunk during GPU execution. The operating system can reclaim mapped pages.
* `--draft 1` proposes one token with block 40. The target checks both positions. Sampling always consumes target logits. On rejection the engine restores the intermediate recurrent state. The short history rings retain enough entries for one rejected token. Saving a checkpoint first resolves outstanding speculation. Four host checkpoints preserve the residual, recurrent matrices, convolution and index histories and Engram token IDs. `--draft 0` disables the prediction block.
* IE_Q4_DRAFT_SHORTLIST=1 limits the Q5_K proposal projection to 52992 rows. It keeps the first 24576 IDs, the last 512 and the two highest previous target logits per remaining group of sixteen. Two consecutive misses switch proposals to the full vocabulary until a hit or new prefill. Target verification and sampling always use all 248320 rows. The launcher enables this option by default. Pass -FullDraftVocabulary to disable it.
* K and V use four bits with a 32-channel Walsh transform. Each completed group of four tokens has an FP16 search key on the GPU. The index grows in pages covering 16384 tokens. Scoring and attention share a bounded scratch buffer. IE_Q4_HOT_KV keeps a prefix in VRAM. Beyond it, mapped RAM grows in 4096-token pages. The GPU stages selected groups once per layer and chunk, with a direct fallback if the staging buffer fills. Without this setting all KV stays in VRAM. IE_Q4_MTP_HOST=1 can place draft experts in mapped RAM at a speed cost.
* Dense prefill uses wave32 FP16 WMMA with FP32 accumulation, padded LDS tiles and 128-bit transfers. Narrow projections use a separate schedule. Routed experts share weights across up to 16 slots using integer WMMA and per-block scales. The kernels use explicit LDS waits and barriers. HIP graphs replay fixed shapes. The dense schedule adapts [AMD's RDNA GEMM guide](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html) to compressed weights. See also [AMD's RDNA 4 WMMA guide](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-1/).

## Short checks

Run `python tests/qwen4_smoke.py` for retrieval and prefix restoration. Add --page to exercise the first GPU index page transition in about 16500 tokens. Run `python tests/qwen4_bench.py` for code or append `--mixed` for prose and sampling. Compare greedy hashes on fresh servers with the same chunk size and cache settings. Timing excludes cached input tokens.

Run `python tests/qwen4_kv.py build/qwen4.hsaco` for a synthetic single-layer boundary check. Set IE_HIP_DLL to the full ROCm runtime DLL path if necessary. This checks routing, draft ID mapping, sparse addressing, ties and attention sums near 128K and 256K. It cannot establish full-model retrieval quality or throughput at those lengths.

## Reference runs

The portable Windows launcher is `run-qwen4.ps1 -Model FIRST_SHARD -Engram TABLE -RocmPackages SITE_PACKAGES`. Use Ctrl+C to stop it. The optional -Bin argument selects the build directory. The original v1 measurements in [qwen4_baseline.json](tests/qwen4_baseline.json) include short greedy and sampled requests, cache reuse, retrieval across the mapped-memory boundary and synthetic attention tests. The last five code prompts reached median 2181 input and 169 generated tokens/s on an RX 9070 XT. See [v2 results](tests/qwen4_v2.json) for the 1024-token chunk build, including measurements before and after cache tests. See the [upstream credits](../README.md#credit-and-license).

The RDNA4 kernels reuse attention data across heads, process recurrent columns together and unpack compressed weights in wider loads. The server overlaps Engram reads with GPU work and grows the GPU search index on demand. The MTP shortlist only changes proposals. The target verifies against its full vocabulary.

| Short code run | Input tok/s | Output tok/s |
| --- | ---: | ---: |
| v1 warm | 2181 | 169 |
| v2 initial batch, warm | 3027 | 208 |
| v2 after cache checks | 3130 | 210 |
| v2 after crossing 16K | 3121 | 208 |

Each row uses the last five of seven greedy requests, 1124 prompt tokens and 64 generated tokens. Input excludes cached tokens. All ten deterministic responses matched v1. Mixed generation ranged from 112.5 to 171.4 tok/s. The first cold request ran at 2318 / 150.

Configured for 262144 tokens total. Real retrieval, prefix reuse and changed suffixes passed at 16496 tokens. The 128K and 256K boundaries were checked with synthetic single-layer tests only. Long-context speed and quality remain unmeasured. Text only, one active conversation. Allow free system RAM and VRAM for growing caches.

Based on SaloQT/rdna4-amd-infer and Han Wang's amd.c. See the repository README for upstream credits and licensing details.

In the binary archive, run checks from engine and pass ./qwen4.hsaco to the synthetic test. Building from source requires the Git checkout. The Windows executable uses native CPU optimizations for the build host (Core i7-12700K). Rebuild on your machine if its instruction set differs.
