# Obtaining and quantizing models

The [Hugging Face](https://huggingface.co) platform hosts [thousands of models](https://huggingface.co/models?library=gguf&sort=trending) compatible with `llama.cpp`:

- [Trending](https://huggingface.co/models?library=gguf&sort=trending)

You can use any `llama.cpp`-compatible model from [Hugging Face](https://huggingface.co/) using this CLI argument: `-hf <user>/<model>[:quant]`. For example:

```sh
llama cli -hf ggml-org/gemma-3-1b-it-GGUF
```

You can use the same CLI invocation to download from other sites, by pointing the `MODEL_ENDPOINT` environment variable to an endpoint compatible with the Hugging Face API.
`llama.cpp` can also run models you have downloaded locally to your filesystem.

## Dory 2.0 on a P104-100

For NVIDIA-Nemotron-Labs-Dory2.0-4B, use `-hf nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`.

On one CUDA device, Dory 2.0 can compute loop conditioning once at model load. It keeps separate FP32 vectors for each execution of a shared layer. Adjacent Q8_0 weights in V, K, Q order can also share a single projection without changing the GGUF. With active LoRA adapters the graph computes the conditioning and projections separately. Set `LLAMA_DORY2_OPT=0` before loading the model to disable both optimizations for comparison.

For example, to run two loops with independent attention caches on a P104-100:

```sh
llama-server -m "$MODEL" -ngl 999 --fit off -c 4096 -np 1 -b 256 -ub 256 -fa off \
    --no-context-shift --jinja --reasoning on \
    --override-kv 'dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop'
```

Changing the loop count or KV cache mode changes the model computation. Keep both fixed when comparing performance. See also [CUDA Graphs on Pascal](build.md#ggml_cuda_pascal_graphs).

## Qwen4 35B A3B on a P104-100

The [Linux launcher](../scripts/qwen4-p104.sh) uses a single 8 GiB P104-100, host experts and on-demand reads of the large PLE embedding table. The profiles were tested with 32 GiB of system RAM. Use the same `llama-server` build as for Dory 2.0. Run one command at a time:

```sh
scripts/qwen4-p104.sh q4  "$Q4_MODEL"
scripts/qwen4-p104.sh mix "$MIX_MODEL"
scripts/qwen4-p104.sh q4  "$Q4_MODEL"  "$MMPROJ"
scripts/qwen4-p104.sh mix "$MIX_MODEL" "$MMPROJ"
```

Pass local GGUF paths. `q4` selects the Q4_K_M profile and `mix` selects the Mix-31G profile. For text the launcher caches experts in 4608 or 4096 MiB of VRAM respectively. Once the cache is full the CPU handles misses. Providing a vision projector runs it on the CPU and uses a static split with the first 30 blocks' routed experts on the CPU. `QWEN_PROFILE=static` or `QWEN_PROFILE=cache` overrides this choice. Both profiles use `--no-op-offload` to avoid transferring host weights for prompt batches.

The launcher defaults to `build-p104/bin/llama-server` and `127.0.0.1:8096`. Set `LLAMA_SERVER`, `QWEN_PORT` or `QWEN_UI` (static UI directory) to override these settings. For a local CUDA toolkit the launcher uses `CUDA_HOME` or the build's `CUDAToolkit_ROOT`. With multiple P104 cards select one by UUID in `CUDA_VISIBLE_DEVICES`.

The launcher enables experimental Pascal graphs; set `GGML_CUDA_PASCAL_GRAPHS=0` to disable them. It defaults to eight threads, `QWEN_REASONING=off` and `QWEN_CHECKPOINTS=0`. Set `QWEN_THREADS` for the thread count and optionally `QWEN_CPU_LIST` for CPU affinity with `taskset`.

On a single device with Flash Attention off, Qwen4 can share one fused QSA mask across attention layers when every padded pool fits the selection budget. Each layer still updates its own index keys. The graph switches to separate masks when ranking can affect the selection.

## Model files and quantization

After downloading a model, use the CLI tools to run it locally - see below.

`llama.cpp` requires the model to be stored in the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) file format. Models in other data formats can be converted to GGUF using the `convert_*.py` Python scripts in this repo.
To learn more about model quantization, [read this documentation](../tools/quantize/README.md)

The Hugging Face platform provides a variety of online tools for converting, quantizing and hosting models with `llama.cpp`:

- Use the [GGUF-my-repo space](https://huggingface.co/spaces/ggml-org/gguf-my-repo) to convert to GGUF format and quantize model weights to smaller sizes
- Use the [GGUF-my-LoRA space](https://huggingface.co/spaces/ggml-org/gguf-my-lora) to convert LoRA adapters to GGUF format (more info: https://github.com/ggml-org/llama.cpp/discussions/10123)
- Use the [GGUF-editor space](https://huggingface.co/spaces/CISCai/gguf-editor) to edit GGUF meta data in the browser (more info: https://github.com/ggml-org/llama.cpp/discussions/9268)
- Use the [Inference Endpoints](https://ui.endpoints.huggingface.co/) to directly host `llama.cpp` in the cloud (more info: https://github.com/ggml-org/llama.cpp/discussions/9669)

## Exporting per-layer embeddings separately

For models with a per-layer embedding (PLE) table, export the backbone and table from the same checkpoint:

```sh
python3 convert_hf_to_gguf.py /path/to/model --no-ple --outfile model-no-ple.gguf
python3 convert_hf_to_gguf.py /path/to/model --ple-only --outfile model-ple.gguf
llama-cli -m model-no-ple.gguf --shard model-ple.gguf
```

`--no-ple` excludes only `per_layer_token_embd.weight` and keeps the PLE metadata and projection weights. `--ple-only` exports only that table, without a tokenizer. Each export supports `--outtype`, so the table and backbone can use different precisions. Default output names start with `no-ple-` and `ple-` respectively.

These modes are mutually exclusive and require a model with a PLE table, such as Qwen3.8 Flash Next or Gemma 4. They cannot be combined with vocabulary, multimodal projector, MTP-only, or DSpark-only export. `--no-ple` can be combined with `--no-mtp`.

`--ple` is an alias for `--shard`. Extra shards can be comma separated or supplied with repeated options, for example `-m backbone.gguf --shard /fast/ple.gguf,/other/token-embd.gguf`. Paths may be on different drives. Tensor names must be unique across all files, except for the PLE case below.

A numbered backbone is auto-discovered and checked as usual; explicitly supplied paths outside that numbered set are appended as extra shards. Their split numbering is ignored, and the loader uses the actual combined tensor count. Paths already in the discovered set are loaded once. If the main filename does not follow the numbered naming scheme, an explicit backbone list must still match its declared split count and order.

If an extra shard holds only `per_layer_token_embd.weight`, it replaces the PLE table of the model. If the model already has the table, the extra shard overrides it. A backbone split that holds only that tensor is skipped, and it can be absent from disk. This lets one PLE file be shared across quants and releases, for example `-m model-Q4_K_M-00001-of-00003.gguf --shard /fast/ple-Q8_0.gguf`.
