# Drama 3 modular weights

[Studio](GUIDE.md) reads two formats. The configured model path wins,
followed by a complete v2 installation and then v1. Reload after switching.

| Version | Format | Installed folder | Full attention |
| --- | --- | --- | --- |
| [v2](https://huggingface.co/PineCookie/drama-3-int4-higgs/tree/f19d1d946ea5259d799f74ecd77466ba0aae5d93) | `drama3-mixed`, version 2 | `fishaudio__drama-3__mixed` | INT8 G128 |
| [v1](https://huggingface.co/PineCookie/drama-3-int4-higgs/tree/dedb85dba9318b2353cec15eda1142f8586a4e80) | `drama3-int4` | `fishaudio__drama-3__int4` | INT4 G32 |

## Direct conversion

The default converter reads the [official FP8 checkpoint](https://huggingface.co/fishaudio/drama-3/tree/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216)
in module order. It writes one shard at a time into a sibling `.build`
directory and promotes the directory after the manifest is complete.

- Routed experts use HIGGS INT4 G128. Each shard owns five consecutive
  layers. All layers use the same grid and the two sign vectors in shard one.
- Q/K/V/O are quantized directly from BF16. Each projection has signed
  INT8 `qweight` [K, N] and FP16 `scales` [K/128, N].
- DeltaNet `in_proj_qkv`, `in_proj_z` and `out_proj` use symmetric
  INT4 G32 with packed weights, scales, zero points and group indices.
- Other tensors retain their original precision. The audio decoder stays
  BF16 on disk. The codec remains in `codec.pth` outside the tensor index.

## Shard layout

All 16 files below use the `.safetensors` extension. Sizes exclude headers.

| File stem | Tensors | MiB | Ownership |
| --- | ---: | ---: | --- |
| `experts-00001-of-00008` | 7,682 | 1,980.01 | Layers 0–4 and both Hadamard sign vectors |
| `experts-00002-of-00008` through `experts-00008-of-00008` | 7,680 each | 1,980 each | Five consecutive layers each, ending at 35–39 |
| `attention` | 80 | 264.06 | Full attention Q/K/V/O weights and scales |
| `linear_attention` | 540 | 565.32 | All linear attention tensors, including convolution, gates and norms |
| `shared_experts` | 160 | 240.16 | Shared experts and shared expert gates |
| `embeddings` | 1 | 985.50 | Language token embeddings |
| `lm_head` | 1 | 985.50 | Language output head |
| `backbone` | 141 | 40.33 | 40 routers, 80 layer norms, 20 Q/K norms and final norm |
| `audio_shared` | 57 | 784.08 | `audio_decoder.*` and `audio_decoder_mtp_shared.*` |
| `audio_mtp` | 135 | 1,548.18 | `audio_decoder_mtp.*` |

## Verification

The v2 index maps 62,557 keys to files. Its `metadata.total_size` counts
22,285,537,536 payload bytes. The complete installation uses about 22.53 GiB.

Startup checks the v2 format, file sizes, config and index hashes, tensor
ownership and full-attention shapes. Use `convert --verify` as shown in
the guide for all SHA-256 checks. Local builds report quantization errors
separately for experts, linear attention and full attention. The published
v2 statistics under `v1_source` describe the earlier INT4 conversion.
