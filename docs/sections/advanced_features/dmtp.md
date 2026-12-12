# Online DMTP training on Ascend NPU

This guide runs Qwen3.6-27B DMTP through an SGLang capture server, Mooncake,
and the canonical DFlash2 trainer with native-MTP conditioning. It does not use
offline feature files.

## Capture providers

Prefer SGLang's native `--enable-return-mtp-hidden-states` when the server
supports it. The capture plugin consumes that output directly and supports
contiguous prefill chunks.

Ascend builds without that flag can set `SPECFORGE_MTP_MODEL_PATH` to the target
checkpoint. The plugin then loads `FrozenMTPCapture` on the writer rank and
computes the same shifted, post-normalization MTP features after target prefill.
The native output takes priority when both are available. The fallback:

- requires the SpecForge checkout and `plugins/sglang-spec-capture` on
  `PYTHONPATH` in the capture-server environment;
- supports text-only, single-document, dense Qwen3.5/Qwen3.6 checkpoints with
  one unquantized native MTP layer and default RoPE;
- requires `--chunked-prefill-size -1` and `--disable-radix-cache`;
- uses SDPA and does not run speculative decoding or the SGLang draft worker.

The captured feature is `mtp_hidden_states` with `anchor_post_norm_v1`
alignment. Row zero is padding, and row `a` consumes token `a` and target state
`a - 1` to predict token `a + 1`.

## Start the online stack

Use the same checkpoint for the target and the frozen provider. The checked-in
recipe defaults to `/weight/Qwen/Qwen3.6-27B`.

```bash
export MODEL=/weight/Qwen/Qwen3.6-27B
export SPECFORGE_ROOT=/path/to/SpecForge
export PYTHONPATH="$SPECFORGE_ROOT:$SPECFORGE_ROOT/plugins/sglang-spec-capture:${PYTHONPATH:-}"
export MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:35551
export MOONCAKE_METADATA_SERVER=http://127.0.0.1:35880/metadata
export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
export MOONCAKE_PROTOCOL=tcp
export MC_FORCE_TCP=1

mooncake_master --enable_http_metadata_server=true \
  --rpc_port=35551 --http_metadata_server_port=35880 \
  --metrics_port=35903 --enable_metric_reporting=false &
```

Start a TP2 capture server on devices 0 and 1. Keep graph replay disabled for
this capture smoke path and stage the assembled features on the host:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
SPECFORGE_SPEC_CAPTURE=1 \
SPECFORGE_MTP_MODEL_PATH="$MODEL" \
SGLANG_PLUGINS=specforge_spec_capture \
SGLANG_SPEC_CAPTURE_GPU_PUT=0 \
python -m sglang.launch_server \
  --model-path "$MODEL" --device npu --dtype bfloat16 --tp-size 2 \
  --mamba-ssm-dtype bfloat16 \
  --attention-backend ascend --skip-tokenizer-init \
  --mem-fraction-static 0.8 \
  --speculative-algorithm DFLASH \
  --enable-return-aux-hidden-states \
  --return-aux-hidden-state-layer-ids 1 16 31 46 61 \
  --return-hidden-states-mode full \
  --disable-radix-cache --disable-cuda-graph --chunked-prefill-size -1 \
  --host 127.0.0.1 --port 30000
```

On 910B3, `--mamba-ssm-dtype bfloat16` avoids GDN kernels that reject FP32
initial state. Validate teacher-feature and serving-token parity when changing
this cache dtype. Remove it only on a stack that supports the model's configured
FP32 state.

`DFLASH` selects the auxiliary-feature convention; it does not enable an MTP
rollout. `/server_info` advertises `spec_capture_mtp_hidden: true` and
`spec_capture_mtp_hidden_alignment: anchor_post_norm_v1` after the provider is
ready.

Start the two-rank trainer on devices 2 and 3 after the server is healthy:

```bash
ASCEND_RT_VISIBLE_DEVICES=2,3 \
HCCL_CONNECT_TIMEOUT=7200 HCCL_EXEC_TIMEOUT=7200 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
specforge train \
  -c examples/configs/online/disaggregated/external/qwen3.6-27b-dmtp-npu.yaml
```

`MC_FORCE_TCP=1` prevents the Ascend Mooncake wheel from initializing its
Ascend transport on the supported host-publication + TCP route. The recipe uses
pageable host receive buffers and moves floating-point features to the trainer
NPU explicitly; it does not rely on the pinned-buffer registration path.

The recipe keeps control and consumer state under `/tmp` because obsfs does not
support the hard links used for producer claims. Checkpoints remain under the
configured `output_dir`. Keep those two state directories on local POSIX storage
when moving the run to another host.

Update the dataset path before a real run. The recipe keeps SDPA, FSDP1,
eager loss, native RMSNorm/SwiGLU, and grouped-convolution fallback on NPU.
`loss.fused: false` is intentional: the default fused CE/L1 token kernel is
CUDA-only. Device counts and `num_anchors` should be adjusted to the available
HBM and the intended production topology.

## Validation

Run the provider, plugin, and NPU objective tests with:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m unittest -v \
  tests.test_runtime.test_dmtp_frozen_capture \
  tests.test_runtime.test_dmtp_capture_plugin \
  tests.test_runtime.test_dmtp_npu_online
```

For a native-weight online smoke, use `tests.test_runtime.test_dmtp_capture_live`
with a server that supports native MTP output, or the commands above with the
frozen provider. A short smoke establishes feature alignment and optimizer
execution only; convergence, numerical parity with a GPU run, and training
throughput require separate measurements.

### Ascend online smoke, 2026-12-12

A real-weight run on 910B3 used `/weight/Qwen/Qwen3.5-4B`, one capture rank,
one FSDP trainer rank, BF16 GDN state, host publication + forced TCP, pageable
receive, and SDPA. Four 256-token prompts completed with `prompts_failed=0`.
The online run completed two optimizer steps and wrote complete step-1 and
step-2 checkpoints. Loss moved from 12.427736 to 12.201630, representative
backbone tensors stayed finite, and `mtp_fusion.up.weight` changed between the
checkpoints. `/server_info` reported `spec_capture_mtp_hidden: true` with
`anchor_post_norm_v1`; the capture server and Mooncake master both exited with
status 0.

The targeted provider/plugin/NPU suite passed 15 tests. The existing capture
suite passed 55 tests with seven CUDA-only skips. This establishes the online
capture, transport, and optimizer path only. It does not establish convergence,
GPU numerical parity, training throughput, a 27B run, or multi-rank HCCL
validation.
