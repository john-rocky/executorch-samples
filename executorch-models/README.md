# ExecuTorch-Models

Converted **.pte model zoo** for iOS / Android / edge with [ExecuTorch](https://pytorch.org/executorch/) XNNPACK.

Every model ships on Hugging Face with a verification card: parity vs PyTorch fp32
(max_abs_diff + correlation), measured latency, exact pre/post-processing spec, and license.
Conversion scripts for all models are in [`convert/`](convert/) — one common harness,
one small script per model.

Models ship in every precision that earns its slot. A reduced-precision `.pte` is
published only if it holds its accuracy against fp32 eager **and** comes out at
least 5% smaller; all variants take and return fp32 tensors, so switching precision
is a file swap. Where a precision did not make it, the card says so and why.

**If you like this repository, please give it a star.**

## Models

All of them are on Hugging Face, one repository each, with the card that qualified the
build: **[ExecuTorch Model Zoo](https://huggingface.co/collections/mlboydaisuke/executorch-model-zoo-6a7ff328390b63075ffeae5e)**.

## The biggest lever is the backend, not the precision

Everything here shipped as XNNPACK first, and XNNPACK is CPU-only. ExecuTorch also
carries a Core ML backend that reaches the Neural Engine, and on the same device
with the same deterministic input it is not a small difference:

| iPhone 17 Pro, same deterministic input | XNNPACK | Core ML | speedup |
|---|---|---|---|
| MODNet 512² | 81.7 ms | **5.9 ms** | 13.9x |
| Depth-Anything-V2-Small 518² | 500.8 ms | **42.7 ms** | 11.7x |
| DINOv2 ViT-S/14 518² | 490.3 ms | **40.8 ms** | 12.0x |
| ormbg 1024² | 292.8 ms | **24.5 ms** | 12.0x |
| U²-Net 320² | 109.8 ms | **10.2 ms** | 10.7x |
| EdgeTAM encoder 1024² | 66.5 ms | **12.2 ms** | 5.5x |
| YOLOX-s 640² | 35.9 ms | **10.2 ms** | 3.5x |

Median 12x, never below 3.5x, at roughly half the file size, with outputs agreeing
to within 3% on the mean — what fp16 compute costs. Depth-Anything-V2 goes from
73.4% delegated across 50 subgraphs to 100% in a single one. Every fp16 and int8
change measured on this shelf was worth at most 1.5x, so the whole quantization
effort does not add up to one backend switch.

Two things this does *not* mean. It does not mean XNNPACK was a mistake: the same
`.pte` runs on Android, and Core ML files do not. And it does not mean the
ExecuTorch layer is dead weight on Apple hardware — the same graph converted
straight through coremltools to a `.mlpackage` runs 47.9 ms against ExecuTorch's
48.0 ms, so wrapping it costs **0.3%**.

It also does not transfer to Android. Lowering the same models to the Vulkan
backend and running them on a Pixel 8a gives a median of 1.7x, not 12x — 3.5x on
ormbg at 1024², and a 0.65x *regression* on MODNet at 512². The win tracks input
size, so Vulkan is a per-model decision rather than a default, and it saves no
space: Vulkan keeps fp32 weights where Core ML halves them. Android ships XNNPACK.
Qualcomm's QNN is untested here — a Pixel is Tensor, so it needs a Snapdragon
device.

Core ML builds convert with `CONVERT_BACKEND=coreml` and no change to any export
script. 26 of the shelf's 29 models lower cleanly; RT-DETRv2 and D-FINE hit a
coremltools restriction on mixed-dtype `matmul`, and LaMa still carries a complex
tensor to its output.

### Vision

Sizes are MB; `corr` is the worst per-output correlation against torch fp32 eager,
measured on a real image.

| Model | Task | fp32 | fp16 | int8 | **Core ML (iOS)** | License |
|-------|------|------|------|------|------|---------|
| [EdgeTAM](https://huggingface.co/mlboydaisuke/EdgeTAM-ExecuTorch) | promptable segmentation | **19.7 enc + 24.7 dec** | 12.6 dec | — | **23.3** | Apache-2.0 |
| [MobileSAM](https://huggingface.co/mlboydaisuke/MobileSAM-ExecuTorch) | promptable segmentation | 28.3 enc + 20.5 dec | 10.5 dec | **14.0 enc** | **31.9** | Apache-2.0 / MIT |
| [SAM2.1-hiera-tiny](https://huggingface.co/mlboydaisuke/SAM2.1-hiera-tiny-ExecuTorch) | promptable segmentation | 109 enc + 25 dec (E2E mask IoU 1.0000) | 55.6 enc + 12.6 dec | — | **82.7** | Apache-2.0 |
| [RT-DETRv2-S](https://huggingface.co/mlboydaisuke/RT-DETRv2-S-ExecuTorch) | object detection (no NMS) | 81 | — | — | — | Apache-2.0 |
| [D-FINE-S](https://huggingface.co/mlboydaisuke/D-FINE-S-ExecuTorch) | object detection (no NMS) | 42 | — | — | — | Apache-2.0 |
| [YOLOX-s](https://huggingface.co/mlboydaisuke/YOLOX-s-ExecuTorch) | object detection | 36 | — | **9.2** (0.9998) | **18.5** | Apache-2.0 |
| [SSDLite320-MobileNetV3](https://huggingface.co/mlboydaisuke/SSDLite320-MobileNetV3-ExecuTorch) | object detection (raw head) | 14 | — | **3.9** (0.9688) | **7.5** | BSD-3 |
| [Depth-Anything-V2-Small](https://huggingface.co/mlboydaisuke/Depth-Anything-V2-Small-ExecuTorch) | monocular depth | 99 | **55.5** (1.0000) | — | **50.2** | Apache-2.0 |
| MoGe-2 ViT-S (not public at the moment, see below) | point map + normals + mask + scale | 141 | 96.6 | **76.4** | **73.2** | MIT |
| [DINOv2 ViT-S/14](https://huggingface.co/mlboydaisuke/DINOv2-ViT-S14-ExecuTorch) | feature extraction | 88 | 44.8 (0.9999) | **24.9** (0.9980) | **44.7** | Apache-2.0 |
| [CLIP ViT-B/32](https://huggingface.co/mlboydaisuke/CLIP-ViT-B32-ExecuTorch) | zero-shot classification | 352 img + 254 txt | 181 + 127 (1.0000) | **95.9** img (0.9957) | **303.6** | MIT |
| [MODNet](https://huggingface.co/mlboydaisuke/MODNet-ExecuTorch) | portrait matting | 26 | **24.4** (1.0000) | — | **13.8** | Apache-2.0 |
| [ormbg (ISNet)](https://huggingface.co/mlboydaisuke/ormbg-ExecuTorch) | background removal | 176 | — | **44.3** (1.0000) | **89.0** | Apache-2.0 |
| [DIS (IS-Net)](https://huggingface.co/mlboydaisuke/DIS-ISNet-ExecuTorch) | high-accuracy cutout | 176 | — | — | **89.0** | Apache-2.0 |
| [U²-Net](https://huggingface.co/mlboydaisuke/U2Net-ExecuTorch) | salient object segmentation | 176 | — | — | **89.0** | Apache-2.0 |
| [PIDNet-S](https://huggingface.co/mlboydaisuke/PIDNet-S-Cityscapes-ExecuTorch) | semantic segmentation | **31** | — | — | **15.8** | MIT |
| [TwinLiteNet](https://huggingface.co/mlboydaisuke/TwinLiteNet-ExecuTorch) | drivable area + lanes | 1.8 | — | — | **1.3** | MIT |
| [EDSR ×4](https://huggingface.co/mlboydaisuke/EDSR-x4-ExecuTorch) | super-resolution | 6.1 | — | **1.6** (0.9999) | **3.3** | Apache-2.0 |
| [Real-ESRGAN x4v3](https://huggingface.co/mlboydaisuke/Real-ESRGAN-x4v3-ExecuTorch) | super-resolution | **4.9** | — | — | **2.7** | BSD-3 |
| [LaMa](https://huggingface.co/mlboydaisuke/LaMa-Inpainting-ExecuTorch) | inpainting (512x512) | 205 | — | — | — | Apache-2.0 |
| [EfficientNet-B1](https://huggingface.co/mlboydaisuke/EfficientNet-B1-ExecuTorch) | classification | 31 | 28.8 (0.9998) | — | **16.3** | BSD-3 |
| [6DRepNet](https://huggingface.co/mlboydaisuke/6DRepNet-HeadPose-ExecuTorch) | head pose (6D rotation) | 157 | — | — | **78.8** | MIT |
| [RTMPose-s](https://huggingface.co/mlboydaisuke/RTMPose-s-Body-ExecuTorch) | 2D body pose (17 kpts) | **21.9** | — | — | — | Apache-2.0 |
| [RTMPose-m Hand](https://huggingface.co/mlboydaisuke/RTMPose-m-Hand-ExecuTorch) | hand pose (21 kpts) | 55.1 | — | — | — | Apache-2.0 |
| [RTMPose-m Face](https://huggingface.co/mlboydaisuke/RTMPose-m-Face-ExecuTorch) | face landmarks (106 kpts) | 67.9 | — | — | **34.4** | Apache-2.0 |
| [RTMPose-m Animal](https://huggingface.co/mlboydaisuke/RTMPose-m-Animal-ExecuTorch) | animal pose (17 kpts, AP-10K) | 54.5 | — | — | — | Apache-2.0 |

The Hugging Face page with our converted MoGe-2 file is not public at the moment, because on December 11, 2026 the authors of [MoGe-2](https://huggingface.co/Ruicheng/moge-2-vits-normal) changed the license of their weights to CC BY-NC-SA 4.0 (non-commercial use only).

Every fp32 variant is corr 1.000000. A dash means that precision is not published —
each model card explains the specific reason.

Every published int8 build has also been checked in its own units, not just in
correlation — mask IoU for the segmenters, PSNR for image-to-image, post-NMS
detection agreement for the detectors, cosine similarity for the embedding models,
delta-1 for depth. Those numbers are on the cards and `convert/audit_int8.py`
produces them:

**The number below is the worst image, not the median.** A build is judged by how
badly it can fail on an input you might feed it, so the gate reads the worst of ten
real images — reporting the median here is what let three builds stay published
after they had already failed.

| model | measured | worst of 10 images |
|-------|----------|--------------------|
| ormbg | mask IoU | 0.987 |
| EDSR | PSNR | 43.2 dB |
| SSDLite | firing detections agreeing | 99.8% |
| YOLOX | post-NMS detections matched | 93.8% |
| DINOv2 / CLIP | embedding cosine | 0.997 / 0.996 |
| MobileSAM encoder | embedding cosine | 1.000 |
| Whisper encoder | hidden-state cosine | 0.999 |
| MoGe-2 | point map / normals cosine | 1.000 |

Five int8 builds did not survive and were withdrawn. Correlation had cleared every
one of them:

| withdrawn | correlation said | the audit measured |
|-----------|------------------|--------------------|
| U²-Net | 0.980 | mask IoU 0.21 |
| DIS | 0.987 | mask IoU 0.46 |
| MODNet | 1.000 | mask IoU 0.60 |
| PIDNet-S | 0.999 | 90.0% of pixels keeping their class |
| Depth-Anything-V2 | 1.000 | delta-1 0.975 |

### Audio

| Model | Task | fp32 | fp16 | int8 | **Core ML (iOS)** | License |
|-------|------|------|------|------|------|---------|
| [Whisper-tiny](https://huggingface.co/mlboydaisuke/Whisper-tiny-ExecuTorch) | speech recognition | 32.9 enc + 198 dec | 17.6 enc + 99.1 dec | **11.7 enc** | **75.9** | Apache-2.0 |

Split encoder/decoder: the encoder runs once per 30-second window, the decoder once
per generated token. Static 128-token window, no KV cache — a greedy step is argmax,
append, re-run. The decoder `.pte` is larger than its 118 MB of weights because
Whisper's tied vocabulary matrix needs two representations in one file: an embedding
table to index and a delegate-packed copy for the output matmul.

### LLM (8da4w + 8-bit embedding, iPhone 17 Pro measured)

| Model | .pte | Decode (on-device) | License |
|-------|------|--------------------|---------|
| [LFM2.5-350M](https://huggingface.co/mlboydaisuke/LFM2.5-350M-ExecuTorch) | 253 MB | ~180 tok/s | — | LFM Open License |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/mlboydaisuke/LFM2.5-1.2B-Instruct-ExecuTorch) | 741 MB | 55–81 tok/s | — | LFM Open License |
| [Qwen3.5-0.8B](https://huggingface.co/mlboydaisuke/Qwen3.5-0.8B-ExecuTorch) | 651 MB | ~10 tok/s | — | Apache-2.0 |

All numbers are single-runtime ExecuTorch XNNPACK (CPU) measurements; details and
conditions are on each model card. LLM exports use `export_llm` configs in
[`llm_params/`](llm_params/) — instruct models **require the chat template**
(raw prompts return EOS immediately; see cards).

## Running one yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install executorch==1.4.0 torch==2.13 coremltools==9.0
python convert/export_yolox.py
```

That writes `pte/yolox_s_xnnpack_fp32.pte` and, on macOS, `pte/yolox_s_coreml_all.pte`
beside it, plus `results/yolox_s.json` with the parity numbers the card is rendered from.
Weights are pulled from their upstream source on first run.

Ten of the scripts import model code from a repository that is not on PyPI, and need to be
told where those checkouts are. Without `CONVERT_REPOS` they fail on the import line
(`ModuleNotFoundError: No module named 'src'` and its neighbours), which looks like a
broken script and is not one:

```bash
mkdir -p ~/third_party && cd ~/third_party
for r in thohemp/6DRepNet xuebinqin/DIS advimman/lama ZHKKKe/MODNet \
         ChaoningZhang/MobileSAM microsoft/MoGe XuJiacong/PIDNet \
         open-mmlab/mmpose chequanghuy/TwinLiteNet xuebinqin/U-2-Net; do
  git clone --depth 1 "https://github.com/$r"
done
export CONVERT_REPOS=~/third_party
```

| script | needs the checkout |
|---|---|
| `export_6drepnet.py` | `6DRepNet` |
| `export_dis.py` | `DIS` |
| `export_lama.py` | `lama` |
| `export_mobilesam.py` | `MobileSAM` |
| `export_modnet.py` | `MODNet` |
| `export_moge2.py` | `MoGe` |
| `export_pidnet.py` | `PIDNet` |
| `export_rtmpose.py` | `mmpose` |
| `export_twinlite.py` | `TwinLiteNet` |
| `export_u2net.py` | `U-2-Net` |

The other twenty-eight need nothing but the pip install.

### Choosing what gets built

A plain run emits the XNNPACK fp32 build and, on macOS, the Core ML one. Three variables
narrow or redirect that:

| variable | default | what it does |
|---|---|---|
| `CONVERT_BACKEND` | both | `xnnpack`, `coreml` or `vulkan` — pins one, and setting it at all stops the automatic Core ML build |
| `CONVERT_COREML_PRECISION` | `fp16` | `fp32` keeps the graph off the fp16 path, for decoders that iterate and lose too much in half |
| `CONVERT_COREML_UNIT` | `all` | which compute units Core ML may use |

So the Core ML fp32 build of a model whose decoder will not survive fp16 is:

```bash
CONVERT_BACKEND=coreml CONVERT_COREML_PRECISION=fp32 python convert/export_rtdetrv2.py
```

### Checking the numbers rather than taking them

The two device sweeps behind the speedup table are in [`results/`](results/), as recorded.
`convert/chart_delegate.py` reads them and draws the comparison, so the picture cannot
drift from the measurement:

```bash
pip install matplotlib
python convert/chart_delegate.py     # writes findings/coreml_vs_xnnpack.png
```

## Conversion recipe

```
torch.export → to_edge_transform_and_lower(XnnpackPartitioner) → .pte
```

[`convert/harness.py`](convert/harness.py) does export → lower → **parity gate vs
torch fp32 eager** (per-output max_abs_diff + correlation) → median latency →
delegate-coverage report → `results/*.json`, and
[`convert/gen_cards.py`](convert/gen_cards.py) renders the cards. Per-model scripts
are thin wrappers that:

- unwrap dict/dataclass outputs to tensors (harness accepts tensors/tuples only)
- tap raw detection heads instead of NMS-bearing forward paths
- fix layout at graph boundaries (`.contiguous()` — see SAM2.1 notes below)

## Picking a precision

Measured across every vision model above, not guessed:

**fp16 only pays off on transformers.** XNNPACK serializes convolution weights as
fp32 whatever dtype the graph carries (`op_conv2d.py` passes `force_fp32=True`), so
only weights that reach the delegate through `linear` actually shrink. ViT-based
models come out at 50–56% of fp32 (DINOv2 88.4 → 44.8 MB, CLIP image 351.6 → 180.7,
Depth-Anything-V2 99.0 → 55.5). Conv-only models come out at exactly 100% — ormbg,
PIDNet, TwinLiteNet, EDSR and SSDLite are byte-for-byte the fp32 file, plus cast
operations that make them slower. On a CNN, skip fp16 and go to int8.

**int8 is static for CNNs and dynamic for ViTs.** Static PT2E quantization takes
ViT outputs apart — DINOv2 drops to corr 0.380, CLIP image to 0.836,
Depth-Anything-V2 to 0.493. Quantizing only `linear` dynamically brings the same
models back to 0.998, 0.996 and 0.99998. Note that a *global* dynamic config also
annotates convolutions, which XNNPACK cannot lower (`ChannelsLastTaggedReshapePass:
required rank 4 tensor`), so scope it with `set_operator_type`.

**Calibrate on the input the model is designed to consume.** Both detectors here were first quantized against landscape photos containing almost no COCO objects, which moved YOLOX's boxes by up to 12 px; re-calibrating on street scenes took its correlation from 0.9988 to 0.9998. RTMPose is the sharper case — it is top-down, so it wants a crop around one person, and on whole photographs the fp32 model produces no coherent pose at all. `convert/make_person_crops.py` builds that set by running the shipped YOLOX over the same photos.

**Calibrate on imagery the model will actually meet.** Both detectors here were first quantized against landscape photos containing almost no COCO objects, which moved YOLOX's boxes by up to 12 px. Re-calibrating on street scenes — 653 firing detections instead of nearly none — took its correlation from 0.9988 to 0.9998 and its post-NMS agreement with fp32 to 94%.

**Calibrate and measure on real images.** A calibrated int8 model clips activations
it never saw, so parity measured on `torch.randn` reads far worse than the model
actually is. `convert/calib.py` loads a small image set for calibration and for the
parity gate.

**When fp16 breaks, check the model in eager before blaming the conversion.**
MobileSAM's TinyViT encoder returns corr -0.37 from a plain `model.half()` in eager,
with no ExecuTorch involved — some architectures simply are not half-precision safe,
and no amount of export-side work recovers that. Dynamic int8 was the answer for
that encoder instead (28.3 → 14.0 MB at corr 0.9999).

**Correlation is a first filter, not the verdict — finish with the task's own metric.** It misses in both directions. LaMa's int8 build clears the 0.95 bar at 0.958 and is 22 dB PSNR against fp32, which is visible degradation, so it is not published. EDSR's int8 reads 0.9999 and measures 47 dB, which really is invisible. 6DRepNet's reads 0.815 and works out to 46° of rotation error — a genuine failure, and the known one for re-parameterized RepVGG, whose fused branches leave weight ranges too wide for an int8 grid. Use PSNR for image-to-image, IoU for masks, degrees for pose, box/score agreement for detection.

**Some models just do not quantize.** EfficientNet-B1's int8 build keeps the fp32
top-1 label on 0 of 10 images, and the fp32 label is not even in its top-5. Neither
per-tensor weights, nor annotating only conv/linear, nor leaving the squeeze-excite
blocks in fp32 moves it, and 100% of its ops are on the delegate — this is a
quantization-accuracy limit that wants cross-layer equalisation or QAT, not
anything on the export side. Worth noting that locating the damage by correlating
intermediate features does not work either: cut at successive stages it reads
0.57, 0.39, 0.31, 0.17, 0.66 — non-monotonic, because correlation between post-SiLU
feature maps means nothing. RT-DETRv2 and D-FINE break in fp16
(corr 0.33 / 0.22) because their decoders refine boxes as
`sigmoid(inverse_sigmoid(ref) + delta)`, which fp16 cannot resolve.

### Verifying the cards, not just the weights

[`convert/verify_cards.py`](convert/verify_cards.py) — the parity gate proves a
`.pte` matches its PyTorch model and says nothing about whether the preprocessing
and decoding written on the card are right. Those are what an app copies, and a card
documenting the wrong normalisation ships a model nobody can use without any
correlation number noticing. This runs the documented recipe on real images and
asserts something that must hold if it is right: RTMPose's SimCC decode has to put
the nose above the shoulders and the shoulders above the hips, YOLOX's boxes have to
land in-frame with positive area after NMS, MODNet's matte has to be neither empty
nor the whole picture, MoGe's valid pixels have to carry positive finite depth, a confident click on any of
the three SAM-family repos has to return a mask that is neither empty nor the whole
frame, "a photo of a person" has to outrank "a photo of a car" on a portrait through
CLIP's two towers, and Whisper's greedy loop has to terminate at `<|endoftext|>`
instead of running to the window limit. All nine pass.

The CLIP and Whisper checks are the ones that earn their keep: they exercise the
tokenisation and the decode loop, which no parity number touches at all.

It has already earned its place twice. MobileSAM's metadata claimed four mask
outputs where the graph returns three. And DIS shipped with a doubled sigmoid — the
IS-Net forward already applies one — which squashed its mask into [0.5, 0.731], so
the documented "threshold at 0.5" marked every pixel as foreground. Parity read
1.000000 in both cases, because the exported graph faithfully reproduces whatever
wrapper it is handed; only running the documented recipe finds this class of error.

The DIS bug had a second victim. With the output compressed into a third of its
range, thresholded masks agreed too easily, and the int8 audit reported IoU 0.96.
Once the fp32 output was correct the real number was 0.91 median and 0.46 at worst,
and that build has been withdrawn. A broken range upstream flatters every quality
metric downstream.

### Re-authoring helpers

[`convert/fft_ops.py`](convert/fft_ops.py) — **inverse FFT that ExecuTorch can
lower.** `torch.fft.rfftn` exports and runs; the inverse does not. Building a
complex tensor hits `aten.complex`, which is outside the Core ATen opset, and
`view_as_complex` lowers but then fails at runtime. For a fixed spatial size the
inverse is a fixed linear map, so `IRFFT2` precomputes it as two real matmuls —
exportable, delegatable, and 3.1 MB of matrices at 512x512. Verified against
`torch.fft.irfftn` to ~1e-6, and a full Fast Fourier Convolution block round-trips
at corr 1.000000 on both the portable kernels and XNNPACK. This is what unblocks
the LaMa family — big-lama itself converts through it at corr 1.000000. Keep real and imaginary parts as separate tensors so no complex
value ever enters the graph.

### Hard-won notes (traps)

- **channels_last poisoning (SAM2.1)**: transformers' `get_image_embeddings()`
  returns channels_last tensors; torch.export specializes the graph to that layout
  and XNNPACK's runtime shape propagation misreads it (phantom `(64,256,64,64)`
  resizes). Fix: `.contiguous()` on encoder outputs / decoder inputs.
- **Non-contiguous runtime inputs are silently misread**: numpy
  `transpose(...).astype(...)` keeps strides (`order='K'`); feeding the result via
  `torch.from_numpy` to the ExecuTorch runtime gives garbage without any error.
  Always `np.ascontiguousarray` first.
- **Graph asserts**: RT-DETRv2 / D-FINE carry `_is_all_true` runtime asserts that
  the Edge verifier rejects — `harness.py convert_and_gate(..., strip_asserts=True)`
  erases them before lowering.
- **A PReLU model cannot be quantized on 1.4.0** — the two workarounds collide.
  Keeping PReLU on the delegate segfaults (below); excluding it from partitioning
  is fine in fp32 and fails at execute once quantized
  (`Propagating input shapes failed`), because the graph then has portable PReLU
  between delegated quantized convolutions. Three conv+PReLU layers reproduce it.
  Reported on [#21480](https://github.com/pytorch/executorch/pull/21480); landing
  that fix removes the need for the exclusion and closes both paths. This is why
  Real-ESRGAN and TwinLiteNet ship fp32-only.
- **XNNPACK PReLU segfault (executorch 1.4.0)**: PReLU constant data is not packed
  → use-after-free ([#17559](https://github.com/pytorch/executorch/issues/17559),
  fixed in [#21480](https://github.com/pytorch/executorch/pull/21480), not in 1.4.0).
  Workaround: exclude `PreluConfig` from the partitioner (see `convert/export_twinlite.py`).
- **Instruct LLMs need the chat template in benches too** — raw text returns
  `<|im_end|>` immediately and looks like broken generation.
- **Reshaping a constant inside the graph can silently corrupt its consumer**:
  MobileSAM's `TwoWayTransformer` opens with `image_pe.flatten(2).permute(0,2,1)`
  on a tensor that is constant for a fixed image size. Left in the graph, layer 0's
  keys come out at corr 0.78 against eager — with **no delegate involved**, and with
  every operator (attention, LayerNorm, MLP, flatten+permute) exact when exported on
  its own. Precompute the reshaped constant and pass it in as a buffer.
- **Quantized `slice` can stop a delegate from loading**: if PT2E gives a slice
  output a scale different from its input's, `xnn_define_static_slice` returns
  `xnn_status_invalid_parameter` and the whole method fails to load
  (`Init failed for backend XnnpackBackend`) — there is no partial fallback.
  It happens when a consumer such as `add` annotates the slice before
  `propagate_annotation` can share the producer's qspec. Workaround: drop
  `SliceCopyConfig` from the partitioner, or annotate conv/linear only.
- **fp16 needs data-dependent norms kept in fp32**: InstanceNorm / GroupNorm /
  LayerNorm compute variance from live activations, which overflows in fp16 and
  returns all-NaN (seen on MODNet's IBNorm). The harness keeps those layers in
  fp32 with cast boundaries; eval-mode BatchNorm is pure affine and stays fp16.

## Environment

- executorch 1.4.0 (pip), torch 2.13, Python 3.12
- LLM params JSONs are not bundled in the pip wheel — copy from the
  [executorch repo](https://github.com/pytorch/executorch) `examples/models/<family>/config/`
  at the matching tag.
