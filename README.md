# ExecuTorch Showreel — iOS

Six models, one iPhone, one screen each. Four run on the Neural Engine through
ExecuTorch's Core ML delegate; the LLM runs on the CPU through XNNPACK. Every
number on screen is measured on the device as it runs.

| Act | Model | Engine | What runs |
|---|---|---|---|
| Object detection | YOLOX-s (COCO) | Core ML | boxes over the frame |
| Semantic segmentation | PIDNet-S (Cityscapes) | Core ML | 19-class palette, dominant classes named |
| Monocular depth | Depth Anything V2-S | Core ML | a wipe sweeps the photograph into its depth |
| Same model, both engines | MODNet | Core ML **and** XNNPACK | the identical graph timed on both, side by side |
| Text generation | Qwen3.5-0.8B, 8da4w | XNNPACK | tokens streamed from a fixed prompt |
| Speech recognition | Whisper-tiny | Core ML | a WAV transcribed, token by token |

The fourth act is the point of the whole thing. It loads MODNet twice — the
Core ML build and the XNNPACK build — and runs both on the same frame in the
same second, drawing both timings as bars. Nothing has to be taken on trust.

## Why iOS

The same `.pte` files run on Android, and on Android they run on the CPU,
because ExecuTorch has no working accelerator path there. On iOS the Core ML
delegate reaches the Neural Engine, and the gap is not subtle — measured on an
iPhone 17 Pro across seven models, **3.5x to 13.9x, median 12x**, at roughly
half the file size:

| model | XNNPACK (CPU) | Core ML (ANE) |
|---|---|---|
| Depth Anything V2-S | 500.8 ms | 42.7 ms |
| MODNet | 81.7 ms | 5.9 ms |

Those figures come from the model cards on the shelf, each of which also
carries the parity check against PyTorch eager that qualified the build.

## Running it

```bash
xcodegen generate
open ETShowreel.xcodeproj
```

The app reads everything from its own Documents directory, so the models go in
over Finder file sharing or `devicectl`:

```bash
D=$(pwd)/models
xcrun devicectl device copy to --device <UDID> --source $D/yolox_s_coreml_all.pte \
  --destination Documents/yolox_s_coreml_all.pte
```

What it looks for:

| file | from |
|---|---|
| `yolox_s_coreml_all.pte` | [YOLOX-s](https://huggingface.co/mlboydaisuke/YOLOX-s-ExecuTorch) |
| `pidnet_s_cityscapes_coreml_all.pte` | [PIDNet-S](https://huggingface.co/mlboydaisuke/PIDNet-S-Cityscapes-ExecuTorch) |
| `depth_anything_v2_small_coreml_all.pte` | [Depth Anything V2-S](https://huggingface.co/mlboydaisuke/Depth-Anything-V2-Small-ExecuTorch) |
| `modnet_portrait_matting_coreml_all.pte` + `..._xnnpack_fp32.pte` | [MODNet](https://huggingface.co/mlboydaisuke/MODNet-ExecuTorch) |
| `qwen.pte` + `qwen_tokenizer.json` | [Qwen3.5-0.8B](https://huggingface.co/mlboydaisuke/Qwen3.5-0.8B-ExecuTorch) |
| `whisper_tiny_encoder_coreml_all.pte` + `..._decoder_...` + `whisper_tokenizer.json` | [Whisper-tiny](https://huggingface.co/mlboydaisuke/Whisper-tiny-ExecuTorch) |
| `whisper_preprocess.pte` | `extension/audio/mel_spectrogram.py` in the ExecuTorch tree |
| `speech.wav` | any 16 kHz mono WAV |
| `scene.mp4` | optional, see below |

An act whose file is missing says so on screen and the reel moves on, so a
subset works fine.

### Recording the comparison

The reel runs on one engine at a time, full screen. Which one is decided by a file:

```bash
printf 'cpu' > engine.txt      # or 'coreml'; anything else, or no file at all, means Core ML
xcrun devicectl device copy to --device <UDID> --source engine.txt \
  --destination Documents/engine.txt
```

Record the whole reel once with each, then put the two side by side:

```bash
tools/side_by_side.sh coreml.mov 12.5 cpu.mov 47.0 36 out.mp4
```

The two runs line up without any syncing work. Acts advance on a wall clock, and the clip is
sampled by act-relative time rather than by frame count — so a slow engine shows the same footage
at the same second as a fast one, instead of also playing the scene in slow motion. The only
difference left between the two halves is the engine.

Give the first act a moment before recording: the Core ML delegate compiles on first use, so the
opening depth act reads about 273 ms and settles to 61 ms on the next lap.

### Recording it

A recording made on live frames shows whatever the lens happened to be pointed
at. Drop a `scene.mp4` in Documents and the reel plays that instead of the
camera, so the same run produces the same frames every time. Each act names its
own start offset into the clip (`sceneOffsetSeconds`), because which model wants
which footage is not a matter of taste — MODNet pointed at an empty pavement
correctly reports no foreground at all.

The app records itself: ReplayKit's `startCapture` feeds an `AVAssetWriter`
writing `reel.mp4` into Documents, and the writer finalizes on its own after a
fixed run length, because a detached launch means nobody is there to tap
anything. Double-tap also stops it.

```bash
tools/record.sh            # launch, record, pull the file and the act boundaries
tools/assemble.sh ~/Desktop/etshowreel-ios/reel_raw.mp4 <in> <out> reel.mp4
```

`record.sh` waits for the app's own log to say the file is written rather than
for the file to appear — `reel.mp4` exists from the moment recording starts, so
its presence proves nothing and pulling it early gives you a file with no moov
atom.

**The phone has to stay unlocked and on the app for the whole run.** A
backgrounded app holding ~700 MB of mapped weights is the first thing the system
kills.

## Five things worth knowing

**Kernels and backends need `-all_load`.** They register themselves from static
initializers in object files nothing references, and the linker drops those.
Without `OTHER_LDFLAGS: -all_load` every `Module.load()` fails with
`Code=32 "Resource not found"` while the `.pte` sits right there on disk, which
looks exactly like a file that failed to copy.

**The frame loop needs an explicit `autoreleasepool` and a pace.** A frame
allocates several full-resolution images, and a loop that re-queues itself never
returns to a runloop that would drain them — the app climbs until the system
kills it, around thirty seconds in. Pacing matters too: on the Neural Engine an
inference costs single-digit milliseconds, so an unpaced loop re-renders the same
30 fps footage hundreds of times a second for nothing.


**There is no ASR runner on the Apple side.** `extension/asr` ships a C++ runner
and an Android `AsrModule`, and nothing for iOS. `Listen.swift` therefore drives
Whisper directly: encoder once, then the decoder per token over a 128-token
window, with a byte-level BPE detokenizer. It is about a hundred lines, which is
roughly the size of the binding that ought to exist.

**Whisper decodes from a prompt, not from a start token.** The four tokens
`<|startoftranscript|><|en|><|transcribe|><|notimestamps|>` are the contract.
Giving it a bare `0` produces a short, confident, wrong string rather than an
error.

**YOLOX takes BGR at 0-255 with no normalization.** The image processor produces
RGB, so `Detect` swaps the outer planes itself. Feeding it the usual 0-1 input
does not fail — it just stops detecting almost anything, which is a slow way to
find a one-line bug.

## Licence

BSD-3-Clause, matching ExecuTorch. The models carry their own licences — see the
cards on the shelf.
