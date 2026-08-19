# ExecuTorch Showreel — iOS

Four models, one iPhone, one screen each, and one question: what does ExecuTorch's Core ML
delegate actually buy you over its CPU backend? The reel runs on one engine per launch, so the
same four acts can be recorded twice and laid side by side. Every number on screen is measured on
the device as it runs.

| Act | Model | What runs |
|---|---|---|
| Monocular depth | Depth Anything V2-S | a wipe sweeps the photograph into its depth |
| Portrait matting | MODNet | the subject lifted off the background |
| Semantic segmentation | PIDNet-S (Cityscapes) | 19-class palette, dominant classes named |
| Object detection | YOLOX-s (COCO) | boxes over the frame |

Measured on an iPhone 17 Pro, steady state, same `.pte` graph on both sides:

| model | XNNPACK (CPU) | Core ML (ANE) | |
|---|---|---|---|
| Depth Anything V2-S | 939 ms | 61 ms | 15.4x |
| YOLOX-s | 175 ms | 11 ms | 15.9x |
| MODNet | 133 ms | 9 ms | 14.9x |
| PIDNet-S | 91.6 ms | 8.7 ms | 10.6x |

`Chat.swift` and `Listen.swift` still hold the Qwen and Whisper acts. They are out of the reel
because a text act has nothing to compare — the LLM has no Core ML build — and the reel exists to
make one comparison four times rather than once among five other things.

## Why iOS

The same `.pte` files run on Android, and on Android they run on the CPU: ExecuTorch has no
working accelerator path there. So on iOS the delegate is not a tuning knob, it is the difference
between the table above and a tenth of it — which is why the reel spends all four acts on that one
comparison. Each model card on the shelf carries the same figures alongside the parity check
against PyTorch eager that qualified the build.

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
| `depth_anything_v2_small_coreml_all.pte` | [Depth Anything V2-S](https://huggingface.co/mlboydaisuke/Depth-Anything-V2-Small-ExecuTorch) |
| `modnet_portrait_matting_coreml_all.pte` | [MODNet](https://huggingface.co/mlboydaisuke/MODNet-ExecuTorch) |
| `pidnet_s_cityscapes_coreml_all.pte` | [PIDNet-S](https://huggingface.co/mlboydaisuke/PIDNet-S-Cityscapes-ExecuTorch) |
| `yolox_s_coreml_all.pte` | [YOLOX-s](https://huggingface.co/mlboydaisuke/YOLOX-s-ExecuTorch) |
| the four matching `..._xnnpack_fp32.pte` | same four repos — these are what the CPU run loads |
| `scene.mp4` | optional, see below |

Both builds of all four have to be on the device before recording, because the engine is chosen at
launch and a missing file means that act says so on screen and shows nothing. An act whose file is
absent does not stop the reel, which is convenient while developing and misleading while recording
— check the log line each act prints before you start.

### Recording the comparison

The reel runs on one engine at a time, full screen. Which one is decided by a file:

```bash
tools/push_models.sh coreml    # eight .pte files and the switch
tools/push_models.sh cpu       # same files, other switch
```

Anything other than `cpu` or `xnnpack` in that file, or no file at all, means Core ML.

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
