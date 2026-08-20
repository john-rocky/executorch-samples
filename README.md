# ExecuTorch Showreel — iOS

Four models, one iPhone, one screen each, and one question: what does ExecuTorch's Core ML
delegate actually buy you over its CPU backend? The reel runs on one engine per launch, so the
same four acts can be recorded twice and laid side by side. Every number on screen is measured on
the device as it runs.

| Act | Model | What runs |
|---|---|---|
| Monocular depth | Depth Anything V2-S | a wipe sweeps the photograph into its depth |
| Background removal | MODNet | the subject lifted off the background |
| Object detection | YOLOX-s (COCO) | boxes over the frame |

PIDNet-S was an act too and is not any more. A Cityscapes model wants a windscreen: wide, level,
a road filling the lower third. Handed a phone held upright on a pavement it labels the paving as
road, scatters vegetation across it and breaks a pedestrian into confetti — all at the eighth
resolution its logits come at, so the mess is also blocky. The model is fine and the footage is
fine; nothing in the export is wrong. It is the wrong pairing, and no amount of overlay tuning
fixes it.

Measured on an iPhone 17 Pro, steady state, same `.pte` graph on both sides:

| model | XNNPACK fp32 (CPU) | Core ML (ANE) | |
|---|---|---|---|
| Depth Anything V2-S | 794.2 ms | 48.8 ms | 16.3x |
| MODNet | 138.8 ms | 8.3 ms | 16.7x |
| YOLOX-s | 48.5 ms | 12.7 ms | 3.8x |

Medians over an act, first three inferences dropped, both engines measured in the same session on
the same files. The reel logs these itself — a number read off a video frame is a number nobody
can check.

YOLOX is the one that does not follow. Its 3.8x against the other two at ~16x is the useful part
of the table: the delegate is not a flat multiplier, and a model whose graph leaves more work
outside the delegated subgraph keeps more of the CPU's cost.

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

## Build it Release before believing a timing

The reel's own numbers are C++ either way, so a Debug build hides nothing about the model — and
everything about the app around it. Measured on the same device, same lap, the only difference the
configuration:

| | Debug | Release |
|---|---|---|
| YOLOX preprocessing | 55.4 ms | 2.6 ms |
| depth compositing | 55.0 ms | 7.0 ms |
| depth act, on screen | 9.2 fps | 17.9 fps |

Swift's per-element bounds checks and retain traffic are the whole gap, and every hot path here is
a loop over a few hundred thousand pixels. A Debug build makes the app look like the runtime's
fault.

## The rate on screen is not one over the inference time

An eight-millisecond model does not put 125 frames on screen. The colour mapping, the compositing
and the hand-off to the main thread are still to pay for, and on the Neural Engine they cost more
than the inference does:

| act | infer | preprocess | decode | draw | on screen |
|---|---|---|---|---|---|
| Depth Anything V2-S | 43 ms | 1.4 | 4.4 | 7 | 17 fps |
| MODNet | 7.1 ms | 1.2 | 4.2 | 29 | 24 fps |
| YOLOX-s | 10.4 ms | 2.6 | 4.4 | 4.3 | 29 fps |

So the reel shows the measured frame-to-frame rate rather than the one the inference time implies.
The implied number is not wrong so much as about a different thing, and putting it next to footage
anybody can watch is a claim that loses.

Note where the delegate leaves you: depth is now inference-bound and honest at 17 fps, while MODNet
at 7 ms is bound by a full-resolution masked composite in the app. Making the model sixteen times
faster moved the bottleneck out of the model.

That app-side floor is also why the reel counts frames. Both engines pay the same ~50 ms of
decoding and compositing per frame, which is nothing next to XNNPACK's 950 ms and everything next
to Core ML's 9 ms — so an eighteen-fold gap in the model arrives on screen as four-and-a-half, and
over a gentle pan four frames a second and twenty look alike. The count rising against a fixed
scale — nine seconds at the loop's 30 fps ceiling — puts the difference somewhere the footage
cannot soften it.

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
