# The reel

`ReelView` and `Engine.swift`. Vision models over a fixed clip, one at a time, with the measured
milliseconds and the frames-per-act on screen. `Documents/engine.txt` picks the backend, so the
same install records a Core ML take and an XNNPACK take for cutting side by side.

## Why iOS

The same XNNPACK `.pte` files run on Android, and there I run them on the CPU. On iOS the Core ML
delegate is the bigger step: 3.5x to 13.9x over XNNPACK in
[the table in `executorch-models/`](../executorch-models/README.md), where the Vulkan backend on a
Pixel 8a gave a median of 1.7x on the same models and Qualcomm's QNN is untested. That is why every
act of the reel shows that one comparison. The reel's own timings further down this page are a separate
measurement from that table, so their ratios differ. Each model card on Hugging Face carries that table's figures alongside the parity check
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
xcrun devicectl device copy to --device <UDID> \
  --domain-type appDataContainer --domain-identifier <your bundle id> \
  --source $D/yolox_s_coreml_all.pte --destination Documents/yolox_s_coreml_all.pte
```

What it looks for:

| file | from |
|---|---|
| `depth_anything_v2_small_coreml_all.pte` | [Depth Anything V2-S](https://huggingface.co/mlboydaisuke/Depth-Anything-V2-Small-ExecuTorch) |
| `modnet_portrait_matting_coreml_all.pte` | [MODNet](https://huggingface.co/mlboydaisuke/MODNet-ExecuTorch) |
| `yolox_s_coreml_all.pte` | [YOLOX-s](https://huggingface.co/mlboydaisuke/YOLOX-s-ExecuTorch) |
| the three matching `..._xnnpack_fp32.pte` | same three repos — these are what the CPU run loads |
| `scene.mp4` | optional, see below |

Both builds of each model you list in `reel.txt` have to be on the device before recording, because the engine is chosen at
launch and a missing file means that act says so on screen and shows nothing. An act whose file is
absent does not stop the reel, which is convenient while developing and misleading while recording
— check the log line each act prints before you start.

### Recording the comparison

The reel runs on one engine at a time, full screen. Which one is decided by a file:

```bash
tools/push_models.sh coreml    # eight .pte files and the switch
tools/push_models.sh cpu       # same files, other switch
```

`tools/push_models.sh` and `tools/record.sh` default to my device and bundle identifier. Pass your device's UDID as the
last argument, set `PTE` to the folder that holds the `.pte` files, and change `BUNDLE` at the top of each script.
`push_models.sh` also expects both [PIDNet-S](https://huggingface.co/mlboydaisuke/PIDNet-S-Cityscapes-ExecuTorch) files, which the reel doesn't play.
It exits if any of the eight is missing, so download them too or remove `pidnet_s_cityscapes` from `MODELS` in the script.

Anything other than `cpu` or `xnnpack` in `engine.txt`, or no file at all, means Core ML.

Record the whole reel once with each, then put the two side by side:

```bash
tools/side_by_side.sh coreml.mov 12.5 cpu.mov 47.0 36 out.mp4
```

The two runs line up without any syncing work. Acts advance on a wall clock, and the clip is
sampled by act-relative time rather than by frame count — so a slow engine shows the same footage
at the same second as a fast one, instead of also playing the scene in slow motion. The only
difference left between the two halves is the engine.

Give the first act a moment before recording: the Core ML delegate compiles on first use, so the
opening depth act reads about 273 ms and settles on the next lap.

### Recording it

A recording made on live frames shows whatever the lens happened to be pointed
at. Drop a `scene.mp4` in Documents and the reel plays that instead of the
camera, so the same run produces the same frames every time. Each act names its
own start offset into the clip (`sceneOffsetSeconds`), because which model wants
which footage is not a matter of taste — MODNet pointed at an empty pavement
correctly reports no foreground at all.

The app can record itself. This is opt-in: copy an empty file named `record` into Documents first.
Then ReplayKit's `startCapture` feeds an `AVAssetWriter`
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
to Core ML's 9 ms, so the gap on screen is far smaller than the gap in the model, and
over a gentle pan four frames a second and twenty look alike. The count rising against a fixed
scale — nine seconds at the loop's 30 fps ceiling — puts the difference somewhere the footage
cannot soften it.
