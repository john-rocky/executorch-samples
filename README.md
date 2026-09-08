# ExecuTorch on iPhone

Three apps in one bundle, chosen by a file. A chat with a language model that never leaves the
phone, a picture reader you can ask questions, and a reel that runs vision models and is meant
to be recorded.

```bash
xcodegen generate
open ETShowreel.xcodeproj
```

Everything is read from the app's Documents directory, so models go over Finder file sharing or
`devicectl`. `Documents/reel.txt` saying `llm` gives the chat, `vlm` the picture reader; anything else gives
the reel.

## The chat

`ChatScreen.swift` and `ChatModel.swift`. A conversation with LFM2.5, streaming, with the
measured rate in the header and the history carried between turns.

Measured on an iPhone 17 Pro, LFM2.5-1.2B, ExecuTorch XNNPACK 8da4w: **48-56 tok/s**.

Put a `.pte` and a tokenizer in Documents:

| file | what |
|---|---|
| `*_xnnpack*.pte` or `*_coreml*.pte` | the model — the header names whichever it opens |
| `lfm_tokenizer.json` | its tokenizer |
| `engine.txt` | `cpu` for XNNPACK, anything else for Core ML |

Builds are on the shelf: [LFM2.5-1.2B](https://huggingface.co/mlboydaisuke/LFM2.5-1.2B-Instruct-ExecuTorch),
[LFM2.5-350M](https://huggingface.co/mlboydaisuke/LFM2.5-350M-ExecuTorch).

### Three things that will stop you

**The tokenizer's decoder may be a `Sequence`.** LFM2.5's is, wrapping a single `ByteLevel`, and
the iOS tokenizer does not walk it — generation comes back empty on *both* backends, which reads
as a broken model rather than a broken tokenizer. Flatten it to the one decoder inside. While
there, drop the `\s+(?!\S)|` alternative from the pretokenizer pattern: RE2 has no lookahead, and
the trailing `\s+` catches the same text ([#21805](https://github.com/pytorch/executorch/issues/21805)).

**The runner does not prepend the beginning-of-text token.** The model carries `get_bos_id` in its
metadata, but that is the runner's own bookkeeping. Without `<|startoftext|>` in the prompt,
LFM2.5 answers `[].` and stops after three tokens.

**The KV cache outlives a `generate` call.** Send a prompt shorter than the one before it and the
model reads the tail of the old conversation: a long turn in Japanese followed by a short question
in English comes back in Japanese. Prompts grow while a history does, so this only appears once
old exchanges start being trimmed. `ChatModel` reopens the model when the prompt shrinks.

## The picture reader

`LookScreen.swift`, `LookModel.swift`, `VLTokenizer.swift`. Pick a photograph, type a question,
and read the answer. Nothing leaves the phone.

Measured on an iPhone 17 Pro, LFM2.5-VL-450M, ExecuTorch XNNPACK 8da4w: opens in **0.3 s**,
answers at **37 tok/s** (96 tokens in 2.6 s).

| file | what |
|---|---|
| `<name>.pte` | the model — put several in and the header becomes a menu |
| `<name>_tokenizer.json` | matched to it by name: the split pattern, merge ranks, vocabulary, byte table, and the prompt in four pieces |

Two families work, and they differ in both halves. SmolVLM's tower begins with a convolution
and takes the picture; LFM2.5-VL's takes the patch sequence. And the prompt is four pieces,
not three: LFM2.5-VL closes the image with an `<|image_end|>` between the rows and the
question, so a bundle that only knows "before" and "after" reorders it.

Builds are on the shelf:
[LFM2.5-VL-450M](https://huggingface.co/mlboydaisuke/LFM2.5-VL-450M-ExecuTorch),
[LFM2.5-VL-1.6B](https://huggingface.co/mlboydaisuke/LFM2.5-VL-1.6B-ExecuTorch),
[SmolVLM2-256M](https://huggingface.co/mlboydaisuke/SmolVLM2-256M-ExecuTorch),
[SmolVLM2-500M](https://huggingface.co/mlboydaisuke/SmolVLM2-500M-ExecuTorch) — the SmolVLM
pair being Apache-2.0. The tokenizer bundle comes from `convert/vl_tokens.py` in
[executorch-models](executorch-models/).

### Three things that will stop you

**`MultimodalRunner` will not drive this.** It hands `vision_encoder` an NCHW image; this encoder
takes the patch sequence. Cutting the picture up inside the graph would have bridged the two, but
the `unfold` chain does not survive lowering — exported, it disagrees with itself at corr 0.36 and
the model describes every photograph as a pixelated abstract pattern. So the app calls the three
methods itself.

**The patches are channels-last within a patch.** The row is (row, column, channel), not the
channel-major order a reader would assume. Getting it backwards is wrong by 1.98 in the worst
element against the reference processor, and the model then reports seeing noise rather than a
street.

**There is no tokenizer in the Swift package.** `TextRunner` and `MultimodalRunner` own theirs
privately, so a typed question has to be encoded by the app. `VLTokenizer` is a byte-level BPE
that reads the pattern, ranks and vocabulary out of the bundle; it agrees with the Python
tokenizer id for id on both families, Japanese and digit runs included. The two do not
pre-tokenize the same way — LFM2.5-VL names a Split regex, SmolVLM leaves it to
`ByteLevel(use_regex)` and puts a `Digits` splitter in front — so the bundle carries the
pattern and a flag rather than the app assuming one.

## The reel

`ReelView` and `Engine.swift`. Vision models over a fixed clip, one at a time, with the measured
milliseconds and the frames-per-act on screen. `Documents/engine.txt` picks the backend, so the
same install records a Core ML take and an XNNPACK take for cutting side by side.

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

## Also here: the Android demos, the post-processing library, and the model zoo scripts

Moved in from their own repositories on 2026-09-08. The originals are archived and point here;
their git history stays there.

| folder | what | was |
|---|---|---|
| [`etllm-demo/`](etllm-demo/) | Android chat app over an ExecuTorch LLM: chat template, thinking budget, and the data-path trap | john-rocky/etllm-demo |
| [`etsam-demo/`](etsam-demo/) | Tap-to-segment on Android: MobileSAM, SAM 2.1 or EdgeTAM through ExecuTorch, encoder once and decoder per tap | john-rocky/etsam-demo |
| [`etvision-demo/`](etvision-demo/) | Android demo: ExecuTorch vision models end to end, preprocessing to drawn result | john-rocky/etvision-demo |
| [`etagent-demo/`](etagent-demo/) | On-device agent: a small LLM picks an ExecuTorch vision model, reads the result, and answers | john-rocky/etagent-demo |
| [`executorch-vision/`](executorch-vision/) | Post-processing for ExecuTorch vision models: coordinate mapping, detection decode, segmentation, depth, embeddings. Plain Kotlin, JVM-testable | john-rocky/executorch-vision |
| [`executorch-models/`](executorch-models/) | The converted `.pte` model zoo: one conversion harness, one script per model, and the verification cards | john-rocky/executorch-models |

Each folder is a standalone project: open the Android ones in Android Studio, run `executorch-models`
with Python.

## Licence

BSD-3-Clause, matching ExecuTorch. `executorch-vision/` carries its own BSD-3-Clause file and
`executorch-models/` its own Apache-2.0 file. The models carry their own licences — see the
cards on the shelf.
