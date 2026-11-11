# ExecuTorch samples for iPhone and Android

Sample apps that run models on the phone with [ExecuTorch](https://github.com/pytorch/executorch), for iOS and Android developers. One iPhone app has three modes: an offline chat, questions about a photo, and a vision demo made for screen recording. The repo also has four Android demos, a post-processing library and conversion scripts for the vision and chat models. It is my own repo, not part of ExecuTorch.

On an iPhone 17 Pro, LFM2.5-1.2B generates 48-56 tokens per second in the chat, and 65-86 in a bare benchmark, on XNNPACK with 8da4w quantization (8-bit activations, 4-bit weights). An earlier 566 MB build of LFM2.5-VL-450M loaded in 0.3 s and answered a question about a photo at 37 tokens per second.

## Try it on an iPhone

You need Xcode and [XcodeGen](https://github.com/yonaskolb/XcodeGen). The app targets iOS 17, and Xcode fetches ExecuTorch 1.4.0 as a Swift package.

```bash
git clone https://github.com/john-rocky/executorch-samples
cd executorch-samples
xcodegen generate
open ETShowreel.xcodeproj
```

Set your own signing team and bundle identifier, then build in Release and install it. The app reads everything from its Documents directory, so copy your files there with Finder file sharing or `devicectl`. A text file named `reel.txt` chooses the mode:

| `reel.txt` says | Mode |
|---|---|
| `llm` or `chat` | The chat |
| `vlm` or `look` | Questions about a photo |
| Anything else, or no file | The vision demo |

For the chat, also add these three files:

| File | What it is |
|---|---|
| `*_xnnpack*.pte` or `*_coreml*.pte` | The model |
| `lfm_tokenizer.json` | `tokenizer.json` from [the original model](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct), with the two edits on [the chat page](docs/chat.md) |
| `engine.txt` | `cpu` or `xnnpack` for XNNPACK, anything else for Core ML, whose builds need iOS 18 or later |

The models are on Hugging Face: [LFM2.5-1.2B](https://huggingface.co/mlboydaisuke/LFM2.5-1.2B-Instruct-ExecuTorch) and [LFM2.5-350M](https://huggingface.co/mlboydaisuke/LFM2.5-350M-ExecuTorch).

For questions about a photo, add `<name>.pte` and a matching `<name>_tokenizer.json`. If you add several models, you can switch between them from a menu at the top. If the chat's `lfm_tokenizer.json` is in Documents, remove it: it also matches every `.pte` whose name starts with `lfm`. The models are [LFM2.5-VL-450M](https://huggingface.co/mlboydaisuke/LFM2.5-VL-450M-ExecuTorch), [LFM2.5-VL-1.6B](https://huggingface.co/mlboydaisuke/LFM2.5-VL-1.6B-ExecuTorch), [SmolVLM2-256M](https://huggingface.co/mlboydaisuke/SmolVLM2-256M-ExecuTorch) and [SmolVLM2-500M](https://huggingface.co/mlboydaisuke/SmolVLM2-500M-ExecuTorch). The tokenizer file has a format of its own. [The photo page](docs/picture-reader.md) says what it holds, and `init?(path:)` in [`Sources/VLTokenizer.swift`](Sources/VLTokenizer.swift) shows its keys. I haven't published the script that writes it, so this mode needs a file you build yourself.

The vision demo runs depth, matting and detection models, one at a time, and shows the milliseconds and the frame count. List the ones you want in `reel.txt`, for example `depth matte detect`. With no list it runs depth only. `engine.txt` picks the backend, so you can compare Core ML and XNNPACK on the same clip. [The vision demo page](docs/reel.md) has the model files and the recording steps.

## Android demos and the other folders

Each folder has its own README. The Android ones open in Android Studio and need an ExecuTorch AAR in `app/libs/`, as their READMEs explain. `etvision-demo`, `etsam-demo` and `etagent-demo` also compile the sources in `executorch-vision/`, so keep the folders together.

| Folder | What it is |
|---|---|
| [`etllm-demo/`](etllm-demo/) | Android chat app over an ExecuTorch LLM |
| [`etsam-demo/`](etsam-demo/) | Tap-to-segment on Android: MobileSAM, SAM 2.1 or EdgeTAM |
| [`etvision-demo/`](etvision-demo/) | Vision models on Android, with preprocessing and drawing of the results |
| [`etagent-demo/`](etagent-demo/) | A small LLM picks an ExecuTorch vision model, reads the result and answers |
| [`executorch-vision/`](executorch-vision/) | Post-processing for vision models, in plain Kotlin |
| [`executorch-models/`](executorch-models/) | Python conversion scripts, and model cards with their checks |

## Documentation

- [The chat](docs/chat.md): the tokenizer, the start token and the KV cache problems I hit
- [Questions about a photo](docs/picture-reader.md): the two model families and why the app calls the model directly
- [The vision demo](docs/reel.md): running it, recording it, and Debug against Release timings
- [Notes on ExecuTorch on iOS](docs/notes.md): linking, the frame loop, Whisper and YOLOX

## Licence

BSD-3-Clause, matching ExecuTorch. `executorch-vision/` is BSD-3-Clause and `executorch-models/` is Apache-2.0, and each has its own file. Each model's licence is on its Hugging Face card.
