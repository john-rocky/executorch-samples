# Notes on ExecuTorch on iOS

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
window, with a byte-level BPE detokenizer. Nothing in the app calls it now. It is 190 lines, which is
roughly the size of the binding that ought to exist.

**Whisper decodes from a prompt, not from a start token.** The four tokens
`<|startoftranscript|><|en|><|transcribe|><|notimestamps|>` are the contract.
Giving it a bare `0` produces a short, confident, wrong string rather than an
error.

**YOLOX takes BGR at 0-255 with no normalization.** The image processor produces
RGB, so `Detect` swaps the outer planes itself. Feeding it the usual 0-1 input
does not fail — it just stops detecting almost anything, which is a slow way to
find a one-line bug.
