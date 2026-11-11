# The picture reader

`LookScreen.swift`, `LookModel.swift`, `VLTokenizer.swift`. Pick a photograph, type a question,
and read the answer. Nothing leaves the phone.

Measured on an iPhone 17 Pro, an earlier 566 MB build of LFM2.5-VL-450M (now 369 MB, not re-measured), ExecuTorch XNNPACK 8da4w: opens in **0.3 s**,
answers at **37 tok/s** (96 tokens in 2.6 s).

| file | what |
|---|---|
| `<name>.pte` | the model — put several in and the header becomes a menu |
| `<name>_tokenizer.json` | matched to it by name: the split pattern, merge ranks, vocabulary, byte table, and the prompt in four pieces |

Two families work, and they differ in both halves. SmolVLM's tower begins with a convolution
and takes the picture; LFM2.5-VL's takes the patch sequence. And the prompt is four pieces,
not three: LFM2.5-VL closes the image with an `<|image_end|>` between the rows and the
question, so a bundle that only knows "before" and "after" reorders it.

Builds are on Hugging Face:
[LFM2.5-VL-450M](https://huggingface.co/mlboydaisuke/LFM2.5-VL-450M-ExecuTorch),
[LFM2.5-VL-1.6B](https://huggingface.co/mlboydaisuke/LFM2.5-VL-1.6B-ExecuTorch),
[SmolVLM2-256M](https://huggingface.co/mlboydaisuke/SmolVLM2-256M-ExecuTorch),
[SmolVLM2-500M](https://huggingface.co/mlboydaisuke/SmolVLM2-500M-ExecuTorch) — the SmolVLM
pair being Apache-2.0. I haven't published the script that writes the tokenizer bundle.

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
