# The chat

`ChatScreen.swift` and `ChatModel.swift`. A conversation with LFM2.5, streaming, with the
measured rate in the header and the history carried between turns.

Measured on an iPhone 17 Pro, LFM2.5-1.2B, ExecuTorch XNNPACK 8da4w: **48-56 tok/s**.

Put a `.pte` and a tokenizer in Documents:

| file | what |
|---|---|
| `*_xnnpack*.pte` or `*_coreml*.pte` | the model — the header names whichever it opens |
| `lfm_tokenizer.json` | its tokenizer |
| `engine.txt` | `cpu` or `xnnpack` for XNNPACK, anything else for Core ML |

Builds are on Hugging Face: [LFM2.5-1.2B](https://huggingface.co/mlboydaisuke/LFM2.5-1.2B-Instruct-ExecuTorch),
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
