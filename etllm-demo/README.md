# etllm-demo

A chat app over an ExecuTorch LLM, kept to the three things that decide whether it works.

## 1. The chat template

Get it wrong and nothing throws — the model just answers something unrelated, which is a slow way
to find a bug. Both shipped models use ChatML:

```
<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n
```

Qwen3.5 is a reasoning model, so it needs one more thing (below).

## 2. Reasoning models will think until the budget runs out

Asked "Name three colours", Qwen3.5-0.8B opened a `<think>` block and spent **2035 tokens** in it
without closing — seven minutes for a one-line answer. The reference template's
`enable_thinking=false` pre-closes an empty block, and that is what the app appends:

```
<|im_start|>assistant\n<think>\n\n</think>\n\n
```

With that, the same question answers in seconds.

## 3. dataPath must be null, not ""

`LlmModuleConfig`'s builder defaults `dataPath` to `""`, and the runner treats an empty string as
a real path. It then fails to open it and the process aborts with `Fatal signal 6` and abort
message `'ptr'` — nothing in that points at a data path. Pass `.dataPath(null)` explicitly. Fixed
upstream in [pytorch/executorch#21835](https://github.com/pytorch/executorch/pull/21835).

## Measured on a Pixel 8a

Qwen3.5-0.8B, XNNPACK, 8da4w with 8-bit embeddings, foreground and unlocked:

| | |
| --- | --- |
| model load | 1.0 s |
| prefill | 5.3 tok/s |
| decode | 5.2 tok/s |

Measure with the screen on and the phone unlocked. An app that is not the foreground activity runs
in the `background` cpuset — the little cluster alone — and every number drops by roughly 15×.

## A model that does not work

LFM2.5-350M exported to 8da4w loads and runs fast on this path (prefill 182 tok/s, decode 102
tok/s) but emits garbage — `fgfffffffff`. The tokenizer is not the cause: the same tokenizer file
encodes correctly through a standalone harness on the same device, special tokens included, and
the `.pte` carries the right eos id. Qwen3.5-0.8B through the identical code path answers
correctly, so it is specific to that export rather than to Android.

## Running it

```bash
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb push model.pte     /sdcard/Android/data/io.github.johnrocky.etllmdemo/files/model.pte
adb push tokenizer.json /sdcard/Android/data/io.github.johnrocky.etllmdemo/files/tokenizer.json
```

A prompt written to `autoprompt.txt` next to the model runs itself on launch, so the whole path
can be exercised over adb without touching the screen.

`app/libs/` needs `executorch_android-debug.aar` built from ExecuTorch main.

## License

BSD-3-Clause.
