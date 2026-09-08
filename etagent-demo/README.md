# etagent-demo

An agent that runs entirely on the phone: a small language model picks a vision model, reads what
it found, and answers. No network, no server — the LLM, the vision models, and the pre- and
post-processing are all ExecuTorch.

```
you asked      What objects are in this photo?
thinking       detect_objects
ran detect_objects
               5 person, 1 clock, 1 chair, 1 potted plant
answer         The objects in this photo are 5 person, 1 clock, 1 chair,
               and 1 potted plant.
```

## The tools

| Tool | Model | Returns |
| --- | --- | --- |
| `detect_objects` | RT-DETRv2-S | what is in the photo, with boxes drawn |
| `estimate_depth` | Depth Anything V2-S | how near or far the scene is |
| `find_people` | MODNet | how much of the frame the subject covers |

Post-processing — decoding, suppression, and mapping coordinates back to the frame — is
[executorch-vision](../executorch-vision/). Preprocessing is ExecuTorch's
own `ImageProcessor` ([#21830](https://github.com/pytorch/executorch/pull/21830) adds the Android
bindings this uses).

## What a 0.8B model can and cannot do

The protocol is one line — `TOOL: name` — not JSON. A model this size emits malformed JSON often
enough that parsing it becomes the bug; a single tool name is something it gets right.

It often does not write the `TOOL:` prefix at all, just the bare name. The parser accepts that,
because the alternative is a loop that reports `detect_objects` as its final answer. That one
accommodation is the difference between this demo working and not.

Qwen3.5-0.8B is a reasoning model, so the prompt pre-closes an empty `<think>` block the way the
reference template does for `enable_thinking=false`. Without it the model can spend thousands of
tokens thinking and the tool line never arrives.

Each tool runs at most once per question. A small model that has found a tool it likes will call
it forever otherwise.

## Measured on a Pixel 8a

Qwen3.5-0.8B (8da4w, 8-bit embeddings) plus RT-DETRv2-S (fp16), foreground and unlocked:

| Stage | |
| --- | --- |
| pick the tool | 17 s |
| run the detector | 0.8 s |
| read the result and answer | 45 s |

The language model dominates; the vision model is a rounding error. Decode is ~5 tok/s for this
model on this phone, so the wall-clock is mostly tokens.

Measure with the screen on and the phone unlocked — an app that is not the foreground activity
runs on the little cluster and everything slows by roughly 15×.

## Running it

```bash
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
F=/sdcard/Android/data/io.github.johnrocky.etagentdemo/files
adb push qwen3_5_0_8b_xnnpack_8da4w_e8.pte    $F/model.pte
adb push tokenizer.json                        $F/tokenizer.json
adb push rtdetrv2_s_r18vd_xnnpack_fp16.pte     $F/rtdetrv2.pte
adb push depth_anything_v2_small_xnnpack_fp16.pte $F/depth.pte
adb push modnet_portrait_matting_xnnpack_fp16.pte $F/modnet.pte
```

A question written to `autoprompt.txt` runs itself on launch. Missing models are reported by the
tool rather than crashing, so a subset works.

`app/libs/` needs `executorch_android-debug.aar` built from ExecuTorch main with
`EXECUTORCH_BUILD_LLAMA_JNI=ON`.

## License

BSD-3-Clause.
