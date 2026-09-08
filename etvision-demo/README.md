# etvision-demo

An Android app that runs a converted ExecuTorch vision model end to end, to show what the two
halves of the pipeline look like in an app:

- **preprocessing** — ExecuTorch's `ImageProcessor` ([pytorch/executorch#21830](https://github.com/pytorch/executorch/pull/21830)
  adds the Android bindings this uses)
- **postprocessing** — [executorch-vision](../executorch-vision/)

Four models, chosen because their outputs are visible rather than numeric:

| Model | Input | Output | Decoder |
| --- | --- | --- | --- |
| RT-DETRv2-S | 640×640, RGB/255 | `[1,300,80]` + `[1,300,4]` | `DetrDecoder` |
| PIDNet-S | 1024×1024, ImageNet norm | `[1,19,128,128]` | `MultiClassSegmentationDecoder` |
| Depth Anything V2 small | 518×518, ImageNet norm | `[1,518,518]` inverse depth | `DepthDecoder` |
| MODNet portrait matting | 512×512, RGB in [-1,1] | `[1,1,512,512]` alpha | `SegmentationDecoder` |

## Measure with the screen on and the phone unlocked

This is worth stating first, because it cost an afternoon to find. Android puts an app that is not
the foreground activity into the `background` cpuset, which on a Pixel 8a is CPUs 0-3 — the little
cluster alone. Screen off, lock screen up, or the notification shade pulled down all count. The mid
and prime clusters then sit at their idle floor for the whole run.

Same APK, same `.pte`, same phone, Depth Anything V2:

| | preprocess | inference | postprocess |
| --- | --- | --- | --- |
| foreground, unlocked | 14 ms | **1836 ms** | 113 ms |
| locked or screen off | 380 ms | **12000-17000 ms** | 1700 ms |

Everything slows by the same factor, which is what makes it look like a model or threading problem
rather than a scheduling one. It does not show up as thermal throttling either —
`scaling_max_freq` still equals `cpuinfo_max_freq`.

Check it with:

```bash
adb shell cat /proc/$(adb shell pidof io.github.johnrocky.etvisiondemo)/cgroup | grep cpuset
# /top-app is what you want; /background means you are timing the little cores
```

## Running it

The models are read from the app's external files directory rather than bundled, so they can be
swapped without rebuilding.

```bash
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb push rtdetrv2_s_r18vd_xnnpack_fp16.pte \
  /sdcard/Android/data/io.github.johnrocky.etvisiondemo/files/rtdetrv2.pte
adb push pidnet_s_cityscapes_xnnpack_fp16.pte \
  /sdcard/Android/data/io.github.johnrocky.etvisiondemo/files/pidnet.pte
adb push depth_anything_v2_small_xnnpack_fp16.pte \
  /sdcard/Android/data/io.github.johnrocky.etvisiondemo/files/depth.pte
adb push modnet_portrait_matting_xnnpack_fp16.pte \
  /sdcard/Android/data/io.github.johnrocky.etvisiondemo/files/modnet.pte
```

Models come from [executorch-models](../executorch-models/). A missing
model is skipped with a line in the log rather than a crash.

`app/libs/` needs `executorch_android-debug.aar` built from the branch in
[#21830](https://github.com/pytorch/executorch/pull/21830); the released AAR has no `ImageProcessor`
yet.

Each result is also written as a PNG next to the models, so `adb pull` gets them at full
resolution.

## License

BSD-3-Clause.
