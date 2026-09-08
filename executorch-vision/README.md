# executorch-vision

Post-processing for ExecuTorch vision models: the step between a model's output tensor and
something an app can draw.

ExecuTorch gives you the two ends. `extension/image` turns a camera frame into a normalized input
tensor, and `Module.forward` runs the model. What sits between the output tensor and a box on
screen — decoding, suppression, thresholding, and getting the coordinates back into frame space —
every app writes itself. This is that layer, written once.

The core is plain Kotlin with no Android dependency, so it runs on the JVM and is testable without
a device. A thin `android` module adds `Bitmap` conversion.

## The part that actually goes wrong

Coordinates. A model sees a resized, usually padded copy of the frame, so its boxes and masks are
in that space. Mapping them back means subtracting the offset and dividing by the scale, and
getting either wrong shifts every result by a constant — invisible on square inputs, obvious on
wide ones.

`CoordinateMapper` reproduces the preprocessor's own arithmetic, in the same order:

```kotlin
val mapper = CoordinateMapper.of(
    sourceWidth = 1920, sourceHeight = 1080,
    targetWidth = 640, targetHeight = 640,
    mode = ResizeMode.LETTERBOX,
)
val detections = DetrDecoder().decode(logits, boxes, mapper)  // boxes in frame pixels
```

Order matters. The resized content size is primary and the padding offset is derived from it —
deriving the scale from a reported padding instead is off by one pixel whenever `target - resized`
is odd, because the preprocessor's offset is an integer division. There is a regression test for
exactly that case.

For dense outputs the same mapper crops the padding away before resizing back, so a letterboxed
mask doesn't drag a grey border into the result. It also maps the other way — `toModelPoint` puts a
tap into the space a prompt-driven model expects, which is what SAM needs to turn a touch into a
mask.

## What's covered

| Decoder | Models it was written against |
| --- | --- |
| `DetrDecoder` + `nonMaxSuppression` | RT-DETRv2, D-FINE |
| `SsdDecoder` + `DefaultBoxGenerator` | SSDLite320-MobileNetV3 |
| `SegmentationDecoder` | U²-Net, DIS, ORMBG, MODNet, TwinLiteNet |
| `MultiClassSegmentationDecoder` | PIDNet |
| `DepthDecoder` | Depth Anything V2 |
| `ImageDecoder` | Real-ESRGAN, EDSR |
| `softmax` / `topK` | EfficientNet |
| `l2Normalize` / `cosineSimilarity` / `rankBySimilarity` | CLIP, DINOv2 |
| `HeadPoseDecoder` | 6DRepNet |
| `ClipTokenizer` | CLIP ViT-B/32 text encoder |

The `android` module adds `Bitmap` conversion and drawing: `drawDetections`, `overlayLabels`,
`tintWithMask`, `applyAlpha`, `toColorMappedBitmap`, `toGrayscaleBitmap`.

Tensor layouts were read out of the export scripts that produced the `.pte` files, not assumed.
`DetrDecoder` takes candidates over every (query, class) pair rather than an argmax per query,
matching the reference postprocessor — an argmax silently drops a query's second label.

`ClipTokenizer` is CLIP's byte-pair tokenizer in plain Kotlin. Without it a CLIP deployment can
only score labels embedded ahead of time on a host; with it the label set is whatever the user
types. Two details decide whether the ids match the reference: digits split one at a time, and
padding uses the end-of-text id because CLIP has no pad token.

`DefaultBoxGenerator` reproduces torchvision's anchors exactly — all 3234 boxes for
`ssdlite320_mobilenet_v3_large` at 320x320 match the reference to 0.00006 px. Anchors are not
derivable from the head shapes, so an SSD export that ships raw heads is unusable without them,
and getting them slightly wrong shifts every box in a way that reads as a badly trained model.

Not covered yet: the SAM family's prompt encoding.

## Notes worth keeping

`SegmentationDecoder(applySigmoid = …)` is explicit because some exports bake the sigmoid into the
graph and some don't. Applying it twice is the usual reason a mask comes out washed out.

`softmax` subtracts the max before exponentiating. A classifier head can emit logits above 80, and
`exp` of that overflows a Float to infinity, which turns the whole vector into NaN.

`HeadPoseDecoder.angleBetween` exists because correlation is a weak read on a six-element output.
On 6DRepNet an int8 build held a correlation of 0.815 while sitting a median 46° off.

Label maps resize nearest-neighbour, never bilinear. Averaging class 3 and class 7 into 5 invents a
class the model never predicted.

## Checks

101 checks, all passing, run as four JVM programs:

```bash
kotlinc -include-runtime -d checks.jar \
  core/src/main/kotlin/io/github/johnrocky/etvision/*.kt \
  core/src/test/kotlin/io/github/johnrocky/etvision/*.kt
java -cp checks.jar io.github.johnrocky.etvision.CoreChecksKt      # 37 geometry, NMS, decode
java -cp checks.jar io.github.johnrocky.etvision.DecoderChecksKt   # 46 dense, classify, pose
java -cp checks.jar io.github.johnrocky.etvision.ClipTokenizerChecksKt /path/to/clip  # 10 tokenizer
java -cp checks.jar io.github.johnrocky.etvision.SsdChecksKt /path/to/anchors.json     # 8 SSD anchors
```

The tokenizer checks compare against ids from `transformers.CLIPTokenizer`
(`openai/clip-vit-base-patch32`) and need that model's `vocab.json` and `merges.txt` in the
directory passed as the argument. The SSD checks compare against anchors dumped from torchvision:

```python
il = ImageList(torch.zeros(1, 3, 320, 320), [(320, 320)])
anchors = model.anchor_generator(il, list(model.backbone(il.tensors).values()))[0]
json.dump({"grids": grids, "anchors": anchors.tolist()}, open("anchors.json", "w"))
```

The `android` module type-checks against `android.jar` but has no instrumentation tests yet.

## Related

- [pytorch/executorch#21830](https://github.com/pytorch/executorch/pull/21830) — Android bindings
  for `extension/image`, the preprocessing half of this pipeline.
- [executorch-models](../executorch-models/) — the converted `.pte`
  models these decoders were written for.

## License

BSD-3-Clause.
