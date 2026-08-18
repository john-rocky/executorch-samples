import UIKit

/// COCO's 80 categories in the order YOLOX emits them.
enum COCO {
  static let labels = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
  ]
}

/// The 19 training classes of Cityscapes, with the palette the dataset ships.
enum Cityscapes {
  static let labels = [
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle",
  ]

  static let palette: [(UInt8, UInt8, UInt8)] = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100),
    (0, 80, 100), (0, 0, 230), (119, 11, 32),
  ]
}

/// A stable colour per class so the same object keeps the same box colour between frames.
func boxColor(for classIndex: Int) -> UIColor {
  let hue = CGFloat((classIndex * 47) % 360) / 360
  return UIColor(hue: hue, saturation: 0.85, brightness: 1.0, alpha: 1.0)
}

/// Turbo, the colour ramp the depth act uses: red is near, blue is far.
enum Turbo {
  static let table: [(UInt8, UInt8, UInt8)] = (0..<256).map { i in
    let x = Double(i) / 255
    let r = 34.61 + x * (1172.33 + x * (-10793.56 + x * (33300.12 + x * (-38394.49 + x * 14825.05))))
    let g = 23.31 + x * (557.33 + x * (1225.33 + x * (-3574.96 + x * (1073.77 + x * 707.56))))
    let b = 27.2 + x * (3211.1 + x * (-15327.97 + x * (27814.0 + x * (-22569.18 + x * 6838.66))))
    func clamp(_ v: Double) -> UInt8 { UInt8(max(0, min(255, v))) }
    return (clamp(r), clamp(g), clamp(b))
  }
}
