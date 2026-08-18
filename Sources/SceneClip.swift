import AVFoundation
import CoreVideo

/// A clip standing in for the camera.
///
/// The reel normally runs on live frames, but a recording made that way shows whatever the lens
/// happened to be pointed at. Dropping a `scene.mp4` next to the models makes the run reproducible:
/// the same frames, the same detections, every time. If the file is absent the app uses the camera
/// and this class is never constructed.
///
/// Each act gets its own reader starting at its own offset, so the footage an act sees is a
/// property of the act rather than of how the reel's cycle divides into the clip's length.
final class SceneClip {
  private let asset: AVAsset
  private let duration: Double
  private var reader: AVAssetReader?
  private var output: AVAssetReaderTrackOutput?
  private var segmentStart: Double = 0

  init?(url: URL) {
    let asset = AVURLAsset(url: url)
    let seconds = CMTimeGetSeconds(asset.duration)
    guard seconds.isFinite, seconds > 0, asset.tracks(withMediaType: .video).first != nil else {
      return nil
    }
    self.asset = asset
    self.duration = seconds
  }

  var lengthSeconds: Double { duration }

  /// Points the reader at `seconds` into the clip and starts reading from there.
  func seek(toSeconds seconds: Double) {
    segmentStart = seconds.truncatingRemainder(dividingBy: duration)
    openReader(at: segmentStart)
  }

  /// The next frame, or the first frame of this act's segment again once the clip runs out.
  func next() -> CVPixelBuffer? {
    if let buffer = pull() { return buffer }
    openReader(at: segmentStart)
    return pull()
  }

  private func pull() -> CVPixelBuffer? {
    guard let output, reader?.status == .reading,
          let sample = output.copyNextSampleBuffer() else { return nil }
    return CMSampleBufferGetImageBuffer(sample)
  }

  private func openReader(at seconds: Double) {
    reader?.cancelReading()
    guard let track = asset.tracks(withMediaType: .video).first,
          let reader = try? AVAssetReader(asset: asset) else { return }
    // BGRA because that is what the camera path hands over too, so the rest of the reel does not
    // have to know which source it is running on.
    let output = AVAssetReaderTrackOutput(
      track: track,
      outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
    output.alwaysCopiesSampleData = false
    guard reader.canAdd(output) else { return }
    reader.add(output)
    reader.timeRange = CMTimeRange(start: CMTime(seconds: seconds, preferredTimescale: 600),
                                   duration: .positiveInfinity)
    guard reader.startReading() else { return }
    self.reader = reader
    self.output = output
  }
}
