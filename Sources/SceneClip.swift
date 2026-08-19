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
  /// The act-relative second the last returned frame answered to, so a wrap can be spotted.
  private var lastTarget: Double = 0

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
    lastTarget = 0
    openReader(at: segmentStart)
  }

  /// The frame that belongs `elapsed` seconds into this act, dropping any the caller was too slow
  /// to collect.
  ///
  /// Tying the clip to the wall clock rather than to the inference loop is what makes two runs
  /// comparable: a slow engine and a fast one both show the same footage at the same second, so
  /// the recordings can be laid side by side and line up. Driven by frame count instead, the slow
  /// run would also play the scene in slow motion, and the two would drift apart.
  func frame(atActTime elapsed: Double) -> CVPixelBuffer? {
    let target = elapsed.truncatingRemainder(dividingBy: max(duration - segmentStart, 0.001))
    // An act that outlasts the footage left after its offset starts the tail over. Doing it on the
    // wrapped target rather than on the reader running dry keeps the moment it happens a property
    // of the clock, so both runs wrap at the same act-relative second.
    if target < lastTarget { openReader(at: segmentStart) }
    lastTarget = target
    var latest: CVPixelBuffer?
    var guardRail = 0
    while guardRail < 120 {
      guard let (buffer, seconds) = pullTimed() else {
        openReader(at: segmentStart)
        return latest ?? pullTimed()?.0
      }
      latest = buffer
      if seconds - segmentStart >= target { break }
      guardRail += 1
    }
    return latest
  }

  private func pullTimed() -> (CVPixelBuffer, Double)? {
    guard let output, reader?.status == .reading,
          let sample = output.copyNextSampleBuffer(),
          let buffer = CMSampleBufferGetImageBuffer(sample) else { return nil }
    return (buffer, CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample)))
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
