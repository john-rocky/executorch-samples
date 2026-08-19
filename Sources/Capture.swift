import AVFoundation
import Combine
import ReplayKit

/// Records the screen straight to a file in Documents.
///
/// `RPScreenRecorder.startRecording` ends in a preview sheet that somebody has to tap through;
/// `startCapture` hands over the sample buffers instead, so a run can be recorded and pulled off
/// the device without touching it.
final class Capture: ObservableObject {
  @Published private(set) var isRecording = false

  private var writer: AVAssetWriter?
  private var input: AVAssetWriterInput?
  private var started = false

  private var url: URL {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("reel.mp4")
  }

  /// How long a recording run lasts before it finalizes itself.
  ///
  /// A run has to be launched detached from any console, so nothing is around to tap the screen.
  /// The writer stops on its own and leaves a finished file behind.
  private let runSeconds: TimeInterval = 85

  func start() {
    // Opt-in. Capturing from the Mac over the cable is the cleaner way to record, and asking
    // ReplayKit for permission puts a system alert on the very screen being filmed. Drop a file
    // named `record` next to the models to use the in-app writer instead.
    let wanted = FileManager.default.fileExists(atPath:
      FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("record").path)
    guard wanted else { return }
    let recorder = RPScreenRecorder.shared()
    reelLog("screen recorder available=%@ recording=%@",
            recorder.isAvailable ? "yes" : "no", isRecording ? "yes" : "no")
    guard !isRecording, recorder.isAvailable else { return }
    try? FileManager.default.removeItem(at: url)
    guard let writer = try? AVAssetWriter(outputURL: url, fileType: .mp4) else { return }
    let bounds = UIScreen.main.nativeBounds
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
      AVVideoCodecKey: AVVideoCodecType.h264,
      AVVideoWidthKey: Int(bounds.width),
      AVVideoHeightKey: Int(bounds.height),
      AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 16_000_000],
    ])
    input.expectsMediaDataInRealTime = true
    guard writer.canAdd(input) else { return }
    writer.add(input)
    self.writer = writer
    self.input = input

    RPScreenRecorder.shared().startCapture { [weak self] sample, type, _ in
      guard let self, type == .video, let writer = self.writer, let input = self.input else {
        return
      }
      if !self.started {
        writer.startWriting()
        writer.startSession(atSourceTime: CMSampleBufferGetPresentationTimeStamp(sample))
        self.started = true
      }
      if input.isReadyForMoreMediaData {
        input.append(sample)
      }
    } completionHandler: { [weak self] error in
      DispatchQueue.main.async {
        guard let self else { return }
        self.isRecording = error == nil
        if let error {
          reelLog("capture failed to start: %@", String(describing: error))
          return
        }
        reelLog("recording for %.0f s", self.runSeconds)
        DispatchQueue.main.asyncAfter(deadline: .now() + self.runSeconds) { self.stop() }
      }
    }
  }

  func stop() {
    guard isRecording else { return }
    RPScreenRecorder.shared().stopCapture { [weak self] _ in
      guard let self else { return }
      self.input?.markAsFinished()
      self.writer?.finishWriting {
        reelLog("wrote %@", self.url.path)
      }
      DispatchQueue.main.async { self.isRecording = false }
    }
  }
}
