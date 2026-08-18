import ExecuTorch
import Foundation

/// Forwards the runtime's own log to the process console.
///
/// Without this the only thing an error surfaces as is a bare `Code=32`; the line explaining which
/// resource was not found is written by the C++ side and goes nowhere a device console shows.
final class RuntimeLog: NSObject, LogSink {
  static let shared = RuntimeLog()

  func install() {
    Log.shared.add(sink: self)
  }

  func log(level: LogLevel, timestamp: TimeInterval, filename: String, line: UInt,
           message: String) {
    NSLog("[et] %@:%lu %@", (filename as NSString).lastPathComponent, line, message)
  }
}
