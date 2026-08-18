import Foundation

/// Writes a line to the console and to `Documents/reel_log.txt`.
///
/// A recording run has to be launched detached — attaching a console means the app dies with the
/// console — so anything worth reading afterwards has to be on the device's own disk.
func reelLog(_ format: String, _ arguments: CVarArg...) {
  let line = String(format: format, arguments: arguments)
  NSLog("[reel] %@", line)
  let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    .appendingPathComponent("reel_log.txt")
  let stamped = "\(Date().formatted(.iso8601)) \(line)\n"
  guard let data = stamped.data(using: .utf8) else { return }
  if let handle = try? FileHandle(forWritingTo: url) {
    handle.seekToEndOfFile()
    handle.write(data)
    try? handle.close()
  } else {
    try? data.write(to: url)
  }
}
