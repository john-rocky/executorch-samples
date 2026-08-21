import Foundation

/// A byte-level BPE tokenizer, because ExecuTorch's Swift package does not expose one.
///
/// The package publishes a text runner and a multimodal runner, both of which own their
/// tokenizer privately. This model is driven method by method instead, so the app has to turn
/// a typed question into ids itself. `vl_tokenizer.json` carries what that takes: the split
/// pattern, the merge ranks, the vocabulary, and a byte string per id.
///
/// Decoding goes through those byte strings rather than per-token text: the pieces are
/// concatenated as bytes and read as UTF-8 once at the end, so a character split across two
/// tokens survives. Joining per-token strings would leave it broken, which in Japanese means
/// visible mojibake.
struct VLTokenizer {
  /// The prompt's two halves, with the picture between them and the question after.
  let before: [Int]
  let after: [Int]
  let endOfTurn: Int
  let question: String

  private let pieces: [Data]
  private let ids: [String: Int]
  private let ranks: [String: Int]
  private let splitter: NSRegularExpression?
  /// Byte-level BPE's printable alphabet: one byte to one character.
  private static let alphabet: [Character] = {
    var printable = Array(UInt8(ascii: "!")...UInt8(ascii: "~")).map(Int.init)
    printable += Array(161...172) + Array(174...255)
    var mapped = printable
    var spare = 0
    for byte in 0..<256 where !printable.contains(byte) {
      printable.append(byte)
      mapped.append(256 + spare)
      spare += 1
    }
    var table = [Character](repeating: " ", count: 256)
    for (byte, code) in zip(printable, mapped) {
      table[byte] = Character(UnicodeScalar(UInt32(code))!)
    }
    return table
  }()

  init?(path: String) {
    guard let raw = FileManager.default.contents(atPath: path),
          let json = try? JSONSerialization.jsonObject(with: raw) as? [String: Any],
          let hex = json["bytes"] as? [String] else { return nil }
    before = json["before"] as? [Int] ?? []
    after = json["after"] as? [Int] ?? []
    endOfTurn = json["end_of_turn"] as? Int ?? 7
    question = json["question"] as? String ?? ""
    ids = json["ids"] as? [String: Int] ?? [:]
    var ordered: [String: Int] = [:]
    for (rank, merge) in ((json["merges"] as? [String]) ?? []).enumerated() {
      ordered[merge] = rank
    }
    ranks = ordered
    splitter = (json["pattern"] as? String).flatMap {
      try? NSRegularExpression(pattern: $0)
    }
    pieces = hex.map { text in
      var bytes = Data(capacity: text.count / 2)
      var index = text.startIndex
      while index < text.endIndex,
            let next = text.index(index, offsetBy: 2, limitedBy: text.endIndex) {
        bytes.append(UInt8(text[index..<next], radix: 16) ?? 0)
        index = next
      }
      return bytes
    }
  }

  /// Split the text the way the vocabulary was built, then merge each piece.
  func encode(_ text: String) -> [Int] {
    guard let splitter else { return [] }
    let whole = text as NSString
    let range = NSRange(location: 0, length: whole.length)
    var out: [Int] = []
    var at = 0
    for match in splitter.matches(in: text, range: range) {
      // Anything the pattern skipped still has to be encoded, or it silently disappears.
      if match.range.location > at {
        out += merge(NSRange(location: at, length: match.range.location - at), of: whole)
      }
      out += merge(match.range, of: whole)
      at = match.range.location + match.range.length
    }
    if at < whole.length {
      out += merge(NSRange(location: at, length: whole.length - at), of: whole)
    }
    return out
  }

  func decode(_ ids: [Int]) -> String {
    var bytes = Data()
    for id in ids where id >= 0 && id < pieces.count {
      bytes.append(pieces[id])
    }
    return String(decoding: bytes, as: UTF8.self)
  }

  /// One piece, byte by byte, joined back up by whichever merge ranks highest each round.
  private func merge(_ range: NSRange, of whole: NSString) -> [Int] {
    var parts = Array(whole.substring(with: range).utf8).map { String(Self.alphabet[Int($0)]) }
    while parts.count > 1 {
      var best = Int.max
      var at = -1
      for i in 0..<(parts.count - 1) {
        if let rank = ranks[parts[i] + " " + parts[i + 1]], rank < best {
          best = rank
          at = i
        }
      }
      if at < 0 { break }
      parts[at] += parts[at + 1]
      parts.remove(at: at + 1)
    }
    return parts.compactMap { ids[$0] }
  }
}
