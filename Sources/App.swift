import SwiftUI

@main
struct ETShowreelApp: App {
  /// Which screen the app is. `Documents/reel.txt` naming `llm` or `chat` gives the chat; anything
  /// else gives the vision reel. They are different programs sharing a bundle: the reel plays
  /// itself and is meant to be recorded, the chat waits for someone to type.
  private var wantsChat: Bool {
    let path = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("reel.txt")
    let named = (try? String(contentsOf: path, encoding: .utf8))?
      .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return named == "llm" || named == "chat"
  }

  /// `reel.txt` naming `vlm` or `look` gives the picture-describing screen.
  private var wantsLook: Bool {
    let path = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("reel.txt")
    let named = (try? String(contentsOf: path, encoding: .utf8))?
      .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return named == "vlm" || named == "look"
  }

  var body: some Scene {
    WindowGroup {
      if wantsLook {
        LookScreen()
      } else if wantsChat {
        ChatScreen()
      } else {
        ReelView()
      }
    }
  }
}

/// A full-screen reel: one model at a time, filling the frame, advancing on its own.
///
/// Vision acts show the model's output over the source frame; text acts take the screen over and
/// stream tokens with the same footage dimmed behind them. Every act carries its own measured
/// latency, so a recording of the app is its own evidence.
///
/// The layout puts the millisecond figure above everything else in the type hierarchy, because on
/// this path it is the whole argument: the same graphs that take hundreds of milliseconds on a
/// phone CPU land in single or low double digits on the Neural Engine.
struct ReelView: View {
  @StateObject private var engine = Engine()
  @StateObject private var capture = Capture()

  private static let accent = Color(red: 0.44, green: 0.93, blue: 0.72)

  var body: some View {
    ZStack {
      Color.black.ignoresSafeArea()
      output
      if engine.showsText { transcript }
      chrome
    }
    .statusBar(hidden: true)
    .persistentSystemOverlays(.hidden)
    .onAppear {
      RuntimeLog.shared.install()
      UIApplication.shared.isIdleTimerDisabled = true
      engine.start()
      capture.start()
    }
    // Two taps stop the recording and leave the file in Documents, so a run can be captured
    // without a cable and pulled off afterwards.
    .onTapGesture(count: 2) { capture.stop() }
  }

  // MARK: - Layers

  private var output: some View {
    Stage(frame: engine.stage)
      .ignoresSafeArea()
  }

  private var transcript: some View {
    ZStack {
      LinearGradient(colors: [.black.opacity(0.55), .black.opacity(0.92)],
                     startPoint: .top, endPoint: .bottom)
        .ignoresSafeArea()
      VStack {
        Spacer()
        (Text(engine.body) + Text(engine.isGenerating ? "▌" : ""))
          .font(.system(size: 27, weight: .regular))
          .foregroundColor(.white)
          .lineSpacing(7)
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding(.horizontal, 26)
        Spacer().frame(height: 30)
      }
    }
    .transition(.opacity)
  }

  private var chrome: some View {
    VStack(spacing: 0) {
      HStack(spacing: 10) {
        Text(engine.backend.uppercased())
          .font(.system(size: 12, weight: .heavy))
          .tracking(1.1)
          .foregroundColor(.black)
          .padding(.horizontal, 10)
          .padding(.vertical, 5)
          .background(Self.accent, in: Capsule())
        Spacer()
        // One dot per act, so a viewer knows how many models this is and where they are in them.
        HStack(spacing: 6) {
          ForEach(0..<engine.actCount, id: \.self) { i in
            Circle()
              .fill(i == engine.index ? Self.accent : Color.white.opacity(0.3))
              .frame(width: i == engine.index ? 9 : 6, height: i == engine.index ? 9 : 6)
          }
        }
      }
      .padding(.horizontal, 20)
      .padding(.top, 14)
      .animation(.easeInOut(duration: 0.2), value: engine.index)

      Spacer()

      VStack(alignment: .leading, spacing: 3) {
        Text(engine.title)
          .font(.system(size: 31, weight: .bold))
          .foregroundColor(.white)
        Text(engine.subtitle)
          .font(.system(size: 15, weight: .medium))
          .foregroundColor(Color(white: 0.72))
        HStack(alignment: .firstTextBaseline, spacing: 12) {
          if !engine.headline.isEmpty {
            Text(engine.headline)
              .font(.system(size: 46, weight: .heavy, design: .rounded))
              .monospacedDigit()
              .foregroundColor(Self.accent)
          }
          Text(engine.detail)
            .font(.system(size: 17, weight: .semibold))
            .foregroundColor(Color(white: 0.88))
        }
        .padding(.top, 4)

        framesBar
          .padding(.top, 12)
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.horizontal, 22)
      .padding(.top, 18)
      .padding(.bottom, 30)
      .background(
        LinearGradient(colors: [.black.opacity(0), .black.opacity(0.82), .black.opacity(0.92)],
                       startPoint: .top, endPoint: .bottom))
    }
    .ignoresSafeArea(edges: .bottom)
  }

  /// How many inferences the act has finished, against a scale both engines share.
  ///
  /// Smoothness is a poor way to show this. Over a slow pan, four frames a second and twenty look
  /// much the same, so every act where the delegate wins by less than an order of magnitude reads
  /// as a tie. A count rising against a fixed scale does not care how gentle the footage is.
  private var framesBar: some View {
    // Nine seconds at the loop's thirty-a-second ceiling. Fixing the scale is the whole point: put
    // each engine against its own best and both bars fill.
    let fraction = min(1, Double(engine.frames) / 270)
    return VStack(alignment: .leading, spacing: 7) {
      GeometryReader { geo in
        ZStack(alignment: .leading) {
          Capsule().fill(Color(white: 1, opacity: 0.16))
          Capsule().fill(Self.accent)
            .frame(width: max(3, geo.size.width * fraction))
        }
      }
      .frame(height: 11)
      Text("\(engine.frames) frames this act")
        .font(.system(size: 20, weight: .heavy, design: .rounded))
        .monospacedDigit()
        .foregroundColor(.white)
    }
  }
}
