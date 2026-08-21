import ExecuTorchLLM
import SwiftUI

/// A chat with a model that is on the phone.
///
/// Separate from the reel on purpose. The reel is a recording of vision models and shows one
/// picture at a time; a language model has no picture, and putting it in that frame left the
/// previous act's photograph behind the words and the answer running under the statistics. This
/// screen is a conversation: what you asked, what it said, and how fast, in that order.
struct ChatScreen: View {
  @StateObject private var chat = ChatModel()
  @FocusState private var writing: Bool

  private static let ink = Color(white: 0.97)
  private static let accent = Color(red: 0.44, green: 0.93, blue: 0.72)

  var body: some View {
    VStack(spacing: 0) {
      header
      transcript
      composer
    }
    .background(Color(red: 0.04, green: 0.05, blue: 0.07).ignoresSafeArea())
    .preferredColorScheme(.dark)
    .onAppear { chat.open() }
  }

  private var header: some View {
    VStack(spacing: 6) {
      Text("On-device chat")
        .font(.system(size: 17, weight: .semibold))
        .foregroundColor(Self.ink)
      HStack(spacing: 6) {
        Image(systemName: chat.isReady ? "checkmark.circle.fill" : "circle.dotted")
          .font(.system(size: 12))
          .foregroundColor(chat.isReady ? Self.accent : Color(white: 0.45))
        Text(chat.model)
          .font(.system(size: 13, weight: .medium))
          .foregroundColor(chat.isReady ? Self.accent : Color(white: 0.55))
        Text("·")
          .foregroundColor(Color(white: 0.35))
        Text(chat.backend)
          .font(.system(size: 13, weight: .medium))
          .foregroundColor(Color(white: 0.55))
        if !chat.size.isEmpty {
          Text("·  \(chat.size)")
            .font(.system(size: 13, weight: .medium))
            .foregroundColor(Color(white: 0.45))
        }
        if !chat.rate.isEmpty {
          Text("·  \(chat.rate)")
            .font(.system(size: 13, weight: .bold, design: .rounded))
            .monospacedDigit()
            .foregroundColor(Self.accent)
        }
      }
      .lineLimit(1)
    }
    .frame(maxWidth: .infinity)
    .padding(.horizontal, 18)
    .padding(.vertical, 12)
    .background(Color(white: 1, opacity: 0.05))
  }

  private var transcript: some View {
    ScrollViewReader { scroll in
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 14) {
          ForEach(chat.turns) { turn in
            bubble(turn).id(turn.id)
          }
          if chat.isBusy && chat.turns.last?.isMine != false && !chat.status.isEmpty {
            Text(chat.status)
              .font(.system(size: 14))
              .foregroundColor(Color(white: 0.5))
              .id("status")
          }
          if !chat.problem.isEmpty {
            Text(chat.problem)
              .font(.system(size: 14))
              .foregroundColor(Color(red: 1, green: 0.42, blue: 0.38))
              .frame(maxWidth: .infinity, alignment: .leading)
          }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 18)
      }
      // Follow the answer as it arrives; a transcript that has to be scrolled by hand while the
      // model is mid-sentence is worse than no transcript.
      .onChange(of: chat.turns.last?.text) { _ in
        withAnimation(.easeOut(duration: 0.15)) {
          if let last = chat.turns.last?.id {
            scroll.scrollTo(last, anchor: .bottom)
          } else {
            scroll.scrollTo("status", anchor: .bottom)
          }
        }
      }
    }
  }

  private func bubble(_ turn: ChatModel.Turn) -> some View {
    HStack {
      if turn.isMine { Spacer(minLength: 44) }
      Text(turn.text)
        .font(.system(size: 16))
        .foregroundColor(turn.isMine ? .black : Self.ink)
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(turn.isMine ? Self.accent : Color(white: 1, opacity: 0.08))
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .textSelection(.enabled)
      if !turn.isMine { Spacer(minLength: 44) }
    }
    .frame(maxWidth: .infinity, alignment: turn.isMine ? .trailing : .leading)
  }

  private var composer: some View {
    HStack(spacing: 10) {
      TextField("Ask it something", text: $chat.draft, axis: .vertical)
        .textFieldStyle(.plain)
        .font(.system(size: 16))
        .foregroundColor(Self.ink)
        .lineLimit(1...4)
        .focused($writing)
        .submitLabel(.send)
        .onSubmit(send)
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color(white: 1, opacity: 0.08))
        .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))

      Button(action: send) {
        Image(systemName: chat.isBusy ? "stop.fill" : "arrow.up")
          .font(.system(size: 16, weight: .bold))
          .foregroundColor(.black)
          .frame(width: 38, height: 38)
          .background(canSend ? Self.accent : Color(white: 0.3))
          .clipShape(Circle())
      }
      .disabled(!canSend)
    }
    .padding(.horizontal, 14)
    .padding(.top, 8)
    .padding(.bottom, 10)
    .background(Color(white: 1, opacity: 0.05))
  }

  private var canSend: Bool {
    chat.isBusy || !chat.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
  }

  private func send() {
    if chat.isBusy {
      chat.stop()
    } else {
      writing = false
      chat.send()
    }
  }
}
