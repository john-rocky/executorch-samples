import PhotosUI
import SwiftUI

/// Pick a photograph, and read what a vision-language model on the phone says about it.
struct LookScreen: View {
  @StateObject private var look = LookModel()
  @State private var picked: PhotosPickerItem?
  @FocusState private var typing: Bool

  private static let ink = Color(white: 0.97)
  private static let accent = Color(red: 0.44, green: 0.93, blue: 0.72)

  var body: some View {
    VStack(spacing: 0) {
      header
      picture
      answer
      asking
      chooser
    }
    .onTapGesture { typing = false }
    .background(Color(red: 0.04, green: 0.05, blue: 0.07).ignoresSafeArea())
    .preferredColorScheme(.dark)
    .onAppear { look.scan() }
  }

  private var header: some View {
    VStack(spacing: 6) {
      Text("On-device vision")
        .font(.system(size: 17, weight: .semibold))
        .foregroundColor(Self.ink)
      HStack(spacing: 6) {
        Image(systemName: look.isReady ? "checkmark.circle.fill" : "circle.dotted")
          .font(.system(size: 12))
          .foregroundColor(look.isReady ? Self.accent : Color(white: 0.45))
        // A menu rather than a label, so a demo can put the two sizes side by side without
        // reinstalling. Only one is held at a time.
        Menu {
          ForEach(look.choices, id: \.self) { choice in
            Button(choice) { look.use(choice) }
          }
        } label: {
          HStack(spacing: 3) {
            Text(look.model.isEmpty ? "no model" : look.model)
              .font(.system(size: 13, weight: .medium))
            if look.choices.count > 1 {
              Image(systemName: "chevron.down").font(.system(size: 9, weight: .bold))
            }
          }
          .foregroundColor(look.isReady ? Self.accent : Color(white: 0.55))
        }
        .disabled(look.isBusy || look.choices.count < 2)
        if !look.rate.isEmpty {
          Text("·  \(look.rate)")
            .font(.system(size: 13, weight: .bold, design: .rounded))
            .monospacedDigit()
            .foregroundColor(Self.accent)
        }
      }
      .lineLimit(1)
    }
    .frame(maxWidth: .infinity)
    .padding(.vertical, 12)
    .background(Color(white: 1, opacity: 0.05))
  }

  private var picture: some View {
    ZStack {
      if let image = look.picture {
        // Shown as the model is fed it — the middle square. A photograph displayed whole beside
        // an answer about its centre invites the wrong conclusion about what was missed.
        Image(uiImage: image)
          .resizable()
          .scaledToFill()
      } else {
        Text("Choose a photograph")
          .font(.system(size: 15))
          .foregroundColor(Color(white: 0.4))
      }
    }
    .frame(maxWidth: .infinity)
    .frame(height: 320)
    .clipped()
  }

  private var answer: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 10) {
        if !look.status.isEmpty {
          Text(look.status)
            .font(.system(size: 14))
            .foregroundColor(Color(white: 0.5))
        }
        if !look.answer.isEmpty {
          Text(look.answer)
            .font(.system(size: 17))
            .foregroundColor(Self.ink)
            .textSelection(.enabled)
        }
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.horizontal, 20)
      .padding(.vertical, 18)
    }
  }

  /// The question, typed rather than fixed. Tokenized on the phone.
  private var asking: some View {
    HStack(spacing: 8) {
      TextField("Ask about the picture", text: $look.question, axis: .vertical)
        .lineLimit(1...3)
        .font(.system(size: 15))
        .foregroundColor(Self.ink)
        .focused($typing)
        .submitLabel(.done)
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color(white: 1, opacity: 0.07))
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
      // Asking again about the picture already on screen, without picking it a second time.
      Button {
        typing = false
        if let image = look.picture { look.look(at: image) }
      } label: {
        Image(systemName: "arrow.up.circle.fill")
          .font(.system(size: 27))
          .foregroundColor(look.picture == nil || look.isBusy ? Color(white: 0.3) : Self.accent)
      }
      .disabled(look.picture == nil || look.isBusy || !look.isReady)
    }
    .padding(.horizontal, 16)
    .padding(.bottom, 10)
  }

  private var chooser: some View {
    PhotosPicker(selection: $picked, matching: .images, photoLibrary: .shared()) {
      Text(look.isBusy ? "looking…" : "Choose a photograph")
        .font(.system(size: 16, weight: .semibold))
        .foregroundColor(.black)
        .frame(maxWidth: .infinity)
        .padding(.vertical, 14)
        .background(look.isBusy ? Color(white: 0.3) : Self.accent)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
    .disabled(look.isBusy || !look.isReady)
    .padding(.horizontal, 16)
    .padding(.bottom, 14)
    .onChange(of: picked) { item in
      guard let item else { return }
      Task {
        guard let data = try? await item.loadTransferable(type: Data.self),
              let image = UIImage(data: data),
              let square = image.squareCropped(to: 512) else { return }
        await MainActor.run {
          typing = false
          look.look(at: square)
        }
      }
    }
  }
}
