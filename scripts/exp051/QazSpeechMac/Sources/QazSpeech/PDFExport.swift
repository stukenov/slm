import SwiftUI
import AppKit

/// Renders a SwiftUI view to an A4 PDF and saves it via NSSavePanel.
@MainActor
enum PDFExport {
    /// A4 page size in points (72 dpi): 595 × 842.
    private static let pageSize = CGSize(width: 595, height: 842)

    /// Render `view` to a single-page A4 PDF, then prompt for a save location.
    static func export(_ view: some View, suggestedName: String) {
        guard let data = renderData(view) else { return }

        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedName
        panel.allowedContentTypes = [.pdf]
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        try? data.write(to: url)
    }

    /// Render the SwiftUI `view` into single-page A4 PDF `Data` backed by a `CGContext`.
    /// This is the exact `ImageRenderer → CGContext` path `export(...)` uses, exposed
    /// so tests (and any non-panel caller) can obtain the PDF bytes without a save panel.
    static func renderData(_ view: some View) -> Data? {
        let renderer = ImageRenderer(content:
            view.frame(width: pageSize.width, height: pageSize.height)
        )
        let pdfData = NSMutableData()
        var ok = false
        renderer.render { _, context in
            guard let consumer = CGDataConsumer(data: pdfData) else { return }
            var mediaBox = CGRect(origin: .zero, size: pageSize)
            guard let pdf = CGContext(consumer: consumer, mediaBox: &mediaBox, nil) else { return }
            pdf.beginPDFPage(nil)
            context(pdf)
            pdf.endPDFPage()
            pdf.closePDF()
            ok = true
        }
        return ok ? (pdfData as Data) : nil
    }
}

/// Minimal printable protocol layout: a title plus the transcript and (optional) summary.
/// The full formal layout comes later — this is enough for a non-empty, readable PDF.
struct ProtocolPDFDocument: View {
    let transcript: String
    let summary: String

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Протокол встречи")
                .font(.title.weight(.bold))
            Text("QazSpeech · KK·RU транскрипция")
                .font(.caption)
                .foregroundStyle(.secondary)

            Divider()

            if !summary.isEmpty {
                Text("Саммари")
                    .font(.headline)
                Text(summary)
                    .font(.system(.body))
                Divider()
            }

            Text("Транскрипт")
                .font(.headline)
            Text(transcript.isEmpty ? "— нет транскрипта —" : transcript)
                .font(.system(.footnote, design: .monospaced))

            Spacer(minLength: 0)
        }
        .padding(36)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color.white)
        .foregroundStyle(Color.black)
    }
}
