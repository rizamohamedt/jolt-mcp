// Read only grayscale lower thirds from stdin. Vision runs on device.
import CoreGraphics
import Foundation
import Vision

let width = 768
let height = 192
let frameSize = width * height
let pixels = FileHandle.standardInput.readDataToEndOfFile()
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
request.recognitionLanguages = ["en-US"]

func caption(_ observation: VNRecognizedTextObservation) -> String? {
    let box = observation.boundingBox
    // Prefer centered subtitles over small slide text, logos and lower tickers.
    guard abs(box.midX - 0.5) < 0.1, (0.12...0.88).contains(box.midY),
          (0.08...0.3).contains(box.height),
          let result = observation.topCandidates(1).first, result.confidence >= 0.65
    else { return nil }
    return result.string
}

var frames: [[String]] = []
for index in 0..<(pixels.count / frameSize) {
    try autoreleasepool {
        let start = index * frameSize
        let frame = pixels.subdata(in: start..<(start + frameSize))
        guard let provider = CGDataProvider(data: frame as CFData),
              let image = CGImage(width: width, height: height,
                                  bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: width,
                                  space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil,
                                  shouldInterpolate: false, intent: .defaultIntent)
        else { exit(1) }
        try VNImageRequestHandler(cgImage: image).perform([request])
        let lines = (request.results ?? []).sorted { $0.boundingBox.midY > $1.boundingBox.midY }
        frames.append(lines.compactMap(caption))
    }
}
FileHandle.standardOutput.write(try JSONEncoder().encode(frames))
