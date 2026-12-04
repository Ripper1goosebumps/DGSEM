import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

func problem(_ message: String) -> NSError {
    NSError(domain: "PNG movie encoder", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

func image(at path: String) throws -> CGImage {
    let url = URL(fileURLWithPath: path) as CFURL
    guard let source = CGImageSourceCreateWithURL(url, nil),
          let result = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw problem("Could not read PNG: \(path)")
    }
    return result
}

func encode(_ arguments: [String]) throws {
    guard arguments.count >= 4, arguments.count.isMultiple(of: 2),
          let fps = Int32(arguments[1]), fps > 0 else {
        throw problem("Usage: encode_held_png_movie.swift OUTPUT.mp4 FPS IMAGE.png FRAME_COUNT ...")
    }
    let first = try image(at: arguments[2])
    let width = first.width
    let height = first.height
    let writer = try AVAssetWriter(outputURL: URL(fileURLWithPath: arguments[0]), fileType: .mp4)
    writer.shouldOptimizeForNetworkUse = true
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
        AVVideoCodecKey: AVVideoCodecType.h264,
        AVVideoWidthKey: width,
        AVVideoHeightKey: height,
        AVVideoCompressionPropertiesKey: [
            AVVideoAverageBitRateKey: 10_000_000,
            AVVideoExpectedSourceFrameRateKey: fps,
            AVVideoMaxKeyFrameIntervalKey: fps,
        ],
    ])
    let adapter = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferWidthKey as String: width,
        kCVPixelBufferHeightKey as String: height,
        kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
    ])
    guard writer.canAdd(input) else { throw problem("Could not configure H.264 encoding") }
    writer.add(input)
    guard writer.startWriting() else { throw writer.error ?? problem("Could not start writing") }
    writer.startSession(atSourceTime: .zero)
    guard let pool = adapter.pixelBufferPool else { throw problem("No video pixel buffer pool") }

    var frame: Int64 = 0
    for i in stride(from: 2, to: arguments.count, by: 2) {
        let source = i == 2 ? first : try image(at: arguments[i])
        guard source.width == width, source.height == height,
              let count = Int(arguments[i + 1]), count > 0 else {
            throw problem("Invalid image dimensions or hold length: \(arguments[i])")
        }
        var allocated: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &allocated) == kCVReturnSuccess,
              let buffer = allocated else { throw problem("Could not allocate video frame") }
        CVPixelBufferLockBaseAddress(buffer, [])
        let bitmap = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height,
                                bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: bitmap)
        context?.draw(source, in: CGRect(x: 0, y: 0, width: width, height: height))
        CVPixelBufferUnlockBaseAddress(buffer, [])
        guard context != nil else { throw problem("Could not draw video frame") }
        for _ in 0..<count {
            let deadline = Date().addingTimeInterval(15)
            while !input.isReadyForMoreMediaData && writer.status == .writing && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.002)
            }
            guard input.isReadyForMoreMediaData,
                  adapter.append(buffer, withPresentationTime: CMTime(value: frame, timescale: fps)) else {
                throw writer.error ?? problem("Could not append video frame \(frame)")
            }
            frame += 1
        }
    }
    writer.endSession(atSourceTime: CMTime(value: frame, timescale: fps))
    input.markAsFinished()
    let finished = DispatchSemaphore(value: 0)
    writer.finishWriting { finished.signal() }
    guard finished.wait(timeout: .now() + 30) == .success, writer.status == .completed else {
        throw writer.error ?? problem("Could not finish MP4")
    }
    print("Encoded \(frame) frames at \(fps) fps in \(width)×\(height)")
}

do {
    try encode(Array(CommandLine.arguments.dropFirst()))
} catch {
    FileHandle.standardError.write(Data("\(error as NSError)\n".utf8))
    exit(1)
}
