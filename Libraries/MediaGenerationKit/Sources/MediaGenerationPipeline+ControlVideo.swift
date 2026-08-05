import CoreGraphics
import DataModels
import Diffusion
import Foundation
import ImageGenerator
import LocalImageGenerator
import Logging
import ModelZoo
import NNC

// Optional per-frame control and mask video for wan21 VACE conditioning.
//
// Extends the conditioning-frames entry with two ordered frame sequences that contribute
// to the VACE latent construction: a control video (RGB, drives the visible-and-subject
// partition when combined with a mask video) and a mask video (single channel, 0 = retain,
// 1 = generate). Both nil = the wan21 VACE branch degenerates to its prior construction,
// so a defaults-only call is byte-inert. Local backend only: this path relies on the
// LocalImageGenerator overload that takes the additional tensors, and the remote execution
// protocol has no comparable surface.

extension MediaGenerationPipeline {
  /// Runs generation with optional per-frame control/mask video contributions to the
  /// wan21 VACE latent construction.
  ///
  /// - Parameters:
  ///   - prompt: Positive prompt text.
  ///   - negativePrompt: Optional negative prompt text.
  ///   - conditioningFrames: Ordered primary-image frames, as in the multi-frame entry.
  ///   - controlVideo: Ordered control video frames (RGB). When supplied together with
  ///     `maskVideo` the VACE branch reads visible-lane content from
  ///     `controlVideo * (1 - maskVideo)` and subject-lane content from
  ///     `controlVideo * maskVideo`. Frame count may differ from `conditioningFrames`;
  ///     the generator clamps or zero-pads to its own frame count.
  ///   - maskVideo: Ordered mask video frames. Interpreted per pixel in [0, 1] as
  ///     0 = visible/background, 1 = reactive/subject.
  ///   - inputs: Additional non-primary inputs (mask, moodboard, depth). A primary image
  ///     input here is rejected: the frames list is the primary image.
  ///   - stateHandler: Optional progress callback.
  /// - Returns: One or more generated image results.
  public func generate(
    prompt: String,
    negativePrompt: String = "",
    conditioningFrames: [Input],
    controlVideo: [Input]?,
    maskVideo: [Input]?,
    // ADR 0102 Amendment A "Arm B": refiner (low-noise expert) text guidance scale, distinct
    // from configuration.guidanceScale (the base/high-noise value). nil = inherit, byte-exact.
    refinerGuidanceScale: Float? = nil,
    inputs: [Input] = [],
    stateHandler: ((State, Preview?) -> Void)? = nil
  ) async throws -> [Result] {
    try Task.checkCancellation()
    stateHandler?(.preparing, nil)
    return try await withTaskCancellationHandler {
      do {
        let results = try await storage.generate(
          prompt: prompt,
          negativePrompt: negativePrompt,
          configuration: configuration,
          conditioningFrames: conditioningFrames,
          controlVideo: controlVideo,
          maskVideo: maskVideo,
          refinerGuidanceScale: refinerGuidanceScale,
          inputs: inputs,
          logger: logger,
          stateHandler: stateHandler
        )
        stateHandler?(.completed, nil)
        return results
      } catch let error as MediaGenerationKitError {
        if case .cancelled = error {
          stateHandler?(.cancelled, nil)
          throw CancellationError()
        }
        throw error
      } catch is CancellationError {
        stateHandler?(.cancelled, nil)
        throw CancellationError()
      }
    } onCancel: {
      stateHandler?(.cancelling, nil)
    }
  }
}

extension MediaGenerationPipeline.Storage {
  func generate(
    prompt: String,
    negativePrompt: String,
    configuration: MediaGenerationPipeline.Configuration,
    conditioningFrames: [MediaGenerationPipeline.Input],
    controlVideo: [MediaGenerationPipeline.Input]?,
    maskVideo: [MediaGenerationPipeline.Input]?,
    refinerGuidanceScale: Float? = nil,
    inputs: [MediaGenerationPipeline.Input],
    logger: Logger,
    stateHandler: ((MediaGenerationPipeline.State, MediaGenerationPipeline.Preview?) -> Void)?
  ) async throws -> [MediaGenerationPipeline.Result] {
    guard !conditioningFrames.isEmpty || controlVideo != nil else {
      throw MediaGenerationKitError.generationFailed(
        "conditioningFrames requires at least one frame")
    }
    let executionInputs = try MediaGenerationPipeline.executionInputs(from: inputs)
    guard executionInputs.image == nil else {
      throw MediaGenerationKitError.generationFailed(
        "pass the primary image as conditioningFrames[0], not as an image input")
    }
    let frames: [Data] = try conditioningFrames.map {
      try MediaGenerationPipeline.encodedImageData(from: $0)
    }
    let controlFrames: [Data]? = try controlVideo.map { videoInputs in
      try videoInputs.map { try MediaGenerationPipeline.encodedImageData(from: $0) }
    }
    let maskFrames: [Data]? = try maskVideo.map { videoInputs in
      try videoInputs.map { try MediaGenerationPipeline.encodedImageData(from: $0) }
    }
    let runtimeConfiguration = try configuration.runtimeConfiguration(
      template: recommendedTemplate)
    let previewModelVersion = ModelZoo.versionForModel(
      runtimeConfiguration.model ?? resolvedModel
    )
    guard remoteExecutor == nil else {
      throw MediaGenerationKitError.generationFailed(
        "control/mask video is supported on the local backend only")
    }
    let cancellationBridge = MediaGenerationCancellationBridge()
    logger.debug(
      "Starting media generation (control/mask video)",
      metadata: [
        "model": "\(runtimeConfiguration.model ?? resolvedModel)",
        "frames": "\(frames.count)",
        "controlFrames": "\(controlFrames?.count ?? 0)",
        "maskFrames": "\(maskFrames?.count ?? 0)",
        "width": "\(configuration.width)",
        "height": "\(configuration.height)",
        "steps": "\(configuration.steps)",
      ]
    )
    let tensors: [Tensor<FloatType>] = try await withTaskCancellationHandler(
      operation: {
        try await withCheckedThrowingContinuation { continuation in
          let feedback: (ImageGeneratorSignpost, Tensor<FloatType>?) -> Bool = {
            signpost, tensor in
            if cancellationBridge.isCancelled {
              return false
            }
            let preview = tensor.map {
              MediaGenerationPipeline.Preview(tensor: $0, version: previewModelVersion)
            }
            stateHandler?(
              MediaGenerationPipeline.State(
                signpost: signpost,
                totalSteps: Int(runtimeConfiguration.steps)
              ),
              preview
            )
            return !cancellationBridge.isCancelled
          }
          let completion: (Swift.Result<[Tensor<FloatType>], MediaGenerationKitError>) -> Void = {
            result in
            cancellationBridge.finish()
            continuation.resume(with: result)
          }
          do {
            try environment.storage.generateLocally(
              prompt: prompt,
              negativePrompt: negativePrompt,
              configuration: runtimeConfiguration,
              imageFrames: frames,
              controlVideoFrames: controlFrames,
              maskVideoFrames: maskFrames,
              refinerGuidanceScale: refinerGuidanceScale,
              mask: executionInputs.mask,
              hints: executionInputs.hints,
              cancellationBridge: cancellationBridge,
              feedback: feedback,
              completion: completion
            )
          } catch let error as MediaGenerationKitError {
            cancellationBridge.finish()
            continuation.resume(throwing: error)
          } catch {
            cancellationBridge.finish()
            continuation.resume(
              throwing: MediaGenerationKitError.generationFailed(error.localizedDescription))
          }
        }
      },
      onCancel: {
        cancellationBridge.cancel()
      })
    return tensors.map(MediaGenerationPipeline.Result.init(tensor:))
  }
}

extension MediaGenerationEnvironment.Storage {
  func generateLocally(
    prompt: String,
    negativePrompt: String = "",
    configuration: GenerationConfiguration,
    imageFrames: [Data],
    controlVideoFrames: [Data]?,
    maskVideoFrames: [Data]?,
    refinerGuidanceScale: Float? = nil,
    mask: Data? = nil,
    hints: [MediaGenerationExecutionHint] = [],
    cancellationBridge: MediaGenerationCancellationBridge?,
    feedback: @escaping (ImageGeneratorSignpost, Tensor<FloatType>?) -> Bool,
    completion: @escaping (Result<[Tensor<FloatType>], MediaGenerationKitError>) -> Void
  ) throws {
    _ = try modelsDirectoryURL()
    let externalUrls = self.externalUrls
    ModelZoo.externalUrls = externalUrls
    let localResources = localResources()
    DeviceCapability.cacheUri = URL(fileURLWithPath: localResources.tempDir)
    MediaGenerationExecutionUtilities.generate(
      on: localResources.queue,
      generator: localResources.generator,
      prompt: prompt,
      negativePrompt: negativePrompt,
      configuration: configuration,
      imageFrames: imageFrames,
      controlVideoFrames: controlVideoFrames,
      maskVideoFrames: maskVideoFrames,
      refinerGuidanceScale: refinerGuidanceScale,
      mask: mask,
      hints: hints,
      cancellationBridge: cancellationBridge,
      feedback: feedback,
      completion: completion
    )
  }
}

extension MediaGenerationExecutionUtilities {
  static func generate(
    on queue: DispatchQueue,
    generator: LocalImageGenerator,
    prompt: String,
    negativePrompt: String = "",
    configuration: GenerationConfiguration,
    imageFrames: [Data],
    controlVideoFrames: [Data]?,
    maskVideoFrames: [Data]?,
    refinerGuidanceScale: Float? = nil,
    mask: Data? = nil,
    hints: [MediaGenerationExecutionHint] = [],
    cancellationBridge: MediaGenerationCancellationBridge?,
    feedback: @escaping (ImageGeneratorSignpost, Tensor<FloatType>?) -> Bool,
    completion: @escaping (Result<[Tensor<FloatType>], MediaGenerationKitError>) -> Void
  ) {
    queue.async {
      let targetWidth = Int(configuration.startWidth) * 64
      let targetHeight = Int(configuration.startHeight) * 64

      // Primary frames: identical decode/resize/tensor path to the conditioning-frames
      // route, then stacked along N.
      var frameTensors: [Tensor<FloatType>] = []
      var autoMask: Tensor<UInt8>? = nil
      for (index, data) in imageFrames.enumerated() {
        guard
          let cgImage = ImageConverter.cgImage(from: data),
          let bitmapContext = ImageConverter.resize(
            from: cgImage, imageWidth: targetWidth, imageHeight: targetHeight)
        else {
          completion(
            .failure(.generationFailed("failed to decode conditioning frame \(index)")))
          return
        }
        let (tensorMaybe, frameMask, _) = ImageConverter.tensor(from: bitmapContext)
        guard let tensor = tensorMaybe else {
          completion(
            .failure(.generationFailed("failed to decode conditioning frame \(index)")))
          return
        }
        if index == 0 {
          autoMask = frameMask
        }
        frameTensors.append(tensor)
      }
      // Zero conditioning frames = no primary image: the generator receives image nil
      // (text-only dispatch) and conditioning comes entirely from the control/mask video
      // and any reference inputs.
      var inputTensor: Tensor<FloatType>?
      if let first = frameTensors.first {
        let shape = first.shape
        if frameTensors.count == 1 {
          inputTensor = first
        } else {
          var packed = Tensor<FloatType>(
            .CPU, .NHWC(frameTensors.count, shape[1], shape[2], shape[3]))
          let frameBytes = shape[1] * shape[2] * shape[3] * MemoryLayout<FloatType>.size
          packed.withUnsafeMutableBytes { dst in
            for (i, frame) in frameTensors.enumerated() {
              frame.withUnsafeBytes { src in
                memcpy(
                  dst.baseAddress!.advanced(by: i * frameBytes), src.baseAddress!, frameBytes)
              }
            }
          }
          inputTensor = packed
        }
      }

      // Control video: same 3-channel decode path as the primary frames.
      let controlVideoTensor: Tensor<FloatType>?
      if let controlFrames = controlVideoFrames {
        do {
          controlVideoTensor = try packRGBFrames(
            controlFrames, width: targetWidth, height: targetHeight)
        } catch let error as MediaGenerationKitError {
          completion(.failure(error))
          return
        } catch {
          completion(.failure(.generationFailed(error.localizedDescription)))
          return
        }
      } else {
        controlVideoTensor = nil
      }

      // Mask video: grayscale luminance packed into a 1-channel FloatType tensor in
      // [0, 1] (0 = retain, 1 = generate).
      let maskVideoTensor: Tensor<FloatType>?
      if let maskFrames = maskVideoFrames {
        do {
          maskVideoTensor = try packMaskFrames(
            maskFrames, width: targetWidth, height: targetHeight)
        } catch let error as MediaGenerationKitError {
          completion(.failure(error))
          return
        } catch {
          completion(.failure(.generationFailed(error.localizedDescription)))
          return
        }
      } else {
        maskVideoTensor = nil
      }

      let maskTensor: Tensor<UInt8>? =
        mask.flatMap {
          maskDataToTensor($0, width: targetWidth, height: targetHeight)
        } ?? autoMask
      let generatorHints: [(ControlHintType, [(AnyTensor, Float)])]
      do {
        generatorHints = try hintsToGeneratorHints(hints)
      } catch let error as MediaGenerationKitError {
        completion(.failure(error))
        return
      } catch {
        completion(.failure(.generationFailed(error.localizedDescription)))
        return
      }

      var wasCancelled = false
      let result: ([Tensor<FloatType>]?, [Tensor<Float>]?, Int)
      result = generator.generate(
        trace: ImageGeneratorTrace(fromBridge: true),
        image: inputTensor,
        scaleFactor: 1,
        mask: maskTensor,
        hints: generatorHints,
        text: prompt,
        negativeText: negativePrompt,
        configuration: configuration,
        fileMapping: [:],
        keywords: [],
        controlVideo: controlVideoTensor,
        maskVideo: maskVideoTensor,
        refinerGuidanceScale: refinerGuidanceScale,
        cancellation: { cancel in
          cancellationBridge?.setCancellation(cancel)
        },
        feedback: { signpost, _, tensor in
          let shouldContinue = feedback(signpost, tensor)
          if !shouldContinue {
            wasCancelled = true
          }
          return shouldContinue
        }
      )

      if wasCancelled {
        completion(.failure(.cancelled))
        return
      }

      guard let tensors = result.0, !tensors.isEmpty else {
        completion(.failure(.generationFailed()))
        return
      }
      completion(.success(tensors))
    }
  }

  // Decode a list of encoded RGB frames and stack along N. Each frame is resized to the
  // configured canvas, matching the conditioning-frames path.
  fileprivate static func packRGBFrames(
    _ framesData: [Data], width: Int, height: Int
  ) throws -> Tensor<FloatType> {
    guard !framesData.isEmpty else {
      throw MediaGenerationKitError.generationFailed("empty video frames")
    }
    var frameTensors: [Tensor<FloatType>] = []
    for (index, data) in framesData.enumerated() {
      guard
        let cgImage = ImageConverter.cgImage(from: data),
        let bitmapContext = ImageConverter.resize(
          from: cgImage, imageWidth: width, imageHeight: height)
      else {
        throw MediaGenerationKitError.generationFailed("failed to decode video frame \(index)")
      }
      let (tensorMaybe, _, _) = ImageConverter.tensor(from: bitmapContext)
      guard let tensor = tensorMaybe else {
        throw MediaGenerationKitError.generationFailed("failed to decode video frame \(index)")
      }
      frameTensors.append(tensor)
    }
    let first = frameTensors[0]
    let shape = first.shape
    if frameTensors.count == 1 {
      return first
    }
    var packed = Tensor<FloatType>(
      .CPU, .NHWC(frameTensors.count, shape[1], shape[2], shape[3]))
    let frameBytes = shape[1] * shape[2] * shape[3] * MemoryLayout<FloatType>.size
    packed.withUnsafeMutableBytes { dst in
      for (i, frame) in frameTensors.enumerated() {
        frame.withUnsafeBytes { src in
          memcpy(dst.baseAddress!.advanced(by: i * frameBytes), src.baseAddress!, frameBytes)
        }
      }
    }
    return packed
  }

  // Decode a list of encoded mask frames as single-channel FloatType in [0, 1] range.
  // The Rec.709-weighted UInt8 luminance from ImageConverter.grayscaleTensor is divided
  // by 255 to reach [0, 1] per pixel.
  fileprivate static func packMaskFrames(
    _ framesData: [Data], width: Int, height: Int
  ) throws -> Tensor<FloatType> {
    guard !framesData.isEmpty else {
      throw MediaGenerationKitError.generationFailed("empty mask frames")
    }
    let frameCount = framesData.count
    var packed = Tensor<FloatType>(.CPU, .NHWC(frameCount, height, width, 1))
    let pixelsPerFrame = height * width
    for (index, data) in framesData.enumerated() {
      guard
        let cgImage = ImageConverter.cgImage(from: data),
        let bitmapContext = ImageConverter.resize(
          from: cgImage, imageWidth: width, imageHeight: height),
        let grayscale = ImageConverter.grayscaleTensor(from: bitmapContext)
      else {
        throw MediaGenerationKitError.generationFailed("failed to decode mask frame \(index)")
      }
      grayscale.withUnsafeBytes { src in
        guard let srcU8 = src.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
        packed.withUnsafeMutableBytes { dst in
          guard let dstF = dst.baseAddress?.assumingMemoryBound(to: FloatType.self) else { return }
          let base = index * pixelsPerFrame
          for p in 0..<pixelsPerFrame {
            dstF[base + p] = FloatType(srcU8[p]) / 255
          }
        }
      }
    }
    return packed
  }
}
