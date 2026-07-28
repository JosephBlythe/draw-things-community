import CoreGraphics
import DataModels
import Diffusion
import Foundation
import ImageGenerator
import LocalImageGenerator
import Logging
import ModelZoo
import NNC

// Multi-frame primary image support.
//
// The single-input `generate(prompt:negativePrompt:inputs:stateHandler:)` marshals the
// primary image through Data -> one CGImage -> a one-frame tensor, which caps the
// conditioned prefix of video models at a single frame. Video conditioning paths accept a
// multi-frame image tensor (the Wan family writes `image.shape[0]` leading frames into
// both the inpainting conditioning and the VACE frame lane), so the cap is purely a
// frontend marshalling limit. This file adds a parallel entry that accepts an ordered list
// of frame inputs, converts each through the same `ImageConverter` path as the single-image
// route, and hands the generator a stacked NHWC tensor. Passing exactly one frame is
// equivalent to the existing entry by construction.
//
// Local backend only for now: the remote execution protocol carries a single image blob.

extension MediaGenerationPipeline {
  /// Runs generation with a multi-frame primary image.
  ///
  /// - Parameters:
  ///   - prompt: Positive prompt text.
  ///   - negativePrompt: Optional negative prompt text.
  ///   - conditioningFrames: Ordered primary-image frames. Frame 0 plays the role of the
  ///     init image; subsequent frames extend the conditioned prefix on video models whose
  ///     conditioning accepts more than one frame. All frames are resized to the
  ///     configured canvas, matching the single-image path.
  ///   - inputs: Additional non-primary inputs (mask, moodboard, depth). A primary image
  ///     input here is rejected: the frames list is the primary image.
  ///   - stateHandler: Optional progress callback.
  /// - Returns: One or more generated image results.
  public func generate(
    prompt: String,
    negativePrompt: String = "",
    conditioningFrames: [Input],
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
    inputs: [MediaGenerationPipeline.Input],
    logger: Logger,
    stateHandler: ((MediaGenerationPipeline.State, MediaGenerationPipeline.Preview?) -> Void)?
  ) async throws -> [MediaGenerationPipeline.Result] {
    guard !conditioningFrames.isEmpty else {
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
    let runtimeConfiguration = try configuration.runtimeConfiguration(
      template: recommendedTemplate)
    let previewModelVersion = ModelZoo.versionForModel(
      runtimeConfiguration.model ?? resolvedModel
    )
    guard remoteExecutor == nil else {
      throw MediaGenerationKitError.generationFailed(
        "multi-frame primary image is supported on the local backend only")
    }
    let cancellationBridge = MediaGenerationCancellationBridge()
    logger.debug(
      "Starting media generation (multi-frame primary)",
      metadata: [
        "model": "\(runtimeConfiguration.model ?? resolvedModel)",
        "frames": "\(frames.count)",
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
    generator: ImageGenerator,
    prompt: String,
    negativePrompt: String = "",
    configuration: GenerationConfiguration,
    imageFrames: [Data],
    mask: Data? = nil,
    hints: [MediaGenerationExecutionHint] = [],
    cancellationBridge: MediaGenerationCancellationBridge?,
    feedback: @escaping (ImageGeneratorSignpost, Tensor<FloatType>?) -> Bool,
    completion: @escaping (Result<[Tensor<FloatType>], MediaGenerationKitError>) -> Void
  ) {
    queue.async {
      let targetWidth = Int(configuration.startWidth) * 64
      let targetHeight = Int(configuration.startHeight) * 64

      // Each frame goes through the same decode/resize/tensor path as the single-image
      // route, then the frames are stacked along N. The alpha-derived auto mask follows
      // frame 0, matching the single-image route's treatment of the init image.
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
      guard let first = frameTensors.first else {
        completion(.failure(.generationFailed("conditioningFrames requires at least one frame")))
        return
      }
      let shape = first.shape
      var inputTensor: Tensor<FloatType>
      if frameTensors.count == 1 {
        inputTensor = first
      } else {
        inputTensor = Tensor<FloatType>(
          .CPU, .NHWC(frameTensors.count, shape[1], shape[2], shape[3]))
        let frameBytes = shape[1] * shape[2] * shape[3] * MemoryLayout<FloatType>.size
        inputTensor.withUnsafeMutableBytes { dst in
          for (i, frame) in frameTensors.enumerated() {
            frame.withUnsafeBytes { src in
              memcpy(
                dst.baseAddress!.advanced(by: i * frameBytes), src.baseAddress!, frameBytes)
            }
          }
        }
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
      do {
        result = try generator.generate(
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
          cancellation: { cancel in
            cancellationBridge?.setCancellation(cancel)
          },
          feedback: { signpost, signposts, tensor in
            let shouldContinue = feedback(signpost, tensor)
            if !shouldContinue {
              wasCancelled = true
            }
            return shouldContinue
          }
        )
      } catch {
        completion(.failure(.generationFailed("generate threw: \(error)")))
        return
      }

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
}
