    // rgba16f matches the f2 post-processing ping-pong pair (LDR data - no visible precision loss)
//  // rgba16f matches the f2 post-processing ping-pong pair (LDR data - no visible precision loss)
    [format("rgba16f")] WTexture2D<float4> textureOutput;
//  [format("rgba16f")] WTexture2D<float4> textureOutput;
    Sampler2D<float4> textureInput;
//  Sampler2D<float4> textureInput;

    // Aberration Strength: Controls the fractional displacement applied to the red and blue color channels across the lens. This simulates the optical dispersion of physical camera lenses, where light of differing wavelengths refracts at slightly different angles.
//  // Aberration Strength: Controls the fractional displacement applied to the red and blue color channels across the lens. This simulates the optical dispersion of physical camera lenses, where light of differing wavelengths refracts at slightly different angles.
    // Slang ignores initialisers on uniforms, so the renderer uploads the default strength (0.01) when it builds this program.
//  // Slang ignores initialisers on uniforms, so the renderer uploads the default strength (0.01) when it builds this program.
    uniform float uAberrationStrength;
//  uniform float uAberrationStrength;

    // Constants
//  // Constants
    static const float RADIAL_DISTORTION_SCALE = 4.0;
//  static const float RADIAL_DISTORTION_SCALE = 4.0;
    static const int SPECTRAL_SAMPLE_COUNT = 8;
//  static const int SPECTRAL_SAMPLE_COUNT = 8;
    // Analytic reciprocal of the triangular spectral weights summed over SPECTRAL_SAMPLE_COUNT = 8 taps.
//  // Analytic reciprocal of the triangular spectral weights summed over SPECTRAL_SAMPLE_COUNT = 8 taps.
    static const float3 INV_CHANNEL_WEIGHT_SUM = float3(7.0 / 16.0, 7.0 / 24.0, 7.0 / 16.0);
//  static const float3 INV_CHANNEL_WEIGHT_SUM = float3(7.0 / 16.0, 7.0 / 24.0, 7.0 / 16.0);

    [shader("compute")]
//  [shader("compute")]
    [numthreads(16, 16, 1)]
//  [numthreads(16, 16, 1)]
    void computeMain(uint3 globalInvocationID : SV_DispatchThreadID, uint localInvocationIndex : SV_GroupIndex) {
//  void computeMain(uint3 globalInvocationID : SV_DispatchThreadID, uint localInvocationIndex : SV_GroupIndex) {
        int2 destinationPixelCoord = int2(globalInvocationID.xy);
//      int2 destinationPixelCoord = int2(globalInvocationID.xy);
        uint2 outputImageSizeUnsigned;
//      uint2 outputImageSizeUnsigned;
        textureOutput.GetDimensions(outputImageSizeUnsigned.x, outputImageSizeUnsigned.y);
//      textureOutput.GetDimensions(outputImageSizeUnsigned.x, outputImageSizeUnsigned.y);
        int2 outputImageSize = int2(outputImageSizeUnsigned);
//      int2 outputImageSize = int2(outputImageSizeUnsigned);

        if (destinationPixelCoord.x >= outputImageSize.x || destinationPixelCoord.y >= outputImageSize.y) {
//      if (destinationPixelCoord.x >= outputImageSize.x || destinationPixelCoord.y >= outputImageSize.y) {
            return;
//          return;
        }
//      }

        float2 imageSizeFloat = float2(outputImageSize);
//      float2 imageSizeFloat = float2(outputImageSize);
        float2 centerUv = (float2(destinationPixelCoord) + 0.5) / imageSizeFloat;
//      float2 centerUv = (float2(destinationPixelCoord) + 0.5) / imageSizeFloat;
        float2 directionFromCenter = centerUv - 0.5;
//      float2 directionFromCenter = centerUv - 0.5;
        // Aspect-corrected radius keeps the cubic lens dispersion circular in pixel space across non-square viewports.
//      // Aspect-corrected radius keeps the cubic lens dispersion circular in pixel space across non-square viewports.
        float2 aspectNormalizedDirection = float2(directionFromCenter.x, directionFromCenter.y * (imageSizeFloat.y / imageSizeFloat.x));
//      float2 aspectNormalizedDirection = float2(directionFromCenter.x, directionFromCenter.y * (imageSizeFloat.y / imageSizeFloat.x));

        // Radial Lens Distortion: Applies a non-linear cubic radial distortion to skew the sampling coordinates. Multiplying the direction vector by its own squared magnitude makes the aberration scale cubically towards the outer fringes of the frame, leaving the centre almost untouched.
//      // Radial Lens Distortion: Applies a non-linear cubic radial distortion to skew the sampling coordinates. Multiplying the direction vector by its own squared magnitude makes the aberration scale cubically towards the outer fringes of the frame, leaving the centre almost untouched.
        float2 radialAberrationOffset = directionFromCenter * dot(aspectNormalizedDirection, aspectNormalizedDirection) * uAberrationStrength * RADIAL_DISTORTION_SCALE;
//      float2 radialAberrationOffset = directionFromCenter * dot(aspectNormalizedDirection, aspectNormalizedDirection) * uAberrationStrength * RADIAL_DISTORTION_SCALE;
        float2 pixelAberrationOffset = radialAberrationOffset * imageSizeFloat;
//      float2 pixelAberrationOffset = radialAberrationOffset * imageSizeFloat;
        if (dot(pixelAberrationOffset, pixelAberrationOffset) < 0.0025) {
//      if (dot(pixelAberrationOffset, pixelAberrationOffset) < 0.0025) {
            textureOutput.Store(destinationPixelCoord, float4(textureInput.SampleLevel(centerUv, 0.0).rgb, 1.0));
//          textureOutput.Store(destinationPixelCoord, float4(textureInput.SampleLevel(centerUv, 0.0).rgb, 1.0));
            return;
//          return;
        }
//      }

        // Spectral Multi-Tap Integration: Replaces the basic per-channel sample shift with a continuous fractional integration loop across the spectrum. Hardware linear + clamp-to-edge sampling matches the previous manual 4-tap gather at 1/4 the texture fetches.
//      // Spectral Multi-Tap Integration: Replaces the basic per-channel sample shift with a continuous fractional integration loop across the spectrum. Hardware linear + clamp-to-edge sampling matches the previous manual 4-tap gather at 1/4 the texture fetches.
        float3 weightedColorSum = float3(0.0);
//      float3 weightedColorSum = float3(0.0);

        [ForceUnroll]
//      [ForceUnroll]
        for (int tapIndex = 0; tapIndex < SPECTRAL_SAMPLE_COUNT; tapIndex++) {
//      for (int tapIndex = 0; tapIndex < SPECTRAL_SAMPLE_COUNT; tapIndex++) {
            float normalizedTapPosition = float(tapIndex) / float(SPECTRAL_SAMPLE_COUNT - 1);
//          float normalizedTapPosition = float(tapIndex) / float(SPECTRAL_SAMPLE_COUNT - 1);
            float spectralShift = (normalizedTapPosition - 0.5) * 2.0;
//          float spectralShift = (normalizedTapPosition - 0.5) * 2.0;

            float2 sampleUv = centerUv + radialAberrationOffset * spectralShift;
//          float2 sampleUv = centerUv + radialAberrationOffset * spectralShift;
            float3 sampledColor = textureInput.SampleLevel(sampleUv, 0.0).rgb;
//          float3 sampledColor = textureInput.SampleLevel(sampleUv, 0.0).rgb;

            // Triangular spectral weights: red peaks at the +1 shift, green at the centre, blue at the -1 shift.
//          // Triangular spectral weights: red peaks at the +1 shift, green at the centre, blue at the -1 shift.
            float3 channelWeights = float3(max(0.0, 1.0 - abs(spectralShift - 1.0)), max(0.0, 1.0 - abs(spectralShift)), max(0.0, 1.0 - abs(spectralShift + 1.0)));
//          float3 channelWeights = float3(max(0.0, 1.0 - abs(spectralShift - 1.0)), max(0.0, 1.0 - abs(spectralShift)), max(0.0, 1.0 - abs(spectralShift + 1.0)));

            weightedColorSum += sampledColor * channelWeights;
//          weightedColorSum += sampledColor * channelWeights;
        }
//      }

        textureOutput.Store(destinationPixelCoord, float4(weightedColorSum * INV_CHANNEL_WEIGHT_SUM, 1.0));
//      textureOutput.Store(destinationPixelCoord, float4(weightedColorSum * INV_CHANNEL_WEIGHT_SUM, 1.0));
    }
//  }
