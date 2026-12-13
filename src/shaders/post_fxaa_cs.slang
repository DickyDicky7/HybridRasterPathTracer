    // rgba16f matches the f2 post-processing ping-pong pair (LDR data - no visible precision loss)
//  // rgba16f matches the f2 post-processing ping-pong pair (LDR data - no visible precision loss)
    [format("rgba16f")] WTexture2D<float4> textureOutput;
//  [format("rgba16f")] WTexture2D<float4> textureOutput;
    Sampler2D<float4> textureInput;
//  Sampler2D<float4> textureInput;

    // FXAA 3.11 - the PC Quality path (Lottes), cranked to a SUPER-ULTRA profile
//  // FXAA 3.11 - the PC Quality path (Lottes), cranked to a SUPER-ULTRA profile
    // (beyond the stock preset 39: 20 search taps and maxed-out edge sensitivity).
//  // (beyond the stock preset 39: 20 search taps and maxed-out edge sensitivity).
    // The input is already tone-mapped and gamma-encoded LDR - the perceptual
//  // The input is already tone-mapped and gamma-encoded LDR - the perceptual
    // space FXAA expects - so luminance is read directly from the encoded signal.
//  // space FXAA expects - so luminance is read directly from the encoded signal.

    // Strength of the sub-pixel aliasing removal (0.75 = standard FXAA 3.11 default, preserves fine detail).
//  // Strength of the sub-pixel aliasing removal (0.75 = standard FXAA 3.11 default, preserves fine detail).
    static const float SUBPIXEL_ALIASING_REMOVAL_STRENGTH    = 0.75;
//  static const float SUBPIXEL_ALIASING_REMOVAL_STRENGTH    = 0.75;
    // Relative edge-contrast sensitivity, pushed about as low as is sane before flat detail starts to soften.
//  // Relative edge-contrast sensitivity, pushed about as low as is sane before flat detail starts to soften.
    static const float RELATIVE_EDGE_CONTRAST_THRESHOLD      = 0.0234;
//  static const float RELATIVE_EDGE_CONTRAST_THRESHOLD      = 0.0234;
    // Absolute contrast floor, so that even dark regions are still anti-aliased.
//  // Absolute contrast floor, so that even dark regions are still anti-aliased.
    static const float MINIMUM_ABSOLUTE_EDGE_CONTRAST        = 0.0117;
//  static const float MINIMUM_ABSOLUTE_EDGE_CONTRAST        = 0.0117;
    // Number of edge-end search taps; more taps reach further along grazing-angle edges.
//  // Number of edge-end search taps; more taps reach further along grazing-angle edges.
    static const int EDGE_END_SEARCH_STEP_COUNT              = 20;
//  static const int EDGE_END_SEARCH_STEP_COUNT              = 20;

    // Step-size schedule without dynamic array indexing (prevents register spills on SPIR-V / WGSL backends).
//  // Step-size schedule without dynamic array indexing (prevents register spills on SPIR-V / WGSL backends).
    float getEdgeEndSearchStepSize(int stepIndex) {
//  float getEdgeEndSearchStepSize(int stepIndex) {
        if (stepIndex < 5) return 1.0;
//      if (stepIndex < 5) return 1.0;
        if (stepIndex == 5) return 1.5;
//      if (stepIndex == 5) return 1.5;
        if (stepIndex < 12) return 2.0;
//      if (stepIndex < 12) return 2.0;
        if (stepIndex < 16) return 4.0;
//      if (stepIndex < 16) return 4.0;
        return 8.0;
//      return 8.0;
    }
//  }

    // Sample precomputed perceptual luminance packed into alpha by post_tonemap_cs.slang.
//  // Sample precomputed perceptual luminance packed into alpha by post_tonemap_cs.slang.
    float samplePerceptualLuminanceAt(float2 uv) {
//  float samplePerceptualLuminanceAt(float2 uv) {
        return textureInput.SampleLevel(uv, 0.0).a;
//      return textureInput.SampleLevel(uv, 0.0).a;
    }
//  }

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

        float2 texelSizeInUv = 1.0 / float2(outputImageSize);
//      float2 texelSizeInUv = 1.0 / float2(outputImageSize);
        float2 centerSampleUv = (float2(destinationPixelCoord) + 0.5) * texelSizeInUv;
//      float2 centerSampleUv = (float2(destinationPixelCoord) + 0.5) * texelSizeInUv;

        // --- Gather local contrast across the center pixel and its north/south/east/west neighbors ---
//      // --- Gather local contrast across the center pixel and its north/south/east/west neighbors ---
        float4 centerPixelSample = textureInput.SampleLevel(centerSampleUv, 0.0);
//      float4 centerPixelSample = textureInput.SampleLevel(centerSampleUv, 0.0);
        float3 centerPixelColor = centerPixelSample.rgb;
//      float3 centerPixelColor = centerPixelSample.rgb;
        float luminanceCenter = centerPixelSample.a;
//      float luminanceCenter = centerPixelSample.a;
        float luminanceNorth = samplePerceptualLuminanceAt(centerSampleUv + float2( 0.0, -1.0) * texelSizeInUv);
//      float luminanceNorth = samplePerceptualLuminanceAt(centerSampleUv + float2( 0.0, -1.0) * texelSizeInUv);
        float luminanceSouth = samplePerceptualLuminanceAt(centerSampleUv + float2( 0.0,  1.0) * texelSizeInUv);
//      float luminanceSouth = samplePerceptualLuminanceAt(centerSampleUv + float2( 0.0,  1.0) * texelSizeInUv);
        float luminanceEast  = samplePerceptualLuminanceAt(centerSampleUv + float2( 1.0,  0.0) * texelSizeInUv);
//      float luminanceEast  = samplePerceptualLuminanceAt(centerSampleUv + float2( 1.0,  0.0) * texelSizeInUv);
        float luminanceWest  = samplePerceptualLuminanceAt(centerSampleUv + float2(-1.0,  0.0) * texelSizeInUv);
//      float luminanceWest  = samplePerceptualLuminanceAt(centerSampleUv + float2(-1.0,  0.0) * texelSizeInUv);

        float maximumLuminance = max(luminanceCenter, max(max(luminanceNorth, luminanceSouth), max(luminanceEast, luminanceWest)));
//      float maximumLuminance = max(luminanceCenter, max(max(luminanceNorth, luminanceSouth), max(luminanceEast, luminanceWest)));
        float minimumLuminance = min(luminanceCenter, min(min(luminanceNorth, luminanceSouth), min(luminanceEast, luminanceWest)));
//      float minimumLuminance = min(luminanceCenter, min(min(luminanceNorth, luminanceSouth), min(luminanceEast, luminanceWest)));
        float luminanceContrastRange = maximumLuminance - minimumLuminance;
//      float luminanceContrastRange = maximumLuminance - minimumLuminance;

        // --- Early out: when local contrast is below threshold (or NaN), pass the pixel through unchanged ---
//      // --- Early out: when local contrast is below threshold (or NaN), pass the pixel through unchanged ---
        if (!(luminanceContrastRange >= max(MINIMUM_ABSOLUTE_EDGE_CONTRAST, maximumLuminance * RELATIVE_EDGE_CONTRAST_THRESHOLD))) {
//      if (!(luminanceContrastRange >= max(MINIMUM_ABSOLUTE_EDGE_CONTRAST, maximumLuminance * RELATIVE_EDGE_CONTRAST_THRESHOLD))) {
            textureOutput.Store(destinationPixelCoord, float4(centerPixelColor, 1.0));
//          textureOutput.Store(destinationPixelCoord, float4(centerPixelColor, 1.0));
            return;
//          return;
        }
//      }

        // --- Gather the diagonal neighbors, used for edge orientation and the low-pass term ---
//      // --- Gather the diagonal neighbors, used for edge orientation and the low-pass term ---
        float luminanceNorthWest = samplePerceptualLuminanceAt(centerSampleUv + float2(-1.0, -1.0) * texelSizeInUv);
//      float luminanceNorthWest = samplePerceptualLuminanceAt(centerSampleUv + float2(-1.0, -1.0) * texelSizeInUv);
        float luminanceNorthEast = samplePerceptualLuminanceAt(centerSampleUv + float2( 1.0, -1.0) * texelSizeInUv);
//      float luminanceNorthEast = samplePerceptualLuminanceAt(centerSampleUv + float2( 1.0, -1.0) * texelSizeInUv);
        float luminanceSouthWest = samplePerceptualLuminanceAt(centerSampleUv + float2(-1.0,  1.0) * texelSizeInUv);
//      float luminanceSouthWest = samplePerceptualLuminanceAt(centerSampleUv + float2(-1.0,  1.0) * texelSizeInUv);
        float luminanceSouthEast = samplePerceptualLuminanceAt(centerSampleUv + float2( 1.0,  1.0) * texelSizeInUv);
//      float luminanceSouthEast = samplePerceptualLuminanceAt(centerSampleUv + float2( 1.0,  1.0) * texelSizeInUv);

        // --- Estimate edge orientation: horizontal vs. vertical contrast magnitude ---
//      // --- Estimate edge orientation: horizontal vs. vertical contrast magnitude ---
        float luminanceNorthSouthSum = luminanceNorth + luminanceSouth;
//      float luminanceNorthSouthSum = luminanceNorth + luminanceSouth;
        float luminanceWestEastSum = luminanceWest + luminanceEast;
//      float luminanceWestEastSum = luminanceWest + luminanceEast;
        float inverseLuminanceContrastRange = 1.0 / luminanceContrastRange;
//      float inverseLuminanceContrastRange = 1.0 / luminanceContrastRange;
        float luminanceCrossNeighborSum = luminanceNorthSouthSum + luminanceWestEastSum;
//      float luminanceCrossNeighborSum = luminanceNorthSouthSum + luminanceWestEastSum;
        float horizontalEdgeTerm1 = (-2.0 * luminanceCenter) + luminanceNorthSouthSum;
//      float horizontalEdgeTerm1 = (-2.0 * luminanceCenter) + luminanceNorthSouthSum;
        float verticalEdgeTerm1 = (-2.0 * luminanceCenter) + luminanceWestEastSum;
//      float verticalEdgeTerm1 = (-2.0 * luminanceCenter) + luminanceWestEastSum;

        float luminanceEastCornerSum = luminanceNorthEast + luminanceSouthEast;
//      float luminanceEastCornerSum = luminanceNorthEast + luminanceSouthEast;
        float luminanceNorthCornerSum = luminanceNorthWest + luminanceNorthEast;
//      float luminanceNorthCornerSum = luminanceNorthWest + luminanceNorthEast;
        float horizontalEdgeTerm2 = (-2.0 * luminanceEast) + luminanceEastCornerSum;
//      float horizontalEdgeTerm2 = (-2.0 * luminanceEast) + luminanceEastCornerSum;
        float verticalEdgeTerm3 = (-2.0 * luminanceNorth) + luminanceNorthCornerSum;
//      float verticalEdgeTerm3 = (-2.0 * luminanceNorth) + luminanceNorthCornerSum;

        float luminanceWestCornerSum = luminanceNorthWest + luminanceSouthWest;
//      float luminanceWestCornerSum = luminanceNorthWest + luminanceSouthWest;
        float luminanceSouthCornerSum = luminanceSouthWest + luminanceSouthEast;
//      float luminanceSouthCornerSum = luminanceSouthWest + luminanceSouthEast;
        float horizontalEdgeTerm4 = (abs(horizontalEdgeTerm1) * 2.0) + abs(horizontalEdgeTerm2);
//      float horizontalEdgeTerm4 = (abs(horizontalEdgeTerm1) * 2.0) + abs(horizontalEdgeTerm2);
        float verticalEdgeTerm4 = (abs(verticalEdgeTerm1) * 2.0) + abs(verticalEdgeTerm3);
//      float verticalEdgeTerm4 = (abs(verticalEdgeTerm1) * 2.0) + abs(verticalEdgeTerm3);
        float horizontalEdgeTerm3 = (-2.0 * luminanceWest) + luminanceWestCornerSum;
//      float horizontalEdgeTerm3 = (-2.0 * luminanceWest) + luminanceWestCornerSum;
        float verticalEdgeTerm2 = (-2.0 * luminanceSouth) + luminanceSouthCornerSum;
//      float verticalEdgeTerm2 = (-2.0 * luminanceSouth) + luminanceSouthCornerSum;
        float horizontalEdgeMagnitude = abs(horizontalEdgeTerm3) + horizontalEdgeTerm4;
//      float horizontalEdgeMagnitude = abs(horizontalEdgeTerm3) + horizontalEdgeTerm4;
        float verticalEdgeMagnitude = abs(verticalEdgeTerm2) + verticalEdgeTerm4;
//      float verticalEdgeMagnitude = abs(verticalEdgeTerm2) + verticalEdgeTerm4;

        float luminanceAllCornersSum = luminanceWestCornerSum + luminanceEastCornerSum;
//      float luminanceAllCornersSum = luminanceWestCornerSum + luminanceEastCornerSum;
        float signedPerpendicularStep = texelSizeInUv.x;
//      float signedPerpendicularStep = texelSizeInUv.x;
        bool edgeIsHorizontal = horizontalEdgeMagnitude >= verticalEdgeMagnitude;
//      bool edgeIsHorizontal = horizontalEdgeMagnitude >= verticalEdgeMagnitude;
        float weightedLowpassLuminanceSum = luminanceCrossNeighborSum * 2.0 + luminanceAllCornersSum;
//      float weightedLowpassLuminanceSum = luminanceCrossNeighborSum * 2.0 + luminanceAllCornersSum;

        // --- Select the two neighbors that straddle the edge (the perpendicular axis) ---
//      // --- Select the two neighbors that straddle the edge (the perpendicular axis) ---
        // A horizontal span has a vertical gradient (north/south); a vertical span has a horizontal one (west/east).
//      // A horizontal span has a vertical gradient (north/south); a vertical span has a horizontal one (west/east).
        float perpendicularNeighborLuminance1;
//      float perpendicularNeighborLuminance1;
        float perpendicularNeighborLuminance2;
//      float perpendicularNeighborLuminance2;
        if (edgeIsHorizontal) {
//      if (edgeIsHorizontal) {
            perpendicularNeighborLuminance1 = luminanceNorth;
//          perpendicularNeighborLuminance1 = luminanceNorth;
            perpendicularNeighborLuminance2 = luminanceSouth;
//          perpendicularNeighborLuminance2 = luminanceSouth;
            signedPerpendicularStep = texelSizeInUv.y;
//          signedPerpendicularStep = texelSizeInUv.y;
        } else {
//      } else {
            perpendicularNeighborLuminance1 = luminanceWest;
//          perpendicularNeighborLuminance1 = luminanceWest;
            perpendicularNeighborLuminance2 = luminanceEast;
//          perpendicularNeighborLuminance2 = luminanceEast;
        }
//      }
        float lowpassLuminanceDelta = (weightedLowpassLuminanceSum * (1.0 / 12.0)) - luminanceCenter;
//      float lowpassLuminanceDelta = (weightedLowpassLuminanceSum * (1.0 / 12.0)) - luminanceCenter;

        // --- Pick the steeper side and build the sub-pixel blend factor ---
//      // --- Pick the steeper side and build the sub-pixel blend factor ---
        float luminanceGradientSide1 = perpendicularNeighborLuminance1 - luminanceCenter;
//      float luminanceGradientSide1 = perpendicularNeighborLuminance1 - luminanceCenter;
        float luminanceGradientSide2 = perpendicularNeighborLuminance2 - luminanceCenter;
//      float luminanceGradientSide2 = perpendicularNeighborLuminance2 - luminanceCenter;
        float pairedLuminanceSum1 = perpendicularNeighborLuminance1 + luminanceCenter;
//      float pairedLuminanceSum1 = perpendicularNeighborLuminance1 + luminanceCenter;
        float pairedLuminanceSum2 = perpendicularNeighborLuminance2 + luminanceCenter;
//      float pairedLuminanceSum2 = perpendicularNeighborLuminance2 + luminanceCenter;
        bool side1HasSteeperGradient = abs(luminanceGradientSide1) >= abs(luminanceGradientSide2);
//      bool side1HasSteeperGradient = abs(luminanceGradientSide1) >= abs(luminanceGradientSide2);
        float steepestGradientMagnitude = max(abs(luminanceGradientSide1), abs(luminanceGradientSide2));
//      float steepestGradientMagnitude = max(abs(luminanceGradientSide1), abs(luminanceGradientSide2));
        if (side1HasSteeperGradient) {
//      if (side1HasSteeperGradient) {
            signedPerpendicularStep = -signedPerpendicularStep;
//          signedPerpendicularStep = -signedPerpendicularStep;
        }
//      }
        float subpixelBlendAmountClamped = clamp(abs(lowpassLuminanceDelta) * inverseLuminanceContrastRange, 0.0, 1.0);
//      float subpixelBlendAmountClamped = clamp(abs(lowpassLuminanceDelta) * inverseLuminanceContrastRange, 0.0, 1.0);

        // --- Step half a texel onto the edge and seed the two search anchors ---
//      // --- Step half a texel onto the edge and seed the two search anchors ---
        float2 edgeMidpointUv = centerSampleUv;
//      float2 edgeMidpointUv = centerSampleUv;
        float2 alongEdgeStepUv;
//      float2 alongEdgeStepUv;
        if (edgeIsHorizontal) {
//      if (edgeIsHorizontal) {
            alongEdgeStepUv.x = texelSizeInUv.x;
//          alongEdgeStepUv.x = texelSizeInUv.x;
            alongEdgeStepUv.y = 0.0;
//          alongEdgeStepUv.y = 0.0;
            edgeMidpointUv.y += signedPerpendicularStep * 0.5;
//          edgeMidpointUv.y += signedPerpendicularStep * 0.5;
        } else {
//      } else {
            alongEdgeStepUv.x = 0.0;
//          alongEdgeStepUv.x = 0.0;
            alongEdgeStepUv.y = texelSizeInUv.y;
//          alongEdgeStepUv.y = texelSizeInUv.y;
            edgeMidpointUv.x += signedPerpendicularStep * 0.5;
//          edgeMidpointUv.x += signedPerpendicularStep * 0.5;
        }
//      }

        float2 negativeSearchUv = edgeMidpointUv - alongEdgeStepUv;
//      float2 negativeSearchUv = edgeMidpointUv - alongEdgeStepUv;
        float2 positiveSearchUv = edgeMidpointUv + alongEdgeStepUv;
//      float2 positiveSearchUv = edgeMidpointUv + alongEdgeStepUv;
        float subpixelBlendCubicSlope = (-2.0 * subpixelBlendAmountClamped) + 3.0;
//      float subpixelBlendCubicSlope = (-2.0 * subpixelBlendAmountClamped) + 3.0;
        float negativeSearchLuminance = samplePerceptualLuminanceAt(negativeSearchUv);
//      float negativeSearchLuminance = samplePerceptualLuminanceAt(negativeSearchUv);
        float subpixelBlendAmountSquared = subpixelBlendAmountClamped * subpixelBlendAmountClamped;
//      float subpixelBlendAmountSquared = subpixelBlendAmountClamped * subpixelBlendAmountClamped;
        float positiveSearchLuminance = samplePerceptualLuminanceAt(positiveSearchUv);
//      float positiveSearchLuminance = samplePerceptualLuminanceAt(positiveSearchUv);

        if (!side1HasSteeperGradient) {
//      if (!side1HasSteeperGradient) {
            pairedLuminanceSum1 = pairedLuminanceSum2;
//          pairedLuminanceSum1 = pairedLuminanceSum2;
        }
//      }
        float edgeEndGradientThreshold = steepestGradientMagnitude * (1.0 / 4.0);
//      float edgeEndGradientThreshold = steepestGradientMagnitude * (1.0 / 4.0);
        float centerLuminanceMinusBaseline = luminanceCenter - pairedLuminanceSum1 * 0.5;
//      float centerLuminanceMinusBaseline = luminanceCenter - pairedLuminanceSum1 * 0.5;
        float subpixelBlendSmoothstep = subpixelBlendCubicSlope * subpixelBlendAmountSquared;
//      float subpixelBlendSmoothstep = subpixelBlendCubicSlope * subpixelBlendAmountSquared;
        bool centerIsBelowPairAverage = centerLuminanceMinusBaseline < 0.0;
//      bool centerIsBelowPairAverage = centerLuminanceMinusBaseline < 0.0;

        negativeSearchLuminance -= pairedLuminanceSum1 * 0.5;
//      negativeSearchLuminance -= pairedLuminanceSum1 * 0.5;
        positiveSearchLuminance -= pairedLuminanceSum1 * 0.5;
//      positiveSearchLuminance -= pairedLuminanceSum1 * 0.5;
        bool negativeSideReachedEnd = abs(negativeSearchLuminance) >= edgeEndGradientThreshold;
//      bool negativeSideReachedEnd = abs(negativeSearchLuminance) >= edgeEndGradientThreshold;
        bool positiveSideReachedEnd = abs(positiveSearchLuminance) >= edgeEndGradientThreshold;
//      bool positiveSideReachedEnd = abs(positiveSearchLuminance) >= edgeEndGradientThreshold;
        if (!negativeSideReachedEnd) {
//      if (!negativeSideReachedEnd) {
            negativeSearchUv -= alongEdgeStepUv;
//          negativeSearchUv -= alongEdgeStepUv;
        }
//      }
        if (!positiveSideReachedEnd) {
//      if (!positiveSideReachedEnd) {
            positiveSearchUv += alongEdgeStepUv;
//          positiveSearchUv += alongEdgeStepUv;
        }
//      }
        bool searchStillActive = (!negativeSideReachedEnd) || (!positiveSideReachedEnd);
//      bool searchStillActive = (!negativeSideReachedEnd) || (!positiveSideReachedEnd);

        // --- Edge-end search: walk both directions until the edge fades out ---
//      // --- Edge-end search: walk both directions until the edge fades out ---
        if (searchStillActive) {
//      if (searchStillActive) {
            for (int searchStepIndex = 2; searchStepIndex < EDGE_END_SEARCH_STEP_COUNT; searchStepIndex++) {
//          for (int searchStepIndex = 2; searchStepIndex < EDGE_END_SEARCH_STEP_COUNT; searchStepIndex++) {
                if (!negativeSideReachedEnd) {
//              if (!negativeSideReachedEnd) {
                    negativeSearchLuminance = samplePerceptualLuminanceAt(negativeSearchUv) - pairedLuminanceSum1 * 0.5;
//                  negativeSearchLuminance = samplePerceptualLuminanceAt(negativeSearchUv) - pairedLuminanceSum1 * 0.5;
                }
//              }
                if (!positiveSideReachedEnd) {
//              if (!positiveSideReachedEnd) {
                    positiveSearchLuminance = samplePerceptualLuminanceAt(positiveSearchUv) - pairedLuminanceSum1 * 0.5;
//                  positiveSearchLuminance = samplePerceptualLuminanceAt(positiveSearchUv) - pairedLuminanceSum1 * 0.5;
                }
//              }
                negativeSideReachedEnd = abs(negativeSearchLuminance) >= edgeEndGradientThreshold;
//              negativeSideReachedEnd = abs(negativeSearchLuminance) >= edgeEndGradientThreshold;
                positiveSideReachedEnd = abs(positiveSearchLuminance) >= edgeEndGradientThreshold;
//              positiveSideReachedEnd = abs(positiveSearchLuminance) >= edgeEndGradientThreshold;
                float searchStepSize = getEdgeEndSearchStepSize(searchStepIndex);
//              float searchStepSize = getEdgeEndSearchStepSize(searchStepIndex);
                if (!negativeSideReachedEnd) {
//              if (!negativeSideReachedEnd) {
                    negativeSearchUv -= alongEdgeStepUv * searchStepSize;
//                  negativeSearchUv -= alongEdgeStepUv * searchStepSize;
                }
//              }
                if (!positiveSideReachedEnd) {
//              if (!positiveSideReachedEnd) {
                    positiveSearchUv += alongEdgeStepUv * searchStepSize;
//                  positiveSearchUv += alongEdgeStepUv * searchStepSize;
                }
//              }
                searchStillActive = (!negativeSideReachedEnd) || (!positiveSideReachedEnd);
//              searchStillActive = (!negativeSideReachedEnd) || (!positiveSideReachedEnd);
                if (!searchStillActive) {
//              if (!searchStillActive) {
                    break;
//                  break;
                }
//              }
            }
//          }
        }
//      }

        // --- Measure the distance to each edge end; the nearer end drives the blend offset ---
//      // --- Measure the distance to each edge end; the nearer end drives the blend offset ---
        float distanceToNegativeEnd;
//      float distanceToNegativeEnd;
        float distanceToPositiveEnd;
//      float distanceToPositiveEnd;
        if (edgeIsHorizontal) {
//      if (edgeIsHorizontal) {
            distanceToNegativeEnd = centerSampleUv.x - negativeSearchUv.x;
//          distanceToNegativeEnd = centerSampleUv.x - negativeSearchUv.x;
            distanceToPositiveEnd = positiveSearchUv.x - centerSampleUv.x;
//          distanceToPositiveEnd = positiveSearchUv.x - centerSampleUv.x;
        } else {
//      } else {
            distanceToNegativeEnd = centerSampleUv.y - negativeSearchUv.y;
//          distanceToNegativeEnd = centerSampleUv.y - negativeSearchUv.y;
            distanceToPositiveEnd = positiveSearchUv.y - centerSampleUv.y;
//          distanceToPositiveEnd = positiveSearchUv.y - centerSampleUv.y;
        }
//      }
        bool negativeEndSpanValid = (negativeSearchLuminance < 0.0) != centerIsBelowPairAverage;
//      bool negativeEndSpanValid = (negativeSearchLuminance < 0.0) != centerIsBelowPairAverage;
        float totalEdgeSpanLength = (distanceToPositiveEnd + distanceToNegativeEnd);
//      float totalEdgeSpanLength = (distanceToPositiveEnd + distanceToNegativeEnd);
        bool positiveEndSpanValid = (positiveSearchLuminance < 0.0) != centerIsBelowPairAverage;
//      bool positiveEndSpanValid = (positiveSearchLuminance < 0.0) != centerIsBelowPairAverage;
        float inverseEdgeSpanLength = 1.0 / totalEdgeSpanLength;
//      float inverseEdgeSpanLength = 1.0 / totalEdgeSpanLength;

        bool nearestEndIsNegative = distanceToNegativeEnd < distanceToPositiveEnd;
//      bool nearestEndIsNegative = distanceToNegativeEnd < distanceToPositiveEnd;
        float distanceToNearestEnd = min(distanceToNegativeEnd, distanceToPositiveEnd);
//      float distanceToNearestEnd = min(distanceToNegativeEnd, distanceToPositiveEnd);
        bool nearestEndSpanValid;
//      bool nearestEndSpanValid;
        if (nearestEndIsNegative) {
//      if (nearestEndIsNegative) {
            nearestEndSpanValid = negativeEndSpanValid;
//          nearestEndSpanValid = negativeEndSpanValid;
        } else {
//      } else {
            nearestEndSpanValid = positiveEndSpanValid;
//          nearestEndSpanValid = positiveEndSpanValid;
        }
//      }
        float subpixelBlendSmoothstepSquared = subpixelBlendSmoothstep * subpixelBlendSmoothstep;
//      float subpixelBlendSmoothstepSquared = subpixelBlendSmoothstep * subpixelBlendSmoothstep;
        float edgeEndBlendOffset = (distanceToNearestEnd * (-inverseEdgeSpanLength)) + 0.5;
//      float edgeEndBlendOffset = (distanceToNearestEnd * (-inverseEdgeSpanLength)) + 0.5;
        float finalSubpixelBlendAmount = subpixelBlendSmoothstepSquared * SUBPIXEL_ALIASING_REMOVAL_STRENGTH;
//      float finalSubpixelBlendAmount = subpixelBlendSmoothstepSquared * SUBPIXEL_ALIASING_REMOVAL_STRENGTH;

        // --- Final offset = max(edge-end blend, sub-pixel blend), applied perpendicular to the edge ---
//      // --- Final offset = max(edge-end blend, sub-pixel blend), applied perpendicular to the edge ---
        float validatedEdgeEndBlendOffset;
//      float validatedEdgeEndBlendOffset;
        if (nearestEndSpanValid) {
//      if (nearestEndSpanValid) {
            validatedEdgeEndBlendOffset = edgeEndBlendOffset;
//          validatedEdgeEndBlendOffset = edgeEndBlendOffset;
        } else {
//      } else {
            validatedEdgeEndBlendOffset = 0.0;
//          validatedEdgeEndBlendOffset = 0.0;
        }
//      }
        float finalPerpendicularBlendOffset = max(validatedEdgeEndBlendOffset, finalSubpixelBlendAmount);
//      float finalPerpendicularBlendOffset = max(validatedEdgeEndBlendOffset, finalSubpixelBlendAmount);
        if (edgeIsHorizontal) {
//      if (edgeIsHorizontal) {
            centerSampleUv.y += finalPerpendicularBlendOffset * signedPerpendicularStep;
//          centerSampleUv.y += finalPerpendicularBlendOffset * signedPerpendicularStep;
        } else {
//      } else {
            centerSampleUv.x += finalPerpendicularBlendOffset * signedPerpendicularStep;
//          centerSampleUv.x += finalPerpendicularBlendOffset * signedPerpendicularStep;
        }
//      }

        // --- Take a single resolved tap through the bilinear sampler ---
//      // --- Take a single resolved tap through the bilinear sampler ---
        float3 antialiasedColor = textureInput.SampleLevel(centerSampleUv, 0.0).rgb;
//      float3 antialiasedColor = textureInput.SampleLevel(centerSampleUv, 0.0).rgb;
        textureOutput.Store(destinationPixelCoord, float4(antialiasedColor, 1.0));
//      textureOutput.Store(destinationPixelCoord, float4(antialiasedColor, 1.0));
    }
//  }
