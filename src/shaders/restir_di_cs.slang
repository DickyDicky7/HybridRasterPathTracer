    // Single-Pass Unified Spatiotemporal ReSTIR Direct Illumination (ST-ReSTIR DI):
//  // Single-Pass Unified Spatiotemporal ReSTIR Direct Illumination (ST-ReSTIR DI):
    // Combines ray-cone screen-footprint mip LOD material resolution, Stratified Per-Light Initial RIS across
//  // Combines ray-cone screen-footprint mip LOD material resolution, Stratified Per-Light Initial RIS across
    // all disjoint sphere lights, and a Zero-Spill Single-Loop 4-Tap (1 Temporal + 3 Golden-Angle Spatial)
//  // all disjoint sphere lights, and a Zero-Spill Single-Loop 4-Tap (1 Temporal + 3 Golden-Angle Spatial)
    // Streaming Defensive Pairwise MIS pass over read-only previousReservoirs. Pairing independent current-frame
//  // Streaming Defensive Pairwise MIS pass over read-only previousReservoirs. Pairing independent current-frame
    // Initial RIS directly against all 4 previous-frame taps avoids correlated intermediate reservoir division
//  // Initial RIS directly against all 4 previous-frame taps avoids correlated intermediate reservoir division
    // bias on grazing normal-mapped surfaces while requiring only 1 compute dispatch and zero local stack arrays.
//  // bias on grazing normal-mapped surfaces while requiring only 1 compute dispatch and zero local stack arrays.
    import math_constants;
//  import math_constants;
    import principled_bsdf;
//  import principled_bsdf;
    import restir_common;
//  import restir_common;

    Texture2D<float4> textureGeometryGlobalPosition;
//  Texture2D<float4> textureGeometryGlobalPosition;
    Texture2D<float4> textureGeometryGlobalNormal;
//  Texture2D<float4> textureGeometryGlobalNormal;
    Texture2D<float4> textureGeometryAlbedo;
//  Texture2D<float4> textureGeometryAlbedo;
    Texture2D<float4> textureGeometryGlobalTangent;
//  Texture2D<float4> textureGeometryGlobalTangent;

    struct VertexData {
//  struct VertexData {
        float4 positionAndTexcoordU;
//      float4 positionAndTexcoordU;
        float4 normalAndTexcoordV;
//      float4 normalAndTexcoordV;
        float4 tangentAndMaterialIndex;
//      float4 tangentAndMaterialIndex;
    };
//  };

    StructuredBuffer<VertexData> vertices;
//  StructuredBuffer<VertexData> vertices;

    struct Material {
//  struct Material {
        float4 albedo;
//      float4 albedo;
        float roughness;
//      float roughness;
        float metallic;
//      float metallic;
        float transmission;
//      float transmission;
        float ior;
//      float ior;
        float textureIndexAlbedo;
//      float textureIndexAlbedo;
        float textureIndexRoughness;
//      float textureIndexRoughness;
        float textureIndexMetallic;
//      float textureIndexMetallic;
        float textureIndexNormal;
//      float textureIndexNormal;
        float emissive;
//      float emissive;
        float textureIndexEmissive;
//      float textureIndexEmissive;
        float textureIndexTransmission;
//      float textureIndexTransmission;
        float padding002;
//      float padding002;
        float2 uvScale;
//      float2 uvScale;
        float2 padding003;
//      float2 padding003;
    };
//  };

    StructuredBuffer<Material> materials;
//  StructuredBuffer<Material> materials;
    StructuredBuffer<Reservoir> previousReservoirs;
//  StructuredBuffer<Reservoir> previousReservoirs;
    RWStructuredBuffer<Reservoir> currentReservoirs;
//  RWStructuredBuffer<Reservoir> currentReservoirs;
    Sampler2DArray<float4> uSceneTextureArray;
//  Sampler2DArray<float4> uSceneTextureArray;

    uniform float3 uCameraGlobalPosition;
//  uniform float3 uCameraGlobalPosition;
    uniform float3 uCurrentRayBase;
//  uniform float3 uCurrentRayBase;
    uniform float3 uPixelDeltaU;
//  uniform float3 uPixelDeltaU;
    uniform float3 uPixelDeltaV;
//  uniform float3 uPixelDeltaV;
    uniform int2 uResolution;
//  uniform int2 uResolution;
    uniform int uFrameCount;
//  uniform int uFrameCount;
    uniform uint uCacheFrameCounter;
//  uniform uint uCacheFrameCounter;
    uniform int uResetHistory;
//  uniform int uResetHistory;
    uniform float uRayConeTexelScale;
//  uniform float uRayConeTexelScale;
    uniform float4x4 uPreviousTransformViewProjection;
//  uniform float4x4 uPreviousTransformViewProjection;
    uniform float3 uPreviousCameraPosition;
//  uniform float3 uPreviousCameraPosition;
    uniform float3 uPreviousRayBase;
//  uniform float3 uPreviousRayBase;
    uniform float3 uPreviousPixelDeltaU;
//  uniform float3 uPreviousPixelDeltaU;
    uniform float3 uPreviousPixelDeltaV;
//  uniform float3 uPreviousPixelDeltaV;
    uniform int uPreviousPointLightCount;
//  uniform int uPreviousPointLightCount;
    uniform PointLight uPreviousPointLights[10];
//  uniform PointLight uPreviousPointLights[10];

    static const float EPSILON_RAND = 0.99999994;
//  static const float EPSILON_RAND = 0.99999994;
    static const float EPSILON_OFFSET = 0.001;
//  static const float EPSILON_OFFSET = 0.001;
    static const float GOLDEN_COS = -0.737368878;
//  static const float GOLDEN_COS = -0.737368878;
    static const float GOLDEN_SIN = 0.675490294;
//  static const float GOLDEN_SIN = 0.675490294;
    static const int TOTAL_REUSE_TAPS = 4;
//  static const int TOTAL_REUSE_TAPS = 4;
    static const float TEMPORAL_PAIR_SHARE = 0.5;
//  static const float TEMPORAL_PAIR_SHARE = 0.5;
    static const float TEMPORAL_PAIR_INV_SHARE = 2.0;
//  static const float TEMPORAL_PAIR_INV_SHARE = 2.0;
    static const float SPATIAL_PAIR_SHARE = 1.0 / 6.0;
//  static const float SPATIAL_PAIR_SHARE = 1.0 / 6.0;
    static const float SPATIAL_PAIR_INV_SHARE = 6.0;
//  static const float SPATIAL_PAIR_INV_SHARE = 6.0;
    static const float INV_SPATIAL_SPIRAL_TAPS = 1.0 / 3.0;
//  static const float INV_SPATIAL_SPIRAL_TAPS = 1.0 / 3.0;

    static uint seed;
//  static uint seed;
    uint wang_hash(uint s) {
//  uint wang_hash(uint s) {
        s = (s ^ 61u) ^ (s >> 16u);
//      s = (s ^ 61u) ^ (s >> 16u);
        s *= 9u;
//      s *= 9u;
        s = s ^ (s >> 4u);
//      s = s ^ (s >> 4u);
        s *= 0x27d4eb2du;
//      s *= 0x27d4eb2du;
        s = s ^ (s >> 15u);
//      s = s ^ (s >> 15u);
        return s;
//      return s;
    }
//  }

    float rand() {
//  float rand() {
        seed = wang_hash(seed);
//      seed = wang_hash(seed);
        return min(float(seed) / 4294967296.0, EPSILON_RAND);
//      return min(float(seed) / 4294967296.0, EPSILON_RAND);
    }
//  }

    void initRNG(int2 pixel) {
//  void initRNG(int2 pixel) {
        // Seed with uCacheFrameCounter rather than uFrameCount so moving-camera frames (where uFrameCount resets to 1)
//      // Seed with uCacheFrameCounter rather than uFrameCount so moving-camera frames (where uFrameCount resets to 1)
        // still draw fresh per-frame random sequences for temporal reuse instead of repeating the same candidates.
//      // still draw fresh per-frame random sequences for temporal reuse instead of repeating the same candidates.
        seed = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + uCacheFrameCounter * 26699u + 104729u;
//      seed = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + uCacheFrameCounter * 26699u + 104729u;
        seed = wang_hash(seed);
//      seed = wang_hash(seed);
    }
//  }

    float3 randomUnitVector() {
//  float3 randomUnitVector() {
        float cosPolar = rand() * 2.0 - 1.0;
//      float cosPolar = rand() * 2.0 - 1.0;
        float azimuthAngle = rand() * TWO_PI;
//      float azimuthAngle = rand() * TWO_PI;
        float sinPolarRadius = sqrt(max(0.0, 1.0 - cosPolar * cosPolar));
//      float sinPolarRadius = sqrt(max(0.0, 1.0 - cosPolar * cosPolar));
        return float3(sinPolarRadius * cos(azimuthAngle), sinPolarRadius * sin(azimuthAngle), cosPolar);
//      return float3(sinPolarRadius * cos(azimuthAngle), sinPolarRadius * sin(azimuthAngle), cosPolar);
    }
//  }

    bool rayHitsCloserSphereLight(float3 rayOrigin, float3 rayDirection, float surfaceDistance) {
//  bool rayHitsCloserSphereLight(float3 rayOrigin, float3 rayDirection, float surfaceDistance) {
        for (int i = 0; i < uPointLightCount; i++) {
//      for (int i = 0; i < uPointLightCount; i++) {
            float3 oc = rayOrigin - uPointLights[i].position;
//          float3 oc = rayOrigin - uPointLights[i].position;
            float halfB = dot(oc, rayDirection);
//          float halfB = dot(oc, rayDirection);
            float c = dot(oc, oc) - uPointLights[i].radius * uPointLights[i].radius;
//          float c = dot(oc, oc) - uPointLights[i].radius * uPointLights[i].radius;
            float disc = halfB * halfB - c;
//          float disc = halfB * halfB - c;
            if (disc > 0.0) {
//          if (disc > 0.0) {
                // Match intersectSphereLights: front-face entry hits only so interior origins are not occluded.
//              // Match intersectSphereLights: front-face entry hits only so interior origins are not occluded.
                float t = -halfB - sqrt(disc);
//              float t = -halfB - sqrt(disc);
                if (t > EPSILON_OFFSET && t < surfaceDistance) {
//              if (t > EPSILON_OFFSET && t < surfaceDistance) {
                    return true;
//                  return true;
                }
//              }
            }
//          }
        }
//      }
        return false;
//      return false;
    }
//  }

    void writeInvalidReservoir(uint pixelIndex) {
//  void writeInvalidReservoir(uint pixelIndex) {
        currentReservoirs[pixelIndex].light_and_count = 0u;
//      currentReservoirs[pixelIndex].light_and_count = 0u;
        currentReservoirs[pixelIndex].surface_depth = 0.0;
//      currentReservoirs[pixelIndex].surface_depth = 0.0;
    }
//  }

    void streamReservoirCandidate(inout int selectedLightIndex, inout uint selectedPackedNormal, inout float3 selectedLightNormal, inout float selectedTargetPdf, inout float weightSum, int candidateLightIndex, uint candidatePackedNormal, float3 candidateLightNormal, float candidateTargetPdf, float streamWeight) {
//  void streamReservoirCandidate(inout int selectedLightIndex, inout uint selectedPackedNormal, inout float3 selectedLightNormal, inout float selectedTargetPdf, inout float weightSum, int candidateLightIndex, uint candidatePackedNormal, float3 candidateLightNormal, float candidateTargetPdf, float streamWeight) {
        if (streamWeight <= 0.0 || isnan(streamWeight) || isinf(streamWeight)) return;
//      if (streamWeight <= 0.0 || isnan(streamWeight) || isinf(streamWeight)) return;
        weightSum += streamWeight;
//      weightSum += streamWeight;
        if (rand() * weightSum < streamWeight) {
//      if (rand() * weightSum < streamWeight) {
            selectedLightIndex = candidateLightIndex;
//          selectedLightIndex = candidateLightIndex;
            selectedPackedNormal = candidatePackedNormal;
//          selectedPackedNormal = candidatePackedNormal;
            selectedLightNormal = candidateLightNormal;
//          selectedLightNormal = candidateLightNormal;
            selectedTargetPdf = candidateTargetPdf;
//          selectedTargetPdf = candidateTargetPdf;
        }
//      }
    }
//  }

    [shader("compute")]
//  [shader("compute")]
    [numthreads(8, 8, 1)]
//  [numthreads(8, 8, 1)]
    void computeMain(uint3 globalInvocationID : SV_DispatchThreadID) {
//  void computeMain(uint3 globalInvocationID : SV_DispatchThreadID) {
        int2 pixelCoordinates = int2(globalInvocationID.xy);
//      int2 pixelCoordinates = int2(globalInvocationID.xy);
        if (pixelCoordinates.x >= uResolution.x || pixelCoordinates.y >= uResolution.y) {
//      if (pixelCoordinates.x >= uResolution.x || pixelCoordinates.y >= uResolution.y) {
            return;
//          return;
        }
//      }

        uint pixelIndex = uint(pixelCoordinates.y * uResolution.x + pixelCoordinates.x);
//      uint pixelIndex = uint(pixelCoordinates.y * uResolution.x + pixelCoordinates.x);
        float4 sampleGlobalPosition = textureGeometryGlobalPosition.Load(int3(pixelCoordinates, 0));
//      float4 sampleGlobalPosition = textureGeometryGlobalPosition.Load(int3(pixelCoordinates, 0));
        if (sampleGlobalPosition.w == 0.0 || uPointLightCount <= 0) {
//      if (sampleGlobalPosition.w == 0.0 || uPointLightCount <= 0) {
            writeInvalidReservoir(pixelIndex);
//          writeInvalidReservoir(pixelIndex);
            return;
//          return;
        }
//      }

        float3 rayVec = uCurrentRayBase + uPixelDeltaU * float(pixelCoordinates.x) + uPixelDeltaV * float(pixelCoordinates.y);
//      float3 rayVec = uCurrentRayBase + uPixelDeltaU * float(pixelCoordinates.x) + uPixelDeltaV * float(pixelCoordinates.y);
        float3 rayDirection = rayVec * rsqrt(max(dot(rayVec, rayVec), 1.0e-12));
//      float3 rayDirection = rayVec * rsqrt(max(dot(rayVec, rayVec), 1.0e-12));
        float3 viewDirection = -rayDirection;
//      float3 viewDirection = -rayDirection;

        float3 hitPoint = sampleGlobalPosition.xyz;
//      float3 hitPoint = sampleGlobalPosition.xyz;
        float hitDistance = length(hitPoint - uCameraGlobalPosition);
//      float hitDistance = length(hitPoint - uCameraGlobalPosition);
        if (rayHitsCloserSphereLight(uCameraGlobalPosition, rayDirection, hitDistance)) {
//      if (rayHitsCloserSphereLight(uCameraGlobalPosition, rayDirection, hitDistance)) {
            writeInvalidReservoir(pixelIndex);
//          writeInvalidReservoir(pixelIndex);
            return;
//          return;
        }
//      }

        int hitTriangleIndex = int(sampleGlobalPosition.w) - 1;
//      int hitTriangleIndex = int(sampleGlobalPosition.w) - 1;
        int materialIndex = int(vertices[hitTriangleIndex * 3].tangentAndMaterialIndex.w);
//      int materialIndex = int(vertices[hitTriangleIndex * 3].tangentAndMaterialIndex.w);
        Material material = materials[materialIndex];
//      Material material = materials[materialIndex];

        if (material.transmission > 0.0 && material.textureIndexTransmission < -0.5) {
//      if (material.transmission > 0.0 && material.textureIndexTransmission < -0.5) {
            writeInvalidReservoir(pixelIndex);
//          writeInvalidReservoir(pixelIndex);
            return;
//          return;
        }
//      }
        if (material.roughness < 0.05 && material.metallic > 0.99 && material.textureIndexRoughness < -0.5 && material.textureIndexMetallic < -0.5) {
//      if (material.roughness < 0.05 && material.metallic > 0.99 && material.textureIndexRoughness < -0.5 && material.textureIndexMetallic < -0.5) {
            writeInvalidReservoir(pixelIndex);
//          writeInvalidReservoir(pixelIndex);
            return;
//          return;
        }
//      }

        float4 sampleGlobalNormal = textureGeometryGlobalNormal.Load(int3(pixelCoordinates, 0));
//      float4 sampleGlobalNormal = textureGeometryGlobalNormal.Load(int3(pixelCoordinates, 0));
        float geoNormalLenSq = dot(sampleGlobalNormal.xyz, sampleGlobalNormal.xyz);
//      float geoNormalLenSq = dot(sampleGlobalNormal.xyz, sampleGlobalNormal.xyz);
        if (!(geoNormalLenSq > 1.0e-12)) {
//      if (!(geoNormalLenSq > 1.0e-12)) {
            writeInvalidReservoir(pixelIndex);
//          writeInvalidReservoir(pixelIndex);
            return;
//          return;
        }
//      }
        float3 geoNormal = sampleGlobalNormal.xyz * rsqrt(geoNormalLenSq);
//      float3 geoNormal = sampleGlobalNormal.xyz * rsqrt(geoNormalLenSq);
        if (dot(rayDirection, geoNormal) >= 0.0) {
//      if (dot(rayDirection, geoNormal) >= 0.0) {
            geoNormal = -geoNormal;
//          geoNormal = -geoNormal;
        }
//      }

        float3 albedo = textureGeometryAlbedo.Load(int3(pixelCoordinates, 0)).rgb;
//      float3 albedo = textureGeometryAlbedo.Load(int3(pixelCoordinates, 0)).rgb;
        if (material.emissive > 0.0 && material.textureIndexEmissive < -0.5) {
//      if (material.emissive > 0.0 && material.textureIndexEmissive < -0.5) {
            if (albedo.r > 0.0 || albedo.g > 0.0 || albedo.b > 0.0) {
//          if (albedo.r > 0.0 || albedo.g > 0.0 || albedo.b > 0.0) {
                writeInvalidReservoir(pixelIndex);
//              writeInvalidReservoir(pixelIndex);
                return;
//              return;
            }
//          }
        }
//      }

        bool hasMaterialTextures = (material.textureIndexRoughness > -0.5)
//      bool hasMaterialTextures = (material.textureIndexRoughness > -0.5)
            || (material.textureIndexMetallic > -0.5)
//          || (material.textureIndexMetallic > -0.5)
            || (material.textureIndexTransmission > -0.5)
//          || (material.textureIndexTransmission > -0.5)
            || (material.textureIndexNormal > -0.5)
//          || (material.textureIndexNormal > -0.5)
            || (material.emissive > 0.0 && material.textureIndexEmissive > -0.5);
//          || (material.emissive > 0.0 && material.textureIndexEmissive > -0.5);

        float roughness = material.roughness;
//      float roughness = material.roughness;
        float metallic = material.metallic;
//      float metallic = material.metallic;
        float transmission = material.transmission;
//      float transmission = material.transmission;
        float3 shadingNormal = geoNormal;
//      float3 shadingNormal = geoNormal;

        if (hasMaterialTextures) {
//      if (hasMaterialTextures) {
            float4 sampleGlobalTangent = textureGeometryGlobalTangent.Load(int3(pixelCoordinates, 0));
//          float4 sampleGlobalTangent = textureGeometryGlobalTangent.Load(int3(pixelCoordinates, 0));
            float2 surfaceTexcoord = float2(sampleGlobalNormal.w, sampleGlobalTangent.w);
//          float2 surfaceTexcoord = float2(sampleGlobalNormal.w, sampleGlobalTangent.w);
            float2 scaledTexcoord = surfaceTexcoord * material.uvScale;
//          float2 scaledTexcoord = surfaceTexcoord * material.uvScale;
            // Match hybrid_shading_cs.slang: ray-cone LOD for ORM/normal maps and distance LOD for emissive maps
//          // Match hybrid_shading_cs.slang: ray-cone LOD for ORM/normal maps and distance LOD for emissive maps
            // so sharp emissive borders never bleed into adjacent pixels and both passes see identical surface properties.
//          // so sharp emissive borders never bleed into adjacent pixels and both passes see identical surface properties.
            float emissiveLodLevel = max(0.0, log2(max(hitDistance * 0.1, 1.0e-6)));
//          float emissiveLodLevel = max(0.0, log2(max(hitDistance * 0.1, 1.0e-6)));
            float uvMaxScale = max(abs(material.uvScale.x), abs(material.uvScale.y));
//          float uvMaxScale = max(abs(material.uvScale.x), abs(material.uvScale.y));
            float grazingFactor = max(abs(dot(geoNormal, viewDirection)), 0.25);
//          float grazingFactor = max(abs(dot(geoNormal, viewDirection)), 0.25);
            float texelFootprint = (hitDistance * uRayConeTexelScale * uvMaxScale) / grazingFactor;
//          float texelFootprint = (hitDistance * uRayConeTexelScale * uvMaxScale) / grazingFactor;
            float textureLodLevel = clamp(log2(max(texelFootprint, 1.0)), 0.0, 6.0);
//          float textureLodLevel = clamp(log2(max(texelFootprint, 1.0)), 0.0, 6.0);

            if (material.emissive > 0.0 && material.textureIndexEmissive > -0.5) {
//          if (material.emissive > 0.0 && material.textureIndexEmissive > -0.5) {
                float3 emissionTex = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexEmissive), emissiveLodLevel).rgb;
//              float3 emissionTex = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexEmissive), emissiveLodLevel).rgb;
                if (emissionTex.r > 0.0 || emissionTex.g > 0.0 || emissionTex.b > 0.0) {
//              if (emissionTex.r > 0.0 || emissionTex.g > 0.0 || emissionTex.b > 0.0) {
                    writeInvalidReservoir(pixelIndex);
//                  writeInvalidReservoir(pixelIndex);
                    return;
//                  return;
                }
//              }
            }
//          }

            float sampledOrmLayer = -10.0;
//          float sampledOrmLayer = -10.0;
            float4 cachedOrm = float4(0.0);
//          float4 cachedOrm = float4(0.0);
            if (material.textureIndexRoughness > -0.5) {
//          if (material.textureIndexRoughness > -0.5) {
                sampledOrmLayer = material.textureIndexRoughness;
//              sampledOrmLayer = material.textureIndexRoughness;
                cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
//              cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
                roughness = cachedOrm.r;
//              roughness = cachedOrm.r;
            }
//          }
            if (material.textureIndexTransmission > -0.5) {
//          if (material.textureIndexTransmission > -0.5) {
                if (abs(material.textureIndexTransmission - sampledOrmLayer) >= 0.25) {
//              if (abs(material.textureIndexTransmission - sampledOrmLayer) >= 0.25) {
                    sampledOrmLayer = material.textureIndexTransmission;
//                  sampledOrmLayer = material.textureIndexTransmission;
                    cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
//                  cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
                }
//              }
                transmission *= cachedOrm.b;
//              transmission *= cachedOrm.b;
            }
//          }
            if (transmission > 0.0) {
//          if (transmission > 0.0) {
                writeInvalidReservoir(pixelIndex);
//              writeInvalidReservoir(pixelIndex);
                return;
//              return;
            }
//          }
            if (material.textureIndexMetallic > -0.5) {
//          if (material.textureIndexMetallic > -0.5) {
                metallic = (abs(material.textureIndexMetallic - sampledOrmLayer) < 0.25)
//              metallic = (abs(material.textureIndexMetallic - sampledOrmLayer) < 0.25)
                    ? cachedOrm.g
//                  ? cachedOrm.g
                    : uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexMetallic), textureLodLevel).g;
//                  : uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexMetallic), textureLodLevel).g;
            }
//          }
            roughness = max(roughness, MIN_ROUGHNESS);
//          roughness = max(roughness, MIN_ROUGHNESS);
            if (roughness < 0.05 && metallic > 0.99) {
//          if (roughness < 0.05 && metallic > 0.99) {
                writeInvalidReservoir(pixelIndex);
//              writeInvalidReservoir(pixelIndex);
                return;
//              return;
            }
//          }

            if (material.textureIndexNormal > -0.5) {
//          if (material.textureIndexNormal > -0.5) {
                float3 tangentSpaceNormal = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexNormal), textureLodLevel).rgb * 2.0 - 1.0;
//              float3 tangentSpaceNormal = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexNormal), textureLodLevel).rgb * 2.0 - 1.0;
                float tangentLenSq = dot(sampleGlobalTangent.xyz, sampleGlobalTangent.xyz);
//              float tangentLenSq = dot(sampleGlobalTangent.xyz, sampleGlobalTangent.xyz);
                float3 tangentVector = (tangentLenSq > 1.0e-12) ? (sampleGlobalTangent.xyz * rsqrt(tangentLenSq)) : float3(0.0);
//              float3 tangentVector = (tangentLenSq > 1.0e-12) ? (sampleGlobalTangent.xyz * rsqrt(tangentLenSq)) : float3(0.0);
                float3 orthogonalizedTangent = tangentVector - dot(tangentVector, geoNormal) * geoNormal;
//              float3 orthogonalizedTangent = tangentVector - dot(tangentVector, geoNormal) * geoNormal;
                if (dot(orthogonalizedTangent, orthogonalizedTangent) > EPSILON_MATH) {
//              if (dot(orthogonalizedTangent, orthogonalizedTangent) > EPSILON_MATH) {
                    tangentVector = normalize(orthogonalizedTangent);
//                  tangentVector = normalize(orthogonalizedTangent);
                } else {
//              } else {
                    float3 basisHelper = (abs(geoNormal.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
//                  float3 basisHelper = (abs(geoNormal.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
                    tangentVector = normalize(cross(basisHelper, geoNormal));
//                  tangentVector = normalize(cross(basisHelper, geoNormal));
                }
//              }
                float3 bitangentVector = cross(geoNormal, tangentVector);
//              float3 bitangentVector = cross(geoNormal, tangentVector);
                float3x3 tangentToWorldMatrix = float3x3(tangentVector, bitangentVector, geoNormal);
//              float3x3 tangentToWorldMatrix = float3x3(tangentVector, bitangentVector, geoNormal);
                float3 rawShadingNormal = mul(tangentSpaceNormal, tangentToWorldMatrix);
//              float3 rawShadingNormal = mul(tangentSpaceNormal, tangentToWorldMatrix);
                float shadingNormalLenSq = dot(rawShadingNormal, rawShadingNormal);
//              float shadingNormalLenSq = dot(rawShadingNormal, rawShadingNormal);
                shadingNormal = (shadingNormalLenSq > 1.0e-12) ? (rawShadingNormal * rsqrt(shadingNormalLenSq)) : geoNormal;
//              shadingNormal = (shadingNormalLenSq > 1.0e-12) ? (rawShadingNormal * rsqrt(shadingNormalLenSq)) : geoNormal;
                if (!(dot(shadingNormal, viewDirection) > 0.0)) {
//              if (!(dot(shadingNormal, viewDirection) > 0.0)) {
                    shadingNormal = geoNormal;
//                  shadingNormal = geoNormal;
                }
//              }
            }
//          }
        } else {
//      } else {
            roughness = max(roughness, MIN_ROUGHNESS);
//          roughness = max(roughness, MIN_ROUGHNESS);
        }
//      }

        initRNG(pixelCoordinates);
//      initRNG(pixelCoordinates);

        uint packedAlbedo = packAlbedoR11G11B10(albedo);
//      uint packedAlbedo = packAlbedoR11G11B10(albedo);
        uint packedShadingNormal = packOctSnorm16x2(shadingNormal);
//      uint packedShadingNormal = packOctSnorm16x2(shadingNormal);
        uint packedGeoNormal = packOctSnorm16x2(geoNormal);
//      uint packedGeoNormal = packOctSnorm16x2(geoNormal);
        uint packedHeaderStub = packReservoirHeader(-1, 0.0, roughness, metallic);
//      uint packedHeaderStub = packReservoirHeader(-1, 0.0, roughness, metallic);
        float quantizedRoughness = unpackReservoirRoughness(packedHeaderStub);
//      float quantizedRoughness = unpackReservoirRoughness(packedHeaderStub);
        float quantizedMetallic = unpackReservoirMetallic(packedHeaderStub);
//      float quantizedMetallic = unpackReservoirMetallic(packedHeaderStub);
        float3 quantizedAlbedo = unpackAlbedoR11G11B10(packedAlbedo);
//      float3 quantizedAlbedo = unpackAlbedoR11G11B10(packedAlbedo);
        float3 quantizedShadingNormal = unpackOctSnorm16x2(packedShadingNormal);
//      float3 quantizedShadingNormal = unpackOctSnorm16x2(packedShadingNormal);
        float3 quantizedGeoNormal = unpackOctSnorm16x2(packedGeoNormal);
//      float3 quantizedGeoNormal = unpackOctSnorm16x2(packedGeoNormal);

        ReSTIRSurface canonSurface = buildReSTIRSurface(hitPoint, quantizedShadingNormal, quantizedGeoNormal, viewDirection, quantizedAlbedo, quantizedRoughness, quantizedMetallic);
//      ReSTIRSurface canonSurface = buildReSTIRSurface(hitPoint, quantizedShadingNormal, quantizedGeoNormal, viewDirection, quantizedAlbedo, quantizedRoughness, quantizedMetallic);

        // Step 1: Stratified Per-Light Initial RIS across all disjoint sphere lights.
//      // Step 1: Stratified Per-Light Initial RIS across all disjoint sphere lights.
        int canonLightIdx = -1;
//      int canonLightIdx = -1;
        uint canonPackedNormal = 0u;
//      uint canonPackedNormal = 0u;
        float3 canonLightNormal = float3(0.0, 1.0, 0.0);
//      float3 canonLightNormal = float3(0.0, 1.0, 0.0);
        float canonTargetPdf = 0.0;
//      float canonTargetPdf = 0.0;
        float canonWeightSum = 0.0;
//      float canonWeightSum = 0.0;
        float canonConfidence = 1.0;
//      float canonConfidence = 1.0;

        for (int lightIdx = 0; lightIdx < uPointLightCount; lightIdx++) {
//      for (int lightIdx = 0; lightIdx < uPointLightCount; lightIdx++) {
            float3 lightPos = uPointLights[lightIdx].position;
//          float3 lightPos = uPointLights[lightIdx].position;
            float lightRadius = uPointLights[lightIdx].radius;
//          float lightRadius = uPointLights[lightIdx].radius;
            float3 toCenter = lightPos - hitPoint;
//          float3 toCenter = lightPos - hitPoint;
            float conservativeRadius = lightRadius * 1.001 + 1.0e-5;
//          float conservativeRadius = lightRadius * 1.001 + 1.0e-5;
            if (dot(toCenter, quantizedGeoNormal) <= -conservativeRadius || dot(toCenter, quantizedShadingNormal) <= -conservativeRadius) {
//          if (dot(toCenter, quantizedGeoNormal) <= -conservativeRadius || dot(toCenter, quantizedShadingNormal) <= -conservativeRadius) {
                continue;
//              continue;
            }
//          }
            float toCenterLenSq = dot(toCenter, toCenter);
//          float toCenterLenSq = dot(toCenter, toCenter);
            float3 lightToSurfaceDir = (toCenterLenSq > 1.0e-8) ? (-toCenter * rsqrt(toCenterLenSq)) : float3(0.0, 1.0, 0.0);
//          float3 lightToSurfaceDir = (toCenterLenSq > 1.0e-8) ? (-toCenter * rsqrt(toCenterLenSq)) : float3(0.0, 1.0, 0.0);
            float3 candNormal = randomUnitVector();
//          float3 candNormal = randomUnitVector();
            if (dot(candNormal, lightToSurfaceDir) < 0.0) candNormal = -candNormal;
//          if (dot(candNormal, lightToSurfaceDir) < 0.0) candNormal = -candNormal;

            uint packedCandNormal = packOctSnorm16x2(candNormal);
//          uint packedCandNormal = packOctSnorm16x2(candNormal);
            float3 quantizedCandNormal = unpackOctSnorm16x2(packedCandNormal);
//          float3 quantizedCandNormal = unpackOctSnorm16x2(packedCandNormal);
            float3 exactToSample = toCenter + quantizedCandNormal * lightRadius;
//          float3 exactToSample = toCenter + quantizedCandNormal * lightRadius;
            if (dot(exactToSample, quantizedGeoNormal) <= 0.0 || dot(exactToSample, quantizedShadingNormal) <= 0.0 || dot(quantizedCandNormal, -exactToSample) <= 0.0) {
//          if (dot(exactToSample, quantizedGeoNormal) <= 0.0 || dot(exactToSample, quantizedShadingNormal) <= 0.0 || dot(quantizedCandNormal, -exactToSample) <= 0.0) {
                continue;
//              continue;
            }
//          }

            float candTargetPdf = evaluateReSTIRSurfaceTargetPdf(canonSurface, lightIdx, quantizedCandNormal);
//          float candTargetPdf = evaluateReSTIRSurfaceTargetPdf(canonSurface, lightIdx, quantizedCandNormal);
            if (candTargetPdf > 0.0) {
//          if (candTargetPdf > 0.0) {
                float lightHemiArea = 2.0 * PI * lightRadius * lightRadius;
//              float lightHemiArea = 2.0 * PI * lightRadius * lightRadius;
                float streamW = candTargetPdf * lightHemiArea;
//              float streamW = candTargetPdf * lightHemiArea;
                streamReservoirCandidate(canonLightIdx, canonPackedNormal, canonLightNormal, canonTargetPdf, canonWeightSum, lightIdx, packedCandNormal, quantizedCandNormal, candTargetPdf, streamW);
//              streamReservoirCandidate(canonLightIdx, canonPackedNormal, canonLightNormal, canonTargetPdf, canonWeightSum, lightIdx, packedCandNormal, quantizedCandNormal, candTargetPdf, streamW);
            }
//          }
        }
//      }
        float canonContributionWeight = (canonTargetPdf > 0.0) ? (canonWeightSum / canonTargetPdf) : 0.0;
//      float canonContributionWeight = (canonTargetPdf > 0.0) ? (canonWeightSum / canonTargetPdf) : 0.0;

        // Step 2: Unified Single-Loop 4-Tap (1 Temporal + 3 Golden-Angle Spatial) Zero-Spill Streaming
//      // Step 2: Unified Single-Loop 4-Tap (1 Temporal + 3 Golden-Angle Spatial) Zero-Spill Streaming
        // Defensive Pairwise MIS over previousReservoirs. Pairing independent current-frame Initial RIS
//      // Defensive Pairwise MIS over previousReservoirs. Pairing independent current-frame Initial RIS
        // directly against each previous-frame tap with confidence-proportional shares (1/2 + 3*(1/6) == 1.0)
//      // directly against each previous-frame tap with confidence-proportional shares (1/2 + 3*(1/6) == 1.0)
        // guarantees an exact
//      // guarantees an exact
        // partition of unity without sequential correlated-reservoir division bias.
//      // partition of unity without sequential correlated-reservoir division bias.
        if (uCacheFrameCounter > 1u && (uResetHistory == 0)) {
//      if (uCacheFrameCounter > 1u && (uResetHistory == 0)) {
            float4 prevClipPos = mul(uPreviousTransformViewProjection, float4(hitPoint, 1.0));
//          float4 prevClipPos = mul(uPreviousTransformViewProjection, float4(hitPoint, 1.0));
            bool hasValidReproj = prevClipPos.w > 0.0;
//          bool hasValidReproj = prevClipPos.w > 0.0;
            float2 prevScreenPos = hasValidReproj
//          float2 prevScreenPos = hasValidReproj
                ? (((prevClipPos.xy / prevClipPos.w) * 0.5 + 0.5) * float2(uResolution))
//              ? (((prevClipPos.xy / prevClipPos.w) * 0.5 + 0.5) * float2(uResolution))
                : (float2(pixelCoordinates) + float2(0.5, 0.5));
//              : (float2(pixelCoordinates) + float2(0.5, 0.5));
            int2 prevPixelCoord = int2(floor(prevScreenPos));
//          int2 prevPixelCoord = int2(floor(prevScreenPos));
            float prevHitDistance = length(hitPoint - uPreviousCameraPosition);
//          float prevHitDistance = length(hitPoint - uPreviousCameraPosition);
            float minShadingDot = lerp(0.99, 0.65, quantizedRoughness);
//          float minShadingDot = lerp(0.99, 0.65, quantizedRoughness);
            uint usedTap0 = 0xFFFFFFFFu;
//          uint usedTap0 = 0xFFFFFFFFu;
            uint usedTap1 = 0xFFFFFFFFu;
//          uint usedTap1 = 0xFFFFFFFFu;
            uint usedTap2 = 0xFFFFFFFFu;
//          uint usedTap2 = 0xFFFFFFFFu;

            bool canonHasValidSample = (canonLightIdx >= 0) && (canonTargetPdf > 0.0) && (canonContributionWeight > 0.0);
//          bool canonHasValidSample = (canonLightIdx >= 0) && (canonTargetPdf > 0.0) && (canonContributionWeight > 0.0);
            bool canonExistsInPrevLights = canonHasValidSample && (canonLightIdx < uPreviousPointLightCount);
//          bool canonExistsInPrevLights = canonHasValidSample && (canonLightIdx < uPreviousPointLightCount);
            float3 prevCanonSampledLightPoint = canonExistsInPrevLights
//          float3 prevCanonSampledLightPoint = canonExistsInPrevLights
                ? (uPreviousPointLights[canonLightIdx].position + canonLightNormal * uPreviousPointLights[canonLightIdx].radius)
//              ? (uPreviousPointLights[canonLightIdx].position + canonLightNormal * uPreviousPointLights[canonLightIdx].radius)
                : float3(0.0);
//              : float3(0.0);
            float maxRadius = lerp(6.0, 20.0, quantizedRoughness);
//          float maxRadius = lerp(6.0, 20.0, quantizedRoughness);
            float baseAngle = rand() * TWO_PI;
//          float baseAngle = rand() * TWO_PI;
            float2 spiralDir = float2(cos(baseAngle), sin(baseAngle));
//          float2 spiralDir = float2(cos(baseAngle), sin(baseAngle));
            float radialJitter = rand();
//          float radialJitter = rand();

            int combLightIdx = -1;
//          int combLightIdx = -1;
            uint combPackedNormal = 0u;
//          uint combPackedNormal = 0u;
            float3 combLightNormal = float3(0.0, 1.0, 0.0);
//          float3 combLightNormal = float3(0.0, 1.0, 0.0);
            float combTargetPdf = 0.0;
//          float combTargetPdf = 0.0;
            float combWeightSum = 0.0;
//          float combWeightSum = 0.0;
            float canonicalMisWeight = 0.0;
//          float canonicalMisWeight = 0.0;
            float totalNeighborConfidence = 0.0;
//          float totalNeighborConfidence = 0.0;

            for (int tap = 0; tap < TOTAL_REUSE_TAPS; tap++) {
//          for (int tap = 0; tap < TOTAL_REUSE_TAPS; tap++) {
                int nx = 0;
//              int nx = 0;
                int ny = 0;
//              int ny = 0;
                bool coordValid = false;
//              bool coordValid = false;
                if (tap == 0) {
//              if (tap == 0) {
                    nx = prevPixelCoord.x;
//                  nx = prevPixelCoord.x;
                    ny = prevPixelCoord.y;
//                  ny = prevPixelCoord.y;
                    coordValid = hasValidReproj && (nx >= 0) && (nx < uResolution.x) && (ny >= 0) && (ny < uResolution.y);
//                  coordValid = hasValidReproj && (nx >= 0) && (nx < uResolution.x) && (ny >= 0) && (ny < uResolution.y);
                } else {
//              } else {
                    float radius = maxRadius * sqrt((float(tap - 1) + radialJitter) * INV_SPATIAL_SPIRAL_TAPS);
//                  float radius = maxRadius * sqrt((float(tap - 1) + radialJitter) * INV_SPATIAL_SPIRAL_TAPS);
                    // prevScreenPos already sits in pixel-centre coordinates (x + 0.5, y + 0.5), so floor maps directly
//                  // prevScreenPos already sits in pixel-centre coordinates (x + 0.5, y + 0.5), so floor maps directly
                    // to the containing pixel without the +0.5 texel bias that round() would introduce. Bounds-check
//                  // to the containing pixel without the +0.5 texel bias that round() would introduce. Bounds-check
                    // instead of clamping so off-screen / border reprojections never duplicate border reservoirs.
//                  // instead of clamping so off-screen / border reprojections never duplicate border reservoirs.
                    nx = int(floor(prevScreenPos.x + radius * spiralDir.x));
//                  nx = int(floor(prevScreenPos.x + radius * spiralDir.x));
                    ny = int(floor(prevScreenPos.y + radius * spiralDir.y));
//                  ny = int(floor(prevScreenPos.y + radius * spiralDir.y));
                    spiralDir = float2(spiralDir.x * GOLDEN_COS - spiralDir.y * GOLDEN_SIN, spiralDir.x * GOLDEN_SIN + spiralDir.y * GOLDEN_COS);
//                  spiralDir = float2(spiralDir.x * GOLDEN_COS - spiralDir.y * GOLDEN_SIN, spiralDir.x * GOLDEN_SIN + spiralDir.y * GOLDEN_COS);
                    coordValid = hasValidReproj && (nx >= 0) && (nx < uResolution.x) && (ny >= 0) && (ny < uResolution.y);
//                  coordValid = hasValidReproj && (nx >= 0) && (nx < uResolution.x) && (ny >= 0) && (ny < uResolution.y);
                }
//              }

                float tapShare = (tap == 0) ? TEMPORAL_PAIR_SHARE : SPATIAL_PAIR_SHARE;
//              float tapShare = (tap == 0) ? TEMPORAL_PAIR_SHARE : SPATIAL_PAIR_SHARE;
                float tapInvShare = (tap == 0) ? TEMPORAL_PAIR_INV_SHARE : SPATIAL_PAIR_INV_SHARE;
//              float tapInvShare = (tap == 0) ? TEMPORAL_PAIR_INV_SHARE : SPATIAL_PAIR_INV_SHARE;
                bool tapAccepted = false;
//              bool tapAccepted = false;
                if (coordValid) {
//              if (coordValid) {
                    uint neighborIndex = uint(ny * uResolution.x + nx);
//                  uint neighborIndex = uint(ny * uResolution.x + nx);
                    bool isDuplicateTap = (neighborIndex == usedTap0) || (neighborIndex == usedTap1) || (neighborIndex == usedTap2);
//                  bool isDuplicateTap = (neighborIndex == usedTap0) || (neighborIndex == usedTap1) || (neighborIndex == usedTap2);
                    if (!isDuplicateTap) {
//                  if (!isDuplicateTap) {
                        if (tap == 0) usedTap0 = neighborIndex;
//                      if (tap == 0) usedTap0 = neighborIndex;
                        else if (tap == 1) usedTap1 = neighborIndex;
//                      else if (tap == 1) usedTap1 = neighborIndex;
                        else if (tap == 2) usedTap2 = neighborIndex;
//                      else if (tap == 2) usedTap2 = neighborIndex;
                        Reservoir nRes = previousReservoirs[neighborIndex];
//                      Reservoir nRes = previousReservoirs[neighborIndex];
                        float nCount = unpackReservoirSampleCount(nRes.light_and_count);
//                      float nCount = unpackReservoirSampleCount(nRes.light_and_count);
                        if (nCount > 0.0 && nRes.surface_depth > 0.0) {
//                      if (nCount > 0.0 && nRes.surface_depth > 0.0) {
                            float depthDiff = abs(nRes.surface_depth - prevHitDistance) / max(prevHitDistance, 1.0e-4);
//                          float depthDiff = abs(nRes.surface_depth - prevHitDistance) / max(prevHitDistance, 1.0e-4);
                            float nRoughness = unpackReservoirRoughness(nRes.light_and_count);
//                          float nRoughness = unpackReservoirRoughness(nRes.light_and_count);
                            float nMetallic = unpackReservoirMetallic(nRes.light_and_count);
//                          float nMetallic = unpackReservoirMetallic(nRes.light_and_count);
                            if (depthDiff < 0.1 && abs(nRoughness - quantizedRoughness) < 0.25 && abs(nMetallic - quantizedMetallic) < 0.25) {
//                          if (depthDiff < 0.1 && abs(nRoughness - quantizedRoughness) < 0.25 && abs(nMetallic - quantizedMetallic) < 0.25) {
                                float3 nGeoNormal = unpackOctSnorm16x2(nRes.packed_geo_normal);
//                              float3 nGeoNormal = unpackOctSnorm16x2(nRes.packed_geo_normal);
                                float3 nShadingNormal = unpackOctSnorm16x2(nRes.packed_shading_normal);
//                              float3 nShadingNormal = unpackOctSnorm16x2(nRes.packed_shading_normal);
                                if (dot(nGeoNormal, quantizedGeoNormal) > 0.9 && dot(nShadingNormal, quantizedShadingNormal) > minShadingDot) {
//                              if (dot(nGeoNormal, quantizedGeoNormal) > 0.9 && dot(nShadingNormal, quantizedShadingNormal) > minShadingDot) {
                                    tapAccepted = true;
//                                  tapAccepted = true;
                                    float capM = (tap == 0) ? RESTIR_M_CAP : RESTIR_SPATIAL_NEIGHBOR_M_CAP;
//                                  float capM = (tap == 0) ? RESTIR_M_CAP : RESTIR_SPATIAL_NEIGHBOR_M_CAP;
                                    float ci = min(nCount, capM);
//                                  float ci = min(nCount, capM);
                                    totalNeighborConfidence += ci;
//                                  totalNeighborConfidence += ci;

                                    if (canonHasValidSample) {
//                                  if (canonHasValidSample) {
                                        float pNeighborAtCanon = 0.0;
//                                      float pNeighborAtCanon = 0.0;
                                        if (canonExistsInPrevLights) {
//                                      if (canonExistsInPrevLights) {
                                            float3 nRayVec = uPreviousRayBase + uPreviousPixelDeltaU * float(nx) + uPreviousPixelDeltaV * float(ny);
//                                          float3 nRayVec = uPreviousRayBase + uPreviousPixelDeltaU * float(nx) + uPreviousPixelDeltaV * float(ny);
                                            float3 nRayDir = nRayVec * rsqrt(max(dot(nRayVec, nRayVec), 1.0e-12));
//                                          float3 nRayDir = nRayVec * rsqrt(max(dot(nRayVec, nRayVec), 1.0e-12));
                                            float3 nHitPoint = uPreviousCameraPosition + nRayDir * nRes.surface_depth;
//                                          float3 nHitPoint = uPreviousCameraPosition + nRayDir * nRes.surface_depth;
                                            float3 nToCanonLight = prevCanonSampledLightPoint - nHitPoint;
//                                          float3 nToCanonLight = prevCanonSampledLightPoint - nHitPoint;
                                            if (dot(nToCanonLight, nGeoNormal) > -1.0e-5 && dot(nToCanonLight, nShadingNormal) > -1.0e-5 && dot(canonLightNormal, -nToCanonLight) > 0.0) {
//                                          if (dot(nToCanonLight, nGeoNormal) > -1.0e-5 && dot(nToCanonLight, nShadingNormal) > -1.0e-5 && dot(canonLightNormal, -nToCanonLight) > 0.0) {
                                                float3 nAlbedo = unpackAlbedoR11G11B10(nRes.packed_albedo);
//                                              float3 nAlbedo = unpackAlbedoR11G11B10(nRes.packed_albedo);
                                                ReSTIRSurface neighborSurface = buildReSTIRSurface(nHitPoint, nShadingNormal, nGeoNormal, -nRayDir, nAlbedo, nRoughness, nMetallic);
//                                              ReSTIRSurface neighborSurface = buildReSTIRSurface(nHitPoint, nShadingNormal, nGeoNormal, -nRayDir, nAlbedo, nRoughness, nMetallic);
                                                pNeighborAtCanon = evaluateReSTIRSurfaceTargetPdfForLight(neighborSurface, uPreviousPointLights[canonLightIdx], canonLightNormal);
//                                              pNeighborAtCanon = evaluateReSTIRSurfaceTargetPdfForLight(neighborSurface, uPreviousPointLights[canonLightIdx], canonLightNormal);
                                            }
//                                          }
                                        }
//                                      }
                                        float denomCanon = canonConfidence * canonTargetPdf + (tapInvShare * ci) * pNeighborAtCanon;
//                                      float denomCanon = canonConfidence * canonTargetPdf + (tapInvShare * ci) * pNeighborAtCanon;
                                        if (denomCanon > 0.0) {
//                                      if (denomCanon > 0.0) {
                                            canonicalMisWeight += tapShare * ((canonConfidence * canonTargetPdf) / denomCanon);
//                                          canonicalMisWeight += tapShare * ((canonConfidence * canonTargetPdf) / denomCanon);
                                        }
//                                      }
                                    }
//                                  }

                                    int neighborLightIdx = unpackReservoirLightIndex(nRes.light_and_count);
//                                  int neighborLightIdx = unpackReservoirLightIndex(nRes.light_and_count);
                                    if (neighborLightIdx >= 0 && nRes.contribution_weight > 0.0 && nRes.target_pdf > 0.0) {
//                                  if (neighborLightIdx >= 0 && nRes.contribution_weight > 0.0 && nRes.target_pdf > 0.0) {
                                        float3 neighborLightNormal = unpackOctSnorm16x2(nRes.packed_light_normal);
//                                      float3 neighborLightNormal = unpackOctSnorm16x2(nRes.packed_light_normal);
                                        float pCanonAtNeighbor = evaluateReSTIRSurfaceTargetPdf(canonSurface, neighborLightIdx, neighborLightNormal);
//                                      float pCanonAtNeighbor = evaluateReSTIRSurfaceTargetPdf(canonSurface, neighborLightIdx, neighborLightNormal);
                                        if (pCanonAtNeighbor > 0.0) {
//                                      if (pCanonAtNeighbor > 0.0) {
                                            float pNeighborOwn = nRes.target_pdf;
//                                          float pNeighborOwn = nRes.target_pdf;
                                            float denomNeighbor = canonConfidence * pCanonAtNeighbor + (tapInvShare * ci) * pNeighborOwn;
//                                          float denomNeighbor = canonConfidence * pCanonAtNeighbor + (tapInvShare * ci) * pNeighborOwn;
                                            float misWeightNeighbor = (denomNeighbor > 0.0) ? ((ci * pNeighborOwn) / denomNeighbor) : 0.0;
//                                          float misWeightNeighbor = (denomNeighbor > 0.0) ? ((ci * pNeighborOwn) / denomNeighbor) : 0.0;
                                            float streamWeightN = misWeightNeighbor * pCanonAtNeighbor * nRes.contribution_weight;
//                                          float streamWeightN = misWeightNeighbor * pCanonAtNeighbor * nRes.contribution_weight;
                                            streamReservoirCandidate(combLightIdx, combPackedNormal, combLightNormal, combTargetPdf, combWeightSum, neighborLightIdx, nRes.packed_light_normal, neighborLightNormal, pCanonAtNeighbor, streamWeightN);
//                                          streamReservoirCandidate(combLightIdx, combPackedNormal, combLightNormal, combTargetPdf, combWeightSum, neighborLightIdx, nRes.packed_light_normal, neighborLightNormal, pCanonAtNeighbor, streamWeightN);
                                        }
//                                      }
                                    }
//                                  }
                                }
//                              }
                            }
//                          }
                        }
//                      }
                    }
//                  }
                }
//              }
                if (!tapAccepted) {
//              if (!tapAccepted) {
                    canonicalMisWeight += tapShare;
//                  canonicalMisWeight += tapShare;
                }
//              }
            }
//          }

            if (totalNeighborConfidence > 0.0) {
//          if (totalNeighborConfidence > 0.0) {
                if (canonHasValidSample) {
//              if (canonHasValidSample) {
                    float streamWeightCanon = canonicalMisWeight * canonWeightSum;
//                  float streamWeightCanon = canonicalMisWeight * canonWeightSum;
                    streamReservoirCandidate(combLightIdx, combPackedNormal, combLightNormal, combTargetPdf, combWeightSum, canonLightIdx, canonPackedNormal, canonLightNormal, canonTargetPdf, streamWeightCanon);
//                  streamReservoirCandidate(combLightIdx, combPackedNormal, combLightNormal, combTargetPdf, combWeightSum, canonLightIdx, canonPackedNormal, canonLightNormal, canonTargetPdf, streamWeightCanon);
                }
//              }
                canonLightIdx = combLightIdx;
//              canonLightIdx = combLightIdx;
                canonPackedNormal = combPackedNormal;
//              canonPackedNormal = combPackedNormal;
                canonLightNormal = combLightNormal;
//              canonLightNormal = combLightNormal;
                canonTargetPdf = combTargetPdf;
//              canonTargetPdf = combTargetPdf;
                canonConfidence = min(canonConfidence + totalNeighborConfidence, RESTIR_M_CAP);
//              canonConfidence = min(canonConfidence + totalNeighborConfidence, RESTIR_M_CAP);
                canonContributionWeight = (combTargetPdf > 0.0) ? (combWeightSum / combTargetPdf) : 0.0;
//              canonContributionWeight = (combTargetPdf > 0.0) ? (combWeightSum / combTargetPdf) : 0.0;
            }
//          }
        }
//      }

        if (isnan(canonContributionWeight) || isinf(canonContributionWeight) || isnan(canonTargetPdf) || isinf(canonTargetPdf)) {
//      if (isnan(canonContributionWeight) || isinf(canonContributionWeight) || isnan(canonTargetPdf) || isinf(canonTargetPdf)) {
            canonLightIdx = -1;
//          canonLightIdx = -1;
            canonPackedNormal = 0u;
//          canonPackedNormal = 0u;
            canonTargetPdf = 0.0;
//          canonTargetPdf = 0.0;
            canonContributionWeight = 0.0;
//          canonContributionWeight = 0.0;
            canonConfidence = 0.0;
//          canonConfidence = 0.0;
        }
//      }

        Reservoir outRes;
//      Reservoir outRes;
        outRes.light_and_count = packReservoirHeader(canonLightIdx, canonConfidence, quantizedRoughness, quantizedMetallic);
//      outRes.light_and_count = packReservoirHeader(canonLightIdx, canonConfidence, quantizedRoughness, quantizedMetallic);
        outRes.packed_light_normal = canonPackedNormal;
//      outRes.packed_light_normal = canonPackedNormal;
        outRes.contribution_weight = canonContributionWeight;
//      outRes.contribution_weight = canonContributionWeight;
        outRes.target_pdf = canonTargetPdf;
//      outRes.target_pdf = canonTargetPdf;
        outRes.surface_depth = hitDistance;
//      outRes.surface_depth = hitDistance;
        outRes.packed_shading_normal = packedShadingNormal;
//      outRes.packed_shading_normal = packedShadingNormal;
        outRes.packed_geo_normal = packedGeoNormal;
//      outRes.packed_geo_normal = packedGeoNormal;
        outRes.packed_albedo = packedAlbedo;
//      outRes.packed_albedo = packedAlbedo;
        currentReservoirs[pixelIndex] = outRes;
//      currentReservoirs[pixelIndex] = outRes;
    }
//  }
