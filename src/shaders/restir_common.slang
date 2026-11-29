    // ============================================================================
//  // ============================================================================
    // Shared Spatiotemporal ReSTIR Direct Illumination (ST-ReSTIR DI) module.
//  // Shared Spatiotemporal ReSTIR Direct Illumination (ST-ReSTIR DI) module.
    //
//  //
    // Defines the compact 32-byte Reservoir layout (8 x 32-bit fields, down from 80 bytes),
//  // Defines the compact 32-byte Reservoir layout (8 x 32-bit fields, down from 80 bytes),
    // octahedral snorm16x2 normal encoding, R11G11B10 linear albedo encoding, PointLight
//  // octahedral snorm16x2 normal encoding, R11G11B10 linear albedo encoding, PointLight
    // uniform bindings, and the precomputed-view ReSTIRSurface integrand evaluator shared
//  // uniform bindings, and the precomputed-view ReSTIRSurface integrand evaluator shared
    // between restir_di_cs.slang and hybrid_shading_cs.slang.
//  // between restir_di_cs.slang and hybrid_shading_cs.slang.
    // ============================================================================
//  // ============================================================================
    module restir_common;
//  module restir_common;

    import math_constants;
//  import math_constants;
    import principled_bsdf;
//  import principled_bsdf;

    public static const float RESTIR_M_CAP = 20.0;
//  public static const float RESTIR_M_CAP = 20.0;
    public static const float RESTIR_SPATIAL_NEIGHBOR_M_CAP = 10.0;
//  public static const float RESTIR_SPATIAL_NEIGHBOR_M_CAP = 10.0;
    public static const float RESTIR_NEE_PDF_EPSILON = 0.0001;
//  public static const float RESTIR_NEE_PDF_EPSILON = 0.0001;

    public struct PointLight {
//  public struct PointLight {
        public float3 position; // light center in world space
//      public float3 position; // light center in world space
        public float radius; // sphere-light radius; the facing hemisphere area 2*PI*r*r drives the NEE solid-angle PDF
//      public float radius; // sphere-light radius; the facing hemisphere area 2*PI*r*r drives the NEE solid-angle PDF
        public float3 color; // emitted radiance (RGB), already scaled by the light's intensity
//      public float3 color; // emitted radiance (RGB), already scaled by the light's intensity
        public float cdf; // cumulative selection probability used to stochastically pick this light from the list
//      public float cdf; // cumulative selection probability used to stochastically pick this light from the list
        public float pdf; // probability of selecting this light, dividing out to keep the NEE estimator unbiased
//      public float pdf; // probability of selecting this light, dividing out to keep the NEE estimator unbiased
        public float padding; // explicit padding to satisfy std430 alignment after the vec3 + scalars
//      public float padding; // explicit padding to satisfy std430 alignment after the vec3 + scalars
    };
//  };

    public uniform int uPointLightCount;
//  public uniform int uPointLightCount;
    public uniform PointLight uPointLights[10];
//  public uniform PointLight uPointLights[10];

    // Compact 32-byte Reservoir (8 scalar 32-bit words; zero-initialized memory is a valid empty reservoir).
//  // Compact 32-byte Reservoir (8 scalar 32-bit words; zero-initialized memory is a valid empty reservoir).
    public struct Reservoir {
//  public struct Reservoir {
        public uint light_and_count;        // bits 0..7: lightIndex+1 (0=empty), bits 8..15: M*8, bits 16..23: roughness, bits 24..31: metallic
//      public uint light_and_count;        // bits 0..7: lightIndex+1 (0=empty), bits 8..15: M*8, bits 16..23: roughness, bits 24..31: metallic
        public uint packed_light_normal;    // octahedral snorm16x2 unit normal on sphere light
//      public uint packed_light_normal;    // octahedral snorm16x2 unit normal on sphere light
        public float contribution_weight;   // fp32 unbiased RIS weight W
//      public float contribution_weight;   // fp32 unbiased RIS weight W
        public float target_pdf;            // fp32 cached scalar target PDF at canonical pixel
//      public float target_pdf;            // fp32 cached scalar target PDF at canonical pixel
        public float surface_depth;         // fp32 primary ray hit distance from camera (0.0 = invalid/non-ReSTIR pixel)
//      public float surface_depth;         // fp32 primary ray hit distance from camera (0.0 = invalid/non-ReSTIR pixel)
        public uint packed_shading_normal;  // octahedral snorm16x2 world shading normal
//      public uint packed_shading_normal;  // octahedral snorm16x2 world shading normal
        public uint packed_geo_normal;      // octahedral snorm16x2 world geometric normal
//      public uint packed_geo_normal;      // octahedral snorm16x2 world geometric normal
        public uint packed_albedo;          // R11G11B10 unorm linear base color
//      public uint packed_albedo;          // R11G11B10 unorm linear base color
    };
//  };

    public Reservoir makeEmptyReservoir() {
//  public Reservoir makeEmptyReservoir() {
        Reservoir emptyRes;
//      Reservoir emptyRes;
        emptyRes.light_and_count = 0u;
//      emptyRes.light_and_count = 0u;
        emptyRes.packed_light_normal = 0u;
//      emptyRes.packed_light_normal = 0u;
        emptyRes.contribution_weight = 0.0;
//      emptyRes.contribution_weight = 0.0;
        emptyRes.target_pdf = 0.0;
//      emptyRes.target_pdf = 0.0;
        emptyRes.surface_depth = 0.0;
//      emptyRes.surface_depth = 0.0;
        emptyRes.packed_shading_normal = 0u;
//      emptyRes.packed_shading_normal = 0u;
        emptyRes.packed_geo_normal = 0u;
//      emptyRes.packed_geo_normal = 0u;
        emptyRes.packed_albedo = 0u;
//      emptyRes.packed_albedo = 0u;
        return emptyRes;
//      return emptyRes;
    }
//  }

    public uint packReservoirHeader(int lightIndex, float sampleCount, float roughness, float metallic) {
//  public uint packReservoirHeader(int lightIndex, float sampleCount, float roughness, float metallic) {
        uint encodedLight = (lightIndex >= 0 && lightIndex < 254) ? uint(lightIndex + 1) : 0u;
//      uint encodedLight = (lightIndex >= 0 && lightIndex < 254) ? uint(lightIndex + 1) : 0u;
        uint encodedM = uint(clamp(sampleCount, 0.0, 31.875) * 8.0 + 0.5) & 255u;
//      uint encodedM = uint(clamp(sampleCount, 0.0, 31.875) * 8.0 + 0.5) & 255u;
        uint encodedRough = uint(clamp(roughness, 0.0, 1.0) * 255.0 + 0.5) & 255u;
//      uint encodedRough = uint(clamp(roughness, 0.0, 1.0) * 255.0 + 0.5) & 255u;
        uint encodedMetal = uint(clamp(metallic, 0.0, 1.0) * 255.0 + 0.5) & 255u;
//      uint encodedMetal = uint(clamp(metallic, 0.0, 1.0) * 255.0 + 0.5) & 255u;
        return encodedLight | (encodedM << 8u) | (encodedRough << 16u) | (encodedMetal << 24u);
//      return encodedLight | (encodedM << 8u) | (encodedRough << 16u) | (encodedMetal << 24u);
    }
//  }

    public int unpackReservoirLightIndex(uint header) {
//  public int unpackReservoirLightIndex(uint header) {
        uint encodedLight = header & 255u;
//      uint encodedLight = header & 255u;
        return (encodedLight > 0u) ? (int(encodedLight) - 1) : -1;
//      return (encodedLight > 0u) ? (int(encodedLight) - 1) : -1;
    }
//  }

    public float unpackReservoirSampleCount(uint header) {
//  public float unpackReservoirSampleCount(uint header) {
        return float((header >> 8u) & 255u) * 0.125;
//      return float((header >> 8u) & 255u) * 0.125;
    }
//  }

    public float unpackReservoirRoughness(uint header) {
//  public float unpackReservoirRoughness(uint header) {
        return max(MIN_ROUGHNESS, float((header >> 16u) & 255u) * (1.0 / 255.0));
//      return max(MIN_ROUGHNESS, float((header >> 16u) & 255u) * (1.0 / 255.0));
    }
//  }

    public float unpackReservoirMetallic(uint header) {
//  public float unpackReservoirMetallic(uint header) {
        return float((header >> 24u) & 255u) * (1.0 / 255.0);
//      return float((header >> 24u) & 255u) * (1.0 / 255.0);
    }
//  }

    public uint packOctSnorm16x2(float3 dir) {
//  public uint packOctSnorm16x2(float3 dir) {
        float l1Norm = abs(dir.x) + abs(dir.y) + abs(dir.z);
//      float l1Norm = abs(dir.x) + abs(dir.y) + abs(dir.z);
        float2 oct = (l1Norm > 1.0e-8) ? (dir.xy * (1.0 / l1Norm)) : float2(0.0, 0.0);
//      float2 oct = (l1Norm > 1.0e-8) ? (dir.xy * (1.0 / l1Norm)) : float2(0.0, 0.0);
        if (dir.z < 0.0) {
//      if (dir.z < 0.0) {
            float2 signNotZero = float2((oct.x >= 0.0) ? 1.0 : -1.0, (oct.y >= 0.0) ? 1.0 : -1.0);
//          float2 signNotZero = float2((oct.x >= 0.0) ? 1.0 : -1.0, (oct.y >= 0.0) ? 1.0 : -1.0);
            oct = (1.0 - abs(oct.yx)) * signNotZero;
//          oct = (1.0 - abs(oct.yx)) * signNotZero;
        }
//      }
        int ix = int(round(clamp(oct.x, -1.0, 1.0) * 32767.0));
//      int ix = int(round(clamp(oct.x, -1.0, 1.0) * 32767.0));
        int iy = int(round(clamp(oct.y, -1.0, 1.0) * 32767.0));
//      int iy = int(round(clamp(oct.y, -1.0, 1.0) * 32767.0));
        uint ux = uint(ix) & 0xFFFFu;
//      uint ux = uint(ix) & 0xFFFFu;
        uint uy = uint(iy) & 0xFFFFu;
//      uint uy = uint(iy) & 0xFFFFu;
        return ux | (uy << 16u);
//      return ux | (uy << 16u);
    }
//  }

    public float3 unpackOctSnorm16x2(uint packed) {
//  public float3 unpackOctSnorm16x2(uint packed) {
        int sx = int(packed << 16u) >> 16;
//      int sx = int(packed << 16u) >> 16;
        int sy = int(packed) >> 16;
//      int sy = int(packed) >> 16;
        float2 oct = clamp(float2(float(sx), float(sy)) * (1.0 / 32767.0), float2(-1.0), float2(1.0));
//      float2 oct = clamp(float2(float(sx), float(sy)) * (1.0 / 32767.0), float2(-1.0), float2(1.0));
        float3 dir = float3(oct.x, oct.y, 1.0 - abs(oct.x) - abs(oct.y));
//      float3 dir = float3(oct.x, oct.y, 1.0 - abs(oct.x) - abs(oct.y));
        if (dir.z < 0.0) {
//      if (dir.z < 0.0) {
            float2 signNotZero = float2((dir.x >= 0.0) ? 1.0 : -1.0, (dir.y >= 0.0) ? 1.0 : -1.0);
//          float2 signNotZero = float2((dir.x >= 0.0) ? 1.0 : -1.0, (dir.y >= 0.0) ? 1.0 : -1.0);
            dir.xy = (1.0 - abs(dir.yx)) * signNotZero;
//          dir.xy = (1.0 - abs(dir.yx)) * signNotZero;
        }
//      }
        float lenSq = dot(dir, dir);
//      float lenSq = dot(dir, dir);
        return (lenSq > 1.0e-12) ? (dir * rsqrt(lenSq)) : float3(0.0, 1.0, 0.0);
//      return (lenSq > 1.0e-12) ? (dir * rsqrt(lenSq)) : float3(0.0, 1.0, 0.0);
    }
//  }

    public uint packAlbedoR11G11B10(float3 albedo) {
//  public uint packAlbedoR11G11B10(float3 albedo) {
        float3 clamped = clamp(albedo, float3(0.0), float3(1.0));
//      float3 clamped = clamp(albedo, float3(0.0), float3(1.0));
        uint r = (clamped.r > 0.0) ? max(1u, uint(clamped.r * 2047.0 + 0.5)) : 0u;
//      uint r = (clamped.r > 0.0) ? max(1u, uint(clamped.r * 2047.0 + 0.5)) : 0u;
        uint g = (clamped.g > 0.0) ? max(1u, uint(clamped.g * 2047.0 + 0.5)) : 0u;
//      uint g = (clamped.g > 0.0) ? max(1u, uint(clamped.g * 2047.0 + 0.5)) : 0u;
        uint b = (clamped.b > 0.0) ? max(1u, uint(clamped.b * 1023.0 + 0.5)) : 0u;
//      uint b = (clamped.b > 0.0) ? max(1u, uint(clamped.b * 1023.0 + 0.5)) : 0u;
        return (r & 2047u) | ((g & 2047u) << 11u) | ((b & 1023u) << 22u);
//      return (r & 2047u) | ((g & 2047u) << 11u) | ((b & 1023u) << 22u);
    }
//  }

    public float3 unpackAlbedoR11G11B10(uint packedAlbedo) {
//  public float3 unpackAlbedoR11G11B10(uint packedAlbedo) {
        float r = float(packedAlbedo & 2047u) * (1.0 / 2047.0);
//      float r = float(packedAlbedo & 2047u) * (1.0 / 2047.0);
        float g = float((packedAlbedo >> 11u) & 2047u) * (1.0 / 2047.0);
//      float g = float((packedAlbedo >> 11u) & 2047u) * (1.0 / 2047.0);
        float b = float((packedAlbedo >> 22u) & 1023u) * (1.0 / 1023.0);
//      float b = float((packedAlbedo >> 22u) & 1023u) * (1.0 / 1023.0);
        return float3(r, g, b);
//      return float3(r, g, b);
    }
//  }

    public float restirLuminance(float3 color) {
//  public float restirLuminance(float3 color) {
        return dot(color, float3(0.2126, 0.7152, 0.0722));
//      return dot(color, float3(0.2126, 0.7152, 0.0722));
    }
//  }

    // Precomputed view-dependent BSDF quantities for a surface vertex, avoiding redundant per-candidate work.
//  // Precomputed view-dependent BSDF quantities for a surface vertex, avoiding redundant per-candidate work.
    public struct ReSTIRSurface {
//  public struct ReSTIRSurface {
        public float3 hitPoint;
//      public float3 hitPoint;
        public float3 shadingNormal;
//      public float3 shadingNormal;
        public float3 geoNormal;
//      public float3 geoNormal;
        public float3 viewDirection;
//      public float3 viewDirection;
        public float3 albedoOverPi;
//      public float3 albedoOverPi;
        public float3 f0;
//      public float3 f0;
        public float roughness;
//      public float roughness;
        public float metallic;
//      public float metallic;
        public float normalDotView;
//      public float normalDotView;
        public float oneMinusNormalDotViewPow5;
//      public float oneMinusNormalDotViewPow5;
        public float ggxAlphaSquared;
//      public float ggxAlphaSquared;
        public float smithGeometryK;
//      public float smithGeometryK;
        public float geometryViewTerm;
//      public float geometryViewTerm;
        public float specularSelectionProbability;
//      public float specularSelectionProbability;
    };
//  };

    public ReSTIRSurface buildReSTIRSurface(float3 hitPoint, float3 shadingNormal, float3 geoNormal, float3 viewDirection, float3 albedo, float roughness, float metallic) {
//  public ReSTIRSurface buildReSTIRSurface(float3 hitPoint, float3 shadingNormal, float3 geoNormal, float3 viewDirection, float3 albedo, float roughness, float metallic) {
        ReSTIRSurface surf;
//      ReSTIRSurface surf;
        surf.hitPoint = hitPoint;
//      surf.hitPoint = hitPoint;
        surf.shadingNormal = shadingNormal;
//      surf.shadingNormal = shadingNormal;
        surf.geoNormal = geoNormal;
//      surf.geoNormal = geoNormal;
        surf.viewDirection = viewDirection;
//      surf.viewDirection = viewDirection;
        surf.albedoOverPi = albedo * (1.0 / PI);
//      surf.albedoOverPi = albedo * (1.0 / PI);
        surf.f0 = lerp(float3(F0_DEFAULT), albedo, metallic);
//      surf.f0 = lerp(float3(F0_DEFAULT), albedo, metallic);
        surf.roughness = roughness;
//      surf.roughness = roughness;
        surf.metallic = metallic;
//      surf.metallic = metallic;
        float ndv = max(dot(shadingNormal, viewDirection), 0.0);
//      float ndv = max(dot(shadingNormal, viewDirection), 0.0);
        surf.normalDotView = ndv;
//      surf.normalDotView = ndv;
        float oneMinusNdv = 1.0 - ndv;
//      float oneMinusNdv = 1.0 - ndv;
        float oneMinusNdv2 = oneMinusNdv * oneMinusNdv;
//      float oneMinusNdv2 = oneMinusNdv * oneMinusNdv;
        surf.oneMinusNormalDotViewPow5 = oneMinusNdv2 * oneMinusNdv2 * oneMinusNdv;
//      surf.oneMinusNormalDotViewPow5 = oneMinusNdv2 * oneMinusNdv2 * oneMinusNdv;
        float ggxAlpha = roughness * roughness;
//      float ggxAlpha = roughness * roughness;
        surf.ggxAlphaSquared = ggxAlpha * ggxAlpha;
//      surf.ggxAlphaSquared = ggxAlpha * ggxAlpha;
        surf.smithGeometryK = ggxAlpha * 0.5;
//      surf.smithGeometryK = ggxAlpha * 0.5;
        surf.geometryViewTerm = ndv * (1.0 - surf.smithGeometryK) + surf.smithGeometryK;
//      surf.geometryViewTerm = ndv * (1.0 - surf.smithGeometryK) + surf.smithGeometryK;
        float3 lobeFresnel = schlickFresnel(ndv, surf.f0);
//      float3 lobeFresnel = schlickFresnel(ndv, surf.f0);
        float avgFresnel = (lobeFresnel.r + lobeFresnel.g + lobeFresnel.b) * (1.0 / 3.0);
//      float avgFresnel = (lobeFresnel.r + lobeFresnel.g + lobeFresnel.b) * (1.0 / 3.0);
        surf.specularSelectionProbability = max(lerp(avgFresnel, 1.0, metallic), 0.15);
//      surf.specularSelectionProbability = max(lerp(avgFresnel, 1.0, metallic), 0.15);
        return surf;
//      return surf;
    }
//  }

    public ReSTIRSurface reconstructSurfaceFromReservoir(Reservoir res, int px, int py, float3 cameraPos, float3 rayBase, float3 pixelDeltaU, float3 pixelDeltaV) {
//  public ReSTIRSurface reconstructSurfaceFromReservoir(Reservoir res, int px, int py, float3 cameraPos, float3 rayBase, float3 pixelDeltaU, float3 pixelDeltaV) {
        float3 rayVec = rayBase + pixelDeltaU * float(px) + pixelDeltaV * float(py);
//      float3 rayVec = rayBase + pixelDeltaU * float(px) + pixelDeltaV * float(py);
        float3 rayDir = rayVec * rsqrt(max(dot(rayVec, rayVec), 1.0e-12));
//      float3 rayDir = rayVec * rsqrt(max(dot(rayVec, rayVec), 1.0e-12));
        float3 hitPoint = cameraPos + rayDir * res.surface_depth;
//      float3 hitPoint = cameraPos + rayDir * res.surface_depth;
        float3 viewDir = -rayDir;
//      float3 viewDir = -rayDir;
        float3 shadingNormal = unpackOctSnorm16x2(res.packed_shading_normal);
//      float3 shadingNormal = unpackOctSnorm16x2(res.packed_shading_normal);
        float3 geoNormal = unpackOctSnorm16x2(res.packed_geo_normal);
//      float3 geoNormal = unpackOctSnorm16x2(res.packed_geo_normal);
        float3 albedo = unpackAlbedoR11G11B10(res.packed_albedo);
//      float3 albedo = unpackAlbedoR11G11B10(res.packed_albedo);
        float roughness = unpackReservoirRoughness(res.light_and_count);
//      float roughness = unpackReservoirRoughness(res.light_and_count);
        float metallic = unpackReservoirMetallic(res.light_and_count);
//      float metallic = unpackReservoirMetallic(res.light_and_count);
        return buildReSTIRSurface(hitPoint, shadingNormal, geoNormal, viewDir, albedo, roughness, metallic);
//      return buildReSTIRSurface(hitPoint, shadingNormal, geoNormal, viewDir, albedo, roughness, metallic);
    }
//  }

    public float3 evaluateReSTIRSurfaceIntegrandForLight(ReSTIRSurface surf, PointLight light, float3 lightSampleNormal, out float3 outLightDirection, out float outActualDistance) {
//  public float3 evaluateReSTIRSurfaceIntegrandForLight(ReSTIRSurface surf, PointLight light, float3 lightSampleNormal, out float3 outLightDirection, out float outActualDistance) {
        outLightDirection = float3(0.0, 1.0, 0.0);
//      outLightDirection = float3(0.0, 1.0, 0.0);
        outActualDistance = 0.0;
//      outActualDistance = 0.0;
        if (surf.normalDotView <= 0.0) return float3(0.0);
//      if (surf.normalDotView <= 0.0) return float3(0.0);

        float3 lightPosition = light.position;
//      float3 lightPosition = light.position;
        float lightRadius = light.radius;
//      float lightRadius = light.radius;
        float lightPdf = light.pdf;
//      float lightPdf = light.pdf;
        float3 sampledLightPoint = lightPosition + lightSampleNormal * lightRadius;
//      float3 sampledLightPoint = lightPosition + lightSampleNormal * lightRadius;

        float3 toLight = sampledLightPoint - surf.hitPoint;
//      float3 toLight = sampledLightPoint - surf.hitPoint;
        float squaredDistance = dot(toLight, toLight);
//      float squaredDistance = dot(toLight, toLight);
        if (squaredDistance < 1.0e-8) return float3(0.0);
//      if (squaredDistance < 1.0e-8) return float3(0.0);

        float invActualDistance = rsqrt(squaredDistance);
//      float invActualDistance = rsqrt(squaredDistance);
        float actualDistance = squaredDistance * invActualDistance;
//      float actualDistance = squaredDistance * invActualDistance;
        float3 lightDirection = toLight * invActualDistance;
//      float3 lightDirection = toLight * invActualDistance;
        outLightDirection = lightDirection;
//      outLightDirection = lightDirection;
        outActualDistance = actualDistance;
//      outActualDistance = actualDistance;

        float cosSurfaceAngle = dot(surf.shadingNormal, lightDirection);
//      float cosSurfaceAngle = dot(surf.shadingNormal, lightDirection);
        float cosLightAngle = dot(lightSampleNormal, -lightDirection);
//      float cosLightAngle = dot(lightSampleNormal, -lightDirection);
        if (cosSurfaceAngle <= 0.0 || cosLightAngle <= 0.0 || dot(surf.geoNormal, lightDirection) <= 0.0) {
//      if (cosSurfaceAngle <= 0.0 || cosLightAngle <= 0.0 || dot(surf.geoNormal, lightDirection) <= 0.0) {
            return float3(0.0);
//          return float3(0.0);
        }
//      }

        float clampedDistanceToLight = max(actualDistance, lightRadius + 0.05);
//      float clampedDistanceToLight = max(actualDistance, lightRadius + 0.05);
        float clampedCosLight = max(cosLightAngle, 1.0e-5);
//      float clampedCosLight = max(cosLightAngle, 1.0e-5);
        float lightSurfaceArea = 2.0 * PI * lightRadius * lightRadius;
//      float lightSurfaceArea = 2.0 * PI * lightRadius * lightRadius;
        float pdfLightArea = lightPdf / max(lightSurfaceArea, 1.0e-5);
//      float pdfLightArea = lightPdf / max(lightSurfaceArea, 1.0e-5);
        float lightPdfSolidAngle = (pdfLightArea * clampedDistanceToLight * clampedDistanceToLight) / clampedCosLight;
//      float lightPdfSolidAngle = (pdfLightArea * clampedDistanceToLight * clampedDistanceToLight) / clampedCosLight;

        float3 halfVectorUnnormalized = surf.viewDirection + lightDirection;
//      float3 halfVectorUnnormalized = surf.viewDirection + lightDirection;
        float halfLenSq = dot(halfVectorUnnormalized, halfVectorUnnormalized);
//      float halfLenSq = dot(halfVectorUnnormalized, halfVectorUnnormalized);
        bool hasValidHalfVector = halfLenSq > 1.0e-12;
//      bool hasValidHalfVector = halfLenSq > 1.0e-12;
        float3 halfVector = hasValidHalfVector ? (halfVectorUnnormalized * rsqrt(halfLenSq)) : surf.shadingNormal;
//      float3 halfVector = hasValidHalfVector ? (halfVectorUnnormalized * rsqrt(halfLenSq)) : surf.shadingNormal;

        float halfDotView = hasValidHalfVector ? max(dot(halfVector, surf.viewDirection), 0.0) : 0.0;
//      float halfDotView = hasValidHalfVector ? max(dot(halfVector, surf.viewDirection), 0.0) : 0.0;
        float3 fresnelReflectance = schlickFresnel(halfDotView, surf.f0);
//      float3 fresnelReflectance = schlickFresnel(halfDotView, surf.f0);
        float3 diffuseWeight = (float3(1.0) - fresnelReflectance) * (1.0 - surf.metallic);
//      float3 diffuseWeight = (float3(1.0) - fresnelReflectance) * (1.0 - surf.metallic);

        float fresnelDiffuse90 = 0.5 + 2.0 * surf.roughness * halfDotView * halfDotView;
//      float fresnelDiffuse90 = 0.5 + 2.0 * surf.roughness * halfDotView * halfDotView;
        float oneMinusNdl = 1.0 - cosSurfaceAngle;
//      float oneMinusNdl = 1.0 - cosSurfaceAngle;
        float oneMinusNdl2 = oneMinusNdl * oneMinusNdl;
//      float oneMinusNdl2 = oneMinusNdl * oneMinusNdl;
        float oneMinusNdl5 = oneMinusNdl2 * oneMinusNdl2 * oneMinusNdl;
//      float oneMinusNdl5 = oneMinusNdl2 * oneMinusNdl2 * oneMinusNdl;
        float lightScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNdl5;
//      float lightScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNdl5;
        float viewScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * surf.oneMinusNormalDotViewPow5;
//      float viewScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * surf.oneMinusNormalDotViewPow5;
        float3 diffuseContribution = diffuseWeight * surf.albedoOverPi * lightScatterFactor * viewScatterFactor;
//      float3 diffuseContribution = diffuseWeight * surf.albedoOverPi * lightScatterFactor * viewScatterFactor;

        float normalDotHalf = hasValidHalfVector ? max(dot(surf.shadingNormal, halfVector), 0.0) : 0.0;
//      float normalDotHalf = hasValidHalfVector ? max(dot(surf.shadingNormal, halfVector), 0.0) : 0.0;
        float ndhSquared = normalDotHalf * normalDotHalf;
//      float ndhSquared = normalDotHalf * normalDotHalf;
        float distributionDenominator = max(1.0 - ndhSquared, 0.0) + ndhSquared * surf.ggxAlphaSquared;
//      float distributionDenominator = max(1.0 - ndhSquared, 0.0) + ndhSquared * surf.ggxAlphaSquared;
        float normalDistribution = hasValidHalfVector ? (surf.ggxAlphaSquared / (PI * distributionDenominator * distributionDenominator)) : 0.0;
//      float normalDistribution = hasValidHalfVector ? (surf.ggxAlphaSquared / (PI * distributionDenominator * distributionDenominator)) : 0.0;
        float geometryLightTerm = cosSurfaceAngle * (1.0 - surf.smithGeometryK) + surf.smithGeometryK;
//      float geometryLightTerm = cosSurfaceAngle * (1.0 - surf.smithGeometryK) + surf.smithGeometryK;
        float3 specularContribution = (normalDistribution * fresnelReflectance) / (4.0 * surf.geometryViewTerm * geometryLightTerm + EPSILON_MATH);
//      float3 specularContribution = (normalDistribution * fresnelReflectance) / (4.0 * surf.geometryViewTerm * geometryLightTerm + EPSILON_MATH);

        float diffusePdf = cosSurfaceAngle * (1.0 / PI);
//      float diffusePdf = cosSurfaceAngle * (1.0 / PI);
        float specularPdf = (normalDistribution * normalDotHalf) / (4.0 * halfDotView + EPSILON_DOT);
//      float specularPdf = (normalDistribution * normalDotHalf) / (4.0 * halfDotView + EPSILON_DOT);
        float brdfPdfSolidAngle = lerp(diffusePdf, specularPdf, surf.specularSelectionProbability);
//      float brdfPdfSolidAngle = lerp(diffusePdf, specularPdf, surf.specularSelectionProbability);

        float3 bsdfValue = diffuseContribution + specularContribution;
//      float3 bsdfValue = diffuseContribution + specularContribution;
        // Scale by 1/maxPdf before squaring so extreme PDFs never overflow fp32 into Inf/Inf = NaN.
//      // Scale by 1/maxPdf before squaring so extreme PDFs never overflow fp32 into Inf/Inf = NaN.
        float maxPdf = max(lightPdfSolidAngle, brdfPdfSolidAngle);
//      float maxPdf = max(lightPdfSolidAngle, brdfPdfSolidAngle);
        float misWeightNee = 0.0;
//      float misWeightNee = 0.0;
        if (maxPdf > 0.0) {
//      if (maxPdf > 0.0) {
            float invMaxPdf = 1.0 / maxPdf;
//          float invMaxPdf = 1.0 / maxPdf;
            float scaledLightPdf = lightPdfSolidAngle * invMaxPdf;
//          float scaledLightPdf = lightPdfSolidAngle * invMaxPdf;
            float scaledBrdfPdf = brdfPdfSolidAngle * invMaxPdf;
//          float scaledBrdfPdf = brdfPdfSolidAngle * invMaxPdf;
            float scaledLightPdfSq = scaledLightPdf * scaledLightPdf;
//          float scaledLightPdfSq = scaledLightPdf * scaledLightPdf;
            misWeightNee = scaledLightPdfSq / (scaledLightPdfSq + scaledBrdfPdf * scaledBrdfPdf);
//          misWeightNee = scaledLightPdfSq / (scaledLightPdfSq + scaledBrdfPdf * scaledBrdfPdf);
        }
//      }
        float areaToSolidAngleJacobian = pdfLightArea / max(lightPdfSolidAngle, RESTIR_NEE_PDF_EPSILON);
//      float areaToSolidAngleJacobian = pdfLightArea / max(lightPdfSolidAngle, RESTIR_NEE_PDF_EPSILON);
        return light.color * bsdfValue * cosSurfaceAngle * areaToSolidAngleJacobian * misWeightNee;
//      return light.color * bsdfValue * cosSurfaceAngle * areaToSolidAngleJacobian * misWeightNee;
    }
//  }

    public float3 evaluateReSTIRSurfaceIntegrand(ReSTIRSurface surf, int lightIndex, float3 lightSampleNormal, out float3 outLightDirection, out float outActualDistance) {
//  public float3 evaluateReSTIRSurfaceIntegrand(ReSTIRSurface surf, int lightIndex, float3 lightSampleNormal, out float3 outLightDirection, out float outActualDistance) {
        if (lightIndex < 0 || lightIndex >= uPointLightCount) {
//      if (lightIndex < 0 || lightIndex >= uPointLightCount) {
            outLightDirection = float3(0.0, 1.0, 0.0);
//          outLightDirection = float3(0.0, 1.0, 0.0);
            outActualDistance = 0.0;
//          outActualDistance = 0.0;
            return float3(0.0);
//          return float3(0.0);
        }
//      }
        return evaluateReSTIRSurfaceIntegrandForLight(surf, uPointLights[lightIndex], lightSampleNormal, outLightDirection, outActualDistance);
//      return evaluateReSTIRSurfaceIntegrandForLight(surf, uPointLights[lightIndex], lightSampleNormal, outLightDirection, outActualDistance);
    }
//  }

    public float evaluateReSTIRSurfaceTargetPdfForLight(ReSTIRSurface surf, PointLight light, float3 lightSampleNormal) {
//  public float evaluateReSTIRSurfaceTargetPdfForLight(ReSTIRSurface surf, PointLight light, float3 lightSampleNormal) {
        float3 unusedDir;
//      float3 unusedDir;
        float unusedDist;
//      float unusedDist;
        float3 integrand = evaluateReSTIRSurfaceIntegrandForLight(surf, light, lightSampleNormal, unusedDir, unusedDist);
//      float3 integrand = evaluateReSTIRSurfaceIntegrandForLight(surf, light, lightSampleNormal, unusedDir, unusedDist);
        return restirLuminance(integrand);
//      return restirLuminance(integrand);
    }
//  }

    public float evaluateReSTIRSurfaceTargetPdf(ReSTIRSurface surf, int lightIndex, float3 lightSampleNormal) {
//  public float evaluateReSTIRSurfaceTargetPdf(ReSTIRSurface surf, int lightIndex, float3 lightSampleNormal) {
        float3 unusedDir;
//      float3 unusedDir;
        float unusedDist;
//      float unusedDist;
        float3 integrand = evaluateReSTIRSurfaceIntegrand(surf, lightIndex, lightSampleNormal, unusedDir, unusedDist);
//      float3 integrand = evaluateReSTIRSurfaceIntegrand(surf, lightIndex, lightSampleNormal, unusedDir, unusedDist);
        return restirLuminance(integrand);
//      return restirLuminance(integrand);
    }
//  }

