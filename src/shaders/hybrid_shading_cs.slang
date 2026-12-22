    // Shared modules. Environment Lighting (sky_environment): evaluates the infinitely distant background radiance arriving along a ray's direction, serving as both the visible backdrop and the scene's image-based light source. When an HDR map is bound, the direction is projected into equirectangular (latitude-longitude) UVs and sampled, with the result clamped to suppress fireflies seeded by a few extreme-intensity texels. Otherwise it synthesizes a sky analytically — a Rayleigh-style zenith-to-horizon gradient, an exponential Mie horizon haze, and layered power-of-cosine glows that build a soft-to-sharp sun disk. Shared with nrc_gather_cs.slang so the Neural Radiance Cache trains against the same sky this pass gathers.
//  // Shared modules. Environment Lighting (sky_environment): evaluates the infinitely distant background radiance arriving along a ray's direction, serving as both the visible backdrop and the scene's image-based light source. When an HDR map is bound, the direction is projected into equirectangular (latitude-longitude) UVs and sampled, with the result clamped to suppress fireflies seeded by a few extreme-intensity texels. Otherwise it synthesizes a sky analytically — a Rayleigh-style zenith-to-horizon gradient, an exponential Mie horizon haze, and layered power-of-cosine glows that build a soft-to-sharp sun disk. Shared with nrc_gather_cs.slang so the Neural Radiance Cache trains against the same sky this pass gathers.
    // Volumetrics (volumetric_common, sky_clouds, participating_media): shared phase/noise helpers, the ray-marched sky cloud layer, and the in-scene participating media the path tracer scatters inside. Media sampling draws from this pass's RNG through ShadingRandom.
//  // Volumetrics (volumetric_common, sky_clouds, participating_media): shared phase/noise helpers, the ray-marched sky cloud layer, and the in-scene participating media the path tracer scatters inside. Media sampling draws from this pass's RNG through ShadingRandom.
    // Principled BSDF Components (principled_bsdf): the building blocks of a Disney-style physically-based surface model. These comprise Schlick's Fresnel approximation for view-dependent reflectivity, three interchangeable diffuse lobes (Lambert, Disney retro-reflective, Oren-Nayar), and the composed energy-conserving evaluation/PDF routine. Shared with nrc_gather_cs.slang so the Neural Radiance Cache trains against the same BSDF this pass shades with.
//  // Principled BSDF Components (principled_bsdf): the building blocks of a Disney-style physically-based surface model. These comprise Schlick's Fresnel approximation for view-dependent reflectivity, three interchangeable diffuse lobes (Lambert, Disney retro-reflective, Oren-Nayar), and the composed energy-conserving evaluation/PDF routine. Shared with nrc_gather_cs.slang so the Neural Radiance Cache trains against the same BSDF this pass shades with.
    import math_constants;
//  import math_constants;
    import sky_environment;
//  import sky_environment;
    import volumetric_common;
//  import volumetric_common;
    import sky_clouds;
//  import sky_clouds;
    import participating_media;
//  import participating_media;
    import principled_bsdf;
//  import principled_bsdf;
    // Neural Radiance Cache network (neural_radiance_cache): layout, workgroup weight copy, input encoding and the
//  // Neural Radiance Cache network (neural_radiance_cache): layout, workgroup weight copy, input encoding and the
    // forward pass, shared with nrc_train_cs.slang so inference and training read the network the same way.
//  // forward pass, shared with nrc_train_cs.slang so inference and training read the network the same way.
    import neural_radiance_cache;
//  import neural_radiance_cache;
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
    // Progressive accumulation ping-pong pair: WebGPU only allows read-write storage access on single-channel 32-bit formats, so the running average is read from last frame's rgba32f target (sampled, integer texel loads) and blended into this frame's write-only target. The renderer swaps the pair after every dispatch.
//  // Progressive accumulation ping-pong pair: WebGPU only allows read-write storage access on single-channel 32-bit formats, so the running average is read from last frame's rgba32f target (sampled, integer texel loads) and blended into this frame's write-only target. The renderer swaps the pair after every dispatch.
    Texture2D<float4> textureAccumHistory;
//  Texture2D<float4> textureAccumHistory;
    [format("rgba32f")] WTexture2D<float4> textureAccum;
//  [format("rgba32f")] WTexture2D<float4> textureAccum;

    // Bounding Volume Hierarchy (BVH) acceleration structure: a binary tree of Axis-Aligned Bounding Boxes (AABBs) that recursively partitions scene primitives to rapidly cull empty space. Each 32-byte node packs its AABB extents into two vec4s, overloading the otherwise-unused w-channels to carry topology — inner nodes store left/right child indices, while leaf nodes encode a primitive triangle offset (signalled by a negative left-child sentinel). This compact, cache-coherent layout collapses ray-scene queries from O(n) brute force to an expected O(log n) walk of intersection tests.
//  // Bounding Volume Hierarchy (BVH) acceleration structure: a binary tree of Axis-Aligned Bounding Boxes (AABBs) that recursively partitions scene primitives to rapidly cull empty space. Each 32-byte node packs its AABB extents into two vec4s, overloading the otherwise-unused w-channels to carry topology — inner nodes store left/right child indices, while leaf nodes encode a primitive triangle offset (signalled by a negative left-child sentinel). This compact, cache-coherent layout collapses ray-scene queries from O(n) brute force to an expected O(log n) walk of intersection tests.
    struct Node {
//  struct Node {
        float4 aabbMinAndLeftChild; // xyz = AABB minimum corner; w = left-child node index, or a negative sentinel that marks this node as a leaf
//      float4 aabbMinAndLeftChild; // xyz = AABB minimum corner; w = left-child node index, or a negative sentinel that marks this node as a leaf
        float4 aabbMaxAndRightChild; // xyz = AABB maximum corner; w = right-child node index for inner nodes, reinterpreted as the primitive triangle index for leaves
//      float4 aabbMaxAndRightChild; // xyz = AABB maximum corner; w = right-child node index for inner nodes, reinterpreted as the primitive triangle index for leaves
    };
//  };

    StructuredBuffer<Node> nodes;
//  StructuredBuffer<Node> nodes;

    // Global Geometry Buffer: a single flat SSBO of interleaved per-vertex attributes (position, normal, tangent, UV) packed into three 16-byte-aligned vec4s for coalesced, cache-friendly GPU reads. Triangles are stored as contiguous vertex triplets addressed by triangleIndex * 3, and this layout is shared with the rasterizer's VBOs so the hybrid pipeline never duplicates geometry between its raster and ray-traced passes.
//  // Global Geometry Buffer: a single flat SSBO of interleaved per-vertex attributes (position, normal, tangent, UV) packed into three 16-byte-aligned vec4s for coalesced, cache-friendly GPU reads. Triangles are stored as contiguous vertex triplets addressed by triangleIndex * 3, and this layout is shared with the rasterizer's VBOs so the hybrid pipeline never duplicates geometry between its raster and ray-traced passes.
    struct VertexData {
//  struct VertexData {
        float4 positionAndTexcoordU; // xyz = world-space vertex position; w = texture coordinate U (packed to keep the vec4 fully utilized)
//      float4 positionAndTexcoordU; // xyz = world-space vertex position; w = texture coordinate U (packed to keep the vec4 fully utilized)
        float4 normalAndTexcoordV; // xyz = vertex shading normal; w = texture coordinate V
//      float4 normalAndTexcoordV; // xyz = vertex shading normal; w = texture coordinate V
        float4 tangentAndMaterialIndex; // xyz = vertex tangent (basis for normal mapping); w = float-encoded material index, read from the triangle's first vertex
//      float4 tangentAndMaterialIndex; // xyz = vertex tangent (basis for normal mapping); w = float-encoded material index, read from the triangle's first vertex
    };
//  };

    StructuredBuffer<VertexData> vertices;
//  StructuredBuffer<VertexData> vertices;

    // Material Properties Buffer: stores the Principled/PBR parameter set per material — base color/albedo, perceptual roughness, metallic mask, transmission and index-of-refraction (IOR) for dielectrics, plus emissive strength and a UV tiling scale. Each material also carries float-encoded layer indices into the shared Texture2DArray (a value below -0.5 acting as an "absent texture" sentinel), enabling spatially varying, texture-driven evaluation of every channel during shading.
//  // Material Properties Buffer: stores the Principled/PBR parameter set per material — base color/albedo, perceptual roughness, metallic mask, transmission and index-of-refraction (IOR) for dielectrics, plus emissive strength and a UV tiling scale. Each material also carries float-encoded layer indices into the shared Texture2DArray (a value below -0.5 acting as an "absent texture" sentinel), enabling spatially varying, texture-driven evaluation of every channel during shading.
    struct Material {
//  struct Material {
        float4 albedo;       // rgb = base color / diffuse reflectance (linear); w = unused padding for std430 16-byte alignment
//      float4 albedo;       // rgb = base color / diffuse reflectance (linear); w = unused padding for std430 16-byte alignment
        float roughness; // perceptual roughness in [0,1]; squared into the GGX alpha and clamped to MIN_ROUGHNESS during shading
//      float roughness; // perceptual roughness in [0,1]; squared into the GGX alpha and clamped to MIN_ROUGHNESS during shading
        float metallic; // metalness mask in [0,1]: 0 = dielectric (F0 = 0.04), 1 = conductor (F0 = albedo, diffuse suppressed)
//      float metallic; // metalness mask in [0,1]: 0 = dielectric (F0 = 0.04), 1 = conductor (F0 = albedo, diffuse suppressed)
        float transmission; // fraction of energy refracted through the surface; > 0 enables the glass/dielectric transmission lobe
//      float transmission; // fraction of energy refracted through the surface; > 0 enables the glass/dielectric transmission lobe
        float ior; // index of refraction for the transmission lobe (e.g. ~1.5 for glass), feeding the Snell/Fresnel terms
//      float ior; // index of refraction for the transmission lobe (e.g. ~1.5 for glass), feeding the Snell/Fresnel terms
        float textureIndexAlbedo; // Texture2DArray layer for the albedo map (sRGB-encoded, decoded to linear on read), or < -0.5 if absent
//      float textureIndexAlbedo; // Texture2DArray layer for the albedo map (sRGB-encoded, decoded to linear on read), or < -0.5 if absent
        float textureIndexRoughness; // Texture2DArray layer for roughness, sampled from the R channel of the packed ORM texture, or < -0.5 if absent
//      float textureIndexRoughness; // Texture2DArray layer for roughness, sampled from the R channel of the packed ORM texture, or < -0.5 if absent
        float textureIndexMetallic; // Texture2DArray layer for metallic, sampled from the G channel of the packed ORM texture, or < -0.5 if absent
//      float textureIndexMetallic; // Texture2DArray layer for metallic, sampled from the G channel of the packed ORM texture, or < -0.5 if absent
        float textureIndexNormal; // Texture2DArray layer for the tangent-space normal map, or < -0.5 if absent
//      float textureIndexNormal; // Texture2DArray layer for the tangent-space normal map, or < -0.5 if absent
        float emissive; // emissive intensity multiplier; scales the emissive texture, or the albedo when no emissive map is bound
//      float emissive; // emissive intensity multiplier; scales the emissive texture, or the albedo when no emissive map is bound
        float textureIndexEmissive; // Texture2DArray layer for the emissive map (sRGB-decoded), or < -0.5 if absent
//      float textureIndexEmissive; // Texture2DArray layer for the emissive map (sRGB-decoded), or < -0.5 if absent
        float textureIndexTransmission; // Texture2DArray layer for transmission, sampled from the B channel of the packed ORM texture, or < -0.5 if absent
//      float textureIndexTransmission; // Texture2DArray layer for transmission, sampled from the B channel of the packed ORM texture, or < -0.5 if absent
        float padding002; // explicit padding to satisfy std430 scalar/vec2 alignment rules
//      float padding002; // explicit padding to satisfy std430 scalar/vec2 alignment rules
        float2 uvScale; // per-material UV tiling factor applied to interpolated texture coordinates before sampling
//      float2 uvScale; // per-material UV tiling factor applied to interpolated texture coordinates before sampling
        float2 padding003; // explicit padding to pad the struct to a 16-byte multiple for std430
//      float2 padding003; // explicit padding to pad the struct to a 16-byte multiple for std430
    };
//  };

    StructuredBuffer<Material> materials;
//  StructuredBuffer<Material> materials;

    struct RadianceCacheEntry {
//  struct RadianceCacheEntry {
        float4 accumulatedRadianceAndSampleCount; // rgb = running radiance accumulator; w = sample count, saturating at CACHE_MAX_SAMPLES so the average keeps adapting
//      float4 accumulatedRadianceAndSampleCount; // rgb = running radiance accumulator; w = sample count, saturating at CACHE_MAX_SAMPLES so the average keeps adapting
        float4 worldPositionAndHashKey; // xyz = world position of the cached point (for spatial-proximity validation on read); w = bit-packed hash key identifying the occupying entry
//      float4 worldPositionAndHashKey; // xyz = world position of the cached point (for spatial-proximity validation on read); w = bit-packed hash key identifying the occupying entry
        float4 surfaceNormalAndLastWriteFrame; // xyz = surface normal, gated against the query normal to reject mismatched surfaces; w = frame index of the last write, used for stale-entry eviction
//      float4 surfaceNormalAndLastWriteFrame; // xyz = surface normal, gated against the query normal to reject mismatched surfaces; w = frame index of the last write, used for stale-entry eviction
        // The former reservedPadding vec4 was removed: three vec4s already satisfy std430
//      // The former reservedPadding vec4 was removed: three vec4s already satisfy std430
        // alignment, and dropping the dead 16 bytes cuts every cache entry read/write by 25%.
//      // alignment, and dropping the dead 16 bytes cuts every cache entry read/write by 25%.
    };
//  };

    RWStructuredBuffer<RadianceCacheEntry> cacheEntries;
//  RWStructuredBuffer<RadianceCacheEntry> cacheEntries;

    // Compact 32-byte final ReSTIR DI reservoirs written by restir_spatial_cs.slang (bound read-only here).
//  // Compact 32-byte final ReSTIR DI reservoirs written by restir_spatial_cs.slang (bound read-only here).
    StructuredBuffer<Reservoir> sampleReservoirs;
//  StructuredBuffer<Reservoir> sampleReservoirs;

    // Neural Radiance Cache (NRC) Weights Buffer (4556 floats total)
//  // Neural Radiance Cache (NRC) Weights Buffer (4556 floats total)
    StructuredBuffer<float> neuralNetworkWeights;
//  StructuredBuffer<float> neuralNetworkWeights;

    struct Ray {
//  struct Ray {
        float3 origin; // ray start point in world space
//      float3 origin; // ray start point in world space
        float3 direction; // ray propagation direction in world space (kept normalized so hit distances read as true world units)
//      float3 direction; // ray propagation direction in world space (kept normalized so hit distances read as true world units)
    };
//  };

    struct RayHitResult {
//  struct RayHitResult {
        float3 hitSurfaceNormal; // interpolated surface normal at the hit, flipped to oppose the incoming ray for consistent shading
//      float3 hitSurfaceNormal; // interpolated surface normal at the hit, flipped to oppose the incoming ray for consistent shading
        float3 hitSurfaceTangent; // interpolated surface tangent at the hit, used to build the TBN basis for normal mapping
//      float3 hitSurfaceTangent; // interpolated surface tangent at the hit, used to build the TBN basis for normal mapping
        float2 hitSurfaceTexcoord; // interpolated UV at the hit; transiently holds the raw (u,v) barycentrics until the closest-hit post-pass resolves them
//      float2 hitSurfaceTexcoord; // interpolated UV at the hit; transiently holds the raw (u,v) barycentrics until the closest-hit post-pass resolves them
        float hitDistance; // parametric distance t from the ray origin to the hit point
//      float hitDistance; // parametric distance t from the ray origin to the hit point
        bool isFrontFaceHit; // true when the ray struck the geometric front face (surface normal opposes the ray direction)
//      bool isFrontFaceHit; // true when the ray struck the geometric front face (surface normal opposes the ray direction)
        int hitTriangleIndex; // index of the intersected triangle, or -1 to denote a miss
//      int hitTriangleIndex; // index of the intersected triangle, or -1 to denote a miss
    };
//  };

    uniform float uTime;
//  uniform float uTime;
    uniform float3 uCameraGlobalPosition;
//  uniform float3 uCameraGlobalPosition;
    uniform int uFrameCount;
//  uniform int uFrameCount;
    Sampler2DArray<float4> uSceneTextureArray;
//  Sampler2DArray<float4> uSceneTextureArray;
    // The HDRI, the volumetric sky cloud layer (baked equirectangular layer, noise volume, coverage and
//  // The HDRI, the volumetric sky cloud layer (baked equirectangular layer, noise volume, coverage and
    // density) and the participating media are parameters of the imported modules.
//  // density) and the participating media are parameters of the imported modules.

    uniform float3 uPixel00Coordinates;
//  uniform float3 uPixel00Coordinates;
    uniform float3 uPixelDeltaU;
//  uniform float3 uPixelDeltaU;
    uniform float3 uPixelDeltaV;
//  uniform float3 uPixelDeltaV;
    uniform float2 uJitter;
//  uniform float2 uJitter;
    uniform uint uCacheFrameCounter;
//  uniform uint uCacheFrameCounter;
    uniform float uCacheBlendFactor;
//  uniform float uCacheBlendFactor;
    uniform int uNRCEnabled;
//  uniform int uNRCEnabled;
    uniform int uReSTIREnabled;
//  uniform int uReSTIREnabled;
    uniform int uVRTEnabled;
//  uniform int uVRTEnabled;
    uniform int uVRTVisualize;
//  uniform int uVRTVisualize;
    uniform int2 uResolution;
//  uniform int2 uResolution;
    uniform float uRayConeTexelScale;
//  uniform float uRayConeTexelScale;
    // The NRC input-domain normalisation (uNRCPositionOffset / uNRCPositionScale) and the workgroup-resident copy of
//  // The NRC input-domain normalisation (uNRCPositionOffset / uNRCPositionScale) and the workgroup-resident copy of
    // the network's Exponential Moving Average weights belong to the imported neural_radiance_cache module.
//  // the network's Exponential Moving Average weights belong to the imported neural_radiance_cache module.

    // Shading Tuning Constants (PI / TWO_PI / INF come from math_constants, MIN_ROUGHNESS and F0_DEFAULT from principled_bsdf)
//  // Shading Tuning Constants (PI / TWO_PI / INF come from math_constants, MIN_ROUGHNESS and F0_DEFAULT from principled_bsdf)
    static const float NEE_PDF_EPSILON = 0.0001;
//  static const float NEE_PDF_EPSILON = 0.0001;
    static const float NEE_DIRECT_LIGHT_CLAMP = 50.0;
//  static const float NEE_DIRECT_LIGHT_CLAMP = 50.0;
    static const float RR_MIN_PROBABILITY = 0.05;
//  static const float RR_MIN_PROBABILITY = 0.05;
    static const float RR_MAX_PROBABILITY = 0.95;
//  static const float RR_MAX_PROBABILITY = 0.95;
    static const uint RR_MIN_BOUNCES = 4u;
//  static const uint RR_MIN_BOUNCES = 4u;
    static const float ACCUM_CLAMP = 20.0;
//  static const float ACCUM_CLAMP = 20.0;
    static const float EPSILON_INTERSECT = 1.0e-7;
//  static const float EPSILON_INTERSECT = 1.0e-7;
    static const float EPSILON_OFFSET = 0.001;
//  static const float EPSILON_OFFSET = 0.001;
    static const float MISS_DISTANCE = INF;
//  static const float MISS_DISTANCE = INF;
    // Variable Rate Tracing (VRT) rate classes; the value is the number of pixels that share one traced ray.
//  // Variable Rate Tracing (VRT) rate classes; the value is the number of pixels that share one traced ray.
    static const uint VRT_RATE_1X1 = 0u; // 1 ray per 1x1 block (100% ray budget)
//  static const uint VRT_RATE_1X1 = 0u; // 1 ray per 1x1 block (100% ray budget)
    static const uint VRT_RATE_2X1 = 1u; // 1 ray per 2x1 block (50% ray budget)
//  static const uint VRT_RATE_2X1 = 1u; // 1 ray per 2x1 block (50% ray budget)
    static const uint VRT_RATE_1X2 = 2u; // 1 ray per 1x2 block (50% ray budget)
//  static const uint VRT_RATE_1X2 = 2u; // 1 ray per 1x2 block (50% ray budget)
    static const uint VRT_RATE_2X2 = 3u; // 1 ray per 2x2 block (25% ray budget)
//  static const uint VRT_RATE_2X2 = 3u; // 1 ray per 2x2 block (25% ray budget)
    static const uint VRT_RATE_4X4 = 4u; // 1 ray per 4x4 block (6.25% ray budget)
//  static const uint VRT_RATE_4X4 = 4u; // 1 ray per 4x4 block (6.25% ray budget)
    static const uint CACHE_SIZE = 131072u;
//  static const uint CACHE_SIZE = 131072u;
    static const float CACHE_CELL_SIZE = 0.5;
//  static const float CACHE_CELL_SIZE = 0.5;
    static const float CACHE_NORMAL_THRESHOLD = 0.7;
//  static const float CACHE_NORMAL_THRESHOLD = 0.7;
    static const float CACHE_MIN_SAMPLES = 4.0;
//  static const float CACHE_MIN_SAMPLES = 4.0;
    static const float CACHE_MAX_SAMPLES = 256.0;
//  static const float CACHE_MAX_SAMPLES = 256.0;
    static const float CACHE_EVICTION_AGE = 30.0;
//  static const float CACHE_EVICTION_AGE = 30.0;
    static const float CACHE_ROUGHNESS_GATE = 0.3;
//  static const float CACHE_ROUGHNESS_GATE = 0.3;

    // Hardcoded Math Constants (EPSILON_MATH / EPSILON_DOT come from principled_bsdf)
//  // Hardcoded Math Constants (EPSILON_MATH / EPSILON_DOT come from principled_bsdf)
    static const float EPSILON_RAND = 0.99999994;
//  static const float EPSILON_RAND = 0.99999994;
    static const int MAX_BOUNCES = 32;
//  static const int MAX_BOUNCES = 32;

    // Xorshift/Wang Hash Pseudo-Random Number Generator (PRNG): a fast integer-avalanche hash maintaining a single 32-bit state, reseeded per-pixel and per-frame so sample streams stay decorrelated across the image and over time (avoiding structured, fixed-pattern noise). Each call avalanches the state through shifts and multiplies, then normalizes it to a uniform float in [0, 1) — supplying the cheap, statistically robust variates that drive every Monte Carlo decision: hemisphere direction sampling, GGX lobe selection, Russian Roulette termination, and Next Event Estimation.
//  // Xorshift/Wang Hash Pseudo-Random Number Generator (PRNG): a fast integer-avalanche hash maintaining a single 32-bit state, reseeded per-pixel and per-frame so sample streams stay decorrelated across the image and over time (avoiding structured, fixed-pattern noise). Each call avalanches the state through shifts and multiplies, then normalizes it to a uniform float in [0, 1) — supplying the cheap, statistically robust variates that drive every Monte Carlo decision: hemisphere direction sampling, GGX lobe selection, Russian Roulette termination, and Next Event Estimation.
    static uint seed;
//  static uint seed;
    uint wang_hash(uint seed) {
//  uint wang_hash(uint seed) {
        seed = (seed ^ 61) ^ (seed >> 16);
//      seed = (seed ^ 61) ^ (seed >> 16);
        seed *= 9;
//      seed *= 9;
        seed = seed ^ (seed >> 4);
//      seed = seed ^ (seed >> 4);
        seed *= 0x27d4eb2d;
//      seed *= 0x27d4eb2d;
        seed = seed ^ (seed >> 15);
//      seed = seed ^ (seed >> 15);
        return seed;
//      return seed;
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
    void initRNG(float2 pixel) {
//  void initRNG(float2 pixel) {
        // Use uint pixel coordinates, wang_hash, and monotonic uCacheFrameCounter so high resolutions and camera motion stay collision-free
//      // Use uint pixel coordinates, wang_hash, and monotonic uCacheFrameCounter so high resolutions and camera motion stay collision-free
        seed = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + uCacheFrameCounter * 26699u;
//      seed = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + uCacheFrameCounter * 26699u;
        seed = wang_hash(seed);
//      seed = wang_hash(seed);
    }
//  }

    uint hashCacheKey(float3 worldPosition, float3 surfaceNormal) {
//  uint hashCacheKey(float3 worldPosition, float3 surfaceNormal) {
        int3 cellCoordinate = int3(floor(worldPosition / CACHE_CELL_SIZE));
//      int3 cellCoordinate = int3(floor(worldPosition / CACHE_CELL_SIZE));
        uint normalDirectionIndex = 0u;
//      uint normalDirectionIndex = 0u;
        float3 absoluteNormal = abs(surfaceNormal);
//      float3 absoluteNormal = abs(surfaceNormal);
        if (absoluteNormal.x >= absoluteNormal.y && absoluteNormal.x >= absoluteNormal.z) normalDirectionIndex = surfaceNormal.x > 0.0 ? 0u : 1u;
//      if (absoluteNormal.x >= absoluteNormal.y && absoluteNormal.x >= absoluteNormal.z) normalDirectionIndex = surfaceNormal.x > 0.0 ? 0u : 1u;
        else if (absoluteNormal.y >= absoluteNormal.z) normalDirectionIndex = surfaceNormal.y > 0.0 ? 2u : 3u;
//      else if (absoluteNormal.y >= absoluteNormal.z) normalDirectionIndex = surfaceNormal.y > 0.0 ? 2u : 3u;
        else normalDirectionIndex = surfaceNormal.z > 0.0 ? 4u : 5u;
//      else normalDirectionIndex = surfaceNormal.z > 0.0 ? 4u : 5u;
        uint hashKey = uint(cellCoordinate.x) * 73856093u ^ uint(cellCoordinate.y) * 19349663u ^ uint(cellCoordinate.z) * 83492791u ^ normalDirectionIndex * 6291469u;
//      uint hashKey = uint(cellCoordinate.x) * 73856093u ^ uint(cellCoordinate.y) * 19349663u ^ uint(cellCoordinate.z) * 83492791u ^ normalDirectionIndex * 6291469u;
        return wang_hash(hashKey);
//      return wang_hash(hashKey);
    }
//  }

    uint cacheSlot(uint hashKey) {
//  uint cacheSlot(uint hashKey) {
        return hashKey & (CACHE_SIZE - 1u);
//      return hashKey & (CACHE_SIZE - 1u);
    }
//  }

    bool readCache(float3 worldPosition, float3 surfaceNormal, out float3 outRadiance) {
//  bool readCache(float3 worldPosition, float3 surfaceNormal, out float3 outRadiance) {
        uint hashKey = hashCacheKey(worldPosition, surfaceNormal);
//      uint hashKey = hashCacheKey(worldPosition, surfaceNormal);
        uint slotIndex = cacheSlot(hashKey);
//      uint slotIndex = cacheSlot(hashKey);
        RadianceCacheEntry entry = cacheEntries[slotIndex];
//      RadianceCacheEntry entry = cacheEntries[slotIndex];
        if (asuint(entry.worldPositionAndHashKey.w) != hashKey) return false;
//      if (asuint(entry.worldPositionAndHashKey.w) != hashKey) return false;
        if (entry.accumulatedRadianceAndSampleCount.w < CACHE_MIN_SAMPLES) return false;
//      if (entry.accumulatedRadianceAndSampleCount.w < CACHE_MIN_SAMPLES) return false;
        float distanceToEntry = length(entry.worldPositionAndHashKey.xyz - worldPosition);
//      float distanceToEntry = length(entry.worldPositionAndHashKey.xyz - worldPosition);
        if (distanceToEntry > CACHE_CELL_SIZE * 1.5) return false;
//      if (distanceToEntry > CACHE_CELL_SIZE * 1.5) return false;
        if (dot(entry.surfaceNormalAndLastWriteFrame.xyz, surfaceNormal) < CACHE_NORMAL_THRESHOLD) return false;
//      if (dot(entry.surfaceNormalAndLastWriteFrame.xyz, surfaceNormal) < CACHE_NORMAL_THRESHOLD) return false;
        outRadiance = entry.accumulatedRadianceAndSampleCount.rgb / entry.accumulatedRadianceAndSampleCount.w;
//      outRadiance = entry.accumulatedRadianceAndSampleCount.rgb / entry.accumulatedRadianceAndSampleCount.w;
        return true;
//      return true;
    }
//  }

    void writeCache(float3 worldPosition, float3 surfaceNormal, float3 radiance) {
//  void writeCache(float3 worldPosition, float3 surfaceNormal, float3 radiance) {
        uint hashKey = hashCacheKey(worldPosition, surfaceNormal);
//      uint hashKey = hashCacheKey(worldPosition, surfaceNormal);
        uint slotIndex = cacheSlot(hashKey);
//      uint slotIndex = cacheSlot(hashKey);
        RadianceCacheEntry entry = cacheEntries[slotIndex];
//      RadianceCacheEntry entry = cacheEntries[slotIndex];
        uint existingHashKey = asuint(entry.worldPositionAndHashKey.w);
//      uint existingHashKey = asuint(entry.worldPositionAndHashKey.w);
        if (existingHashKey == hashKey) {
//      if (existingHashKey == hashKey) {
            float sampleCount = min(entry.accumulatedRadianceAndSampleCount.w + 1.0, CACHE_MAX_SAMPLES);
//          float sampleCount = min(entry.accumulatedRadianceAndSampleCount.w + 1.0, CACHE_MAX_SAMPLES);
            float blendAlpha = 1.0 / sampleCount;
//          float blendAlpha = 1.0 / sampleCount;
            float3 previousAverageRadiance = entry.accumulatedRadianceAndSampleCount.rgb / max(entry.accumulatedRadianceAndSampleCount.w, 1.0);
//          float3 previousAverageRadiance = entry.accumulatedRadianceAndSampleCount.rgb / max(entry.accumulatedRadianceAndSampleCount.w, 1.0);
            cacheEntries[slotIndex].accumulatedRadianceAndSampleCount = float4(lerp(previousAverageRadiance, radiance, blendAlpha) * sampleCount, sampleCount);
//          cacheEntries[slotIndex].accumulatedRadianceAndSampleCount = float4(lerp(previousAverageRadiance, radiance, blendAlpha) * sampleCount, sampleCount);
            cacheEntries[slotIndex].surfaceNormalAndLastWriteFrame.w = float(uCacheFrameCounter);
//          cacheEntries[slotIndex].surfaceNormalAndLastWriteFrame.w = float(uCacheFrameCounter);
        } else {
//      } else {
            float entryAge = float(uCacheFrameCounter) - entry.surfaceNormalAndLastWriteFrame.w;
//          float entryAge = float(uCacheFrameCounter) - entry.surfaceNormalAndLastWriteFrame.w;
            if (existingHashKey == 0u || entryAge > CACHE_EVICTION_AGE || entry.accumulatedRadianceAndSampleCount.w < 1.0) {
//          if (existingHashKey == 0u || entryAge > CACHE_EVICTION_AGE || entry.accumulatedRadianceAndSampleCount.w < 1.0) {
                cacheEntries[slotIndex].accumulatedRadianceAndSampleCount = float4(radiance, 1.0);
//              cacheEntries[slotIndex].accumulatedRadianceAndSampleCount = float4(radiance, 1.0);
                cacheEntries[slotIndex].worldPositionAndHashKey = float4(worldPosition, asfloat(hashKey));
//              cacheEntries[slotIndex].worldPositionAndHashKey = float4(worldPosition, asfloat(hashKey));
                cacheEntries[slotIndex].surfaceNormalAndLastWriteFrame = float4(surfaceNormal, float(uCacheFrameCounter));
//              cacheEntries[slotIndex].surfaceNormalAndLastWriteFrame = float4(surfaceNormal, float(uCacheFrameCounter));
            }
//          }
        }
//      }
    }
//  }

    float3 randomUnitVector() {
//  float3 randomUnitVector() {
        float cosPolar = rand() * 2.0 - 1.0;
//      float cosPolar = rand() * 2.0 - 1.0;
        float azimuthAngle = rand() * 2.0 * PI;
//      float azimuthAngle = rand() * 2.0 * PI;
        float sinPolarRadius = sqrt(max(0.0, 1.0 - cosPolar * cosPolar));
//      float sinPolarRadius = sqrt(max(0.0, 1.0 - cosPolar * cosPolar));
        float directionX = sinPolarRadius * cos(azimuthAngle);
//      float directionX = sinPolarRadius * cos(azimuthAngle);
        float directionY = sinPolarRadius * sin(azimuthAngle);
//      float directionY = sinPolarRadius * sin(azimuthAngle);
        return float3(directionX, directionY, cosPolar);
//      return float3(directionX, directionY, cosPolar);
    }
//  }

    // This pass's random source for the participating media trackers.
//  // This pass's random source for the participating media trackers.
    struct ShadingRandom : IMediumRandom {
//  struct ShadingRandom : IMediumRandom {
        static float next() {
//      static float next() {
            return rand();
//          return rand();
        }
//      }
    }
//  }

    // New Structs and Helper Functions
//  // New Structs and Helper Functions

    struct Interval {
//  struct Interval {
        float min;
//      float min;
        float max;
//      float max;
    };
//  };

    bool intervalContain(Interval interval, float value) { return interval.min <= value && value <= interval.max; }
//  bool intervalContain(Interval interval, float value) { return interval.min <= value && value <= interval.max; }
    bool intervalSurround(Interval interval, float value) { return interval.min < value && value < interval.max; }
//  bool intervalSurround(Interval interval, float value) { return interval.min < value && value < interval.max; }

    // Vector Utilities: Helper functions for component-wise min/max operations
//  // Vector Utilities: Helper functions for component-wise min/max operations
    float maxVec3(float3 vector) { return max(vector.x, max(vector.y, vector.z)); }
//  float maxVec3(float3 vector) { return max(vector.x, max(vector.y, vector.z)); }
    float minVec3(float3 vector) { return min(vector.x, min(vector.y, vector.z)); }
//  float minVec3(float3 vector) { return min(vector.x, min(vector.y, vector.z)); }

    // Ray-AABB Intersection (Slab Method): a branchless overlap test against the three pairs of parallel "slab" planes that bound an AABB. Using the precomputed reciprocal ray direction (turning costly divides into multiplies), it derives per-axis entry/exit distances, then collapses them to the latest entry and earliest exit via component-wise min/max — the box is hit only if that interval stays non-empty within the ray's valid travel range. Robust against axis-aligned rays through the reciprocal's signed infinities, this is the per-node rejection test that prunes whole subtrees during BVH traversal.
//  // Ray-AABB Intersection (Slab Method): a branchless overlap test against the three pairs of parallel "slab" planes that bound an AABB. Using the precomputed reciprocal ray direction (turning costly divides into multiplies), it derives per-axis entry/exit distances, then collapses them to the latest entry and earliest exit via component-wise min/max — the box is hit only if that interval stays non-empty within the ray's valid travel range. Robust against axis-aligned rays through the reciprocal's signed infinities, this is the per-node rejection test that prunes whole subtrees during BVH traversal.
    bool intersectAABB_Interval(float3 inverseRayDirection, float3 rayOrigin, Interval rayTravelDistanceLimit, float3 boxMinBound, float3 boxMaxBound) {
//  bool intersectAABB_Interval(float3 inverseRayDirection, float3 rayOrigin, Interval rayTravelDistanceLimit, float3 boxMinBound, float3 boxMaxBound) {
        float3 distanceToMinPlanes = (boxMinBound - rayOrigin) * inverseRayDirection;
//      float3 distanceToMinPlanes = (boxMinBound - rayOrigin) * inverseRayDirection;
        float3 distanceToMaxPlanes = (boxMaxBound - rayOrigin) * inverseRayDirection;
//      float3 distanceToMaxPlanes = (boxMaxBound - rayOrigin) * inverseRayDirection;
        float3 perAxisNearDistance = min(distanceToMinPlanes, distanceToMaxPlanes);
//      float3 perAxisNearDistance = min(distanceToMinPlanes, distanceToMaxPlanes);
        float3 perAxisFarDistance = max(distanceToMinPlanes, distanceToMaxPlanes);
//      float3 perAxisFarDistance = max(distanceToMinPlanes, distanceToMaxPlanes);

        float nearestEntryDistance = maxVec3(perAxisNearDistance);
//      float nearestEntryDistance = maxVec3(perAxisNearDistance);
        float farthestExitDistance = minVec3(perAxisFarDistance);
//      float farthestExitDistance = minVec3(perAxisFarDistance);

        float clampedEntryDistance = max(rayTravelDistanceLimit.min, nearestEntryDistance);
//      float clampedEntryDistance = max(rayTravelDistanceLimit.min, nearestEntryDistance);
        float clampedExitDistance = min(rayTravelDistanceLimit.max, farthestExitDistance);
//      float clampedExitDistance = min(rayTravelDistanceLimit.max, farthestExitDistance);

        return clampedExitDistance >= clampedEntryDistance;
//      return clampedExitDistance >= clampedEntryDistance;
    }
//  }

    // Distance Estimation to AABB: returns the parametric entry distance (t) at which a ray first pierces a bounding box, or a MISS sentinel when the box is missed entirely or lies wholly behind the ray's current valid range. Unlike the boolean slab test, this scalar lets the traversal order a node's two children front-to-back — pushing the farther child first so the nearer one is popped and tested first — which tightens the closest-hit interval sooner and prunes the more distant subtree, sharply reducing the number of traversal steps.
//  // Distance Estimation to AABB: returns the parametric entry distance (t) at which a ray first pierces a bounding box, or a MISS sentinel when the box is missed entirely or lies wholly behind the ray's current valid range. Unlike the boolean slab test, this scalar lets the traversal order a node's two children front-to-back — pushing the farther child first so the nearer one is popped and tested first — which tightens the closest-hit interval sooner and prunes the more distant subtree, sharply reducing the number of traversal steps.
    float calculateDistanceToAABB3D(float3 inverseRayDirection, float3 rayOrigin, Interval rayTravelDistanceLimit, float3 boxMinBound, float3 boxMaxBound) {
//  float calculateDistanceToAABB3D(float3 inverseRayDirection, float3 rayOrigin, Interval rayTravelDistanceLimit, float3 boxMinBound, float3 boxMaxBound) {
        float3 distanceToMinPlanes = (boxMinBound - rayOrigin) * inverseRayDirection;
//      float3 distanceToMinPlanes = (boxMinBound - rayOrigin) * inverseRayDirection;
        float3 distanceToMaxPlanes = (boxMaxBound - rayOrigin) * inverseRayDirection;
//      float3 distanceToMaxPlanes = (boxMaxBound - rayOrigin) * inverseRayDirection;

        float3 clampedNearDistances = max(min(distanceToMinPlanes, distanceToMaxPlanes), float3(rayTravelDistanceLimit.min));
//      float3 clampedNearDistances = max(min(distanceToMinPlanes, distanceToMaxPlanes), float3(rayTravelDistanceLimit.min));
        float3 clampedFarDistances = min(max(distanceToMinPlanes, distanceToMaxPlanes), float3(rayTravelDistanceLimit.max));
//      float3 clampedFarDistances = min(max(distanceToMinPlanes, distanceToMaxPlanes), float3(rayTravelDistanceLimit.max));

        float nearestEntryDistance = maxVec3(clampedNearDistances);
//      float nearestEntryDistance = maxVec3(clampedNearDistances);
        float farthestExitDistance = minVec3(clampedFarDistances);
//      float farthestExitDistance = minVec3(clampedFarDistances);

        if (farthestExitDistance >= nearestEntryDistance && nearestEntryDistance < rayTravelDistanceLimit.max) {
//      if (farthestExitDistance >= nearestEntryDistance && nearestEntryDistance < rayTravelDistanceLimit.max) {
            return nearestEntryDistance;
//          return nearestEntryDistance;
        }
//      }
        return MISS_DISTANCE;
//      return MISS_DISTANCE;
    }
//  }

    // Ray-Triangle Fast Intersection (Any-Hit): a Möller-Trumbore test specialized for boolean occlusion queries. It computes only the barycentric coordinates and hit distance required to accept or reject — skipping all attribute interpolation — and deliberately treats strongly transmissive surfaces (transmission > 0.5) as non-occluding so glass and other refractive media cast no opaque shadow. Returning true on the first qualifying hit within the distance limits makes it the ideal primitive test for the binary shadow rays of Next Event Estimation.
//  // Ray-Triangle Fast Intersection (Any-Hit): a Möller-Trumbore test specialized for boolean occlusion queries. It computes only the barycentric coordinates and hit distance required to accept or reject — skipping all attribute interpolation — and deliberately treats strongly transmissive surfaces (transmission > 0.5) as non-occluding so glass and other refractive media cast no opaque shadow. Returning true on the first qualifying hit within the distance limits makes it the ideal primitive test for the binary shadow rays of Next Event Estimation.
    bool intersectTriangleAnyHit(Ray ray, int triangleIndex, Interval rayTravelDistanceLimit) {
//  bool intersectTriangleAnyHit(Ray ray, int triangleIndex, Interval rayTravelDistanceLimit) {
        int vertexBaseIndex = triangleIndex * 3;
//      int vertexBaseIndex = triangleIndex * 3;
        float3 vertexPosition0 = vertices[vertexBaseIndex + 0].positionAndTexcoordU.xyz;
//      float3 vertexPosition0 = vertices[vertexBaseIndex + 0].positionAndTexcoordU.xyz;
        float3 vertexPosition1 = vertices[vertexBaseIndex + 1].positionAndTexcoordU.xyz;
//      float3 vertexPosition1 = vertices[vertexBaseIndex + 1].positionAndTexcoordU.xyz;
        float3 vertexPosition2 = vertices[vertexBaseIndex + 2].positionAndTexcoordU.xyz;
//      float3 vertexPosition2 = vertices[vertexBaseIndex + 2].positionAndTexcoordU.xyz;

        const float intersectionEpsilon = EPSILON_INTERSECT;
//      const float intersectionEpsilon = EPSILON_INTERSECT;

        float3 edge01 = vertexPosition1 - vertexPosition0;
//      float3 edge01 = vertexPosition1 - vertexPosition0;
        float3 edge02 = vertexPosition2 - vertexPosition0;
//      float3 edge02 = vertexPosition2 - vertexPosition0;

        float3 directionCrossEdge02 = cross(ray.direction, edge02);
//      float3 directionCrossEdge02 = cross(ray.direction, edge02);
        float determinant = dot(edge01, directionCrossEdge02);
//      float determinant = dot(edge01, directionCrossEdge02);

        if (abs(determinant) < intersectionEpsilon) return false;
//      if (abs(determinant) < intersectionEpsilon) return false;

        float inverseDeterminant = 1.0 / determinant;
//      float inverseDeterminant = 1.0 / determinant;
        float3 originToVertex0 = ray.origin - vertexPosition0;
//      float3 originToVertex0 = ray.origin - vertexPosition0;
        float barycentricU = inverseDeterminant * dot(originToVertex0, directionCrossEdge02);
//      float barycentricU = inverseDeterminant * dot(originToVertex0, directionCrossEdge02);

        if (barycentricU < 0.0 || barycentricU > 1.0) return false;
//      if (barycentricU < 0.0 || barycentricU > 1.0) return false;

        float3 originCrossEdge01 = cross(originToVertex0, edge01);
//      float3 originCrossEdge01 = cross(originToVertex0, edge01);
        float barycentricV = inverseDeterminant * dot(ray.direction, originCrossEdge01);
//      float barycentricV = inverseDeterminant * dot(ray.direction, originCrossEdge01);

        if (barycentricV < 0.0 || barycentricU + barycentricV > 1.0) return false;
//      if (barycentricV < 0.0 || barycentricU + barycentricV > 1.0) return false;

        float hitDistanceAlongRay = inverseDeterminant * dot(edge02, originCrossEdge01);
//      float hitDistanceAlongRay = inverseDeterminant * dot(edge02, originCrossEdge01);

        if (!intervalSurround(rayTravelDistanceLimit, hitDistanceAlongRay)) return false;
//      if (!intervalSurround(rayTravelDistanceLimit, hitDistanceAlongRay)) return false;

        int materialIndex = int(vertices[vertexBaseIndex].tangentAndMaterialIndex.w);
//      int materialIndex = int(vertices[vertexBaseIndex].tangentAndMaterialIndex.w);
        if (materials[materialIndex].transmission > 0.5) return false;
//      if (materials[materialIndex].transmission > 0.5) return false;

        return true;
//      return true;
    }
//  }

    // Ray-Triangle Detailed Intersection (Closest-Hit): a full Möller-Trumbore test that, on a successful hit, records the hit distance, triangle index, and raw barycentric coordinates. Rather than interpolating attributes here, it defers that work to the traversal routine — so the per-vertex UVs, normals, and tangents are reconstructed from barycentrics exactly once, for the single winning surface — delivering the smooth, high-fidelity shading inputs of the closest visible hit while avoiding wasted interpolation on candidates that later prove occluded.
//  // Ray-Triangle Detailed Intersection (Closest-Hit): a full Möller-Trumbore test that, on a successful hit, records the hit distance, triangle index, and raw barycentric coordinates. Rather than interpolating attributes here, it defers that work to the traversal routine — so the per-vertex UVs, normals, and tangents are reconstructed from barycentrics exactly once, for the single winning surface — delivering the smooth, high-fidelity shading inputs of the closest visible hit while avoiding wasted interpolation on candidates that later prove occluded.
    RayHitResult intersectTriangleClosestHit(Ray ray, int triangleIndex, Interval rayTravelDistanceLimit) {
//  RayHitResult intersectTriangleClosestHit(Ray ray, int triangleIndex, Interval rayTravelDistanceLimit) {
        RayHitResult hitResult;
//      RayHitResult hitResult;
        hitResult.hitTriangleIndex = -1;
//      hitResult.hitTriangleIndex = -1;
        hitResult.hitDistance = rayTravelDistanceLimit.max;
//      hitResult.hitDistance = rayTravelDistanceLimit.max;

        int vertexBaseIndex = triangleIndex * 3;
//      int vertexBaseIndex = triangleIndex * 3;
        float3 vertexPosition0 = vertices[vertexBaseIndex + 0].positionAndTexcoordU.xyz;
//      float3 vertexPosition0 = vertices[vertexBaseIndex + 0].positionAndTexcoordU.xyz;
        float3 vertexPosition1 = vertices[vertexBaseIndex + 1].positionAndTexcoordU.xyz;
//      float3 vertexPosition1 = vertices[vertexBaseIndex + 1].positionAndTexcoordU.xyz;
        float3 vertexPosition2 = vertices[vertexBaseIndex + 2].positionAndTexcoordU.xyz;
//      float3 vertexPosition2 = vertices[vertexBaseIndex + 2].positionAndTexcoordU.xyz;

        const float intersectionEpsilon = EPSILON_INTERSECT;
//      const float intersectionEpsilon = EPSILON_INTERSECT;
        float3 edge01 = vertexPosition1 - vertexPosition0;
//      float3 edge01 = vertexPosition1 - vertexPosition0;
        float3 edge02 = vertexPosition2 - vertexPosition0;
//      float3 edge02 = vertexPosition2 - vertexPosition0;

        float3 directionCrossEdge02 = cross(ray.direction, edge02);
//      float3 directionCrossEdge02 = cross(ray.direction, edge02);
        float determinant = dot(edge01, directionCrossEdge02);
//      float determinant = dot(edge01, directionCrossEdge02);

        if (abs(determinant) < intersectionEpsilon) return hitResult;
//      if (abs(determinant) < intersectionEpsilon) return hitResult;

        float inverseDeterminant = 1.0 / determinant;
//      float inverseDeterminant = 1.0 / determinant;
        float3 originToVertex0 = ray.origin - vertexPosition0;
//      float3 originToVertex0 = ray.origin - vertexPosition0;
        float barycentricU = inverseDeterminant * dot(originToVertex0, directionCrossEdge02);
//      float barycentricU = inverseDeterminant * dot(originToVertex0, directionCrossEdge02);

        if (barycentricU < 0.0 || barycentricU > 1.0) return hitResult;
//      if (barycentricU < 0.0 || barycentricU > 1.0) return hitResult;

        float3 originCrossEdge01 = cross(originToVertex0, edge01);
//      float3 originCrossEdge01 = cross(originToVertex0, edge01);
        float barycentricV = inverseDeterminant * dot(ray.direction, originCrossEdge01);
//      float barycentricV = inverseDeterminant * dot(ray.direction, originCrossEdge01);

        if (barycentricV < 0.0 || barycentricU + barycentricV > 1.0) return hitResult;
//      if (barycentricV < 0.0 || barycentricU + barycentricV > 1.0) return hitResult;

        float hitDistanceAlongRay = inverseDeterminant * dot(edge02, originCrossEdge01);
//      float hitDistanceAlongRay = inverseDeterminant * dot(edge02, originCrossEdge01);

        if (!intervalSurround(rayTravelDistanceLimit, hitDistanceAlongRay)) return hitResult;
//      if (!intervalSurround(rayTravelDistanceLimit, hitDistanceAlongRay)) return hitResult;

        if (hitDistanceAlongRay > intersectionEpsilon) {
//      if (hitDistanceAlongRay > intersectionEpsilon) {
            hitResult.hitDistance = hitDistanceAlongRay;
//          hitResult.hitDistance = hitDistanceAlongRay;
            hitResult.hitTriangleIndex = triangleIndex;
//          hitResult.hitTriangleIndex = triangleIndex;
            hitResult.hitSurfaceTexcoord = float2(barycentricU, barycentricV);
//          hitResult.hitSurfaceTexcoord = float2(barycentricU, barycentricV);

            return hitResult;
//          return hitResult;
        }
//      }

        return hitResult;
//      return hitResult;
    }
//  }

    // BVH Occlusion Query (Any-Hit Traversal): a stack-based depth-first walk that answers a single boolean — does any primitive block the segment between two points? Because it needs only existence, not the nearest hit, it keeps a fixed [min, max] distance interval (never narrowing it) and returns the instant a blocker is found, abandoning the rest of the stack. This early-out, combined with the any-hit triangle test that skips attribute interpolation, makes shadow-ray visibility for Next Event Estimation dramatically cheaper than a full closest-hit search.
//  // BVH Occlusion Query (Any-Hit Traversal): a stack-based depth-first walk that answers a single boolean — does any primitive block the segment between two points? Because it needs only existence, not the nearest hit, it keeps a fixed [min, max] distance interval (never narrowing it) and returns the instant a blocker is found, abandoning the rest of the stack. This early-out, combined with the any-hit triangle test that skips attribute interpolation, makes shadow-ray visibility for Next Event Estimation dramatically cheaper than a full closest-hit search.
    bool traverseBVHAnyHit(Ray ray, Interval rayTravelDistanceLimit) {
//  bool traverseBVHAnyHit(Ray ray, Interval rayTravelDistanceLimit) {
        // A NaN ray fails every triangle test but passes every box test (min/max drop the NaN), so it would walk the whole tree and stall its warp; it cannot hit anything, so return immediately.
//      // A NaN ray fails every triangle test but passes every box test (min/max drop the NaN), so it would walk the whole tree and stall its warp; it cannot hit anything, so return immediately.
        if (any(isnan(ray.origin)) || any(isnan(ray.direction))) {
//      if (any(isnan(ray.origin)) || any(isnan(ray.direction))) {
            return false;
//          return false;
        }
//      }
        float3 directionSign = sign(ray.direction);
//      float3 directionSign = sign(ray.direction);
        directionSign += 1.0 - abs(directionSign);
//      directionSign += 1.0 - abs(directionSign);
        float3 safeRayDirection = ray.direction + step(abs(ray.direction), float3(1e-8)) * directionSign * 1e-8;
//      float3 safeRayDirection = ray.direction + step(abs(ray.direction), float3(1e-8)) * directionSign * 1e-8;
        float3 inverseRayDirection = 1.0 / safeRayDirection;
//      float3 inverseRayDirection = 1.0 / safeRayDirection;
        int traversalStack[32];
//      int traversalStack[32];
        traversalStack[0] = 0;
//      traversalStack[0] = 0;
        int traversalStackPointer = 0;
//      int traversalStackPointer = 0;

        // Check Root
//      // Check Root
        Node rootNode = nodes[0];
//      Node rootNode = nodes[0];
        if (!intersectAABB_Interval(inverseRayDirection, ray.origin, rayTravelDistanceLimit, rootNode.aabbMinAndLeftChild.xyz, rootNode.aabbMaxAndRightChild.xyz)) {
//      if (!intersectAABB_Interval(inverseRayDirection, ray.origin, rayTravelDistanceLimit, rootNode.aabbMinAndLeftChild.xyz, rootNode.aabbMaxAndRightChild.xyz)) {
            return false;
//          return false;
        }
//      }

        int currentNodeIndex = 0;
//      int currentNodeIndex = 0;

        while (true) {
//      while (true) {
            Node currentNode = nodes[currentNodeIndex];
//          Node currentNode = nodes[currentNodeIndex];

            if (currentNode.aabbMinAndLeftChild.w < 0.0) { // Leaf
//          if (currentNode.aabbMinAndLeftChild.w < 0.0) { // Leaf
                int leafTriangleIndex = int(currentNode.aabbMaxAndRightChild.w);
//              int leafTriangleIndex = int(currentNode.aabbMaxAndRightChild.w);
                if (intersectTriangleAnyHit(ray, leafTriangleIndex, rayTravelDistanceLimit)) {
//              if (intersectTriangleAnyHit(ray, leafTriangleIndex, rayTravelDistanceLimit)) {
                    return true;
//                  return true;
                }
//              }
                if (traversalStackPointer == 0) break;
//              if (traversalStackPointer == 0) break;
                currentNodeIndex = traversalStack[--traversalStackPointer];
//              currentNodeIndex = traversalStack[--traversalStackPointer];
                continue;
//              continue;
            }
//          }

            // Internal
//          // Internal
            int leftChildIndex = int(currentNode.aabbMinAndLeftChild.w);
//          int leftChildIndex = int(currentNode.aabbMinAndLeftChild.w);
            int rightChildIndex = int(currentNode.aabbMaxAndRightChild.w);
//          int rightChildIndex = int(currentNode.aabbMaxAndRightChild.w);

            Node leftChild = nodes[leftChildIndex];
//          Node leftChild = nodes[leftChildIndex];
            Node rightChild = nodes[rightChildIndex];
//          Node rightChild = nodes[rightChildIndex];

            float leftChildDistance = calculateDistanceToAABB3D(inverseRayDirection, ray.origin, rayTravelDistanceLimit, leftChild.aabbMinAndLeftChild.xyz, leftChild.aabbMaxAndRightChild.xyz);
//          float leftChildDistance = calculateDistanceToAABB3D(inverseRayDirection, ray.origin, rayTravelDistanceLimit, leftChild.aabbMinAndLeftChild.xyz, leftChild.aabbMaxAndRightChild.xyz);
            float rightChildDistance = calculateDistanceToAABB3D(inverseRayDirection, ray.origin, rayTravelDistanceLimit, rightChild.aabbMinAndLeftChild.xyz, rightChild.aabbMaxAndRightChild.xyz);
//          float rightChildDistance = calculateDistanceToAABB3D(inverseRayDirection, ray.origin, rayTravelDistanceLimit, rightChild.aabbMinAndLeftChild.xyz, rightChild.aabbMaxAndRightChild.xyz);

            bool isLeftNearer = leftChildDistance < rightChildDistance;
//          bool isLeftNearer = leftChildDistance < rightChildDistance;
            float nearChildDistance = isLeftNearer ? leftChildDistance : rightChildDistance;
//          float nearChildDistance = isLeftNearer ? leftChildDistance : rightChildDistance;
            float farChildDistance = isLeftNearer ? rightChildDistance : leftChildDistance;
//          float farChildDistance = isLeftNearer ? rightChildDistance : leftChildDistance;
            int nearChildIndex = isLeftNearer ? leftChildIndex : rightChildIndex;
//          int nearChildIndex = isLeftNearer ? leftChildIndex : rightChildIndex;
            int farChildIndex = isLeftNearer ? rightChildIndex : leftChildIndex;
//          int farChildIndex = isLeftNearer ? rightChildIndex : leftChildIndex;

            if (nearChildDistance < MISS_DISTANCE) {
//          if (nearChildDistance < MISS_DISTANCE) {
                if (farChildDistance < MISS_DISTANCE && traversalStackPointer < 32) {
//              if (farChildDistance < MISS_DISTANCE && traversalStackPointer < 32) {
                    traversalStack[traversalStackPointer++] = farChildIndex;
//                  traversalStack[traversalStackPointer++] = farChildIndex;
                }
//              }
                currentNodeIndex = nearChildIndex;
//              currentNodeIndex = nearChildIndex;
            } else {
//          } else {
                if (traversalStackPointer == 0) break;
//              if (traversalStackPointer == 0) break;
                currentNodeIndex = traversalStack[--traversalStackPointer];
//              currentNodeIndex = traversalStack[--traversalStackPointer];
            }
//          }
        }
//      }
        return false;
//      return false;
    }
//  }

    // BVH Nearest Hit Query (Closest-Hit Traversal): a stack-based search for the single closest intersection along a ray. As each nearer surface is discovered it shrinks the interval's upper bound to that hit distance, so every subsequent node-box and triangle test culls anything lying farther away; ordering child pushes by entry distance (nearest walked directly, farther pushed with its entry distance) avoids redundant node reloads and AABB re-tests. Once the stack drains, a final pass reconstructs the winning hit's interpolated UVs, normals, and tangents to feed the shading model.
//  // BVH Nearest Hit Query (Closest-Hit Traversal): a stack-based search for the single closest intersection along a ray. As each nearer surface is discovered it shrinks the interval's upper bound to that hit distance, so every subsequent node-box and triangle test culls anything lying farther away; ordering child pushes by entry distance (nearest walked directly, farther pushed with its entry distance) avoids redundant node reloads and AABB re-tests. Once the stack drains, a final pass reconstructs the winning hit's interpolated UVs, normals, and tangents to feed the shading model.
    RayHitResult traverseBVHClosestHit(Ray ray, Interval rayTravelDistanceLimit) {
//  RayHitResult traverseBVHClosestHit(Ray ray, Interval rayTravelDistanceLimit) {
        RayHitResult closestHitResult;
//      RayHitResult closestHitResult;
        closestHitResult.hitTriangleIndex = -1;
//      closestHitResult.hitTriangleIndex = -1;
        closestHitResult.hitDistance = rayTravelDistanceLimit.max; // Initialize with max
//      closestHitResult.hitDistance = rayTravelDistanceLimit.max; // Initialize with max
        float closestHitDistance = rayTravelDistanceLimit.max;
//      float closestHitDistance = rayTravelDistanceLimit.max;
        // A NaN ray fails every triangle test but passes every box test (min/max drop the NaN), so it would walk the whole tree and stall its warp; it cannot hit anything, so return immediately.
//      // A NaN ray fails every triangle test but passes every box test (min/max drop the NaN), so it would walk the whole tree and stall its warp; it cannot hit anything, so return immediately.
        if (any(isnan(ray.origin)) || any(isnan(ray.direction))) {
//      if (any(isnan(ray.origin)) || any(isnan(ray.direction))) {
            return closestHitResult;
//          return closestHitResult;
        }
//      }

        float3 directionSign = sign(ray.direction);
//      float3 directionSign = sign(ray.direction);
        directionSign += 1.0 - abs(directionSign);
//      directionSign += 1.0 - abs(directionSign);
        float3 safeRayDirection = ray.direction + step(abs(ray.direction), float3(1e-8)) * directionSign * 1e-8;
//      float3 safeRayDirection = ray.direction + step(abs(ray.direction), float3(1e-8)) * directionSign * 1e-8;
        float3 inverseRayDirection = 1.0 / safeRayDirection;
//      float3 inverseRayDirection = 1.0 / safeRayDirection;
        int traversalStack[32];
//      int traversalStack[32];
        float distStack[32];
//      float distStack[32];
        traversalStack[0] = 0;
//      traversalStack[0] = 0;
        distStack[0] = 0.0;
//      distStack[0] = 0.0;
        int traversalStackPointer = 0;
//      int traversalStackPointer = 0;

        Node rootNode = nodes[0];
//      Node rootNode = nodes[0];
        if (!intersectAABB_Interval(inverseRayDirection, ray.origin, rayTravelDistanceLimit, rootNode.aabbMinAndLeftChild.xyz, rootNode.aabbMaxAndRightChild.xyz)) {
//      if (!intersectAABB_Interval(inverseRayDirection, ray.origin, rayTravelDistanceLimit, rootNode.aabbMinAndLeftChild.xyz, rootNode.aabbMaxAndRightChild.xyz)) {
            return closestHitResult;
//          return closestHitResult;
        }
//      }
        int currentNodeIndex = 0;
//      int currentNodeIndex = 0;

        while (true) {
//      while (true) {
            Node currentNode = nodes[currentNodeIndex];
//          Node currentNode = nodes[currentNodeIndex];

            Interval currentDistanceLimit;
//          Interval currentDistanceLimit;
            currentDistanceLimit.min = rayTravelDistanceLimit.min;
//          currentDistanceLimit.min = rayTravelDistanceLimit.min;
            currentDistanceLimit.max = closestHitDistance;
//          currentDistanceLimit.max = closestHitDistance;

            if (currentNode.aabbMinAndLeftChild.w < 0.0) { // Leaf
//          if (currentNode.aabbMinAndLeftChild.w < 0.0) { // Leaf
                int leafTriangleIndex = int(currentNode.aabbMaxAndRightChild.w);
//              int leafTriangleIndex = int(currentNode.aabbMaxAndRightChild.w);
                RayHitResult candidateHit = intersectTriangleClosestHit(ray, leafTriangleIndex, currentDistanceLimit);
//              RayHitResult candidateHit = intersectTriangleClosestHit(ray, leafTriangleIndex, currentDistanceLimit);
                if (candidateHit.hitTriangleIndex != -1) {
//              if (candidateHit.hitTriangleIndex != -1) {
                    closestHitResult = candidateHit;
//                  closestHitResult = candidateHit;
                    closestHitDistance = candidateHit.hitDistance;
//                  closestHitDistance = candidateHit.hitDistance;
                }
//              }
                bool foundNext = false;
//              bool foundNext = false;
                while (traversalStackPointer > 0) {
//              while (traversalStackPointer > 0) {
                    traversalStackPointer--;
//                  traversalStackPointer--;
                    if (distStack[traversalStackPointer] < closestHitDistance) {
//                  if (distStack[traversalStackPointer] < closestHitDistance) {
                        currentNodeIndex = traversalStack[traversalStackPointer];
//                      currentNodeIndex = traversalStack[traversalStackPointer];
                        foundNext = true;
//                      foundNext = true;
                        break;
//                      break;
                    }
//                  }
                }
//              }
                if (!foundNext) break;
//              if (!foundNext) break;
                continue;
//              continue;
            }
//          }

            // Internal
//          // Internal
            int leftChildIndex = int(currentNode.aabbMinAndLeftChild.w);
//          int leftChildIndex = int(currentNode.aabbMinAndLeftChild.w);
            int rightChildIndex = int(currentNode.aabbMaxAndRightChild.w);
//          int rightChildIndex = int(currentNode.aabbMaxAndRightChild.w);
            Node leftChild = nodes[leftChildIndex];
//          Node leftChild = nodes[leftChildIndex];
            Node rightChild = nodes[rightChildIndex];
//          Node rightChild = nodes[rightChildIndex];

            float leftChildDistance = calculateDistanceToAABB3D(inverseRayDirection, ray.origin, currentDistanceLimit, leftChild.aabbMinAndLeftChild.xyz, leftChild.aabbMaxAndRightChild.xyz);
//          float leftChildDistance = calculateDistanceToAABB3D(inverseRayDirection, ray.origin, currentDistanceLimit, leftChild.aabbMinAndLeftChild.xyz, leftChild.aabbMaxAndRightChild.xyz);
            float rightChildDistance = calculateDistanceToAABB3D(inverseRayDirection, ray.origin, currentDistanceLimit, rightChild.aabbMinAndLeftChild.xyz, rightChild.aabbMaxAndRightChild.xyz);
//          float rightChildDistance = calculateDistanceToAABB3D(inverseRayDirection, ray.origin, currentDistanceLimit, rightChild.aabbMinAndLeftChild.xyz, rightChild.aabbMaxAndRightChild.xyz);

            bool isLeftNearer = leftChildDistance < rightChildDistance;
//          bool isLeftNearer = leftChildDistance < rightChildDistance;
            float nearChildDistance = isLeftNearer ? leftChildDistance : rightChildDistance;
//          float nearChildDistance = isLeftNearer ? leftChildDistance : rightChildDistance;
            float farChildDistance = isLeftNearer ? rightChildDistance : leftChildDistance;
//          float farChildDistance = isLeftNearer ? rightChildDistance : leftChildDistance;
            int nearChildIndex = isLeftNearer ? leftChildIndex : rightChildIndex;
//          int nearChildIndex = isLeftNearer ? leftChildIndex : rightChildIndex;
            int farChildIndex = isLeftNearer ? rightChildIndex : leftChildIndex;
//          int farChildIndex = isLeftNearer ? rightChildIndex : leftChildIndex;

            if (nearChildDistance < closestHitDistance) {
//          if (nearChildDistance < closestHitDistance) {
                if (farChildDistance < closestHitDistance && traversalStackPointer < 32) {
//              if (farChildDistance < closestHitDistance && traversalStackPointer < 32) {
                    traversalStack[traversalStackPointer] = farChildIndex;
//                  traversalStack[traversalStackPointer] = farChildIndex;
                    distStack[traversalStackPointer] = farChildDistance;
//                  distStack[traversalStackPointer] = farChildDistance;
                    traversalStackPointer++;
//                  traversalStackPointer++;
                }
//              }
                currentNodeIndex = nearChildIndex;
//              currentNodeIndex = nearChildIndex;
            } else {
//          } else {
                bool foundNext = false;
//              bool foundNext = false;
                while (traversalStackPointer > 0) {
//              while (traversalStackPointer > 0) {
                    traversalStackPointer--;
//                  traversalStackPointer--;
                    if (distStack[traversalStackPointer] < closestHitDistance) {
//                  if (distStack[traversalStackPointer] < closestHitDistance) {
                        currentNodeIndex = traversalStack[traversalStackPointer];
//                      currentNodeIndex = traversalStack[traversalStackPointer];
                        foundNext = true;
//                      foundNext = true;
                        break;
//                      break;
                    }
//                  }
                }
//              }
                if (!foundNext) break;
//              if (!foundNext) break;
            }
//          }
        }
//      }

        if (closestHitResult.hitTriangleIndex != -1) {
//      if (closestHitResult.hitTriangleIndex != -1) {
            float barycentricU = closestHitResult.hitSurfaceTexcoord.x;
//          float barycentricU = closestHitResult.hitSurfaceTexcoord.x;
            float barycentricV = closestHitResult.hitSurfaceTexcoord.y;
//          float barycentricV = closestHitResult.hitSurfaceTexcoord.y;
            int hitTriangleIndex = closestHitResult.hitTriangleIndex;
//          int hitTriangleIndex = closestHitResult.hitTriangleIndex;
            int vertexBaseIndex = hitTriangleIndex * 3;
//          int vertexBaseIndex = hitTriangleIndex * 3;

            // Interpolate UVs
//          // Interpolate UVs
            float2 texcoord0 = float2(vertices[vertexBaseIndex + 0].positionAndTexcoordU.w, vertices[vertexBaseIndex + 0].normalAndTexcoordV.w);
//          float2 texcoord0 = float2(vertices[vertexBaseIndex + 0].positionAndTexcoordU.w, vertices[vertexBaseIndex + 0].normalAndTexcoordV.w);
            float2 texcoord1 = float2(vertices[vertexBaseIndex + 1].positionAndTexcoordU.w, vertices[vertexBaseIndex + 1].normalAndTexcoordV.w);
//          float2 texcoord1 = float2(vertices[vertexBaseIndex + 1].positionAndTexcoordU.w, vertices[vertexBaseIndex + 1].normalAndTexcoordV.w);
            float2 texcoord2 = float2(vertices[vertexBaseIndex + 2].positionAndTexcoordU.w, vertices[vertexBaseIndex + 2].normalAndTexcoordV.w);
//          float2 texcoord2 = float2(vertices[vertexBaseIndex + 2].positionAndTexcoordU.w, vertices[vertexBaseIndex + 2].normalAndTexcoordV.w);
            closestHitResult.hitSurfaceTexcoord = (1.0 - barycentricU - barycentricV) * texcoord0 + barycentricU * texcoord1 + barycentricV * texcoord2;
//          closestHitResult.hitSurfaceTexcoord = (1.0 - barycentricU - barycentricV) * texcoord0 + barycentricU * texcoord1 + barycentricV * texcoord2;

            // Interpolate Normals (guard zero-length cancellation against NaN)
//          // Interpolate Normals (guard zero-length cancellation against NaN)
            float3 normal0 = vertices[vertexBaseIndex + 0].normalAndTexcoordV.xyz;
//          float3 normal0 = vertices[vertexBaseIndex + 0].normalAndTexcoordV.xyz;
            float3 normal1 = vertices[vertexBaseIndex + 1].normalAndTexcoordV.xyz;
//          float3 normal1 = vertices[vertexBaseIndex + 1].normalAndTexcoordV.xyz;
            float3 normal2 = vertices[vertexBaseIndex + 2].normalAndTexcoordV.xyz;
//          float3 normal2 = vertices[vertexBaseIndex + 2].normalAndTexcoordV.xyz;
            float3 interpolatedNormal = (1.0 - barycentricU - barycentricV) * normal0 + barycentricU * normal1 + barycentricV * normal2;
//          float3 interpolatedNormal = (1.0 - barycentricU - barycentricV) * normal0 + barycentricU * normal1 + barycentricV * normal2;
            float interpolatedNormalLenSq = dot(interpolatedNormal, interpolatedNormal);
//          float interpolatedNormalLenSq = dot(interpolatedNormal, interpolatedNormal);
            if (interpolatedNormalLenSq > 1.0e-12) {
//          if (interpolatedNormalLenSq > 1.0e-12) {
                closestHitResult.hitSurfaceNormal = interpolatedNormal * rsqrt(interpolatedNormalLenSq);
//              closestHitResult.hitSurfaceNormal = interpolatedNormal * rsqrt(interpolatedNormalLenSq);
            } else {
//          } else {
                float3 v0 = vertices[vertexBaseIndex + 0].positionAndTexcoordU.xyz;
//              float3 v0 = vertices[vertexBaseIndex + 0].positionAndTexcoordU.xyz;
                float3 v1 = vertices[vertexBaseIndex + 1].positionAndTexcoordU.xyz;
//              float3 v1 = vertices[vertexBaseIndex + 1].positionAndTexcoordU.xyz;
                float3 v2 = vertices[vertexBaseIndex + 2].positionAndTexcoordU.xyz;
//              float3 v2 = vertices[vertexBaseIndex + 2].positionAndTexcoordU.xyz;
                float3 geoFaceNormal = cross(v1 - v0, v2 - v0);
//              float3 geoFaceNormal = cross(v1 - v0, v2 - v0);
                float geoFaceNormalLenSq = dot(geoFaceNormal, geoFaceNormal);
//              float geoFaceNormalLenSq = dot(geoFaceNormal, geoFaceNormal);
                closestHitResult.hitSurfaceNormal = (geoFaceNormalLenSq > 1.0e-12) ? (geoFaceNormal * rsqrt(geoFaceNormalLenSq)) : float3(0.0, 1.0, 0.0);
//              closestHitResult.hitSurfaceNormal = (geoFaceNormalLenSq > 1.0e-12) ? (geoFaceNormal * rsqrt(geoFaceNormalLenSq)) : float3(0.0, 1.0, 0.0);
            }
//          }

            // Interpolate Tangents (guard zero-length cancellation against NaN)
//          // Interpolate Tangents (guard zero-length cancellation against NaN)
            float3 tangent0 = vertices[vertexBaseIndex + 0].tangentAndMaterialIndex.xyz;
//          float3 tangent0 = vertices[vertexBaseIndex + 0].tangentAndMaterialIndex.xyz;
            float3 tangent1 = vertices[vertexBaseIndex + 1].tangentAndMaterialIndex.xyz;
//          float3 tangent1 = vertices[vertexBaseIndex + 1].tangentAndMaterialIndex.xyz;
            float3 tangent2 = vertices[vertexBaseIndex + 2].tangentAndMaterialIndex.xyz;
//          float3 tangent2 = vertices[vertexBaseIndex + 2].tangentAndMaterialIndex.xyz;
            float3 interpolatedTangent = (1.0 - barycentricU - barycentricV) * tangent0 + barycentricU * tangent1 + barycentricV * tangent2;
//          float3 interpolatedTangent = (1.0 - barycentricU - barycentricV) * tangent0 + barycentricU * tangent1 + barycentricV * tangent2;
            float interpolatedTangentLenSq = dot(interpolatedTangent, interpolatedTangent);
//          float interpolatedTangentLenSq = dot(interpolatedTangent, interpolatedTangent);
            closestHitResult.hitSurfaceTangent = (interpolatedTangentLenSq > 1.0e-12) ? (interpolatedTangent * rsqrt(interpolatedTangentLenSq)) : float3(1.0, 0.0, 0.0);
//          closestHitResult.hitSurfaceTangent = (interpolatedTangentLenSq > 1.0e-12) ? (interpolatedTangent * rsqrt(interpolatedTangentLenSq)) : float3(1.0, 0.0, 0.0);
        }
//      }

        return closestHitResult;
//      return closestHitResult;
    }
//  }

    float3 sampleGGX(float3 normal, float roughness) {
//  float3 sampleGGX(float3 normal, float roughness) {
        float randomAzimuth = rand();
//      float randomAzimuth = rand();
        // Clamp randomElevation to prevent NaN/Inf in GGX sampling
//      // Clamp randomElevation to prevent NaN/Inf in GGX sampling
        float randomElevation = clamp(rand(), 0.0, EPSILON_RAND);
//      float randomElevation = clamp(rand(), 0.0, EPSILON_RAND);

        float alphaRoughness = roughness * roughness;
//      float alphaRoughness = roughness * roughness;
        float azimuthAngle = 2.0 * PI * randomAzimuth;
//      float azimuthAngle = 2.0 * PI * randomAzimuth;
        float cosElevation = sqrt((1.0 - randomElevation) / (1.0 + (alphaRoughness * alphaRoughness - 1.0) * randomElevation));
//      float cosElevation = sqrt((1.0 - randomElevation) / (1.0 + (alphaRoughness * alphaRoughness - 1.0) * randomElevation));
        // Rounding can push cosElevation one ulp past 1 on rough surfaces; clamp so sqrt never returns NaN (a NaN direction makes the BVH walk visit every node).
//      // Rounding can push cosElevation one ulp past 1 on rough surfaces; clamp so sqrt never returns NaN (a NaN direction makes the BVH walk visit every node).
        float sinElevation = sqrt(max(0.0, 1.0 - cosElevation * cosElevation));
//      float sinElevation = sqrt(max(0.0, 1.0 - cosElevation * cosElevation));

        float localX = sinElevation * cos(azimuthAngle);
//      float localX = sinElevation * cos(azimuthAngle);
        float localY = sinElevation * sin(azimuthAngle);
//      float localY = sinElevation * sin(azimuthAngle);
        float localZ = cosElevation;
//      float localZ = cosElevation;

        // Tangent space basis construction (orthonormal basis); keep a generous gimbal threshold separate from EPSILON_RAND
//      // Tangent space basis construction (orthonormal basis); keep a generous gimbal threshold separate from EPSILON_RAND
        float3 basisHelper;
//      float3 basisHelper;
        if (abs(normal.z) < 0.999) {
//      if (abs(normal.z) < 0.999) {
            basisHelper = float3(0.0, 0.0, 1.0);
//          basisHelper = float3(0.0, 0.0, 1.0);
        } else {
//      } else {
            basisHelper = float3(1.0, 0.0, 0.0);
//          basisHelper = float3(1.0, 0.0, 0.0);
        }
//      }
        float3 tangentAxis = normalize(cross(basisHelper, normal));
//      float3 tangentAxis = normalize(cross(basisHelper, normal));
        float3 bitangentAxis = cross(normal, tangentAxis);
//      float3 bitangentAxis = cross(normal, tangentAxis);

        // Transform the sampled half-vector to world space
//      // Transform the sampled half-vector to world space
        return normalize(tangentAxis * localX + bitangentAxis * localY + normal * localZ);
//      return normalize(tangentAxis * localX + bitangentAxis * localY + normal * localZ);
    }
//  }

    float3 reflectPrincipled(float3 incomingVector, float3 normal) {
//  float3 reflectPrincipled(float3 incomingVector, float3 normal) {
        return incomingVector - 2.0 * dot(incomingVector, normal) * normal;
//      return incomingVector - 2.0 * dot(incomingVector, normal) * normal;
    }
//  }

    float3 refractPrincipled(float3 incomingVector, float3 normal, float etaRatioOfIncidenceOverTransmission, float cosIncidentAngle, float sinTransmittedAngleSquared) {
//  float3 refractPrincipled(float3 incomingVector, float3 normal, float etaRatioOfIncidenceOverTransmission, float cosIncidentAngle, float sinTransmittedAngleSquared) {
        float cosTransmittedAngle = sqrt(max(0.0, 1.0 - sinTransmittedAngleSquared));
//      float cosTransmittedAngle = sqrt(max(0.0, 1.0 - sinTransmittedAngleSquared));
        float3 refractedDirection = normalize(etaRatioOfIncidenceOverTransmission * incomingVector + (etaRatioOfIncidenceOverTransmission * cosIncidentAngle - cosTransmittedAngle) * normal);
//      float3 refractedDirection = normalize(etaRatioOfIncidenceOverTransmission * incomingVector + (etaRatioOfIncidenceOverTransmission * cosIncidentAngle - cosTransmittedAngle) * normal);
        return refractedDirection;
//      return refractedDirection;
    }
//  }


    // Fused BSDF + PDF Evaluation: returns the bidirectional reflectance value f_r for a given view/light direction pair (the per-steradian throughput, before any cosine or PDF weighting) and, through the out parameter, the matching importance-sampling PDF. The BSDF sums a Disney diffuse lobe with a Cook-Torrance specular term — the GGX distribution D, the Smith geometry factor G, and the Schlick Fresnel F combined as D·F·G / (4·N·V·N·L) — where Fresnel partitions energy between the lobes and the metallic mask removes the diffuse component from conductors. Every scatter and NEE sample needs both the value and the PDF, so fusing them shares the half-vector, dot products, Fresnel and GGX D terms the previously separate routines each recomputed, halving the per-sample shading math without changing a single term of either result.
//  // Fused BSDF + PDF Evaluation: returns the bidirectional reflectance value f_r for a given view/light direction pair (the per-steradian throughput, before any cosine or PDF weighting) and, through the out parameter, the matching importance-sampling PDF. The BSDF sums a Disney diffuse lobe with a Cook-Torrance specular term — the GGX distribution D, the Smith geometry factor G, and the Schlick Fresnel F combined as D·F·G / (4·N·V·N·L) — where Fresnel partitions energy between the lobes and the metallic mask removes the diffuse component from conductors. Every scatter and NEE sample needs both the value and the PDF, so fusing them shares the half-vector, dot products, Fresnel and GGX D terms the previously separate routines each recomputed, halving the per-sample shading math without changing a single term of either result.

    float calculateLuminance(float3 color) {
//  float calculateLuminance(float3 color) {
        return dot(color, float3(0.2126, 0.7152, 0.0722));
//      return dot(color, float3(0.2126, 0.7152, 0.0722));
    }
//  }

    // Variable Rate Tracing (VRT) rate classification and temporal allocation.
//  // Variable Rate Tracing (VRT) rate classification and temporal allocation.
    // The rate encodes how many pixels share a single traced ray: 1x1 spends the full ray budget,
//  // The rate encodes how many pixels share a single traced ray: 1x1 spends the full ray budget,
    // 4x4 spends 1/16th of it, and the remaining pixels in a tile live off the ReSTIR history instead.
//  // 4x4 spends 1/16th of it, and the remaining pixels in a tile live off the ReSTIR history instead.
    uint classifyPixelTracingRate(float3 geometricNormal, float roughness, float metallic, float transmission, float emissive) {
//  uint classifyPixelTracingRate(float3 geometricNormal, float roughness, float metallic, float transmission, float emissive) {
        if (uVRTEnabled == 0) {
//      if (uVRTEnabled == 0) {
            return VRT_RATE_1X1;
//          return VRT_RATE_1X1;
        }
//      }

        // Specular reflections, glass transmission and smooth surfaces carry high-frequency detail: full rate.
//      // Specular reflections, glass transmission and smooth surfaces carry high-frequency detail: full rate.
        if (metallic > 0.1 || transmission > 0.0 || roughness < 0.25) {
//      if (metallic > 0.1 || transmission > 0.0 || roughness < 0.25) {
            return VRT_RATE_1X1;
//          return VRT_RATE_1X1;
        }
//      }

        // Direct emitters: full rate.
//      // Direct emitters: full rate.
        if (emissive > 0.0) {
//      if (emissive > 0.0) {
            return VRT_RATE_1X1;
//          return VRT_RATE_1X1;
        }
//      }

        // Planar diffuse geometry (floors, walls, ceilings) tolerates the coarsest rate.
//      // Planar diffuse geometry (floors, walls, ceilings) tolerates the coarsest rate.
        bool isCardinalPlane = (abs(geometricNormal.x) > 0.95 || abs(geometricNormal.y) > 0.95 || abs(geometricNormal.z) > 0.95);
//      bool isCardinalPlane = (abs(geometricNormal.x) > 0.95 || abs(geometricNormal.y) > 0.95 || abs(geometricNormal.z) > 0.95);

        if (roughness >= 0.5 && isCardinalPlane) {
//      if (roughness >= 0.5 && isCardinalPlane) {
            return VRT_RATE_4X4;
//          return VRT_RATE_4X4;
        }
//      }

        if (roughness >= 0.35) {
//      if (roughness >= 0.35) {
            return VRT_RATE_2X2;
//          return VRT_RATE_2X2;
        }
//      }

        if (abs(geometricNormal.y) > 0.9) {
//      if (abs(geometricNormal.y) > 0.9) {
            return VRT_RATE_2X1;
//          return VRT_RATE_2X1;
        }
//      }

        return VRT_RATE_2X2;
//      return VRT_RATE_2X2;
    }
//  }

    // Rotates which pixel inside a tile owns the ray this frame, so every pixel is refreshed over time.
//  // Rotates which pixel inside a tile owns the ray this frame, so every pixel is refreshed over time.
    bool isPixelActiveForVRT(uint pixelX, uint pixelY, uint rate, uint frameIndex) {
//  bool isPixelActiveForVRT(uint pixelX, uint pixelY, uint rate, uint frameIndex) {
        if (rate == VRT_RATE_2X1) {
//      if (rate == VRT_RATE_2X1) {
            uint tileId = pixelX / 2u;
//          uint tileId = pixelX / 2u;
            uint activeOffset = (frameIndex + tileId) % 2u;
//          uint activeOffset = (frameIndex + tileId) % 2u;
            return (pixelX % 2u) == activeOffset;
//          return (pixelX % 2u) == activeOffset;
        }
//      }
        if (rate == VRT_RATE_1X2) {
//      if (rate == VRT_RATE_1X2) {
            uint tileId = pixelY / 2u;
//          uint tileId = pixelY / 2u;
            uint activeOffset = (frameIndex + tileId) % 2u;
//          uint activeOffset = (frameIndex + tileId) % 2u;
            return (pixelY % 2u) == activeOffset;
//          return (pixelY % 2u) == activeOffset;
        }
//      }
        if (rate == VRT_RATE_2X2) {
//      if (rate == VRT_RATE_2X2) {
            uint tileX = pixelX / 2u;
//          uint tileX = pixelX / 2u;
            uint tileY = pixelY / 2u;
//          uint tileY = pixelY / 2u;
            uint subPixel = (pixelY % 2u) * 2u + (pixelX % 2u);
//          uint subPixel = (pixelY % 2u) * 2u + (pixelX % 2u);
            uint dither = (tileX * 3u + tileY * 7u) % 4u;
//          uint dither = (tileX * 3u + tileY * 7u) % 4u;
            uint activeSub = (frameIndex + dither) % 4u;
//          uint activeSub = (frameIndex + dither) % 4u;
            return subPixel == activeSub;
//          return subPixel == activeSub;
        }
//      }
        if (rate == VRT_RATE_4X4) {
//      if (rate == VRT_RATE_4X4) {
            uint tileX = pixelX / 4u;
//          uint tileX = pixelX / 4u;
            uint tileY = pixelY / 4u;
//          uint tileY = pixelY / 4u;
            uint subPixel = (pixelY % 4u) * 4u + (pixelX % 4u);
//          uint subPixel = (pixelY % 4u) * 4u + (pixelX % 4u);
            uint dither = (tileX * 7u + tileY * 11u) % 16u;
//          uint dither = (tileX * 7u + tileY * 11u) % 16u;
            uint activeSub = (frameIndex * 3u + dither) % 16u;
//          uint activeSub = (frameIndex * 3u + dither) % 16u;
            return subPixel == activeSub;
//          return subPixel == activeSub;
        }
//      }
        return true;
//      return true;
    }
//  }

    // Heatmap colours matching the Experiment001 legend: red 1x1, yellow 2x1/1x2, green 2x2, blue 4x4.
//  // Heatmap colours matching the Experiment001 legend: red 1x1, yellow 2x1/1x2, green 2x2, blue 4x4.
    float3 visualizeTracingRate(uint rate, bool isActiveTrace) {
//  float3 visualizeTracingRate(uint rate, bool isActiveTrace) {
        float3 heatColor = float3(0.9, 0.15, 0.15);
//      float3 heatColor = float3(0.9, 0.15, 0.15);
        if (rate == VRT_RATE_2X1 || rate == VRT_RATE_1X2) {
//      if (rate == VRT_RATE_2X1 || rate == VRT_RATE_1X2) {
            heatColor = float3(0.95, 0.85, 0.1);
//          heatColor = float3(0.95, 0.85, 0.1);
        } else if (rate == VRT_RATE_2X2) {
//      } else if (rate == VRT_RATE_2X2) {
            heatColor = float3(0.1, 0.85, 0.25);
//          heatColor = float3(0.1, 0.85, 0.25);
        } else if (rate == VRT_RATE_4X4) {
//      } else if (rate == VRT_RATE_4X4) {
            heatColor = float3(0.15, 0.55, 1.0);
//          heatColor = float3(0.15, 0.55, 1.0);
        }
//      }
        if (isActiveTrace) {
//      if (isActiveTrace) {
            heatColor = min(heatColor + float3(0.3, 0.3, 0.3), float3(1.0));
//          heatColor = min(heatColor + float3(0.3, 0.3, 0.3), float3(1.0));
        } else {
//      } else {
            heatColor *= 0.55;
//          heatColor *= 0.55;
        }
//      }
        return heatColor;
//      return heatColor;
    }
//  }
    // Stochastic Importance Sampling: chooses a secondary ray direction by first stochastically picking a lobe — Fresnel-weighted specular, diffuse, or transmission — then sampling that lobe according to its matching BSDF PDF: GGX half-vectors for specular reflection and refraction, a cosine-weighted hemisphere for diffuse. Concentrating samples where the integrand is large minimizes Monte Carlo variance. It also resolves Walter-style microfacet refraction with a total-internal-reflection fallback, returns the path throughput f·cos θ / pdf folded into a single attenuation, and flags delta (perfectly specular/transmissive) bounces so the integrator skips Next Event Estimation on them.
//  // Stochastic Importance Sampling: chooses a secondary ray direction by first stochastically picking a lobe — Fresnel-weighted specular, diffuse, or transmission — then sampling that lobe according to its matching BSDF PDF: GGX half-vectors for specular reflection and refraction, a cosine-weighted hemisphere for diffuse. Concentrating samples where the integrand is large minimizes Monte Carlo variance. It also resolves Walter-style microfacet refraction with a total-internal-reflection fallback, returns the path throughput f·cos θ / pdf folded into a single attenuation, and flags delta (perfectly specular/transmissive) bounces so the integrator skips Next Event Estimation on them.
    bool scatterPrincipled(Ray incomingRay, RayHitResult hitResult, Material material, float pathRoughnessFloor, bool isPrimaryHit, out float3 outAlbedo, out float outRoughness, out float outMetallic, out float outTransmission, out float3 outShadingNormal, out float3 outEmission, out float3 outScatteredDirection, out float3 outAttenuation, out float outPdf, out bool outIsDelta) {
//  bool scatterPrincipled(Ray incomingRay, RayHitResult hitResult, Material material, float pathRoughnessFloor, bool isPrimaryHit, out float3 outAlbedo, out float outRoughness, out float outMetallic, out float outTransmission, out float3 outShadingNormal, out float3 outEmission, out float3 outScatteredDirection, out float3 outAttenuation, out float outPdf, out bool outIsDelta) {
        outScatteredDirection = float3(0.0);
//      outScatteredDirection = float3(0.0);
        outAttenuation = float3(0.0);
//      outAttenuation = float3(0.0);
        outEmission = float3(0.0);
//      outEmission = float3(0.0);
        outPdf = 0.0;
//      outPdf = 0.0;
        outIsDelta = false;
//      outIsDelta = false;
        // Seeded from the raw scalar so the value is defined on every early return below; the packed
//      // Seeded from the raw scalar so the value is defined on every early return below; the packed
        // ORM fetch further down overwrites it with the texture-resolved value where a map exists.
//      // ORM fetch further down overwrites it with the texture-resolved value where a map exists.
        outTransmission = material.transmission;
//      outTransmission = material.transmission;

        // Check texture indices
//      // Check texture indices
        float3 albedo = material.albedo.rgb;
//      float3 albedo = material.albedo.rgb;
        float roughness = material.roughness;
//      float roughness = material.roughness;
        float metallic = material.metallic;
//      float metallic = material.metallic;

        // Texture Sampling (using textureLod for Compute Shader safety)
//      // Texture Sampling (using textureLod for Compute Shader safety)
        // Primary hits match restir_di_cs.slang's ray-cone LOD for ORM/normal maps (keeping L2 cache hit rate high
//      // Primary hits match restir_di_cs.slang's ray-cone LOD for ORM/normal maps (keeping L2 cache hit rate high
        // and ReSTIR target/integrand surfaces aligned), while emissive maps stay sharp at the distance LOD.
//      // and ReSTIR target/integrand surfaces aligned), while emissive maps stay sharp at the distance LOD.
        float emissiveLodLevel = max(0.0, log2(max(hitResult.hitDistance * 0.1, 1.0e-6)));
//      float emissiveLodLevel = max(0.0, log2(max(hitResult.hitDistance * 0.1, 1.0e-6)));
        float textureLodLevel = emissiveLodLevel;
//      float textureLodLevel = emissiveLodLevel;
        if (isPrimaryHit && uRayConeTexelScale > 0.0) {
//      if (isPrimaryHit && uRayConeTexelScale > 0.0) {
            float uvMaxScale = max(abs(material.uvScale.x), abs(material.uvScale.y));
//          float uvMaxScale = max(abs(material.uvScale.x), abs(material.uvScale.y));
            float grazingFactor = max(abs(dot(hitResult.hitSurfaceNormal, -incomingRay.direction)), 0.25);
//          float grazingFactor = max(abs(dot(hitResult.hitSurfaceNormal, -incomingRay.direction)), 0.25);
            float texelFootprint = (hitResult.hitDistance * uRayConeTexelScale * uvMaxScale) / grazingFactor;
//          float texelFootprint = (hitResult.hitDistance * uRayConeTexelScale * uvMaxScale) / grazingFactor;
            textureLodLevel = clamp(log2(max(texelFootprint, 1.0)), 0.0, 6.0);
//          textureLodLevel = clamp(log2(max(texelFootprint, 1.0)), 0.0, 6.0);
        }
//      }
        float2 scaledTexcoord = hitResult.hitSurfaceTexcoord * material.uvScale;
//      float2 scaledTexcoord = hitResult.hitSurfaceTexcoord * material.uvScale;

        if (material.textureIndexAlbedo > -0.5) {
//      if (material.textureIndexAlbedo > -0.5) {
            // Albedo is stored sRGB-encoded in 8-bit; decode to linear here
//          // Albedo is stored sRGB-encoded in 8-bit; decode to linear here
            albedo *= pow(uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexAlbedo), textureLodLevel).rgb, float3(2.2));
//          albedo *= pow(uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexAlbedo), textureLodLevel).rgb, float3(2.2));
        }
//      }
        float sampledOrmLayer = -10.0;
//      float sampledOrmLayer = -10.0;
        float4 cachedOrm = float4(0.0);
//      float4 cachedOrm = float4(0.0);
        if (material.textureIndexRoughness > -0.5) {
//      if (material.textureIndexRoughness > -0.5) {
            // Packed ORM layer: roughness is in the R channel
//          // Packed ORM layer: roughness is in the R channel
            sampledOrmLayer = material.textureIndexRoughness;
//          sampledOrmLayer = material.textureIndexRoughness;
            cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
//          cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
            roughness = cachedOrm.r;
//          roughness = cachedOrm.r;
        }
//      }
        if (material.textureIndexMetallic > -0.5) {
//      if (material.textureIndexMetallic > -0.5) {
            // Packed ORM layer: metallic is in the G channel
//          // Packed ORM layer: metallic is in the G channel
            if (abs(material.textureIndexMetallic - sampledOrmLayer) >= 0.25) {
//          if (abs(material.textureIndexMetallic - sampledOrmLayer) >= 0.25) {
                sampledOrmLayer = material.textureIndexMetallic;
//              sampledOrmLayer = material.textureIndexMetallic;
                cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
//              cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
            }
//          }
            metallic = cachedOrm.g;
//          metallic = cachedOrm.g;
        }
//      }

        if (material.textureIndexTransmission > -0.5) {
//      if (material.textureIndexTransmission > -0.5) {
            // Packed ORM layer: transmission is in the B channel
//          // Packed ORM layer: transmission is in the B channel
            float transTex = (abs(material.textureIndexTransmission - sampledOrmLayer) < 0.25)
//          float transTex = (abs(material.textureIndexTransmission - sampledOrmLayer) < 0.25)
                ? cachedOrm.b
//              ? cachedOrm.b
                : uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexTransmission), textureLodLevel).b;
//              : uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexTransmission), textureLodLevel).b;
            material.transmission *= transTex;
//          material.transmission *= transTex;
        }
//      }
        // Hand the resolved value back. computeMain() gates ReSTIR and the Neural Radiance Cache on it, and
//      // Hand the resolved value back. computeMain() gates ReSTIR and the Neural Radiance Cache on it, and
        // material.transmission there is only the raw scalar -- a 1.0 placeholder on any material that
//      // material.transmission there is only the raw scalar -- a 1.0 placeholder on any material that
        // carries a transmission map, exactly the trap already fixed for metallic and roughness.
//      // carries a transmission map, exactly the trap already fixed for metallic and roughness.
        outTransmission = material.transmission;
//      outTransmission = material.transmission;

        // Roughness annealing (SDS variance mitigation) is applied HERE, after the texture fetch: the old
//      // Roughness annealing (SDS variance mitigation) is applied HERE, after the texture fetch: the old
        // pre-scatter clamp in computeMain() was silently overwritten whenever a roughness texture was bound,
//      // pre-scatter clamp in computeMain() was silently overwritten whenever a roughness texture was bound,
        // so textured surfaces never annealed. Also clamp to MIN_ROUGHNESS to prevent division by zero
//      // so textured surfaces never annealed. Also clamp to MIN_ROUGHNESS to prevent division by zero
        // in the specular calculations.
//      // in the specular calculations.
        roughness = max(max(roughness, pathRoughnessFloor), MIN_ROUGHNESS);
//      roughness = max(max(roughness, pathRoughnessFloor), MIN_ROUGHNESS);

        if (material.textureIndexEmissive > -0.5) {
//      if (material.textureIndexEmissive > -0.5) {
            // Emissive is stored sRGB-encoded in 8-bit; decode to linear here
//          // Emissive is stored sRGB-encoded in 8-bit; decode to linear here
            outEmission = material.emissive * pow(uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexEmissive), emissiveLodLevel).rgb, float3(2.2));
//          outEmission = material.emissive * pow(uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexEmissive), emissiveLodLevel).rgb, float3(2.2));
        } else {
//      } else {
            outEmission = material.emissive * albedo;
//          outEmission = material.emissive * albedo;
        }
//      }

        if (outEmission.r > 0.0 || outEmission.g > 0.0 || outEmission.b > 0.0) {
//      if (outEmission.r > 0.0 || outEmission.g > 0.0 || outEmission.b > 0.0) {
            return false;
//          return false;
        }
//      }

        // Principled Logic
//      // Principled Logic

        // 1. Shading Normal Calculation (Normal Mapping)
//      // 1. Shading Normal Calculation (Normal Mapping)
        float3 shadingNormal = hitResult.hitSurfaceNormal;
//      float3 shadingNormal = hitResult.hitSurfaceNormal;

        if (material.textureIndexNormal > -0.5) {
//      if (material.textureIndexNormal > -0.5) {
            float3 tangentSpaceNormal = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexNormal), textureLodLevel).rgb;
//          float3 tangentSpaceNormal = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexNormal), textureLodLevel).rgb;
            tangentSpaceNormal = tangentSpaceNormal * 2.0 - 1.0;
//          tangentSpaceNormal = tangentSpaceNormal * 2.0 - 1.0;

            float3 normalizedShadingNormal = normalize(shadingNormal);
//          float3 normalizedShadingNormal = normalize(shadingNormal);
            float3 tangentVector = normalize(hitResult.hitSurfaceTangent);
//          float3 tangentVector = normalize(hitResult.hitSurfaceTangent);
            // Re-orthogonalize the tangent with respect to the shading normal
//          // Re-orthogonalize the tangent with respect to the shading normal
            float3 orthogonalizedTangent = tangentVector - dot(tangentVector, normalizedShadingNormal) * normalizedShadingNormal;
//          float3 orthogonalizedTangent = tangentVector - dot(tangentVector, normalizedShadingNormal) * normalizedShadingNormal;
            if (dot(orthogonalizedTangent, orthogonalizedTangent) > EPSILON_MATH) {
//          if (dot(orthogonalizedTangent, orthogonalizedTangent) > EPSILON_MATH) {
                tangentVector = normalize(orthogonalizedTangent);
//              tangentVector = normalize(orthogonalizedTangent);
            } else {
//          } else {
                // Fallback to avoid NaN if the tangent and normal are collinear
//              // Fallback to avoid NaN if the tangent and normal are collinear
                float3 basisHelper;
//              float3 basisHelper;
                if (abs(normalizedShadingNormal.z) < 0.999) {
//              if (abs(normalizedShadingNormal.z) < 0.999) {
                    basisHelper = float3(0.0, 0.0, 1.0);
//                  basisHelper = float3(0.0, 0.0, 1.0);
                } else {
//              } else {
                    basisHelper = float3(1.0, 0.0, 0.0);
//                  basisHelper = float3(1.0, 0.0, 0.0);
                }
//              }
                tangentVector = normalize(cross(basisHelper, normalizedShadingNormal));
//              tangentVector = normalize(cross(basisHelper, normalizedShadingNormal));
            }
//          }
            float3 bitangentVector = cross(normalizedShadingNormal, tangentVector);
//          float3 bitangentVector = cross(normalizedShadingNormal, tangentVector);
            // Slang matrix constructors take rows (GLSL mat3 takes columns), so the TBN basis vectors are laid in as rows and the tangent-space normal is multiplied from the left, which places them as the columns of the tangent-to-world transform.
//          // Slang matrix constructors take rows (GLSL mat3 takes columns), so the TBN basis vectors are laid in as rows and the tangent-space normal is multiplied from the left, which places them as the columns of the tangent-to-world transform.
            float3x3 tangentToWorldMatrix = float3x3(tangentVector, bitangentVector, normalizedShadingNormal);
//          float3x3 tangentToWorldMatrix = float3x3(tangentVector, bitangentVector, normalizedShadingNormal);

            shadingNormal = normalize(mul(tangentSpaceNormal, tangentToWorldMatrix));
//          shadingNormal = normalize(mul(tangentSpaceNormal, tangentToWorldMatrix));
        } else if (material.textureIndexNormal < -1.5) {
//      } else if (material.textureIndexNormal < -1.5) {
            shadingNormal = hitResult.hitSurfaceTangent;
//          shadingNormal = hitResult.hitSurfaceTangent;
        }
//      }

        // Store material properties for NEE
//      // Store material properties for NEE
        outAlbedo = albedo;
//      outAlbedo = albedo;
        outRoughness = roughness;
//      outRoughness = roughness;
        outMetallic = metallic;
//      outMetallic = metallic;
        // F0 calculation: 0.04 for dielectrics, albedo for metals
//      // F0 calculation: 0.04 for dielectrics, albedo for metals
        float3 reflectanceAtNormalIncidence = lerp(float3(F0_DEFAULT), albedo, metallic);
//      float3 reflectanceAtNormalIncidence = lerp(float3(F0_DEFAULT), albedo, metallic);

        // Fix normal map pointing away from incoming ray to prevent black fringes
//      // Fix normal map pointing away from incoming ray to prevent black fringes
        if (dot(shadingNormal, -incomingRay.direction) <= 0.0) {
//      if (dot(shadingNormal, -incomingRay.direction) <= 0.0) {
            shadingNormal = hitResult.hitSurfaceNormal;
//          shadingNormal = hitResult.hitSurfaceNormal;
        }
//      }

        outShadingNormal = shadingNormal;
//      outShadingNormal = shadingNormal;

        // Schlick's fresnel approximation (uses transmitted angle / 1.0 TIR when exiting a denser dielectric)
//      // Schlick's fresnel approximation (uses transmitted angle / 1.0 TIR when exiting a denser dielectric)
        float exitingIor = (!hitResult.isFrontFaceHit && material.transmission > 0.0) ? material.ior : 0.0;
//      float exitingIor = (!hitResult.isFrontFaceHit && material.transmission > 0.0) ? material.ior : 0.0;
        float cosIncidentAngle = clamp(dot(-incomingRay.direction, shadingNormal), 0.0, 1.0);
//      float cosIncidentAngle = clamp(dot(-incomingRay.direction, shadingNormal), 0.0, 1.0);
        float3 fresnelReflectance = evalDielectricFresnel(cosIncidentAngle, reflectanceAtNormalIncidence, exitingIor);
//      float3 fresnelReflectance = evalDielectricFresnel(cosIncidentAngle, reflectanceAtNormalIncidence, exitingIor);
        // Use average fresnel for importance sampling probability
//      // Use average fresnel for importance sampling probability
        float averageFresnel = (fresnelReflectance.r + fresnelReflectance.g + fresnelReflectance.b) / 3.0;
//      float averageFresnel = (fresnelReflectance.r + fresnelReflectance.g + fresnelReflectance.b) / 3.0;

        float randomLobeSelector = rand();
//      float randomLobeSelector = rand();

        // --- PATH A: METALLIC REFLECTION ---
//      // --- PATH A: METALLIC REFLECTION ---
        // Clamp specular probability to minimum 15% to eliminate dielectric fireflies caused by extremely low 1/PDF divisions;
//      // Clamp specular probability to minimum 15% to eliminate dielectric fireflies caused by extremely low 1/PDF divisions;
        // cap exiting-dielectric probability at 95% so rough microfacets below the critical angle still reach refraction.
//      // cap exiting-dielectric probability at 95% so rough microfacets below the critical angle still reach refraction.
        float specularSelectionProbability = max(lerp(averageFresnel, 1.0, metallic), 0.15);
//      float specularSelectionProbability = max(lerp(averageFresnel, 1.0, metallic), 0.15);
        if (exitingIor > 1.0 && metallic < 1.0) {
//      if (exitingIor > 1.0 && metallic < 1.0) {
            specularSelectionProbability = min(specularSelectionProbability, 0.95);
//          specularSelectionProbability = min(specularSelectionProbability, 0.95);
        }
//      }

        if (randomLobeSelector < specularSelectionProbability) {
//      if (randomLobeSelector < specularSelectionProbability) {
            // SPECULAR REFLECTION (METAL OR DIELECTRIC COAT)
//          // SPECULAR REFLECTION (METAL OR DIELECTRIC COAT)
            float3 microfacetNormal = sampleGGX(shadingNormal, roughness);
//          float3 microfacetNormal = sampleGGX(shadingNormal, roughness);
            float3 specularReflectedDirection = reflectPrincipled(incomingRay.direction, microfacetNormal);
//          float3 specularReflectedDirection = reflectPrincipled(incomingRay.direction, microfacetNormal);

            // Reject microfacet reflections falling below the shading hemisphere before normal-map horizon folding so flat rough surfaces stay energy-conserving.
//          // Reject microfacet reflections falling below the shading hemisphere before normal-map horizon folding so flat rough surfaces stay energy-conserving.
            if (dot(specularReflectedDirection, shadingNormal) <= 0.0) return false;
//          if (dot(specularReflectedDirection, shadingNormal) <= 0.0) return false;
            if (dot(specularReflectedDirection, hitResult.hitSurfaceNormal) <= 0.0) {
//          if (dot(specularReflectedDirection, hitResult.hitSurfaceNormal) <= 0.0) {
                specularReflectedDirection = normalize(specularReflectedDirection - 2.0 * dot(specularReflectedDirection, hitResult.hitSurfaceNormal) * hitResult.hitSurfaceNormal);
//              specularReflectedDirection = normalize(specularReflectedDirection - 2.0 * dot(specularReflectedDirection, hitResult.hitSurfaceNormal) * hitResult.hitSurfaceNormal);
                if (dot(specularReflectedDirection, shadingNormal) <= 0.0) return false;
//              if (dot(specularReflectedDirection, shadingNormal) <= 0.0) return false;
            }
//          }
            outScatteredDirection = specularReflectedDirection;
//          outScatteredDirection = specularReflectedDirection;
            float pdfValue;
//          float pdfValue;
            float3 bsdfValue = evalPrincipledBSDFAndPDF(incomingRay.direction, specularReflectedDirection, shadingNormal, albedo, roughness, metallic, material.transmission, pdfValue, exitingIor);
//          float3 bsdfValue = evalPrincipledBSDFAndPDF(incomingRay.direction, specularReflectedDirection, shadingNormal, albedo, roughness, metallic, material.transmission, pdfValue, exitingIor);
            float cosOutgoingAngle = max(dot(shadingNormal, specularReflectedDirection), 0.0);
//          float cosOutgoingAngle = max(dot(shadingNormal, specularReflectedDirection), 0.0);
            outAttenuation = bsdfValue * cosOutgoingAngle / max(pdfValue, EPSILON_MATH);
//          outAttenuation = bsdfValue * cosOutgoingAngle / max(pdfValue, EPSILON_MATH);
            outIsDelta = false;
//          outIsDelta = false;
            outPdf = pdfValue;
//          outPdf = pdfValue;
        } else {
//      } else {
            // --- PATH B: DIELECTRIC (DIFFUSE OR TRANSMISSION) ---
//          // --- PATH B: DIELECTRIC (DIFFUSE OR TRANSMISSION) ---

            // Re-normalize random variable for the next choice
//          // Re-normalize random variable for the next choice
            float remappedRandom = (randomLobeSelector - specularSelectionProbability) / (1.0 - specularSelectionProbability);
//          float remappedRandom = (randomLobeSelector - specularSelectionProbability) / (1.0 - specularSelectionProbability);

            if (material.transmission > 0.0 && remappedRandom < material.transmission) {
//          if (material.transmission > 0.0 && remappedRandom < material.transmission) {
                // TRANSMISSION (REFRACTION)
//              // TRANSMISSION (REFRACTION)
                float etaRatioOfIncidenceOverTransmission = 1.0 / material.ior;
//              float etaRatioOfIncidenceOverTransmission = 1.0 / material.ior;
                if (!hitResult.isFrontFaceHit) {
//              if (!hitResult.isFrontFaceHit) {
                    etaRatioOfIncidenceOverTransmission = material.ior;
//                  etaRatioOfIncidenceOverTransmission = material.ior;
                }
//              }

                float3 microfacetNormal = sampleGGX(shadingNormal, roughness);
//              float3 microfacetNormal = sampleGGX(shadingNormal, roughness);

                float cosIncidentAngleMicro = dot(-incomingRay.direction, microfacetNormal);
//              float cosIncidentAngleMicro = dot(-incomingRay.direction, microfacetNormal);
                if (cosIncidentAngleMicro <= 0.0) return false;
//              if (cosIncidentAngleMicro <= 0.0) return false;
                float sinTransmittedAngleSquared = (1.0 - cosIncidentAngleMicro * cosIncidentAngleMicro) * (etaRatioOfIncidenceOverTransmission * etaRatioOfIncidenceOverTransmission);
//              float sinTransmittedAngleSquared = (1.0 - cosIncidentAngleMicro * cosIncidentAngleMicro) * (etaRatioOfIncidenceOverTransmission * etaRatioOfIncidenceOverTransmission);

                float3 refractedDirection = refractPrincipled(incomingRay.direction, microfacetNormal, etaRatioOfIncidenceOverTransmission, cosIncidentAngleMicro, sinTransmittedAngleSquared);
//              float3 refractedDirection = refractPrincipled(incomingRay.direction, microfacetNormal, etaRatioOfIncidenceOverTransmission, cosIncidentAngleMicro, sinTransmittedAngleSquared);
                float3 reflectedDirection = reflectPrincipled(incomingRay.direction, microfacetNormal);
//              float3 reflectedDirection = reflectPrincipled(incomingRay.direction, microfacetNormal);

                // When [ sinTransmittedAngleSquared <= 1.0 ] then Refraction happened else Total Internal Reflection happened
//              // When [ sinTransmittedAngleSquared <= 1.0 ] then Refraction happened else Total Internal Reflection happened

                // Fresnel matches Path A's evalDielectricFresnel so Path A + Path B conserve energy across all angles:
//              // Fresnel matches Path A's evalDielectricFresnel so Path A + Path B conserve energy across all angles:
                // below the critical angle Path A reflects F(theta_t) and Path B transmits (1 - F(theta_t));
//              // below the critical angle Path A reflects F(theta_t) and Path B transmits (1 - F(theta_t));
                // above the critical angle (TIR) Path A already carries 100% reflection (F = 1), so Path B terminates.
//              // above the critical angle (TIR) Path A already carries 100% reflection (F = 1), so Path B terminates.
                if (sinTransmittedAngleSquared > 1.0) {
//              if (sinTransmittedAngleSquared > 1.0) {
                    if (exitingIor > 1.0) {
//                  if (exitingIor > 1.0) {
                        return false;
//                      return false;
                    }
//                  }
                }
//              }
                float3 microfacetFresnel = evalDielectricFresnel(cosIncidentAngleMicro, reflectanceAtNormalIncidence, exitingIor);
//              float3 microfacetFresnel = evalDielectricFresnel(cosIncidentAngleMicro, reflectanceAtNormalIncidence, exitingIor);

                // NDF-sampled microfacet weight: G * |V.Hm| / (|N.V| * |N.Hm|), with the same Smith
//              // NDF-sampled microfacet weight: G * |V.Hm| / (|N.V| * |N.Hm|), with the same Smith
                // convention as the reflection BSDF (k = roughness^2 / 2). Degrades to ~1.0 at MIN_ROUGHNESS.
//              // convention as the reflection BSDF (k = roughness^2 / 2). Degrades to ~1.0 at MIN_ROUGHNESS.
                float smithGeometryK = (roughness * roughness) / 2.0;
//              float smithGeometryK = (roughness * roughness) / 2.0;
                float normalDotViewMicro = max(dot(shadingNormal, -incomingRay.direction), EPSILON_DOT);
//              float normalDotViewMicro = max(dot(shadingNormal, -incomingRay.direction), EPSILON_DOT);
                float normalDotHalfMicro = max(dot(shadingNormal, microfacetNormal), EPSILON_DOT);
//              float normalDotHalfMicro = max(dot(shadingNormal, microfacetNormal), EPSILON_DOT);
                float geometrySmithView = normalDotViewMicro / (normalDotViewMicro * (1.0 - smithGeometryK) + smithGeometryK);
//              float geometrySmithView = normalDotViewMicro / (normalDotViewMicro * (1.0 - smithGeometryK) + smithGeometryK);

                // material.transmission cancels between BSDF numerator and branch selection probability (1 - p_s) * T;
//              // material.transmission cancels between BSDF numerator and branch selection probability (1 - p_s) * T;
                // TIR complements Path A's F with (1 - F).
//              // TIR complements Path A's F with (1 - F).
                float transmissionWeight = (1.0 - metallic) / max(1.0 - specularSelectionProbability, EPSILON_MATH);
//              float transmissionWeight = (1.0 - metallic) / max(1.0 - specularSelectionProbability, EPSILON_MATH);

                if (sinTransmittedAngleSquared <= 1.0) {
//              if (sinTransmittedAngleSquared <= 1.0) {
                    if (dot(refractedDirection, hitResult.hitSurfaceNormal) >= 0.0 || dot(refractedDirection, shadingNormal) >= 0.0) {
//                  if (dot(refractedDirection, hitResult.hitSurfaceNormal) >= 0.0 || dot(refractedDirection, shadingNormal) >= 0.0) {
                        return false;
//                      return false;
                    }
//                  }
                    outScatteredDirection = refractedDirection;
//                  outScatteredDirection = refractedDirection;
                    // Reflection-form weight is exact for refraction too: Walter 2007's eta_t^2, D(Hm)
//                  // Reflection-form weight is exact for refraction too: Walter 2007's eta_t^2, D(Hm)
                    // and the transmission half-vector Jacobian all cancel against the full-NDF sampling
//                  // and the transmission half-vector Jacobian all cancel against the full-NDF sampling
                    // pdf, leaving G*|V.Hm|/(|N.V|*|N.Hm|). normalDotLightMicro uses abs() since transmitted L is far-side.
//                  // pdf, leaving G*|V.Hm|/(|N.V|*|N.Hm|). normalDotLightMicro uses abs() since transmitted L is far-side.
                    float normalDotLightMicro = max(abs(dot(shadingNormal, refractedDirection)), EPSILON_DOT);
//                  float normalDotLightMicro = max(abs(dot(shadingNormal, refractedDirection)), EPSILON_DOT);
                    float geometrySmithLight = normalDotLightMicro / (normalDotLightMicro * (1.0 - smithGeometryK) + smithGeometryK);
//                  float geometrySmithLight = normalDotLightMicro / (normalDotLightMicro * (1.0 - smithGeometryK) + smithGeometryK);
                    float microfacetWeight = (geometrySmithView * geometrySmithLight) * cosIncidentAngleMicro / (normalDotViewMicro * normalDotHalfMicro);
//                  float microfacetWeight = (geometrySmithView * geometrySmithLight) * cosIncidentAngleMicro / (normalDotViewMicro * normalDotHalfMicro);
                    outAttenuation = (float3(1.0) - microfacetFresnel) * albedo * (microfacetWeight * transmissionWeight);
//                  outAttenuation = (float3(1.0) - microfacetFresnel) * albedo * (microfacetWeight * transmissionWeight);
                } else {
//              } else {
                    if (dot(reflectedDirection, hitResult.hitSurfaceNormal) <= 0.0 || dot(reflectedDirection, shadingNormal) <= 0.0) {
//                  if (dot(reflectedDirection, hitResult.hitSurfaceNormal) <= 0.0 || dot(reflectedDirection, shadingNormal) <= 0.0) {
                        return false;
//                      return false;
                    }
//                  }
                    outScatteredDirection = reflectedDirection;
//                  outScatteredDirection = reflectedDirection;
                    float normalDotLightMicro = max(dot(shadingNormal, reflectedDirection), EPSILON_DOT);
//                  float normalDotLightMicro = max(dot(shadingNormal, reflectedDirection), EPSILON_DOT);
                    float geometrySmithLight = normalDotLightMicro / (normalDotLightMicro * (1.0 - smithGeometryK) + smithGeometryK);
//                  float geometrySmithLight = normalDotLightMicro / (normalDotLightMicro * (1.0 - smithGeometryK) + smithGeometryK);
                    float microfacetWeight = (geometrySmithView * geometrySmithLight) * cosIncidentAngleMicro / (normalDotViewMicro * normalDotHalfMicro);
//                  float microfacetWeight = (geometrySmithView * geometrySmithLight) * cosIncidentAngleMicro / (normalDotViewMicro * normalDotHalfMicro);
                    outAttenuation = (float3(1.0) - microfacetFresnel) * (microfacetWeight * transmissionWeight);
//                  outAttenuation = (float3(1.0) - microfacetFresnel) * (microfacetWeight * transmissionWeight);
                }
//              }
                outIsDelta = true; // No NEE for transmission
//              outIsDelta = true; // No NEE for transmission
                outPdf = 1.0;
//              outPdf = 1.0;
            } else {
//          } else {
                // DIFFUSE (LAMBERTIAN)
//              // DIFFUSE (LAMBERTIAN)
                float3 diffuseDirectionUnnormalized = shadingNormal + randomUnitVector();
//              float3 diffuseDirectionUnnormalized = shadingNormal + randomUnitVector();
                float3 diffuseDirection;
//              float3 diffuseDirection;
                if (dot(diffuseDirectionUnnormalized, diffuseDirectionUnnormalized) > EPSILON_MATH) {
//              if (dot(diffuseDirectionUnnormalized, diffuseDirectionUnnormalized) > EPSILON_MATH) {
                    diffuseDirection = normalize(diffuseDirectionUnnormalized);
//                  diffuseDirection = normalize(diffuseDirectionUnnormalized);
                } else {
//              } else {
                    diffuseDirection = shadingNormal;
//                  diffuseDirection = shadingNormal;
                }
//              }

                if (dot(diffuseDirection, hitResult.hitSurfaceNormal) <= 0.0) {
//              if (dot(diffuseDirection, hitResult.hitSurfaceNormal) <= 0.0) {
                    diffuseDirection = normalize(diffuseDirection - 2.0 * dot(diffuseDirection, hitResult.hitSurfaceNormal) * hitResult.hitSurfaceNormal);
//                  diffuseDirection = normalize(diffuseDirection - 2.0 * dot(diffuseDirection, hitResult.hitSurfaceNormal) * hitResult.hitSurfaceNormal);
                }
//              }
                if (dot(diffuseDirection, shadingNormal) <= 0.0) {
//              if (dot(diffuseDirection, shadingNormal) <= 0.0) {
                    diffuseDirection = normalize(diffuseDirection + hitResult.hitSurfaceNormal * 0.2);
//                  diffuseDirection = normalize(diffuseDirection + hitResult.hitSurfaceNormal * 0.2);
                }
//              }

                outScatteredDirection = diffuseDirection;
//              outScatteredDirection = diffuseDirection;
                float pdfValue;
//              float pdfValue;
                float3 bsdfValue = evalPrincipledBSDFAndPDF(incomingRay.direction, diffuseDirection, shadingNormal, albedo, roughness, metallic, material.transmission, pdfValue, exitingIor);
//              float3 bsdfValue = evalPrincipledBSDFAndPDF(incomingRay.direction, diffuseDirection, shadingNormal, albedo, roughness, metallic, material.transmission, pdfValue, exitingIor);
                float cosOutgoingAngle = max(dot(shadingNormal, diffuseDirection), 0.0);
//              float cosOutgoingAngle = max(dot(shadingNormal, diffuseDirection), 0.0);
                outAttenuation = bsdfValue * cosOutgoingAngle / max(pdfValue, EPSILON_MATH);
//              outAttenuation = bsdfValue * cosOutgoingAngle / max(pdfValue, EPSILON_MATH);
                outIsDelta = false;
//              outIsDelta = false;
                outPdf = pdfValue;
//              outPdf = pdfValue;
            }
//          }
        }
//      }
        return true;
//      return true;
    }
//  }

    struct SphereLightHit {
//  struct SphereLightHit {
        float distanceToHit;
//      float distanceToHit;
        int lightIndex;
//      int lightIndex;
    };
//  };

    SphereLightHit intersectSphereLights(Ray ray) {
//  SphereLightHit intersectSphereLights(Ray ray) {
        SphereLightHit closestLightHit;
//      SphereLightHit closestLightHit;
        closestLightHit.distanceToHit = INF;
//      closestLightHit.distanceToHit = INF;
        closestLightHit.lightIndex = -1;
//      closestLightHit.lightIndex = -1;

        for (int lightLoopIndex = 0; lightLoopIndex < uPointLightCount; lightLoopIndex++) {
//      for (int lightLoopIndex = 0; lightLoopIndex < uPointLightCount; lightLoopIndex++) {
            float3 originToCenter = ray.origin - uPointLights[lightLoopIndex].position;
//          float3 originToCenter = ray.origin - uPointLights[lightLoopIndex].position;
            float halfBCoefficient = dot(originToCenter, ray.direction);
//          float halfBCoefficient = dot(originToCenter, ray.direction);
            float centerDistanceTerm = dot(originToCenter, originToCenter) - uPointLights[lightLoopIndex].radius * uPointLights[lightLoopIndex].radius;
//          float centerDistanceTerm = dot(originToCenter, originToCenter) - uPointLights[lightLoopIndex].radius * uPointLights[lightLoopIndex].radius;
            float discriminant = halfBCoefficient * halfBCoefficient - centerDistanceTerm;
//          float discriminant = halfBCoefficient * halfBCoefficient - centerDistanceTerm;
            if (discriminant > 0.0) {
//          if (discriminant > 0.0) {
                // Only accept front-face entry hits: falling back to the far exit root when a ray starts
//              // Only accept front-face entry hits: falling back to the far exit root when a ray starts
                // inside a sphere light swallows bounces from overlapping geometry and blinds the camera.
//              // inside a sphere light swallows bounces from overlapping geometry and blinds the camera.
                float rootDistance = -halfBCoefficient - sqrt(discriminant);
//              float rootDistance = -halfBCoefficient - sqrt(discriminant);
                if (rootDistance > EPSILON_OFFSET && rootDistance < closestLightHit.distanceToHit) {
//              if (rootDistance > EPSILON_OFFSET && rootDistance < closestLightHit.distanceToHit) {
                    closestLightHit.distanceToHit = rootDistance;
//                  closestLightHit.distanceToHit = rootDistance;
                    closestLightHit.lightIndex = lightLoopIndex;
//                  closestLightHit.lightIndex = lightLoopIndex;
                }
//              }
            }
//          }
        }
//      }
        return closestLightHit;
//      return closestLightHit;
    }
//  }

    [shader("compute")]
//  [shader("compute")]
    [numthreads(16, 16, 1)]
//  [numthreads(16, 16, 1)]
    void computeMain(uint3 globalInvocationID : SV_DispatchThreadID, uint localInvocationIndex : SV_GroupIndex) {
//  void computeMain(uint3 globalInvocationID : SV_DispatchThreadID, uint localInvocationIndex : SV_GroupIndex) {
        // Stage the NRC EMA weights in shared memory. This runs before the bounds check on purpose:
//      // Stage the NRC EMA weights in shared memory. This runs before the bounds check on purpose:
        // barrier() must be reached by every invocation in the workgroup, so no thread may return first.
//      // barrier() must be reached by every invocation in the workgroup, so no thread may return first.
        //
//      //
        // The copy is skipped outright when the cache is off. uNRCEnabled is a uniform, so this is
//      // The copy is skipped outright when the cache is off. uNRCEnabled is a uniform, so this is
        // uniform control flow across the workgroup and the barrier below stays legal; the barrier is
//      // uniform control flow across the workgroup and the barrier below stays legal; the barrier is
        // kept outside the guard so it is reached unconditionally either way. This saves 1139 scalar
//      // kept outside the guard so it is reached unconditionally either way. This saves 1139 scalar
        // SSBO loads per workgroup per frame whenever the Neural Radiance Cache is disabled, and it is
//      // SSBO loads per workgroup per frame whenever the Neural Radiance Cache is disabled, and it is
        // safe because the sole reader, evaluateNeuralRadianceCache, is only reached through
//      // safe because the sole reader, evaluateNeuralRadianceCache, is only reached through
        // nrcTerminatesPath, which already requires uNRCEnabled.
//      // nrcTerminatesPath, which already requires uNRCEnabled.
        if (uNRCEnabled != 0) {
//      if (uNRCEnabled != 0) {
            // The EMA copy, staged as float4 segments of the network (see neural_radiance_cache.slang).
//          // The EMA copy, staged as float4 segments of the network (see neural_radiance_cache.slang).
            for (uint segment = localInvocationIndex; segment < NRC_NETWORK_FLOAT4_COUNT; segment += 256u) {
//          for (uint segment = localInvocationIndex; segment < NRC_NETWORK_FLOAT4_COUNT; segment += 256u) {
                float4 segmentWeights = float4(0.0);
//              float4 segmentWeights = float4(0.0);
                [ForceUnroll]
//              [ForceUnroll]
                for (uint lane = 0u; lane < 4u; lane++) {
//              for (uint lane = 0u; lane < 4u; lane++) {
                    if (segment * 4u + lane < NRC_NETWORK_FLOAT_COUNT) {
//                  if (segment * 4u + lane < NRC_NETWORK_FLOAT_COUNT) {
                        segmentWeights[lane] = neuralNetworkWeights[NRC_EMA_WEIGHTS_OFFSET + segment * 4u + lane];
//                      segmentWeights[lane] = neuralNetworkWeights[NRC_EMA_WEIGHTS_OFFSET + segment * 4u + lane];
                    }
//                  }
                }
//              }
                nrcStoreSharedWeights(segment, segmentWeights);
//              nrcStoreSharedWeights(segment, segmentWeights);
            }
//          }
        }
//      }
        GroupMemoryBarrierWithGroupSync();
//      GroupMemoryBarrierWithGroupSync();

        int2 pixelCoordinates = int2(globalInvocationID.xy);
//      int2 pixelCoordinates = int2(globalInvocationID.xy);
        // Bounds-check against uResolution rather than the accumulation texture's dimensions. Both describe the
//      // Bounds-check against uResolution rather than the accumulation texture's dimensions. Both describe the
        // same extent and agree today only because the window is a fixed size, but they are two
//      // same extent and agree today only because the window is a fixed size, but they are two
        // independent sources of truth and only one of them is the one that matters here: every
//      // independent sources of truth and only one of them is the one that matters here: every
        // reservoir index below is built from uResolution, and ssbo_sample_reservoirs is sized for
//      // reservoir index below is built from uResolution, and ssbo_sample_reservoirs is sized for
        // exactly that many pixels. An out-of-range texture store is a defined no-op, whereas an
//      // exactly that many pixels. An out-of-range texture store is a defined no-op, whereas an
        // out-of-range SSBO write corrupts memory, so the guard is derived from the buffer's extent.
//      // out-of-range SSBO write corrupts memory, so the guard is derived from the buffer's extent.
        int2 dimensions = uResolution;
//      int2 dimensions = uResolution;

        if (pixelCoordinates.x >= dimensions.x || pixelCoordinates.y >= dimensions.y) {
//      if (pixelCoordinates.x >= dimensions.x || pixelCoordinates.y >= dimensions.y) {
            return;
//          return;
        }
//      }

        initRNG(float2(pixelCoordinates));
//      initRNG(float2(pixelCoordinates));

        float3 accumulatedColor = float3(0.0);
//      float3 accumulatedColor = float3(0.0);
        float3 attenuation = float3(1.0);
//      float3 attenuation = float3(1.0);

        // Primary Ray Initialization: reconstructs this pixel's world-space camera ray from the precomputed sensor basis — the top-left sample position plus per-pixel horizontal and vertical step vectors scaled by the integer pixel coordinate — then normalizes the vector from the camera origin through that point. A per-frame sub-pixel jitter nudges the sample within the pixel's footprint, so temporal accumulation effectively integrates over the entire pixel area, yielding anti-aliasing and smoother convergence without an explicit per-pixel multi-sample loop.
//      // Primary Ray Initialization: reconstructs this pixel's world-space camera ray from the precomputed sensor basis — the top-left sample position plus per-pixel horizontal and vertical step vectors scaled by the integer pixel coordinate — then normalizes the vector from the camera origin through that point. A per-frame sub-pixel jitter nudges the sample within the pixel's footprint, so temporal accumulation effectively integrates over the entire pixel area, yielding anti-aliasing and smoother convergence without an explicit per-pixel multi-sample loop.
        float3 pixelSampleCenter = uPixel00Coordinates + uPixelDeltaU * (float(pixelCoordinates.x) + uJitter.x) + uPixelDeltaV * (float(pixelCoordinates.y) + uJitter.y);
//      float3 pixelSampleCenter = uPixel00Coordinates + uPixelDeltaU * (float(pixelCoordinates.x) + uJitter.x) + uPixelDeltaV * (float(pixelCoordinates.y) + uJitter.y);

        Ray currentRay;
//      Ray currentRay;
        currentRay.origin = uCameraGlobalPosition;
//      currentRay.origin = uCameraGlobalPosition;
        currentRay.direction = normalize(pixelSampleCenter - uCameraGlobalPosition);
//      currentRay.direction = normalize(pixelSampleCenter - uCameraGlobalPosition);

        int maxDepth = MAX_BOUNCES;
//      int maxDepth = MAX_BOUNCES;

        float lastBrdfPdfSolidAngle = 1.0;
//      float lastBrdfPdfSolidAngle = 1.0;
        bool lastWasDelta = true;
//      bool lastWasDelta = true;
        // Tracker for roughness annealing to mitigate Specular-Diffuse-Specular (SDS) variance explosions
//      // Tracker for roughness annealing to mitigate Specular-Diffuse-Specular (SDS) variance explosions
        float pathRoughness = 0.0;
//      float pathRoughness = 0.0;
        float3 hitPoint = float3(0.0);
//      float3 hitPoint = float3(0.0);
        bool lastSkippedNEE = false;
//      bool lastSkippedNEE = false;
        int diffuseBounceCount = 0;
//      int diffuseBounceCount = 0;

        for (int depth = 0; depth < maxDepth; depth++) {
//      for (int depth = 0; depth < maxDepth; depth++) {
            RayHitResult rayHitResult;
//          RayHitResult rayHitResult;

            if (depth == 0) {
//          if (depth == 0) {
                // Hybrid Start: Fetch base surface properties from G-Buffer to avoid first-hit traversal overhead
//              // Hybrid Start: Fetch base surface properties from G-Buffer to avoid first-hit traversal overhead
                float4 sampleGlobalPosition = textureGeometryGlobalPosition.Load(int3(pixelCoordinates, 0));
//              float4 sampleGlobalPosition = textureGeometryGlobalPosition.Load(int3(pixelCoordinates, 0));

                if (sampleGlobalPosition.w == 0.0) {
//              if (sampleGlobalPosition.w == 0.0) {
                    rayHitResult.hitTriangleIndex = -1;
//                  rayHitResult.hitTriangleIndex = -1;
                } else {
//              } else {
                    float4 sampleGlobalNormal = textureGeometryGlobalNormal.Load(int3(pixelCoordinates, 0));
//                  float4 sampleGlobalNormal = textureGeometryGlobalNormal.Load(int3(pixelCoordinates, 0));
                    float4 sampleGlobalTangent = textureGeometryGlobalTangent.Load(int3(pixelCoordinates, 0));
//                  float4 sampleGlobalTangent = textureGeometryGlobalTangent.Load(int3(pixelCoordinates, 0));
                    hitPoint = sampleGlobalPosition.xyz;
//                  hitPoint = sampleGlobalPosition.xyz;
                    float normalLenSq = dot(sampleGlobalNormal.xyz, sampleGlobalNormal.xyz);
//                  float normalLenSq = dot(sampleGlobalNormal.xyz, sampleGlobalNormal.xyz);
                    rayHitResult.hitSurfaceNormal = (normalLenSq > 1.0e-12) ? (sampleGlobalNormal.xyz * rsqrt(normalLenSq)) : float3(0.0, 1.0, 0.0);
//                  rayHitResult.hitSurfaceNormal = (normalLenSq > 1.0e-12) ? (sampleGlobalNormal.xyz * rsqrt(normalLenSq)) : float3(0.0, 1.0, 0.0);
                    float tangentLenSq = dot(sampleGlobalTangent.xyz, sampleGlobalTangent.xyz);
//                  float tangentLenSq = dot(sampleGlobalTangent.xyz, sampleGlobalTangent.xyz);
                    rayHitResult.hitSurfaceTangent = (tangentLenSq > 1.0e-12) ? (sampleGlobalTangent.xyz * rsqrt(tangentLenSq)) : float3(1.0, 0.0, 0.0);
//                  rayHitResult.hitSurfaceTangent = (tangentLenSq > 1.0e-12) ? (sampleGlobalTangent.xyz * rsqrt(tangentLenSq)) : float3(1.0, 0.0, 0.0);
                    rayHitResult.hitSurfaceTexcoord = float2(sampleGlobalNormal.w, sampleGlobalTangent.w);
//                  rayHitResult.hitSurfaceTexcoord = float2(sampleGlobalNormal.w, sampleGlobalTangent.w);
                    rayHitResult.isFrontFaceHit = dot(currentRay.direction, rayHitResult.hitSurfaceNormal) < 0.0;
//                  rayHitResult.isFrontFaceHit = dot(currentRay.direction, rayHitResult.hitSurfaceNormal) < 0.0;
                    if (!rayHitResult.isFrontFaceHit) {
//                  if (!rayHitResult.isFrontFaceHit) {
                        rayHitResult.hitSurfaceNormal = -rayHitResult.hitSurfaceNormal;
//                      rayHitResult.hitSurfaceNormal = -rayHitResult.hitSurfaceNormal;
                    }
//                  }
                    rayHitResult.hitTriangleIndex = int(sampleGlobalPosition.w) - 1;
//                  rayHitResult.hitTriangleIndex = int(sampleGlobalPosition.w) - 1;
                    rayHitResult.hitDistance = length(hitPoint - currentRay.origin);
//                  rayHitResult.hitDistance = length(hitPoint - currentRay.origin);
                }
//              }
            } else {
//          } else {
                Interval hitInterval;
//              Interval hitInterval;
                hitInterval.min = EPSILON_OFFSET;
//              hitInterval.min = EPSILON_OFFSET;
                hitInterval.max = INF;
//              hitInterval.max = INF;

                rayHitResult = traverseBVHClosestHit(currentRay, hitInterval);
//              rayHitResult = traverseBVHClosestHit(currentRay, hitInterval);

                if (rayHitResult.hitTriangleIndex != -1) {
//              if (rayHitResult.hitTriangleIndex != -1) {
                    hitPoint = currentRay.origin + currentRay.direction * rayHitResult.hitDistance;
//                  hitPoint = currentRay.origin + currentRay.direction * rayHitResult.hitDistance;

                    // Fix front face normal
//                  // Fix front face normal
                    bool isFrontFace = dot(currentRay.direction, rayHitResult.hitSurfaceNormal) < 0.0;
//                  bool isFrontFace = dot(currentRay.direction, rayHitResult.hitSurfaceNormal) < 0.0;
                    rayHitResult.isFrontFaceHit = isFrontFace;
//                  rayHitResult.isFrontFaceHit = isFrontFace;
                    if (!isFrontFace) {
//                  if (!isFrontFace) {
                        rayHitResult.hitSurfaceNormal = -rayHitResult.hitSurfaceNormal;
//                      rayHitResult.hitSurfaceNormal = -rayHitResult.hitSurfaceNormal;
                    }
//                  }
                }
//              }
            }
//          }

            SphereLightHit lightHit = intersectSphereLights(currentRay);
//          SphereLightHit lightHit = intersectSphereLights(currentRay);

            bool hitLight = false;
//          bool hitLight = false;
            if (lightHit.lightIndex != -1) {
//          if (lightHit.lightIndex != -1) {
                if (rayHitResult.hitTriangleIndex == -1 || lightHit.distanceToHit < rayHitResult.hitDistance) {
//              if (rayHitResult.hitTriangleIndex == -1 || lightHit.distanceToHit < rayHitResult.hitDistance) {
                    hitLight = true;
//                  hitLight = true;
                }
//              }
            }
//          }

            // Participating media: sample a free flight along the segment up to whatever the ray hits
//          // Participating media: sample a free flight along the segment up to whatever the ray hits
            // (surface, light, or nothing). A real collision turns this bounce into a medium vertex:
//          // (surface, light, or nothing). A real collision turns this bounce into a medium vertex:
            // next event estimation through the phase function, then a phase-sampled continuation.
//          // next event estimation through the phase function, then a phase-sampled continuation.
            // This runs at depth 0 too, so a medium in front of the G-Buffer surface pre-empts it; the
//          // This runs at depth 0 too, so a medium in front of the G-Buffer surface pre-empts it; the
            // pixel's ReSTIR reservoir was already cleared at the top of depth 0 and stays empty.
//          // pixel's ReSTIR reservoir was already cleared at the top of depth 0 and stays empty.
            float mediumScatterDistance;
//          float mediumScatterDistance;
            int mediumVolumeIndex;
//          int mediumVolumeIndex;
            float mediumSegmentEnd = hitLight ? lightHit.distanceToHit : ((rayHitResult.hitTriangleIndex != -1) ? rayHitResult.hitDistance : INF);
//          float mediumSegmentEnd = hitLight ? lightHit.distanceToHit : ((rayHitResult.hitTriangleIndex != -1) ? rayHitResult.hitDistance : INF);
            if (sampleMediumScattering<ShadingRandom>(currentRay.origin, currentRay.direction, mediumSegmentEnd, mediumScatterDistance, mediumVolumeIndex)) {
//          if (sampleMediumScattering<ShadingRandom>(currentRay.origin, currentRay.direction, mediumSegmentEnd, mediumScatterDistance, mediumVolumeIndex)) {
                hitPoint = currentRay.origin + currentRay.direction * mediumScatterDistance;
//              hitPoint = currentRay.origin + currentRay.direction * mediumScatterDistance;
                float3 mediumAlbedo = uMediumVolumes[mediumVolumeIndex].albedo;
//              float3 mediumAlbedo = uMediumVolumes[mediumVolumeIndex].albedo;
                float mediumAnisotropy = uMediumVolumes[mediumVolumeIndex].anisotropy;
//              float mediumAnisotropy = uMediumVolumes[mediumVolumeIndex].anisotropy;

                if (uPointLightCount > 0) {
//              if (uPointLightCount > 0) {
                    float lightSelectionRandom = rand();
//                  float lightSelectionRandom = rand();
                    int selectedLightIndex = max(0, uPointLightCount - 1);
//                  int selectedLightIndex = max(0, uPointLightCount - 1);
                    for (int lightSearchIndex = 0; lightSearchIndex < uPointLightCount; lightSearchIndex++) {
//                  for (int lightSearchIndex = 0; lightSearchIndex < uPointLightCount; lightSearchIndex++) {
                        if (lightSelectionRandom <= uPointLights[lightSearchIndex].cdf) {
//                      if (lightSelectionRandom <= uPointLights[lightSearchIndex].cdf) {
                            selectedLightIndex = lightSearchIndex;
//                          selectedLightIndex = lightSearchIndex;
                            break;
//                          break;
                        }
//                      }
                    }
//                  }
                    float3 lightPosition = uPointLights[selectedLightIndex].position;
//                  float3 lightPosition = uPointLights[selectedLightIndex].position;
                    float lightRadius = uPointLights[selectedLightIndex].radius;
//                  float lightRadius = uPointLights[selectedLightIndex].radius;
                    // Same facing-hemisphere light sampling as the surface NEE below, so the BRDF-hit MIS
//                  // Same facing-hemisphere light sampling as the surface NEE below, so the BRDF-hit MIS
                    // branch above weighs medium and surface vertices against one light pdf.
//                  // branch above weighs medium and surface vertices against one light pdf.
                    float3 lightSampleNormal = randomUnitVector();
//                  float3 lightSampleNormal = randomUnitVector();
                    float3 toScatter = hitPoint - lightPosition;
//                  float3 toScatter = hitPoint - lightPosition;
                    float toScatterLenSq = dot(toScatter, toScatter);
//                  float toScatterLenSq = dot(toScatter, toScatter);
                    if (toScatterLenSq > 1.0e-12 && dot(lightSampleNormal, toScatter) < 0.0) lightSampleNormal = -lightSampleNormal;
//                  if (toScatterLenSq > 1.0e-12 && dot(lightSampleNormal, toScatter) < 0.0) lightSampleNormal = -lightSampleNormal;
                    float3 sampledLightPoint = lightPosition + lightSampleNormal * lightRadius;
//                  float3 sampledLightPoint = lightPosition + lightSampleNormal * lightRadius;
                    float3 shadowRayDirection = sampledLightPoint - hitPoint;
//                  float3 shadowRayDirection = sampledLightPoint - hitPoint;
                    float actualDistanceToLight = length(shadowRayDirection);
//                  float actualDistanceToLight = length(shadowRayDirection);
                    float clampedDistanceToLight = max(actualDistanceToLight, lightRadius + 0.05);
//                  float clampedDistanceToLight = max(actualDistanceToLight, lightRadius + 0.05);
                    if (actualDistanceToLight > EPSILON_OFFSET * 2.0) {
//                  if (actualDistanceToLight > EPSILON_OFFSET * 2.0) {
                    shadowRayDirection /= actualDistanceToLight;
//                  shadowRayDirection /= actualDistanceToLight;
                    float cosLightAngle = dot(lightSampleNormal, -shadowRayDirection);
//                  float cosLightAngle = dot(lightSampleNormal, -shadowRayDirection);
                    if (cosLightAngle > 0.0) {
//                  if (cosLightAngle > 0.0) {
                        Ray shadowRay;
//                      Ray shadowRay;
                        shadowRay.origin = hitPoint;
//                      shadowRay.origin = hitPoint;
                        shadowRay.direction = shadowRayDirection;
//                      shadowRay.direction = shadowRayDirection;
                        Interval shadowInterval;
//                      Interval shadowInterval;
                        shadowInterval.min = EPSILON_OFFSET;
//                      shadowInterval.min = EPSILON_OFFSET;
                        shadowInterval.max = actualDistanceToLight - EPSILON_OFFSET;
//                      shadowInterval.max = actualDistanceToLight - EPSILON_OFFSET;
                        if (!traverseBVHAnyHit(shadowRay, shadowInterval)) {
//                      if (!traverseBVHAnyHit(shadowRay, shadowInterval)) {
                            float shadowTransmittance = estimateMediumTransmittance<ShadingRandom>(hitPoint, shadowRayDirection, actualDistanceToLight);
//                          float shadowTransmittance = estimateMediumTransmittance<ShadingRandom>(hitPoint, shadowRayDirection, actualDistanceToLight);
                            float lightSurfaceArea = max(2.0 * PI * lightRadius * lightRadius, 1.0e-5);
//                          float lightSurfaceArea = max(2.0 * PI * lightRadius * lightRadius, 1.0e-5);
                            float pdfLightArea = uPointLights[selectedLightIndex].pdf / lightSurfaceArea;
//                          float pdfLightArea = uPointLights[selectedLightIndex].pdf / lightSurfaceArea;
                            float lightPdfSolidAngle = (pdfLightArea * clampedDistanceToLight * clampedDistanceToLight) / max(cosLightAngle, 1.0e-5);
//                          float lightPdfSolidAngle = (pdfLightArea * clampedDistanceToLight * clampedDistanceToLight) / max(cosLightAngle, 1.0e-5);
                            float phaseValue = henyeyGreenstein(dot(currentRay.direction, shadowRayDirection), mediumAnisotropy);
//                          float phaseValue = henyeyGreenstein(dot(currentRay.direction, shadowRayDirection), mediumAnisotropy);
                            float maxPdf = max(lightPdfSolidAngle, phaseValue);
//                          float maxPdf = max(lightPdfSolidAngle, phaseValue);
                            float misWeightNee = 0.0;
//                          float misWeightNee = 0.0;
                            if (maxPdf > 0.0) {
//                          if (maxPdf > 0.0) {
                                float scaledLightPdf = lightPdfSolidAngle / maxPdf;
//                              float scaledLightPdf = lightPdfSolidAngle / maxPdf;
                                float scaledPhasePdf = phaseValue / maxPdf;
//                              float scaledPhasePdf = phaseValue / maxPdf;
                                misWeightNee = (scaledLightPdf * scaledLightPdf) / (scaledLightPdf * scaledLightPdf + scaledPhasePdf * scaledPhasePdf);
//                              misWeightNee = (scaledLightPdf * scaledLightPdf) / (scaledLightPdf * scaledLightPdf + scaledPhasePdf * scaledPhasePdf);
                            }
//                          }
                            float3 directLight = uPointLights[selectedLightIndex].color * phaseValue * shadowTransmittance * misWeightNee / max(lightPdfSolidAngle, NEE_PDF_EPSILON);
//                          float3 directLight = uPointLights[selectedLightIndex].color * phaseValue * shadowTransmittance * misWeightNee / max(lightPdfSolidAngle, NEE_PDF_EPSILON);
                            if (any(isnan(directLight)) || any(isinf(directLight))) {
//                          if (any(isnan(directLight)) || any(isinf(directLight))) {
                                directLight = float3(0.0);
//                              directLight = float3(0.0);
                            } else {
//                          } else {
                                directLight = clamp(directLight, float3(0.0), float3(NEE_DIRECT_LIGHT_CLAMP));
//                              directLight = clamp(directLight, float3(0.0), float3(NEE_DIRECT_LIGHT_CLAMP));
                            }
//                          }
                            accumulatedColor += attenuation * mediumAlbedo * directLight;
//                          accumulatedColor += attenuation * mediumAlbedo * directLight;
                        }
//                      }
                    }
//                  }
                    }
//                  }
                }
//              }

                // Phase sampling is exact, so phase / pdf = 1 and only the albedo enters the throughput.
//              // Phase sampling is exact, so phase / pdf = 1 and only the albedo enters the throughput.
                float3 mediumScatteredDirection = sampleHenyeyGreenstein(currentRay.direction, mediumAnisotropy, rand(), rand());
//              float3 mediumScatteredDirection = sampleHenyeyGreenstein(currentRay.direction, mediumAnisotropy, rand(), rand());
                float phasePdf = henyeyGreenstein(dot(currentRay.direction, mediumScatteredDirection), mediumAnisotropy);
//              float phasePdf = henyeyGreenstein(dot(currentRay.direction, mediumScatteredDirection), mediumAnisotropy);
                attenuation *= mediumAlbedo;
//              attenuation *= mediumAlbedo;

                if (depth >= int(RR_MIN_BOUNCES)) {
//              if (depth >= int(RR_MIN_BOUNCES)) {
                    float survivalProbability = clamp(maxVec3(attenuation), RR_MIN_PROBABILITY, RR_MAX_PROBABILITY);
//                  float survivalProbability = clamp(maxVec3(attenuation), RR_MIN_PROBABILITY, RR_MAX_PROBABILITY);
                    if (rand() > survivalProbability) break;
//                  if (rand() > survivalProbability) break;
                    attenuation *= 1.0 / survivalProbability;
//                  attenuation *= 1.0 / survivalProbability;
                }
//              }

                currentRay.origin = hitPoint;
//              currentRay.origin = hitPoint;
                currentRay.direction = mediumScatteredDirection;
//              currentRay.direction = mediumScatteredDirection;
                lastBrdfPdfSolidAngle = phasePdf;
//              lastBrdfPdfSolidAngle = phasePdf;
                lastWasDelta = false;
//              lastWasDelta = false;
                lastSkippedNEE = false;
//              lastSkippedNEE = false;
                // Counts as a diffuse bounce: a scattered path is already blurred enough that the
//              // Counts as a diffuse bounce: a scattered path is already blurred enough that the
                // Neural Radiance Cache may terminate it at the next surface.
//              // Neural Radiance Cache may terminate it at the next surface.
                diffuseBounceCount++;
//              diffuseBounceCount++;
                continue;
//              continue;
            }
//          }

            if (hitLight) {
//          if (hitLight) {
                float3 emittedRadiance = uPointLights[lightHit.lightIndex].color;
//              float3 emittedRadiance = uPointLights[lightHit.lightIndex].color;

                if (depth == 0 || lastWasDelta) {
//              if (depth == 0 || lastWasDelta) {
                    accumulatedColor += attenuation * emittedRadiance;
//                  accumulatedColor += attenuation * emittedRadiance;
                } else {
//              } else {
                    float3 lightHitNormal = normalize((currentRay.origin + currentRay.direction * lightHit.distanceToHit) - uPointLights[lightHit.lightIndex].position);
//                  float3 lightHitNormal = normalize((currentRay.origin + currentRay.direction * lightHit.distanceToHit) - uPointLights[lightHit.lightIndex].position);
                    float cosLightAngle = dot(lightHitNormal, -currentRay.direction);
//                  float cosLightAngle = dot(lightHitNormal, -currentRay.direction);
                    if (cosLightAngle <= 0.0) {
//                  if (cosLightAngle <= 0.0) {
                        break;
//                      break;
                    }
//                  }
                    float lightRadius = uPointLights[lightHit.lightIndex].radius;
//                  float lightRadius = uPointLights[lightHit.lightIndex].radius;
                    float lightPdf = uPointLights[lightHit.lightIndex].pdf;
//                  float lightPdf = uPointLights[lightHit.lightIndex].pdf;
                    // NEE samples only the hemisphere facing the shading point, so the light area is 2*PI*r*r
//                  // NEE samples only the hemisphere facing the shading point, so the light area is 2*PI*r*r
                    float lightSurfaceArea = 2.0 * PI * lightRadius * lightRadius;
//                  float lightSurfaceArea = 2.0 * PI * lightRadius * lightRadius;
                    float pdfLightArea = lightPdf / max(lightSurfaceArea, 1.0e-5);
//                  float pdfLightArea = lightPdf / max(lightSurfaceArea, 1.0e-5);
                    float clampedLightHitDistance = max(lightHit.distanceToHit, lightRadius + 0.05);
//                  float clampedLightHitDistance = max(lightHit.distanceToHit, lightRadius + 0.05);
                    float lightPdfSolidAngle = (pdfLightArea * clampedLightHitDistance * clampedLightHitDistance) / max(cosLightAngle, 1.0e-5);
//                  float lightPdfSolidAngle = (pdfLightArea * clampedLightHitDistance * clampedLightHitDistance) / max(cosLightAngle, 1.0e-5);

                    float misWeightBrdf = 1.0;
//                  float misWeightBrdf = 1.0;
                    if (lightPdfSolidAngle > 0.0) {
//                  if (lightPdfSolidAngle > 0.0) {
                        // Scale by max PDF before squaring so large specular/light PDFs never overflow fp32.
//                      // Scale by max PDF before squaring so large specular/light PDFs never overflow fp32.
                        float maxPdf = max(lastBrdfPdfSolidAngle, lightPdfSolidAngle);
//                      float maxPdf = max(lastBrdfPdfSolidAngle, lightPdfSolidAngle);
                        misWeightBrdf = 0.0;
//                      misWeightBrdf = 0.0;
                        if (maxPdf > 0.0) {
//                      if (maxPdf > 0.0) {
                            float scaledBrdfPdf = lastBrdfPdfSolidAngle / maxPdf;
//                          float scaledBrdfPdf = lastBrdfPdfSolidAngle / maxPdf;
                            float scaledLightPdf = lightPdfSolidAngle / maxPdf;
//                          float scaledLightPdf = lightPdfSolidAngle / maxPdf;
                            misWeightBrdf = (scaledBrdfPdf * scaledBrdfPdf) / (scaledBrdfPdf * scaledBrdfPdf + scaledLightPdf * scaledLightPdf);
//                          misWeightBrdf = (scaledBrdfPdf * scaledBrdfPdf) / (scaledBrdfPdf * scaledBrdfPdf + scaledLightPdf * scaledLightPdf);
                        }
//                      }
                    }
//                  }

                    if (lastSkippedNEE) {
//                  if (lastSkippedNEE) {
                        misWeightBrdf = 1.0;
//                      misWeightBrdf = 1.0;
                    }
//                  }

                    accumulatedColor += attenuation * emittedRadiance * misWeightBrdf;
//                  accumulatedColor += attenuation * emittedRadiance * misWeightBrdf;
                }
//              }
                break;
//              break;
            }
//          }

            if (rayHitResult.hitTriangleIndex == -1) {
//          if (rayHitResult.hitTriangleIndex == -1) {
                // Sky
//              // Sky
                // Directly visible sky (camera ray, or a chain of perfect mirrors/glass) marches the cloud
//              // Directly visible sky (camera ray, or a chain of perfect mirrors/glass) marches the cloud
                // layer live at full resolution; blurrier bounces read the baked layer instead.
//              // layer live at full resolution; blurrier bounces read the baked layer instead.
                float3 skyRadiance = (depth == 0 || lastWasDelta) ? getSkyColorRayMarched(currentRay.direction, rand()) : getSkyColor(currentRay.direction);
//              float3 skyRadiance = (depth == 0 || lastWasDelta) ? getSkyColorRayMarched(currentRay.direction, rand()) : getSkyColor(currentRay.direction);
                accumulatedColor += attenuation * skyRadiance;
//              accumulatedColor += attenuation * skyRadiance;
                break;
//              break;
            }
//          }

            // Retrieve actual material index from the packed vertex buffer (stored in tangent w-component of the first vertex of the triangle)
//          // Retrieve actual material index from the packed vertex buffer (stored in tangent w-component of the first vertex of the triangle)
            int materialIndex = int(vertices[rayHitResult.hitTriangleIndex * 3].tangentAndMaterialIndex.w);
//          int materialIndex = int(vertices[rayHitResult.hitTriangleIndex * 3].tangentAndMaterialIndex.w);
            Material material = materials[materialIndex];
//          Material material = materials[materialIndex];

            // Optimize first-hit albedo by using the pre-evaluated G-Buffer, bypassing a redundant texture fetch
//          // Optimize first-hit albedo by using the pre-evaluated G-Buffer, bypassing a redundant texture fetch
            if (depth == 0) {
//          if (depth == 0) {
                material.albedo = textureGeometryAlbedo.Load(int3(pixelCoordinates, 0));
//              material.albedo = textureGeometryAlbedo.Load(int3(pixelCoordinates, 0));
                material.textureIndexAlbedo = -1.0;
//              material.textureIndexAlbedo = -1.0;
            }
//          }

            // As the ray depth increases, the surface roughness is artificially increased based on previous bounces to blur secondary reflections.
//          // As the ray depth increases, the surface roughness is artificially increased based on previous bounces to blur secondary reflections.
            // The clamp itself lives inside scatterPrincipled (after its texture fetches) via the pathRoughness floor;
//          // The clamp itself lives inside scatterPrincipled (after its texture fetches) via the pathRoughness floor;
            // pathRoughness is updated below from the true post-texture sampled roughness, not the base value
//          // pathRoughness is updated below from the true post-texture sampled roughness, not the base value
            // (which is often a 1.0 placeholder on textured materials and used to poison the anneal).
//          // (which is often a 1.0 placeholder on textured materials and used to poison the anneal).

            if (depth >= 1 && uCacheBlendFactor > 0.0 && max(material.roughness, pathRoughness) > CACHE_ROUGHNESS_GATE && material.transmission < 0.5) {
//          if (depth >= 1 && uCacheBlendFactor > 0.0 && max(material.roughness, pathRoughness) > CACHE_ROUGHNESS_GATE && material.transmission < 0.5) {
                float3 cachedRadiance;
//              float3 cachedRadiance;
                if (readCache(hitPoint, rayHitResult.hitSurfaceNormal, cachedRadiance)) {
//              if (readCache(hitPoint, rayHitResult.hitSurfaceNormal, cachedRadiance)) {
                    float depthFactor = clamp(float(depth - 1) / 3.0, 0.0, 1.0);
//                  float depthFactor = clamp(float(depth - 1) / 3.0, 0.0, 1.0);
                    float blendWeight = uCacheBlendFactor * lerp(0.3, 0.9, depthFactor);
//                  float blendWeight = uCacheBlendFactor * lerp(0.3, 0.9, depthFactor);
                    if (rand() < blendWeight) {
//                  if (rand() < blendWeight) {
                        accumulatedColor += attenuation * cachedRadiance;
//                      accumulatedColor += attenuation * cachedRadiance;
                        break;
//                      break;
                    }
//                  }
                }
//              }
            }
//          }

            // Early Neural Radiance Cache termination: on cacheable secondary bounces, resolve only emission and
//          // Early Neural Radiance Cache termination: on cacheable secondary bounces, resolve only emission and
            // un-annealed ORM so NRC matches nrc_gather_cs.slang's exact cacheability predicate and avoids wasted
//          // un-annealed ORM so NRC matches nrc_gather_cs.slang's exact cacheability predicate and avoids wasted
            // normal mapping, TBN orthonormalization, and Principled BSDF sampling before breaking out of the path.
//          // normal mapping, TBN orthonormalization, and Principled BSDF sampling before breaking out of the path.
            if (depth >= 1 && (uNRCEnabled != 0) && diffuseBounceCount >= 1) {
//          if (depth >= 1 && (uNRCEnabled != 0) && diffuseBounceCount >= 1) {
                float nrcLod = max(0.0, log2(max(rayHitResult.hitDistance * 0.1, 1.0e-6)));
//              float nrcLod = max(0.0, log2(max(rayHitResult.hitDistance * 0.1, 1.0e-6)));
                float2 nrcScaledUv = rayHitResult.hitSurfaceTexcoord * material.uvScale;
//              float2 nrcScaledUv = rayHitResult.hitSurfaceTexcoord * material.uvScale;
                if (material.emissive > 0.0) {
//              if (material.emissive > 0.0) {
                    float3 nrcEmission;
//                  float3 nrcEmission;
                    if (material.textureIndexEmissive > -0.5) {
//                  if (material.textureIndexEmissive > -0.5) {
                        nrcEmission = material.emissive * pow(uSceneTextureArray.SampleLevel(float3(nrcScaledUv, material.textureIndexEmissive), nrcLod).rgb, float3(2.2));
//                      nrcEmission = material.emissive * pow(uSceneTextureArray.SampleLevel(float3(nrcScaledUv, material.textureIndexEmissive), nrcLod).rgb, float3(2.2));
                    } else {
//                  } else {
                        float3 nrcEmitAlbedo = material.albedo.rgb;
//                      float3 nrcEmitAlbedo = material.albedo.rgb;
                        if (material.textureIndexAlbedo > -0.5) {
//                      if (material.textureIndexAlbedo > -0.5) {
                            nrcEmitAlbedo *= pow(uSceneTextureArray.SampleLevel(float3(nrcScaledUv, material.textureIndexAlbedo), nrcLod).rgb, float3(2.2));
//                          nrcEmitAlbedo *= pow(uSceneTextureArray.SampleLevel(float3(nrcScaledUv, material.textureIndexAlbedo), nrcLod).rgb, float3(2.2));
                        }
//                      }
                        nrcEmission = material.emissive * nrcEmitAlbedo;
//                      nrcEmission = material.emissive * nrcEmitAlbedo;
                    }
//                  }
                    if (nrcEmission.r > 0.0 || nrcEmission.g > 0.0 || nrcEmission.b > 0.0) {
//                  if (nrcEmission.r > 0.0 || nrcEmission.g > 0.0 || nrcEmission.b > 0.0) {
                        accumulatedColor += attenuation * nrcEmission;
//                      accumulatedColor += attenuation * nrcEmission;
                        break;
//                      break;
                    }
//                  }
                }
//              }
                float nrcRoughness = material.roughness;
//              float nrcRoughness = material.roughness;
                float nrcMetallic = material.metallic;
//              float nrcMetallic = material.metallic;
                float nrcTransmission = material.transmission;
//              float nrcTransmission = material.transmission;
                float nrcOrmLayer = -10.0;
//              float nrcOrmLayer = -10.0;
                float4 nrcOrm = float4(0.0);
//              float4 nrcOrm = float4(0.0);
                if (material.textureIndexRoughness > -0.5) {
//              if (material.textureIndexRoughness > -0.5) {
                    nrcOrmLayer = material.textureIndexRoughness;
//                  nrcOrmLayer = material.textureIndexRoughness;
                    nrcOrm = uSceneTextureArray.SampleLevel(float3(nrcScaledUv, nrcOrmLayer), nrcLod);
//                  nrcOrm = uSceneTextureArray.SampleLevel(float3(nrcScaledUv, nrcOrmLayer), nrcLod);
                    nrcRoughness = nrcOrm.r;
//                  nrcRoughness = nrcOrm.r;
                }
//              }
                if (material.textureIndexMetallic > -0.5) {
//              if (material.textureIndexMetallic > -0.5) {
                    if (abs(material.textureIndexMetallic - nrcOrmLayer) >= 0.25) {
//                  if (abs(material.textureIndexMetallic - nrcOrmLayer) >= 0.25) {
                        nrcOrmLayer = material.textureIndexMetallic;
//                      nrcOrmLayer = material.textureIndexMetallic;
                        nrcOrm = uSceneTextureArray.SampleLevel(float3(nrcScaledUv, nrcOrmLayer), nrcLod);
//                      nrcOrm = uSceneTextureArray.SampleLevel(float3(nrcScaledUv, nrcOrmLayer), nrcLod);
                    }
//                  }
                    nrcMetallic = nrcOrm.g;
//                  nrcMetallic = nrcOrm.g;
                }
//              }
                if (material.textureIndexTransmission > -0.5) {
//              if (material.textureIndexTransmission > -0.5) {
                    float nrcTransTex = (abs(material.textureIndexTransmission - nrcOrmLayer) < 0.25)
//                  float nrcTransTex = (abs(material.textureIndexTransmission - nrcOrmLayer) < 0.25)
                        ? nrcOrm.b
//                      ? nrcOrm.b
                        : uSceneTextureArray.SampleLevel(float3(nrcScaledUv, material.textureIndexTransmission), nrcLod).b;
//                      : uSceneTextureArray.SampleLevel(float3(nrcScaledUv, material.textureIndexTransmission), nrcLod).b;
                    nrcTransmission *= nrcTransTex;
//                  nrcTransmission *= nrcTransTex;
                }
//              }
                nrcRoughness = max(nrcRoughness, MIN_ROUGHNESS);
//              nrcRoughness = max(nrcRoughness, MIN_ROUGHNESS);
                if (nrcMetallic < 0.99 && nrcTransmission < 0.01 && nrcRoughness >= 0.05) {
//              if (nrcMetallic < 0.99 && nrcTransmission < 0.01 && nrcRoughness >= 0.05) {
                    accumulatedColor += attenuation * evaluateNeuralRadianceCache(hitPoint, rayHitResult.hitSurfaceNormal);
//                  accumulatedColor += attenuation * evaluateNeuralRadianceCache(hitPoint, rayHitResult.hitSurfaceNormal);
                    break;
//                  break;
                }
//              }
            }
//          }

            float3 albedo;
//          float3 albedo;
            float roughness;
//          float roughness;
            float metallic;
//          float metallic;
            float transmission;
//          float transmission;
            float3 shadingNormal;
//          float3 shadingNormal;
            float3 emission;
//          float3 emission;
            float3 scatteredDirection;
//          float3 scatteredDirection;
            float3 scatterAttenuation;
//          float3 scatterAttenuation;
            float scatterPdf;
//          float scatterPdf;
            bool scatterIsDelta;
//          bool scatterIsDelta;

            bool isScattered = scatterPrincipled(currentRay, rayHitResult, material, (depth > 0) ? pathRoughness : 0.0, depth == 0, albedo, roughness, metallic, transmission, shadingNormal, emission, scatteredDirection, scatterAttenuation, scatterPdf, scatterIsDelta);
//          bool isScattered = scatterPrincipled(currentRay, rayHitResult, material, (depth > 0) ? pathRoughness : 0.0, depth == 0, albedo, roughness, metallic, transmission, shadingNormal, emission, scatteredDirection, scatterAttenuation, scatterPdf, scatterIsDelta);

            accumulatedColor += attenuation * emission;
//          accumulatedColor += attenuation * emission;
            float3 bounceDirectRadiance = emission;
//          float3 bounceDirectRadiance = emission;

            // Emitters end the path here. A rejected BSDF sample only ends the indirect path: direct lighting below is an
//          // Emitters end the path here. A rejected BSDF sample only ends the indirect path: direct lighting below is an
            // independent estimator, so it must still run or rough surfaces lose light in proportion to the rejection rate.
//          // independent estimator, so it must still run or rough surfaces lose light in proportion to the rejection rate.
            if (!isScattered && any(emission > float3(0.0))) {
//          if (!isScattered && any(emission > float3(0.0))) {
                break;
//              break;
            }
//          }

            // Track the true (post-texture) sampled roughness so deeper bounces anneal correctly
//          // Track the true (post-texture) sampled roughness so deeper bounces anneal correctly
            pathRoughness = max(pathRoughness, roughness);
//          pathRoughness = max(pathRoughness, roughness);

            // Spatiotemporal ReSTIR Direct Illumination (ST-ReSTIR DI)
//          // Spatiotemporal ReSTIR Direct Illumination (ST-ReSTIR DI)
            bool isSpecularDelta = roughness < 0.05 && (metallic > 0.99 || transmission > 0.99);
//          bool isSpecularDelta = roughness < 0.05 && (metallic > 0.99 || transmission > 0.99);
            bool skipNEE = isSpecularDelta;
//          bool skipNEE = isSpecularDelta;
            // Run ReSTIR DI on all non-delta opaque primary surfaces (including glossy/rough metals),
//          // Run ReSTIR DI on all non-delta opaque primary surfaces (including glossy/rough metals),
            // paired with complementary Power-Heuristic BSDF MIS at bounce 1.
//          // paired with complementary Power-Heuristic BSDF MIS at bounce 1.
            bool executeReSTIR = (depth == 0) && (uReSTIREnabled != 0) && (uPointLightCount > 0) && !isSpecularDelta && (transmission <= 0.0);
//          bool executeReSTIR = (depth == 0) && (uReSTIREnabled != 0) && (uPointLightCount > 0) && !isSpecularDelta && (transmission <= 0.0);

            if (executeReSTIR) {
//          if (executeReSTIR) {
                uint pixelIndex = uint(pixelCoordinates.y * uResolution.x + pixelCoordinates.x);
//              uint pixelIndex = uint(pixelCoordinates.y * uResolution.x + pixelCoordinates.x);
                Reservoir resolvedReservoir = sampleReservoirs[pixelIndex];
//              Reservoir resolvedReservoir = sampleReservoirs[pixelIndex];
                if (resolvedReservoir.surface_depth > 0.0) {
//              if (resolvedReservoir.surface_depth > 0.0) {
                    int finalLightIdx = unpackReservoirLightIndex(resolvedReservoir.light_and_count);
//                  int finalLightIdx = unpackReservoirLightIndex(resolvedReservoir.light_and_count);
                    float finalContributionWeight = resolvedReservoir.contribution_weight;
//                  float finalContributionWeight = resolvedReservoir.contribution_weight;
                    if (finalLightIdx >= 0 && finalContributionWeight > 0.0) {
//                  if (finalLightIdx >= 0 && finalContributionWeight > 0.0) {
                        float3 finalLightNormal = unpackOctSnorm16x2(resolvedReservoir.packed_light_normal);
//                      float3 finalLightNormal = unpackOctSnorm16x2(resolvedReservoir.packed_light_normal);
                        ReSTIRSurface primarySurface = buildReSTIRSurface(hitPoint, shadingNormal, rayHitResult.hitSurfaceNormal, -currentRay.direction, albedo, roughness, metallic);
//                      ReSTIRSurface primarySurface = buildReSTIRSurface(hitPoint, shadingNormal, rayHitResult.hitSurfaceNormal, -currentRay.direction, albedo, roughness, metallic);
                        float3 lightDirection;
//                      float3 lightDirection;
                        float distanceToLight;
//                      float distanceToLight;
                        float3 unshadowedIntegrand = evaluateReSTIRSurfaceIntegrand(primarySurface, finalLightIdx, finalLightNormal, lightDirection, distanceToLight);
//                      float3 unshadowedIntegrand = evaluateReSTIRSurfaceIntegrand(primarySurface, finalLightIdx, finalLightNormal, lightDirection, distanceToLight);
                        if (distanceToLight > EPSILON_OFFSET && any(unshadowedIntegrand > float3(0.0))) {
//                      if (distanceToLight > EPSILON_OFFSET && any(unshadowedIntegrand > float3(0.0))) {
                            Ray shadowRay;
//                          Ray shadowRay;
                            shadowRay.origin = hitPoint;
//                          shadowRay.origin = hitPoint;
                            shadowRay.direction = lightDirection;
//                          shadowRay.direction = lightDirection;
                            Interval shadowInterval;
//                          Interval shadowInterval;
                            shadowInterval.min = EPSILON_OFFSET;
//                          shadowInterval.min = EPSILON_OFFSET;
                            shadowInterval.max = distanceToLight - EPSILON_OFFSET;
//                          shadowInterval.max = distanceToLight - EPSILON_OFFSET;
                            if (!traverseBVHAnyHit(shadowRay, shadowInterval)) {
//                          if (!traverseBVHAnyHit(shadowRay, shadowInterval)) {
                                float3 directLight = unshadowedIntegrand * finalContributionWeight;
//                              float3 directLight = unshadowedIntegrand * finalContributionWeight;
                                directLight *= estimateMediumTransmittance<ShadingRandom>(hitPoint, lightDirection, distanceToLight);
//                              directLight *= estimateMediumTransmittance<ShadingRandom>(hitPoint, lightDirection, distanceToLight);
                                if (any(isnan(directLight)) || any(isinf(directLight))) {
//                              if (any(isnan(directLight)) || any(isinf(directLight))) {
                                    directLight = float3(0.0);
//                                  directLight = float3(0.0);
                                } else {
//                              } else {
                                    directLight = clamp(directLight, float3(0.0), float3(NEE_DIRECT_LIGHT_CLAMP));
//                                  directLight = clamp(directLight, float3(0.0), float3(NEE_DIRECT_LIGHT_CLAMP));
                                }
//                              }
                                accumulatedColor += attenuation * directLight;
//                              accumulatedColor += attenuation * directLight;
                                bounceDirectRadiance += directLight;
//                              bounceDirectRadiance += directLight;
                            }
//                          }
                        }
//                      }
                    }
//                  }
                    skipNEE = true;
//                  skipNEE = true;
                }
//              }
            }
//          }

            // Variable Rate Tracing heatmap overlay (only classified when the visualization toggle is active).
//          // Variable Rate Tracing heatmap overlay (only classified when the visualization toggle is active).
            if (depth == 0 && (uVRTVisualize != 0)) {
//          if (depth == 0 && (uVRTVisualize != 0)) {
                uint vrtRate = classifyPixelTracingRate(rayHitResult.hitSurfaceNormal, roughness, metallic, transmission, maxVec3(emission));
//              uint vrtRate = classifyPixelTracingRate(rayHitResult.hitSurfaceNormal, roughness, metallic, transmission, maxVec3(emission));
                bool isActiveTrace = isPixelActiveForVRT(uint(pixelCoordinates.x), uint(pixelCoordinates.y), vrtRate, uCacheFrameCounter);
//              bool isActiveTrace = isPixelActiveForVRT(uint(pixelCoordinates.x), uint(pixelCoordinates.y), vrtRate, uCacheFrameCounter);
                accumulatedColor = lerp(accumulatedColor, visualizeTracingRate(vrtRate, isActiveTrace) * 2.5, 0.75);
//              accumulatedColor = lerp(accumulatedColor, visualizeTracingRate(vrtRate, isActiveTrace) * 2.5, 0.75);
            }
//          }

            // NRC training records are collected by the dedicated nrc_gather_cs.slang pass.
//          // NRC training records are collected by the dedicated nrc_gather_cs.slang pass.

            // Direct Illumination (Next Event Estimation) with MIS
//          // Direct Illumination (Next Event Estimation) with MIS
            if (uPointLightCount > 0 && !skipNEE) {
//          if (uPointLightCount > 0 && !skipNEE) {
                float lightSelectionRandom = rand();
//              float lightSelectionRandom = rand();
                int selectedLightIndex = max(0, uPointLightCount - 1);
//              int selectedLightIndex = max(0, uPointLightCount - 1);
                for (int lightSearchIndex = 0; lightSearchIndex < uPointLightCount; lightSearchIndex++) {
//              for (int lightSearchIndex = 0; lightSearchIndex < uPointLightCount; lightSearchIndex++) {
                    if (lightSelectionRandom <= uPointLights[lightSearchIndex].cdf) {
//                  if (lightSelectionRandom <= uPointLights[lightSearchIndex].cdf) {
                        selectedLightIndex = lightSearchIndex;
//                      selectedLightIndex = lightSearchIndex;
                        break;
//                      break;
                    }
//                  }
                }
//              }

                float3 lightPosition = uPointLights[selectedLightIndex].position;
//              float3 lightPosition = uPointLights[selectedLightIndex].position;
                float lightRadius = uPointLights[selectedLightIndex].radius;
//              float lightRadius = uPointLights[selectedLightIndex].radius;
                float lightPdf = uPointLights[selectedLightIndex].pdf;
//              float lightPdf = uPointLights[selectedLightIndex].pdf;
                // Sample only the hemisphere of the light sphere facing the shading point to halve wasted (culled) samples
//              // Sample only the hemisphere of the light sphere facing the shading point to halve wasted (culled) samples
                float3 lightToSurfaceOffset = hitPoint - lightPosition;
//              float3 lightToSurfaceOffset = hitPoint - lightPosition;
                float lightToSurfaceLenSq = dot(lightToSurfaceOffset, lightToSurfaceOffset);
//              float lightToSurfaceLenSq = dot(lightToSurfaceOffset, lightToSurfaceOffset);
                float3 lightToSurfaceDirection = (lightToSurfaceLenSq > 1.0e-12) ? (lightToSurfaceOffset * rsqrt(lightToSurfaceLenSq)) : float3(0.0, 1.0, 0.0);
//              float3 lightToSurfaceDirection = (lightToSurfaceLenSq > 1.0e-12) ? (lightToSurfaceOffset * rsqrt(lightToSurfaceLenSq)) : float3(0.0, 1.0, 0.0);
                float3 lightSampleNormal = randomUnitVector();
//              float3 lightSampleNormal = randomUnitVector();
                if (dot(lightSampleNormal, lightToSurfaceDirection) < 0.0) lightSampleNormal = -lightSampleNormal;
//              if (dot(lightSampleNormal, lightToSurfaceDirection) < 0.0) lightSampleNormal = -lightSampleNormal;
                float3 sampledLightPoint = lightPosition + lightSampleNormal * lightRadius;
//              float3 sampledLightPoint = lightPosition + lightSampleNormal * lightRadius;

                float3 shadowRayOffset = sampledLightPoint - hitPoint;
//              float3 shadowRayOffset = sampledLightPoint - hitPoint;
                float actualDistanceToLight = length(shadowRayOffset);
//              float actualDistanceToLight = length(shadowRayOffset);
                // Clamp to slightly above the light's radius to prevent division-by-zero singularities
//              // Clamp to slightly above the light's radius to prevent division-by-zero singularities
                float clampedDistanceToLight = max(actualDistanceToLight, lightRadius + 0.05);
//              float clampedDistanceToLight = max(actualDistanceToLight, lightRadius + 0.05);
                float3 shadowRayDirection = (actualDistanceToLight > 1.0e-6) ? (shadowRayOffset / actualDistanceToLight) : float3(0.0, 1.0, 0.0);
//              float3 shadowRayDirection = (actualDistanceToLight > 1.0e-6) ? (shadowRayOffset / actualDistanceToLight) : float3(0.0, 1.0, 0.0);

                float cosSurfaceAngle = max(0.0, dot(shadingNormal, shadowRayDirection));
//              float cosSurfaceAngle = max(0.0, dot(shadingNormal, shadowRayDirection));
                float3 sampledLightNormal = lightSampleNormal;
//              float3 sampledLightNormal = lightSampleNormal;
                // Removed clamp to correctly cull occluded samples
//              // Removed clamp to correctly cull occluded samples
                float cosLightAngle = dot(sampledLightNormal, -shadowRayDirection);
//              float cosLightAngle = dot(sampledLightNormal, -shadowRayDirection);

                if (lightRadius > 0.0 && actualDistanceToLight > EPSILON_OFFSET && cosSurfaceAngle > 0.0 && cosLightAngle > 0.0 && dot(rayHitResult.hitSurfaceNormal, shadowRayDirection) > 0.0) {
//              if (lightRadius > 0.0 && actualDistanceToLight > EPSILON_OFFSET && cosSurfaceAngle > 0.0 && cosLightAngle > 0.0 && dot(rayHitResult.hitSurfaceNormal, shadowRayDirection) > 0.0) {
                    cosLightAngle = max(cosLightAngle, 1.0e-5);
//                  cosLightAngle = max(cosLightAngle, 1.0e-5);
                    Ray shadowRay;
//                  Ray shadowRay;
                    shadowRay.origin = hitPoint;
//                  shadowRay.origin = hitPoint;
                    shadowRay.direction = shadowRayDirection;
//                  shadowRay.direction = shadowRayDirection;

                    Interval shadowInterval;
//                  Interval shadowInterval;
                    shadowInterval.min = EPSILON_OFFSET;
//                  shadowInterval.min = EPSILON_OFFSET;
                    shadowInterval.max = actualDistanceToLight - EPSILON_OFFSET;
//                  shadowInterval.max = actualDistanceToLight - EPSILON_OFFSET;

                    if (!traverseBVHAnyHit(shadowRay, shadowInterval)) {
//                  if (!traverseBVHAnyHit(shadowRay, shadowInterval)) {
                        // Hemisphere sampling (see above): the sampleable light area is 2*PI*r*r, matching the BRDF-hit MIS area
//                      // Hemisphere sampling (see above): the sampleable light area is 2*PI*r*r, matching the BRDF-hit MIS area
                        float lightSurfaceArea = 2.0 * PI * lightRadius * lightRadius;
//                      float lightSurfaceArea = 2.0 * PI * lightRadius * lightRadius;
                        float pdfLightArea = lightPdf / lightSurfaceArea;
//                      float pdfLightArea = lightPdf / lightSurfaceArea;
                        float lightPdfSolidAngle = (pdfLightArea * clampedDistanceToLight * clampedDistanceToLight) / cosLightAngle;
//                      float lightPdfSolidAngle = (pdfLightArea * clampedDistanceToLight * clampedDistanceToLight) / cosLightAngle;

                        // Single fused evaluation supplies both the MIS counter-pdf and the BSDF value
//                      // Single fused evaluation supplies both the MIS counter-pdf and the BSDF value
                        float brdfPdfSolidAngle;
//                      float brdfPdfSolidAngle;
                        float neeExitingIor = (!rayHitResult.isFrontFaceHit && transmission > 0.0) ? material.ior : 0.0;
//                      float neeExitingIor = (!rayHitResult.isFrontFaceHit && transmission > 0.0) ? material.ior : 0.0;
                        float3 bsdfValue = evalPrincipledBSDFAndPDF(currentRay.direction, shadowRayDirection, shadingNormal, albedo, roughness, metallic, transmission, brdfPdfSolidAngle, neeExitingIor);
//                      float3 bsdfValue = evalPrincipledBSDFAndPDF(currentRay.direction, shadowRayDirection, shadingNormal, albedo, roughness, metallic, transmission, brdfPdfSolidAngle, neeExitingIor);

                        // Scale by max PDF before squaring so large specular/light PDFs never overflow fp32.
//                      // Scale by max PDF before squaring so large specular/light PDFs never overflow fp32.
                        float maxPdf = max(lightPdfSolidAngle, brdfPdfSolidAngle);
//                      float maxPdf = max(lightPdfSolidAngle, brdfPdfSolidAngle);
                        float misWeightNee = 0.0;
//                      float misWeightNee = 0.0;
                        if (maxPdf > 0.0) {
//                      if (maxPdf > 0.0) {
                            float scaledLightPdf = lightPdfSolidAngle / maxPdf;
//                          float scaledLightPdf = lightPdfSolidAngle / maxPdf;
                            float scaledBrdfPdf = brdfPdfSolidAngle / maxPdf;
//                          float scaledBrdfPdf = brdfPdfSolidAngle / maxPdf;
                            misWeightNee = (scaledLightPdf * scaledLightPdf) / (scaledLightPdf * scaledLightPdf + scaledBrdfPdf * scaledBrdfPdf);
//                          misWeightNee = (scaledLightPdf * scaledLightPdf) / (scaledLightPdf * scaledLightPdf + scaledBrdfPdf * scaledBrdfPdf);
                        }
//                      }

                        // Radiance emitted by the point light's surface (MIS-weighted before firefly clamp to match ReSTIR DI)
//                      // Radiance emitted by the point light's surface (MIS-weighted before firefly clamp to match ReSTIR DI)
                        float3 directLight = uPointLights[selectedLightIndex].color * bsdfValue * cosSurfaceAngle * misWeightNee / max(lightPdfSolidAngle, NEE_PDF_EPSILON);
//                      float3 directLight = uPointLights[selectedLightIndex].color * bsdfValue * cosSurfaceAngle * misWeightNee / max(lightPdfSolidAngle, NEE_PDF_EPSILON);
                        directLight *= estimateMediumTransmittance<ShadingRandom>(hitPoint, shadowRayDirection, actualDistanceToLight);
//                      directLight *= estimateMediumTransmittance<ShadingRandom>(hitPoint, shadowRayDirection, actualDistanceToLight);
                        // Sanitize before clamping so NaN/Inf cannot turn into NEE_DIRECT_LIGHT_CLAMP fireflies.
//                      // Sanitize before clamping so NaN/Inf cannot turn into NEE_DIRECT_LIGHT_CLAMP fireflies.
                        if (any(isnan(directLight)) || any(isinf(directLight))) {
//                      if (any(isnan(directLight)) || any(isinf(directLight))) {
                            directLight = float3(0.0);
//                          directLight = float3(0.0);
                        } else {
//                      } else {
                            directLight = clamp(directLight, float3(0.0), float3(NEE_DIRECT_LIGHT_CLAMP));
//                          directLight = clamp(directLight, float3(0.0), float3(NEE_DIRECT_LIGHT_CLAMP));
                        }
//                      }
                        accumulatedColor += attenuation * directLight;
//                      accumulatedColor += attenuation * directLight;
                        bounceDirectRadiance += directLight;
//                      bounceDirectRadiance += directLight;
                    }
//                  }
                }
//              }
            }
//          }

            if (depth >= 1 && uCacheBlendFactor > 0.0 && !scatterIsDelta) {
//          if (depth >= 1 && uCacheBlendFactor > 0.0 && !scatterIsDelta) {
                writeCache(hitPoint, rayHitResult.hitSurfaceNormal, bounceDirectRadiance);
//              writeCache(hitPoint, rayHitResult.hitSurfaceNormal, bounceDirectRadiance);
            }
//          }

            // No valid continuation direction was sampled: stop after direct lighting has been added.
//          // No valid continuation direction was sampled: stop after direct lighting has been added.
            if (!isScattered) {
//          if (!isScattered) {
                break;
//              break;
            }
//          }

            attenuation *= scatterAttenuation;
//          attenuation *= scatterAttenuation;

            // Russian Roulette: Stochastically terminate low-contribution paths to improve performance
//          // Russian Roulette: Stochastically terminate low-contribution paths to improve performance
            uint minBouncesForRR = RR_MIN_BOUNCES;
//          uint minBouncesForRR = RR_MIN_BOUNCES;
            if (depth >= minBouncesForRR) {
//          if (depth >= minBouncesForRR) {
                // Clamp probability to avoid extreme weights and premature termination
//              // Clamp probability to avoid extreme weights and premature termination
                float survivalProbability = clamp(maxVec3(attenuation), RR_MIN_PROBABILITY, RR_MAX_PROBABILITY);
//              float survivalProbability = clamp(maxVec3(attenuation), RR_MIN_PROBABILITY, RR_MAX_PROBABILITY);
                if (rand() > survivalProbability) break;
//              if (rand() > survivalProbability) break;
                attenuation *= 1.0 / survivalProbability;
//              attenuation *= 1.0 / survivalProbability;
            }
//          }

            currentRay.origin = hitPoint;
//          currentRay.origin = hitPoint;
            currentRay.direction = scatteredDirection;
//          currentRay.direction = scatteredDirection;
            lastBrdfPdfSolidAngle = scatterPdf;
//          lastBrdfPdfSolidAngle = scatterPdf;
            bool isDeltaBounce = scatterIsDelta || isSpecularDelta;
//          bool isDeltaBounce = scatterIsDelta || isSpecularDelta;
            lastWasDelta = isDeltaBounce;
//          lastWasDelta = isDeltaBounce;
            if (!isDeltaBounce) {
//          if (!isDeltaBounce) {
                diffuseBounceCount++;
//              diffuseBounceCount++;
            }
//          }
            lastSkippedNEE = isSpecularDelta;
//          lastSkippedNEE = isSpecularDelta;
        }
//      }

        // Prevent NaN, Inf, or negative radiance propagation BEFORE ACCUM_CLAMP so min(NaN, clamp) never turns NaN into white fireflies
//      // Prevent NaN, Inf, or negative radiance propagation BEFORE ACCUM_CLAMP so min(NaN, clamp) never turns NaN into white fireflies
        if (any(isnan(accumulatedColor)) || any(isinf(accumulatedColor))) {
//      if (any(isnan(accumulatedColor)) || any(isinf(accumulatedColor))) {
            accumulatedColor = float3(0.0);
//          accumulatedColor = float3(0.0);
        } else {
//      } else {
            accumulatedColor = clamp(accumulatedColor, float3(0.0), float3(ACCUM_CLAMP));
//          accumulatedColor = clamp(accumulatedColor, float3(0.0), float3(ACCUM_CLAMP));
        }
//      }

        // Temporal Reprojection Accumulation: folds this frame's noisy radiance estimate into a persistent history buffer as a cumulative moving average, blending with weight 1/uFrameCount so each new sample contributes its equal share of the running mean. On the first frame (or after a camera/scene reset) the history is discarded and the buffer reseeded with full weight; across many stationary frames the variance of the mean falls as ~1/N, progressively resolving the stochastic noise into a clean, converged image. Tone mapping and final output are deferred to the separate denoise pass.
//      // Temporal Reprojection Accumulation: folds this frame's noisy radiance estimate into a persistent history buffer as a cumulative moving average, blending with weight 1/uFrameCount so each new sample contributes its equal share of the running mean. On the first frame (or after a camera/scene reset) the history is discarded and the buffer reseeded with full weight; across many stationary frames the variance of the mean falls as ~1/N, progressively resolving the stochastic noise into a clean, converged image. Tone mapping and final output are deferred to the separate denoise pass.
        float4 previousAccumulation = textureAccumHistory.Load(int3(pixelCoordinates, 0));
//      float4 previousAccumulation = textureAccumHistory.Load(int3(pixelCoordinates, 0));
        float3 historyColor = previousAccumulation.rgb;
//      float3 historyColor = previousAccumulation.rgb;
        float blendAlpha = 1.0 / float(uFrameCount);
//      float blendAlpha = 1.0 / float(uFrameCount);
        blendAlpha = max(blendAlpha, 0.001 /* 0.01 */);
//      blendAlpha = max(blendAlpha, 0.001 /* 0.01 */);
        if (uFrameCount == 1) {
//      if (uFrameCount == 1) {
            historyColor = float3(0.0);
//          historyColor = float3(0.0);
            blendAlpha = 1.0;
//          blendAlpha = 1.0;
        }
//      }
        float3 blendedColor = lerp(historyColor, accumulatedColor, blendAlpha);
//      float3 blendedColor = lerp(historyColor, accumulatedColor, blendAlpha);
        textureAccum.Store(pixelCoordinates, float4(blendedColor, 1.0));
//      textureAccum.Store(pixelCoordinates, float4(blendedColor, 1.0));

        // Note: Tone mapping and output moved to hybrid_denoise_cs.slang
//      // Note: Tone mapping and output moved to hybrid_denoise_cs.slang
    }
//  }
