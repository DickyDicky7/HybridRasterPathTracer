    // ============================================================================
//  // ============================================================================
    // In-scene participating media.
//  // In-scene participating media.
    //
//  //
    // Axis-aligned volumes of fog (homogeneous) or cloud (procedural, heterogeneous) that the path
//  // Axis-aligned volumes of fog (homogeneous) or cloud (procedural, heterogeneous) that the path
    // tracer scatters inside, instead of treating the space between surfaces as vacuum.
//  // tracer scatters inside, instead of treating the space between surfaces as vacuum.
    //
//  //
    // Free-flight distances are sampled per volume -- analytically for fog, by delta tracking
//  // Free-flight distances are sampled per volume -- analytically for fog, by delta tracking
    // (Woodcock) against the volume's own majorant for clouds -- and the nearest collision wins.
//  // (Woodcock) against the volume's own majorant for clouds -- and the nearest collision wins.
    // Overlapping volumes stay unbiased this way: extinction coefficients add, and the first
//  // Overlapping volumes stay unbiased this way: extinction coefficients add, and the first
    // collision of a sum of independent media is the earliest of each medium's first collision.
//  // collision of a sum of independent media is the earliest of each medium's first collision.
    // Shadow rays use the matching transmittance estimators: Beer-Lambert for fog, ratio tracking
//  // Shadow rays use the matching transmittance estimators: Beer-Lambert for fog, ratio tracking
    // (Cramer 1978, Novak et al. 2014) for clouds.
//  // (Cramer 1978, Novak et al. 2014) for clouds.
    //
//  //
    // Extinction is grey (one scalar per volume) and colour lives in the single-scattering albedo, so
//  // Extinction is grey (one scalar per volume) and colour lives in the single-scattering albedo, so
    // a real collision always scatters and multiplies the throughput by the albedo, and passing
//  // a real collision always scatters and multiplies the throughput by the albedo, and passing
    // through leaves the throughput untouched.
//  // through leaves the throughput untouched.
    //
//  //
    // The trackers draw their random numbers through IMediumRandom: each pass passes its own generator
//  // The trackers draw their random numbers through IMediumRandom: each pass passes its own generator
    // as the generic argument (e.g. estimateMediumTransmittance<ShadingRandom>(...)), so the volumes
//  // as the generic argument (e.g. estimateMediumTransmittance<ShadingRandom>(...)), so the volumes
    // consume the same RNG stream as the rest of that pass.
//  // consume the same RNG stream as the rest of that pass.
    // ============================================================================
//  // ============================================================================
    module participating_media;
//  module participating_media;

    import math_constants;
//  import math_constants;
    import volumetric_common;
//  import volumetric_common;

    // A pass's random number generator: next() yields a uniform float in [0, 1).
//  // A pass's random number generator: next() yields a uniform float in [0, 1).
    public interface IMediumRandom {
//  public interface IMediumRandom {
        static float next();
//      static float next();
    }
//  }

    public static const int MAX_MEDIUM_VOLUMES = 4;
//  public static const int MAX_MEDIUM_VOLUMES = 4;
    public static const int MEDIUM_KIND_FOG = 0;
//  public static const int MEDIUM_KIND_FOG = 0;
    public static const int MEDIUM_KIND_CLOUD = 1;
//  public static const int MEDIUM_KIND_CLOUD = 1;
    public static const int MEDIUM_MAX_TRACKING_STEPS = 256;
//  public static const int MEDIUM_MAX_TRACKING_STEPS = 256;
    public static const float MEDIUM_DETAIL_EROSION = 0.3;
//  public static const float MEDIUM_DETAIL_EROSION = 0.3;
    public static const float MEDIUM_RATIO_TRACKING_ROULETTE = 0.1;
//  public static const float MEDIUM_RATIO_TRACKING_ROULETTE = 0.1;

    public struct MediumVolume {
//  public struct MediumVolume {
        public float3 aabbMin;
//      public float3 aabbMin;
        public float density;        // majorant extinction coefficient, per world unit
//      public float density;        // majorant extinction coefficient, per world unit
        public float3 aabbMax;
//      public float3 aabbMax;
        public float anisotropy;     // Henyey-Greenstein g
//      public float anisotropy;     // Henyey-Greenstein g
        public float3 albedo;          // single-scattering albedo
//      public float3 albedo;          // single-scattering albedo
        public float noiseFrequency; // noise tiles per world unit (clouds only)
//      public float noiseFrequency; // noise tiles per world unit (clouds only)
        public int kind;             // MEDIUM_KIND_FOG or MEDIUM_KIND_CLOUD
//      public int kind;             // MEDIUM_KIND_FOG or MEDIUM_KIND_CLOUD
    };
//  };

    public uniform int uMediaEnabled;
//  public uniform int uMediaEnabled;
    public uniform int uMediumVolumeCount;
//  public uniform int uMediumVolumeCount;
    public uniform MediumVolume uMediumVolumes[MAX_MEDIUM_VOLUMES];
//  public uniform MediumVolume uMediumVolumes[MAX_MEDIUM_VOLUMES];

    public bool isMediaActive() {
//  public bool isMediaActive() {
        return (uMediaEnabled != 0) && uMediumVolumeCount > 0;
//      return (uMediaEnabled != 0) && uMediumVolumeCount > 0;
    }
//  }

    // Intersects a volume clipped to [0, segmentEnd], outputting the box-normalized ray coordinates for clouds
//  // Intersects a volume clipped to [0, segmentEnd], outputting the box-normalized ray coordinates for clouds
    // so tracking loops reuse them directly. Cloud volumes intersect their inscribed ellipsoid directly (strict
//  // so tracking loops reuse them directly. Cloud volumes intersect their inscribed ellipsoid directly (strict
    // subset of the AABB, skipping the redundant slab test) using Haines' cancellation-free ray-sphere form.
//  // subset of the AABB, skipping the redundant slab test) using Haines' cancellation-free ray-sphere form.
    bool intersectMediumVolumeLocal(int volumeIndex, float3 rayOrigin, float3 rayDirection, float segmentEnd,
//  bool intersectMediumVolumeLocal(int volumeIndex, float3 rayOrigin, float3 rayDirection, float segmentEnd,
                                    out float entryDistance, out float exitDistance,
//                                  out float entryDistance, out float exitDistance,
                                    out float3 localOrigin, out float3 localDirection) {
//                                  out float3 localOrigin, out float3 localDirection) {
        entryDistance = 0.0;
//      entryDistance = 0.0;
        exitDistance = 0.0;
//      exitDistance = 0.0;
        localOrigin = float3(0.0);
//      localOrigin = float3(0.0);
        localDirection = float3(0.0);
//      localDirection = float3(0.0);
        if (uMediumVolumes[volumeIndex].kind == MEDIUM_KIND_CLOUD) {
//      if (uMediumVolumes[volumeIndex].kind == MEDIUM_KIND_CLOUD) {
            // A cloud is clipped to the ellipsoid inscribed in its box: mediumVolumeDensity's shape mask is exactly 0
//          // A cloud is clipped to the ellipsoid inscribed in its box: mediumVolumeDensity's shape mask is exactly 0
            // wherever the box-normalized radius reaches 1, so the density outside that ellipsoid is 0. Walking only the
//          // wherever the box-normalized radius reaches 1, so the density outside that ellipsoid is 0. Walking only the
            // inner part is exact, not an approximation -- delta tracking's free flights are memoryless, so null collisions
//          // inner part is exact, not an approximation -- delta tracking's free flights are memoryless, so null collisions
            // skipped in empty space cannot move the first real one, and ratio tracking's factor there is 1 - 0 = 1 -- and it
//          // skipped in empty space cannot move the first real one, and ratio tracking's factor there is 1 - 0 = 1 -- and it
            // spares every tracking step (up to two noise fetches each) the box corners used to cost.
//          // spares every tracking step (up to two noise fetches each) the box corners used to cost.
            // Haines' ray-unit-sphere form: project origin onto the ray first so distant origins never lose precision.
//          // Haines' ray-unit-sphere form: project origin onto the ray first so distant origins never lose precision.
            float3 volumeCentre = 0.5 * (uMediumVolumes[volumeIndex].aabbMin + uMediumVolumes[volumeIndex].aabbMax);
//          float3 volumeCentre = 0.5 * (uMediumVolumes[volumeIndex].aabbMin + uMediumVolumes[volumeIndex].aabbMax);
            float3 volumeHalfExtent = max(0.5 * (uMediumVolumes[volumeIndex].aabbMax - uMediumVolumes[volumeIndex].aabbMin), float3(1.0e-6));
//          float3 volumeHalfExtent = max(0.5 * (uMediumVolumes[volumeIndex].aabbMax - uMediumVolumes[volumeIndex].aabbMin), float3(1.0e-6));
            float3 invHalfExtent = 1.0 / volumeHalfExtent;
//          float3 invHalfExtent = 1.0 / volumeHalfExtent;
            localOrigin = (rayOrigin - volumeCentre) * invHalfExtent;
//          localOrigin = (rayOrigin - volumeCentre) * invHalfExtent;
            localDirection = rayDirection * invHalfExtent;
//          localDirection = rayDirection * invHalfExtent;
            float quadraticA = dot(localDirection, localDirection);
//          float quadraticA = dot(localDirection, localDirection);
            if (!(quadraticA > 1.0e-12)) {
//          if (!(quadraticA > 1.0e-12)) {
                return false;
//              return false;
            }
//          }
            float invQuadraticA = 1.0 / quadraticA;
//          float invQuadraticA = 1.0 / quadraticA;
            float closestT = -dot(localOrigin, localDirection) * invQuadraticA;
//          float closestT = -dot(localOrigin, localDirection) * invQuadraticA;
            float3 closestPoint = localOrigin + localDirection * closestT;
//          float3 closestPoint = localOrigin + localDirection * closestT;
            float radiusOffsetSquared = 1.0 - dot(closestPoint, closestPoint);
//          float radiusOffsetSquared = 1.0 - dot(closestPoint, closestPoint);
            if (!(radiusOffsetSquared > 0.0)) {
//          if (!(radiusOffsetSquared > 0.0)) {
                return false;
//              return false;
            }
//          }
            float halfChord = sqrt(radiusOffsetSquared * invQuadraticA);
//          float halfChord = sqrt(radiusOffsetSquared * invQuadraticA);
            entryDistance = max(closestT - halfChord, 0.0);
//          entryDistance = max(closestT - halfChord, 0.0);
            exitDistance = min(closestT + halfChord, segmentEnd);
//          exitDistance = min(closestT + halfChord, segmentEnd);
            return exitDistance > entryDistance;
//          return exitDistance > entryDistance;
        }
//      }
        float3 directionSign = sign(rayDirection);
//      float3 directionSign = sign(rayDirection);
        directionSign += 1.0 - abs(directionSign);
//      directionSign += 1.0 - abs(directionSign);
        float3 safeDirection = rayDirection + step(abs(rayDirection), float3(1e-8)) * directionSign * 1e-8;
//      float3 safeDirection = rayDirection + step(abs(rayDirection), float3(1e-8)) * directionSign * 1e-8;
        float3 inverseDirection = 1.0 / safeDirection;
//      float3 inverseDirection = 1.0 / safeDirection;
        float3 slabNear = (uMediumVolumes[volumeIndex].aabbMin - rayOrigin) * inverseDirection;
//      float3 slabNear = (uMediumVolumes[volumeIndex].aabbMin - rayOrigin) * inverseDirection;
        float3 slabFar = (uMediumVolumes[volumeIndex].aabbMax - rayOrigin) * inverseDirection;
//      float3 slabFar = (uMediumVolumes[volumeIndex].aabbMax - rayOrigin) * inverseDirection;
        float3 slabMin = min(slabNear, slabFar);
//      float3 slabMin = min(slabNear, slabFar);
        float3 slabMax = max(slabNear, slabFar);
//      float3 slabMax = max(slabNear, slabFar);
        entryDistance = max(max(max(slabMin.x, slabMin.y), slabMin.z), 0.0);
//      entryDistance = max(max(max(slabMin.x, slabMin.y), slabMin.z), 0.0);
        exitDistance = min(min(min(slabMax.x, slabMax.y), slabMax.z), segmentEnd);
//      exitDistance = min(min(min(slabMax.x, slabMax.y), slabMax.z), segmentEnd);
        return exitDistance > entryDistance;
//      return exitDistance > entryDistance;
    }
//  }

    // Slab test clipped to [0, segmentEnd]; returns the overlap as (entry, exit).
//  // Slab test clipped to [0, segmentEnd]; returns the overlap as (entry, exit).
    public bool intersectMediumVolume(int volumeIndex, float3 rayOrigin, float3 rayDirection, float segmentEnd, out float entryDistance, out float exitDistance) {
//  public bool intersectMediumVolume(int volumeIndex, float3 rayOrigin, float3 rayDirection, float segmentEnd, out float entryDistance, out float exitDistance) {
        float3 unusedLocalOrigin;
//      float3 unusedLocalOrigin;
        float3 unusedLocalDirection;
//      float3 unusedLocalDirection;
        return intersectMediumVolumeLocal(volumeIndex, rayOrigin, rayDirection, segmentEnd, entryDistance, exitDistance, unusedLocalOrigin, unusedLocalDirection);
//      return intersectMediumVolumeLocal(volumeIndex, rayOrigin, rayDirection, segmentEnd, entryDistance, exitDistance, unusedLocalOrigin, unusedLocalDirection);
    }
//  }

    // Coarse cloud density before high-frequency detail erosion, in [0, 1].
//  // Coarse cloud density before high-frequency detail erosion, in [0, 1].
    // Because detail is strictly in [0, 1], eroding by detail * MEDIUM_DETAIL_EROSION only moves density
//  // Because detail is strictly in [0, 1], eroding by detail * MEDIUM_DETAIL_EROSION only moves density
    // inside [max(0, (d - e) / (1 - e)), d], letting delta tracking skip the 3D detail fetch whenever the
//  // inside [max(0, (d - e) / (1 - e)), d], letting delta tracking skip the 3D detail fetch whenever the
    // collision random falls outside that narrow interval (exact, zero approximation).
//  // collision random falls outside that narrow interval (exact, zero approximation).
    float cloudBaseDensityFromLocal(float3 localPosition, float3 noiseCoordinates) {
//  float cloudBaseDensityFromLocal(float3 localPosition, float3 noiseCoordinates) {
        float localRadiusSquared = dot(localPosition, localPosition);
//      float localRadiusSquared = dot(localPosition, localPosition);
        if (!(localRadiusSquared < 1.0) || !(localPosition.y > -1.0)) {
//      if (!(localRadiusSquared < 1.0) || !(localPosition.y > -1.0)) {
            return 0.0;
//          return 0.0;
        }
//      }
        float shape = clamp(remapValue(sqrt(localRadiusSquared), 1.0, 0.3, 0.0, 1.0), 0.0, 1.0);
//      float shape = clamp(remapValue(sqrt(localRadiusSquared), 1.0, 0.3, 0.0, 1.0), 0.0, 1.0);
        shape *= clamp(remapValue(localPosition.y, -1.0, -0.6, 0.0, 1.0), 0.0, 1.0);
//      shape *= clamp(remapValue(localPosition.y, -1.0, -0.6, 0.0, 1.0), 0.0, 1.0);
        if (!(shape > 0.0)) {
//      if (!(shape > 0.0)) {
            return 0.0;
//          return 0.0;
        }
//      }
        float baseShape = sampleCloudBaseShape(noiseCoordinates);
//      float baseShape = sampleCloudBaseShape(noiseCoordinates);
        return clamp(remapValue(baseShape, 1.0 - shape, 1.0, 0.0, 1.0), 0.0, 1.0);
//      return clamp(remapValue(baseShape, 1.0 - shape, 1.0, 0.0, 1.0), 0.0, 1.0);
    }
//  }

    // Normalized cloud density evaluated from pre-transformed local ellipsoid and noise coordinates so
//  // Normalized cloud density evaluated from pre-transformed local ellipsoid and noise coordinates so
    // tracking loops avoid repeating box-centre / reciprocal-extent divisions on every free-flight step.
//  // tracking loops avoid repeating box-centre / reciprocal-extent divisions on every free-flight step.
    float cloudDensityFromLocal(float3 localPosition, float3 noiseCoordinates) {
//  float cloudDensityFromLocal(float3 localPosition, float3 noiseCoordinates) {
        float density = cloudBaseDensityFromLocal(localPosition, noiseCoordinates);
//      float density = cloudBaseDensityFromLocal(localPosition, noiseCoordinates);
        if (!(density > 0.0)) {
//      if (!(density > 0.0)) {
            return 0.0;
//          return 0.0;
        }
//      }
        float detail = sampleCloudDetail(noiseCoordinates * 4.0);
//      float detail = sampleCloudDetail(noiseCoordinates * 4.0);
        return clamp(remapValue(density, detail * MEDIUM_DETAIL_EROSION, 1.0, 0.0, 1.0), 0.0, 1.0);
//      return clamp(remapValue(density, detail * MEDIUM_DETAIL_EROSION, 1.0, 0.0, 1.0), 0.0, 1.0);
    }
//  }

    // Normalized density in [0, 1], so the volume's density field doubles as its exact majorant.
//  // Normalized density in [0, 1], so the volume's density field doubles as its exact majorant.
    // Clouds are an ellipsoidal puff with a flattened base, carved by the shared Perlin-Worley noise.
//  // Clouds are an ellipsoidal puff with a flattened base, carved by the shared Perlin-Worley noise.
    public float mediumVolumeDensity(int volumeIndex, float3 position) {
//  public float mediumVolumeDensity(int volumeIndex, float3 position) {
        if (uMediumVolumes[volumeIndex].kind == MEDIUM_KIND_FOG) {
//      if (uMediumVolumes[volumeIndex].kind == MEDIUM_KIND_FOG) {
            return 1.0;
//          return 1.0;
        }
//      }
        float3 volumeCentre = 0.5 * (uMediumVolumes[volumeIndex].aabbMin + uMediumVolumes[volumeIndex].aabbMax);
//      float3 volumeCentre = 0.5 * (uMediumVolumes[volumeIndex].aabbMin + uMediumVolumes[volumeIndex].aabbMax);
        float3 volumeHalfExtent = max(0.5 * (uMediumVolumes[volumeIndex].aabbMax - uMediumVolumes[volumeIndex].aabbMin), float3(1.0e-6));
//      float3 volumeHalfExtent = max(0.5 * (uMediumVolumes[volumeIndex].aabbMax - uMediumVolumes[volumeIndex].aabbMin), float3(1.0e-6));
        return cloudDensityFromLocal((position - volumeCentre) / volumeHalfExtent, position * uMediumVolumes[volumeIndex].noiseFrequency);
//      return cloudDensityFromLocal((position - volumeCentre) / volumeHalfExtent, position * uMediumVolumes[volumeIndex].noiseFrequency);
    }
//  }

    float sampleMediumVolumeFreeFlightLocal<Random : IMediumRandom>(int volumeIndex, float3 rayOrigin, float3 rayDirection,
//  float sampleMediumVolumeFreeFlightLocal<Random : IMediumRandom>(int volumeIndex, float3 rayOrigin, float3 rayDirection,
                                                                    float entryDistance, float exitDistance,
//                                                                  float entryDistance, float exitDistance,
                                                                    float3 localOrigin, float3 localDirection) {
//                                                                  float3 localOrigin, float3 localDirection) {
        float majorant = uMediumVolumes[volumeIndex].density;
//      float majorant = uMediumVolumes[volumeIndex].density;
        if (!(majorant > 0.0)) {
//      if (!(majorant > 0.0)) {
            return INF;
//          return INF;
        }
//      }
        float invMajorant = 1.0 / majorant;
//      float invMajorant = 1.0 / majorant;
        float trackedDistance = entryDistance;
//      float trackedDistance = entryDistance;
        if (uMediumVolumes[volumeIndex].kind == MEDIUM_KIND_FOG) {
//      if (uMediumVolumes[volumeIndex].kind == MEDIUM_KIND_FOG) {
            trackedDistance -= log(1.0 - Random.next()) * invMajorant;
//          trackedDistance -= log(1.0 - Random.next()) * invMajorant;
            return (trackedDistance < exitDistance) ? trackedDistance : INF;
//          return (trackedDistance < exitDistance) ? trackedDistance : INF;
        }
//      }
        float noiseFrequency = uMediumVolumes[volumeIndex].noiseFrequency;
//      float noiseFrequency = uMediumVolumes[volumeIndex].noiseFrequency;
        float3 noiseOrigin = rayOrigin * noiseFrequency;
//      float3 noiseOrigin = rayOrigin * noiseFrequency;
        float3 noiseDirection = rayDirection * noiseFrequency;
//      float3 noiseDirection = rayDirection * noiseFrequency;
        const float invOneMinusErosion = 1.0 / (1.0 - MEDIUM_DETAIL_EROSION);
//      const float invOneMinusErosion = 1.0 / (1.0 - MEDIUM_DETAIL_EROSION);
        for (int trackingStep = 0; trackingStep < MEDIUM_MAX_TRACKING_STEPS; trackingStep++) {
//      for (int trackingStep = 0; trackingStep < MEDIUM_MAX_TRACKING_STEPS; trackingStep++) {
            trackedDistance -= log(1.0 - Random.next()) * invMajorant;
//          trackedDistance -= log(1.0 - Random.next()) * invMajorant;
            if (!(trackedDistance < exitDistance)) {
//          if (!(trackedDistance < exitDistance)) {
                return INF;
//              return INF;
            }
//          }
            // Draw the acceptance variate upfront so the RNG stream stays identical while exact upper/lower
//          // Draw the acceptance variate upfront so the RNG stream stays identical while exact upper/lower
            // bounds on detail erosion skip the second 3D texture fetch on most steps.
//          // bounds on detail erosion skip the second 3D texture fetch on most steps.
            float collisionRandom = Random.next();
//          float collisionRandom = Random.next();
            float3 sampleNoiseCoordinates = noiseOrigin + noiseDirection * trackedDistance;
//          float3 sampleNoiseCoordinates = noiseOrigin + noiseDirection * trackedDistance;
            float baseDensity = cloudBaseDensityFromLocal(localOrigin + localDirection * trackedDistance, sampleNoiseCoordinates);
//          float baseDensity = cloudBaseDensityFromLocal(localOrigin + localDirection * trackedDistance, sampleNoiseCoordinates);
            if (!(collisionRandom < baseDensity)) {
//          if (!(collisionRandom < baseDensity)) {
                continue;
//              continue;
            }
//          }
            float minErodedDensity = (baseDensity - MEDIUM_DETAIL_EROSION) * invOneMinusErosion;
//          float minErodedDensity = (baseDensity - MEDIUM_DETAIL_EROSION) * invOneMinusErosion;
            if (collisionRandom < minErodedDensity - 1.0e-5) {
//          if (collisionRandom < minErodedDensity - 1.0e-5) {
                return trackedDistance;
//              return trackedDistance;
            }
//          }
            float detail = sampleCloudDetail(sampleNoiseCoordinates * 4.0);
//          float detail = sampleCloudDetail(sampleNoiseCoordinates * 4.0);
            float erodedDensity = clamp(remapValue(baseDensity, detail * MEDIUM_DETAIL_EROSION, 1.0, 0.0, 1.0), 0.0, 1.0);
//          float erodedDensity = clamp(remapValue(baseDensity, detail * MEDIUM_DETAIL_EROSION, 1.0, 0.0, 1.0), 0.0, 1.0);
            if (collisionRandom < erodedDensity) {
//          if (collisionRandom < erodedDensity) {
                return trackedDistance;
//              return trackedDistance;
            }
//          }
        }
//      }
        return INF;
//      return INF;
    }
//  }

    // Distance to this volume's first real collision inside [entryDistance, exitDistance], or INF.
//  // Distance to this volume's first real collision inside [entryDistance, exitDistance], or INF.
    public float sampleMediumVolumeFreeFlight<Random : IMediumRandom>(int volumeIndex, float3 rayOrigin, float3 rayDirection, float entryDistance, float exitDistance) {
//  public float sampleMediumVolumeFreeFlight<Random : IMediumRandom>(int volumeIndex, float3 rayOrigin, float3 rayDirection, float entryDistance, float exitDistance) {
        float3 volumeCentre = 0.5 * (uMediumVolumes[volumeIndex].aabbMin + uMediumVolumes[volumeIndex].aabbMax);
//      float3 volumeCentre = 0.5 * (uMediumVolumes[volumeIndex].aabbMin + uMediumVolumes[volumeIndex].aabbMax);
        float3 invHalfExtent = 1.0 / max(0.5 * (uMediumVolumes[volumeIndex].aabbMax - uMediumVolumes[volumeIndex].aabbMin), float3(1.0e-6));
//      float3 invHalfExtent = 1.0 / max(0.5 * (uMediumVolumes[volumeIndex].aabbMax - uMediumVolumes[volumeIndex].aabbMin), float3(1.0e-6));
        return sampleMediumVolumeFreeFlightLocal<Random>(volumeIndex, rayOrigin, rayDirection, entryDistance, exitDistance,
//      return sampleMediumVolumeFreeFlightLocal<Random>(volumeIndex, rayOrigin, rayDirection, entryDistance, exitDistance,
                                                         (rayOrigin - volumeCentre) * invHalfExtent, rayDirection * invHalfExtent);
//                                                       (rayOrigin - volumeCentre) * invHalfExtent, rayDirection * invHalfExtent);
    }
//  }

    // Samples where along [0, segmentEnd] the ray first scatters in any volume. Returns false when the
//  // Samples where along [0, segmentEnd] the ray first scatters in any volume. Returns false when the
    // ray crosses every volume unscattered, which (with grey extinction) needs no throughput change.
//  // ray crosses every volume unscattered, which (with grey extinction) needs no throughput change.
    public bool sampleMediumScattering<Random : IMediumRandom>(float3 rayOrigin, float3 rayDirection, float segmentEnd, out float scatterDistance, out int scatterVolumeIndex) {
//  public bool sampleMediumScattering<Random : IMediumRandom>(float3 rayOrigin, float3 rayDirection, float segmentEnd, out float scatterDistance, out int scatterVolumeIndex) {
        scatterDistance = INF;
//      scatterDistance = INF;
        scatterVolumeIndex = -1;
//      scatterVolumeIndex = -1;
        if (!isMediaActive()) {
//      if (!isMediaActive()) {
            return false;
//          return false;
        }
//      }
        for (int volumeIndex = 0; volumeIndex < min(uMediumVolumeCount, MAX_MEDIUM_VOLUMES); volumeIndex++) {
//      for (int volumeIndex = 0; volumeIndex < min(uMediumVolumeCount, MAX_MEDIUM_VOLUMES); volumeIndex++) {
            float entryDistance;
//          float entryDistance;
            float exitDistance;
//          float exitDistance;
            float3 localOrigin;
//          float3 localOrigin;
            float3 localDirection;
//          float3 localDirection;
            if (!intersectMediumVolumeLocal(volumeIndex, rayOrigin, rayDirection, min(segmentEnd, scatterDistance),
//          if (!intersectMediumVolumeLocal(volumeIndex, rayOrigin, rayDirection, min(segmentEnd, scatterDistance),
                                            entryDistance, exitDistance, localOrigin, localDirection)) {
//                                          entryDistance, exitDistance, localOrigin, localDirection)) {
                continue;
//              continue;
            }
//          }
            float collisionDistance = sampleMediumVolumeFreeFlightLocal<Random>(volumeIndex, rayOrigin, rayDirection,
//          float collisionDistance = sampleMediumVolumeFreeFlightLocal<Random>(volumeIndex, rayOrigin, rayDirection,
                                                                                entryDistance, exitDistance, localOrigin, localDirection);
//                                                                              entryDistance, exitDistance, localOrigin, localDirection);
            if (collisionDistance < scatterDistance) {
//          if (collisionDistance < scatterDistance) {
                scatterDistance = collisionDistance;
//              scatterDistance = collisionDistance;
                scatterVolumeIndex = volumeIndex;
//              scatterVolumeIndex = volumeIndex;
            }
//          }
        }
//      }
        return scatterVolumeIndex != -1;
//      return scatterVolumeIndex != -1;
    }
//  }

    // Unbiased estimate of the transmittance along [0, segmentEnd], for shadow rays.
//  // Unbiased estimate of the transmittance along [0, segmentEnd], for shadow rays.
    public float estimateMediumTransmittance<Random : IMediumRandom>(float3 rayOrigin, float3 rayDirection, float segmentEnd) {
//  public float estimateMediumTransmittance<Random : IMediumRandom>(float3 rayOrigin, float3 rayDirection, float segmentEnd) {
        if (!isMediaActive()) {
//      if (!isMediaActive()) {
            return 1.0;
//          return 1.0;
        }
//      }
        float transmittance = 1.0;
//      float transmittance = 1.0;
        for (int volumeIndex = 0; volumeIndex < min(uMediumVolumeCount, MAX_MEDIUM_VOLUMES); volumeIndex++) {
//      for (int volumeIndex = 0; volumeIndex < min(uMediumVolumeCount, MAX_MEDIUM_VOLUMES); volumeIndex++) {
            float entryDistance;
//          float entryDistance;
            float exitDistance;
//          float exitDistance;
            float3 localOrigin;
//          float3 localOrigin;
            float3 localDirection;
//          float3 localDirection;
            if (!intersectMediumVolumeLocal(volumeIndex, rayOrigin, rayDirection, segmentEnd,
//          if (!intersectMediumVolumeLocal(volumeIndex, rayOrigin, rayDirection, segmentEnd,
                                            entryDistance, exitDistance, localOrigin, localDirection)) {
//                                          entryDistance, exitDistance, localOrigin, localDirection)) {
                continue;
//              continue;
            }
//          }
            float majorant = uMediumVolumes[volumeIndex].density;
//          float majorant = uMediumVolumes[volumeIndex].density;
            if (!(majorant > 0.0)) {
//          if (!(majorant > 0.0)) {
                continue;
//              continue;
            }
//          }
            if (uMediumVolumes[volumeIndex].kind == MEDIUM_KIND_FOG) {
//          if (uMediumVolumes[volumeIndex].kind == MEDIUM_KIND_FOG) {
                transmittance *= exp(-majorant * (exitDistance - entryDistance));
//              transmittance *= exp(-majorant * (exitDistance - entryDistance));
                continue;
//              continue;
            }
//          }
            float invMajorant = 1.0 / majorant;
//          float invMajorant = 1.0 / majorant;
            float noiseFrequency = uMediumVolumes[volumeIndex].noiseFrequency;
//          float noiseFrequency = uMediumVolumes[volumeIndex].noiseFrequency;
            float3 noiseOrigin = rayOrigin * noiseFrequency;
//          float3 noiseOrigin = rayOrigin * noiseFrequency;
            float3 noiseDirection = rayDirection * noiseFrequency;
//          float3 noiseDirection = rayDirection * noiseFrequency;
            float trackedDistance = entryDistance;
//          float trackedDistance = entryDistance;
            for (int trackingStep = 0; trackingStep < MEDIUM_MAX_TRACKING_STEPS; trackingStep++) {
//          for (int trackingStep = 0; trackingStep < MEDIUM_MAX_TRACKING_STEPS; trackingStep++) {
                trackedDistance -= log(1.0 - Random.next()) * invMajorant;
//              trackedDistance -= log(1.0 - Random.next()) * invMajorant;
                if (!(trackedDistance < exitDistance)) {
//              if (!(trackedDistance < exitDistance)) {
                    break;
//                  break;
                }
//              }
                transmittance *= 1.0 - cloudDensityFromLocal(localOrigin + localDirection * trackedDistance, noiseOrigin + noiseDirection * trackedDistance);
//              transmittance *= 1.0 - cloudDensityFromLocal(localOrigin + localDirection * trackedDistance, noiseOrigin + noiseDirection * trackedDistance);
                if (!(transmittance > 0.0)) {
//              if (!(transmittance > 0.0)) {
                    return 0.0;
//                  return 0.0;
                }
//              }
                // Russian roulette keeps deep shadow rays from marching on for vanishing returns.
//              // Russian roulette keeps deep shadow rays from marching on for vanishing returns.
                if (transmittance < MEDIUM_RATIO_TRACKING_ROULETTE) {
//              if (transmittance < MEDIUM_RATIO_TRACKING_ROULETTE) {
                    if (Random.next() < 0.5) {
//                  if (Random.next() < 0.5) {
                        return 0.0;
//                      return 0.0;
                    }
//                  }
                    transmittance *= 2.0;
//                  transmittance *= 2.0;
                }
//              }
            }
//          }
        }
//      }
        return transmittance;
//      return transmittance;
    }
//  }
