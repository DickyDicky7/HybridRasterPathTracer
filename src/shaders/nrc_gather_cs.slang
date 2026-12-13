    // Shared modules: principled_bsdf so the cache is trained against the same BSDF hybrid_shading_cs.slang
//  // Shared modules: principled_bsdf so the cache is trained against the same BSDF hybrid_shading_cs.slang
    // later evaluates it with, sky_environment for the same environment radiance the shading pass gathers,
//  // later evaluates it with, sky_environment for the same environment radiance the shading pass gathers,
    // and the participating media for shadow-ray transmittance.
//  // and the participating media for shadow-ray transmittance.
    import math_constants;
//  import math_constants;
    import principled_bsdf;
//  import principled_bsdf;
    // Neural Radiance Cache network (neural_radiance_cache): layout, workgroup weight copy, input encoding and the
//  // Neural Radiance Cache network (neural_radiance_cache): layout, workgroup weight copy, input encoding and the
    // forward pass, shared with nrc_train_cs.slang so inference and training read the network the same way.
//  // forward pass, shared with nrc_train_cs.slang so inference and training read the network the same way.
    import neural_radiance_cache;
//  import neural_radiance_cache;
    import sky_environment;
//  import sky_environment;
    import volumetric_common;
//  import volumetric_common;
    import participating_media;
//  import participating_media;

    Texture2D<float4> textureGeometryGlobalPosition;
//  Texture2D<float4> textureGeometryGlobalPosition;
    Texture2D<float4> textureGeometryGlobalNormal;
//  Texture2D<float4> textureGeometryGlobalNormal;
    Texture2D<float4> textureGeometryAlbedo;
//  Texture2D<float4> textureGeometryAlbedo;
    // Only the w channel is used, and only for the primary vertex: hybrid_shading_cs.slang packs the
//  // Only the w channel is used, and only for the primary vertex: hybrid_shading_cs.slang packs the
    // interpolated texcoord V there (U lives in the normal target), which is what the material
//  // interpolated texcoord V there (U lives in the normal target), which is what the material
    // resolution below needs to sample the same maps the shading pass shades that pixel with.
//  // resolution below needs to sample the same maps the shading pass shades that pixel with.
    Texture2D<float4> textureGeometryGlobalTangent;
//  Texture2D<float4> textureGeometryGlobalTangent;

    struct Node {
//  struct Node {
        float4 aabbMinAndLeftChild;
//      float4 aabbMinAndLeftChild;
        float4 aabbMaxAndRightChild;
//      float4 aabbMaxAndRightChild;
    };
//  };

    StructuredBuffer<Node> nodes;
//  StructuredBuffer<Node> nodes;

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

    StructuredBuffer<float> neuralNetworkWeights;
//  StructuredBuffer<float> neuralNetworkWeights;

    RWStructuredBuffer<float> nrcTrainingRecords;
//  RWStructuredBuffer<float> nrcTrainingRecords;

    RWStructuredBuffer<Atomic<uint>> trainingRecordCounter;
//  RWStructuredBuffer<Atomic<uint>> trainingRecordCounter;

    struct PointLight {
//  struct PointLight {
        float3 position;
//      float3 position;
        float radius;
//      float radius;
        float3 color;
//      float3 color;
        float cdf;
//      float cdf;
        float pdf;
//      float pdf;
        float padding;
//      float padding;
    };
//  };

    uniform int uPointLightCount;
//  uniform int uPointLightCount;
    uniform PointLight uPointLights[10];
//  uniform PointLight uPointLights[10];
    uniform uint uTrainingStep;
//  uniform uint uTrainingStep;
    uniform int2 uResolution;
//  uniform int2 uResolution;
    // The training target evaluates a view-dependent BSDF, so this pass needs the direction each path
//  // The training target evaluates a view-dependent BSDF, so this pass needs the direction each path
    // vertex was reached along. For the first vertex, taken from the G-Buffer, that is the camera ray.
//  // vertex was reached along. For the first vertex, taken from the G-Buffer, that is the camera ray.
    uniform float3 uCameraGlobalPosition;
//  uniform float3 uCameraGlobalPosition;
    // The NRC input-domain normalisation (uNRCPositionOffset / uNRCPositionScale) belongs to neural_radiance_cache.
//  // The NRC input-domain normalisation (uNRCPositionOffset / uNRCPositionScale) belongs to neural_radiance_cache.

    // Environment lighting inputs (HDRI, baked cloud layer) and the cloud noise volume belong to the imported
//  // Environment lighting inputs (HDRI, baked cloud layer) and the cloud noise volume belong to the imported
    // sky_environment / volumetric_common modules. The cache regresses total outgoing radiance, so the
//  // sky_environment / volumetric_common modules. The cache regresses total outgoing radiance, so the
    // training target has to see the same cloudy sky hybrid_shading_cs.slang gathers on its secondary bounces.
//  // training target has to see the same cloudy sky hybrid_shading_cs.slang gathers on its secondary bounces.

    // The scene texture array, shared with hybrid_shading_cs.slang. Without it this pass could only see
//  // The scene texture array, shared with hybrid_shading_cs.slang. Without it this pass could only see
    // a material's scalar roughness/metallic/albedo, which on any textured material is a placeholder
//  // a material's scalar roughness/metallic/albedo, which on any textured material is a placeholder
    // rather than the value the shading pass actually shades with. That mismatch used to be masked by
//  // rather than the value the shading pass actually shades with. That mismatch used to be masked by
    // the exact Next Event Estimation term at the vertex the cache terminates a path on; since that
//  // the exact Next Event Estimation term at the vertex the cache terminates a path on; since that
    // term is (correctly) suppressed there, the network is the sole source of direct light at that
//  // term is (correctly) suppressed there, the network is the sole source of direct light at that
    // vertex and the target has to be built from the same material the renderer will ask about.
//  // vertex and the target has to be built from the same material the renderer will ask about.
    Sampler2DArray<float4> uSceneTextureArray;
//  Sampler2DArray<float4> uSceneTextureArray;

    static const float EPSILON_OFFSET = 0.001;
//  static const float EPSILON_OFFSET = 0.001;

    static uint gRngState;
//  static uint gRngState;

    uint randUint() {
//  uint randUint() {
        gRngState = gRngState * 747796405u + 2891336453u;
//      gRngState = gRngState * 747796405u + 2891336453u;
        uint word = ((gRngState >> ((gRngState >> 28u) + 4u)) ^ gRngState) * 277803737u;
//      uint word = ((gRngState >> ((gRngState >> 28u) + 4u)) ^ gRngState) * 277803737u;
        return (word >> 22u) ^ word;
//      return (word >> 22u) ^ word;
    }
//  }

    float randFloat() {
//  float randFloat() {
        return float(randUint() >> 8u) / 16777216.0;
//      return float(randUint() >> 8u) / 16777216.0;
    }
//  }

    float3 randomUnitVector() {
//  float3 randomUnitVector() {
        float cosPolar = randFloat() * 2.0 - 1.0;
//      float cosPolar = randFloat() * 2.0 - 1.0;
        float azimuthAngle = randFloat() * TWO_PI;
//      float azimuthAngle = randFloat() * TWO_PI;
        float sinPolar = sqrt(max(0.0, 1.0 - cosPolar * cosPolar));
//      float sinPolar = sqrt(max(0.0, 1.0 - cosPolar * cosPolar));
        return float3(sinPolar * cos(azimuthAngle), sinPolar * sin(azimuthAngle), cosPolar);
//      return float3(sinPolar * cos(azimuthAngle), sinPolar * sin(azimuthAngle), cosPolar);
    }
//  }

    // This pass's random source for the participating media trackers. Only the shadow-ray transmittance
//  // This pass's random source for the participating media trackers. Only the shadow-ray transmittance
    // is used: the training target then carries media shadows on the direct light, while its bounce rays
//  // is used: the training target then carries media shadows on the direct light, while its bounce rays
    // still cross media unscattered.
//  // still cross media unscattered.
    struct GatherRandom : IMediumRandom {
//  struct GatherRandom : IMediumRandom {
        static float next() {
//      static float next() {
            return randFloat();
//          return randFloat();
        }
//      }
    }
//  }

    bool intersectAABB(float3 rayOrigin, float3 rayInverseDirection, float3 aabbMin, float3 aabbMax, float maxDistance) {
//  bool intersectAABB(float3 rayOrigin, float3 rayInverseDirection, float3 aabbMin, float3 aabbMax, float maxDistance) {
        float3 t0 = (aabbMin - rayOrigin) * rayInverseDirection;
//      float3 t0 = (aabbMin - rayOrigin) * rayInverseDirection;
        float3 t1 = (aabbMax - rayOrigin) * rayInverseDirection;
//      float3 t1 = (aabbMax - rayOrigin) * rayInverseDirection;
        float3 tmin = min(t0, t1);
//      float3 tmin = min(t0, t1);
        float3 tmax = max(t0, t1);
//      float3 tmax = max(t0, t1);
        float enterDistance = max(max(tmin.x, tmin.y), max(tmin.z, 0.001));
//      float enterDistance = max(max(tmin.x, tmin.y), max(tmin.z, 0.001));
        float exitDistance = min(min(tmax.x, tmax.y), min(tmax.z, maxDistance));
//      float exitDistance = min(min(tmax.x, tmax.y), min(tmax.z, maxDistance));
        return enterDistance <= exitDistance;
//      return enterDistance <= exitDistance;
    }
//  }

    // Same slab test as intersectAABB, returning the entry distance (INF on a miss) so traversal can order children.
//  // Same slab test as intersectAABB, returning the entry distance (INF on a miss) so traversal can order children.
    float aabbEntryDistance(float3 rayOrigin, float3 rayInverseDirection, float3 aabbMin, float3 aabbMax, float maxDistance) {
//  float aabbEntryDistance(float3 rayOrigin, float3 rayInverseDirection, float3 aabbMin, float3 aabbMax, float maxDistance) {
        float3 t0 = (aabbMin - rayOrigin) * rayInverseDirection;
//      float3 t0 = (aabbMin - rayOrigin) * rayInverseDirection;
        float3 t1 = (aabbMax - rayOrigin) * rayInverseDirection;
//      float3 t1 = (aabbMax - rayOrigin) * rayInverseDirection;
        float3 tmin = min(t0, t1);
//      float3 tmin = min(t0, t1);
        float3 tmax = max(t0, t1);
//      float3 tmax = max(t0, t1);
        float enterDistance = max(max(tmin.x, tmin.y), max(tmin.z, 0.001));
//      float enterDistance = max(max(tmin.x, tmin.y), max(tmin.z, 0.001));
        float exitDistance = min(min(tmax.x, tmax.y), min(tmax.z, maxDistance));
//      float exitDistance = min(min(tmax.x, tmax.y), min(tmax.z, maxDistance));
        return (enterDistance <= exitDistance) ? enterDistance : INF;
//      return (enterDistance <= exitDistance) ? enterDistance : INF;
    }
//  }

    bool traverseShadowRay(float3 origin, float3 direction, float maxDistance) {
//  bool traverseShadowRay(float3 origin, float3 direction, float maxDistance) {
        if (any(isnan(origin)) || any(isnan(direction))) {
//      if (any(isnan(origin)) || any(isnan(direction))) {
            return false;
//          return false;
        }
//      }
        float3 directionSign = sign(direction);
//      float3 directionSign = sign(direction);
        directionSign += 1.0 - abs(directionSign);
//      directionSign += 1.0 - abs(directionSign);
        float3 safeDirection = direction + step(abs(direction), float3(1e-8)) * directionSign * 1e-8;
//      float3 safeDirection = direction + step(abs(direction), float3(1e-8)) * directionSign * 1e-8;
        float3 invDir = 1.0 / safeDirection;
//      float3 invDir = 1.0 / safeDirection;
        int stack[32];
//      int stack[32];
        stack[0] = 0;
//      stack[0] = 0;
        int stackPointer = 0;
//      int stackPointer = 0;
        Node rootNode = nodes[0];
//      Node rootNode = nodes[0];
        if (!intersectAABB(origin, invDir, rootNode.aabbMinAndLeftChild.xyz, rootNode.aabbMaxAndRightChild.xyz, maxDistance)) {
//      if (!intersectAABB(origin, invDir, rootNode.aabbMinAndLeftChild.xyz, rootNode.aabbMaxAndRightChild.xyz, maxDistance)) {
            return false;
//          return false;
        }
//      }
        int nodeIndex = 0;
//      int nodeIndex = 0;

        while (true) {
//      while (true) {
            Node node = nodes[nodeIndex];
//          Node node = nodes[nodeIndex];

            if (node.aabbMinAndLeftChild.w < 0.0) {
//          if (node.aabbMinAndLeftChild.w < 0.0) {
                int triangleIndex = int(node.aabbMaxAndRightChild.w);
//              int triangleIndex = int(node.aabbMaxAndRightChild.w);
                float3 v0 = vertices[triangleIndex * 3 + 0].positionAndTexcoordU.xyz;
//              float3 v0 = vertices[triangleIndex * 3 + 0].positionAndTexcoordU.xyz;
                float3 v1 = vertices[triangleIndex * 3 + 1].positionAndTexcoordU.xyz;
//              float3 v1 = vertices[triangleIndex * 3 + 1].positionAndTexcoordU.xyz;
                float3 v2 = vertices[triangleIndex * 3 + 2].positionAndTexcoordU.xyz;
//              float3 v2 = vertices[triangleIndex * 3 + 2].positionAndTexcoordU.xyz;

                float3 edge1 = v1 - v0;
//              float3 edge1 = v1 - v0;
                float3 edge2 = v2 - v0;
//              float3 edge2 = v2 - v0;
                float3 rayCrossEdge2 = cross(direction, edge2);
//              float3 rayCrossEdge2 = cross(direction, edge2);
                float determinant = dot(edge1, rayCrossEdge2);
//              float determinant = dot(edge1, rayCrossEdge2);

                if (abs(determinant) > 1.0e-7) {
//              if (abs(determinant) > 1.0e-7) {
                    float inverseDeterminant = 1.0 / determinant;
//                  float inverseDeterminant = 1.0 / determinant;
                    float3 originToVertex0 = origin - v0;
//                  float3 originToVertex0 = origin - v0;
                    float u = dot(originToVertex0, rayCrossEdge2) * inverseDeterminant;
//                  float u = dot(originToVertex0, rayCrossEdge2) * inverseDeterminant;
                    if (u >= 0.0 && u <= 1.0) {
//                  if (u >= 0.0 && u <= 1.0) {
                        float3 originCrossEdge1 = cross(originToVertex0, edge1);
//                      float3 originCrossEdge1 = cross(originToVertex0, edge1);
                        float v = dot(direction, originCrossEdge1) * inverseDeterminant;
//                      float v = dot(direction, originCrossEdge1) * inverseDeterminant;
                        if (v >= 0.0 && (u + v) <= 1.0) {
//                      if (v >= 0.0 && (u + v) <= 1.0) {
                            float hitDist = dot(edge2, originCrossEdge1) * inverseDeterminant;
//                          float hitDist = dot(edge2, originCrossEdge1) * inverseDeterminant;
                            if (hitDist > 0.001 && hitDist < maxDistance - 0.001) {
//                          if (hitDist > 0.001 && hitDist < maxDistance - 0.001) {
                                int matIdx = int(vertices[triangleIndex * 3].tangentAndMaterialIndex.w);
//                              int matIdx = int(vertices[triangleIndex * 3].tangentAndMaterialIndex.w);
                                if (materials[matIdx].transmission <= 0.5) {
//                              if (materials[matIdx].transmission <= 0.5) {
                                    return true;
//                                  return true;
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
                if (stackPointer == 0) break;
//              if (stackPointer == 0) break;
                nodeIndex = stack[--stackPointer];
//              nodeIndex = stack[--stackPointer];
                continue;
//              continue;
            }
//          }

            int leftChildIndex = int(node.aabbMinAndLeftChild.w);
//          int leftChildIndex = int(node.aabbMinAndLeftChild.w);
            int rightChildIndex = int(node.aabbMaxAndRightChild.w);
//          int rightChildIndex = int(node.aabbMaxAndRightChild.w);
            Node leftChild = nodes[leftChildIndex];
//          Node leftChild = nodes[leftChildIndex];
            Node rightChild = nodes[rightChildIndex];
//          Node rightChild = nodes[rightChildIndex];
            float leftDist = aabbEntryDistance(origin, invDir, leftChild.aabbMinAndLeftChild.xyz, leftChild.aabbMaxAndRightChild.xyz, maxDistance);
//          float leftDist = aabbEntryDistance(origin, invDir, leftChild.aabbMinAndLeftChild.xyz, leftChild.aabbMaxAndRightChild.xyz, maxDistance);
            float rightDist = aabbEntryDistance(origin, invDir, rightChild.aabbMinAndLeftChild.xyz, rightChild.aabbMaxAndRightChild.xyz, maxDistance);
//          float rightDist = aabbEntryDistance(origin, invDir, rightChild.aabbMinAndLeftChild.xyz, rightChild.aabbMaxAndRightChild.xyz, maxDistance);
            bool isLeftNearer = leftDist < rightDist;
//          bool isLeftNearer = leftDist < rightDist;
            float nearDist = isLeftNearer ? leftDist : rightDist;
//          float nearDist = isLeftNearer ? leftDist : rightDist;
            float farDist = isLeftNearer ? rightDist : leftDist;
//          float farDist = isLeftNearer ? rightDist : leftDist;
            int nearChildIndex = isLeftNearer ? leftChildIndex : rightChildIndex;
//          int nearChildIndex = isLeftNearer ? leftChildIndex : rightChildIndex;
            int farChildIndex = isLeftNearer ? rightChildIndex : leftChildIndex;
//          int farChildIndex = isLeftNearer ? rightChildIndex : leftChildIndex;
            if (nearDist < INF) {
//          if (nearDist < INF) {
                if (farDist < INF && stackPointer < 32) {
//              if (farDist < INF && stackPointer < 32) {
                    stack[stackPointer++] = farChildIndex;
//                  stack[stackPointer++] = farChildIndex;
                }
//              }
                nodeIndex = nearChildIndex;
//              nodeIndex = nearChildIndex;
            } else {
//          } else {
                if (stackPointer == 0) break;
//              if (stackPointer == 0) break;
                nodeIndex = stack[--stackPointer];
//              nodeIndex = stack[--stackPointer];
            }
//          }
        }
//      }
        return false;
//      return false;
    }
//  }

    bool traverseClosestHit(float3 origin, float3 direction, float maxDistance, out float3 outHitPoint, out float3 outNormal, out int outTriangleIndex, out float2 outTexcoord, out float outDistance) {
//  bool traverseClosestHit(float3 origin, float3 direction, float maxDistance, out float3 outHitPoint, out float3 outNormal, out int outTriangleIndex, out float2 outTexcoord, out float outDistance) {
        outHitPoint = float3(0.0);
//      outHitPoint = float3(0.0);
        outNormal = float3(0.0, 1.0, 0.0);
//      outNormal = float3(0.0, 1.0, 0.0);
        outTriangleIndex = -1;
//      outTriangleIndex = -1;
        outTexcoord = float2(0.0);
//      outTexcoord = float2(0.0);
        outDistance = maxDistance;
//      outDistance = maxDistance;
        if (any(isnan(origin)) || any(isnan(direction))) {
//      if (any(isnan(origin)) || any(isnan(direction))) {
            return false;
//          return false;
        }
//      }
        float3 directionSign = sign(direction);
//      float3 directionSign = sign(direction);
        directionSign += 1.0 - abs(directionSign);
//      directionSign += 1.0 - abs(directionSign);
        float3 safeDirection = direction + step(abs(direction), float3(1e-8)) * directionSign * 1e-8;
//      float3 safeDirection = direction + step(abs(direction), float3(1e-8)) * directionSign * 1e-8;
        float3 invDir = 1.0 / safeDirection;
//      float3 invDir = 1.0 / safeDirection;
        int stack[32];
//      int stack[32];
        float distStack[32];
//      float distStack[32];
        stack[0] = 0;
//      stack[0] = 0;
        distStack[0] = 0.0;
//      distStack[0] = 0.0;
        int stackPointer = 0;
//      int stackPointer = 0;

        float closestDist = maxDistance;
//      float closestDist = maxDistance;
        Node rootNode = nodes[0];
//      Node rootNode = nodes[0];
        float rootDist = aabbEntryDistance(origin, invDir, rootNode.aabbMinAndLeftChild.xyz, rootNode.aabbMaxAndRightChild.xyz, closestDist);
//      float rootDist = aabbEntryDistance(origin, invDir, rootNode.aabbMinAndLeftChild.xyz, rootNode.aabbMaxAndRightChild.xyz, closestDist);
        if (rootDist >= closestDist) {
//      if (rootDist >= closestDist) {
            return false;
//          return false;
        }
//      }
        int nodeIndex = 0;
//      int nodeIndex = 0;

        int hitTriangle = -1;
//      int hitTriangle = -1;
        float bestU = 0.0;
//      float bestU = 0.0;
        float bestV = 0.0;
//      float bestV = 0.0;

        while (true) {
//      while (true) {
            Node node = nodes[nodeIndex];
//          Node node = nodes[nodeIndex];

            if (node.aabbMinAndLeftChild.w < 0.0) {
//          if (node.aabbMinAndLeftChild.w < 0.0) {
                int triangleIndex = int(node.aabbMaxAndRightChild.w);
//              int triangleIndex = int(node.aabbMaxAndRightChild.w);
                float3 v0 = vertices[triangleIndex * 3 + 0].positionAndTexcoordU.xyz;
//              float3 v0 = vertices[triangleIndex * 3 + 0].positionAndTexcoordU.xyz;
                float3 v1 = vertices[triangleIndex * 3 + 1].positionAndTexcoordU.xyz;
//              float3 v1 = vertices[triangleIndex * 3 + 1].positionAndTexcoordU.xyz;
                float3 v2 = vertices[triangleIndex * 3 + 2].positionAndTexcoordU.xyz;
//              float3 v2 = vertices[triangleIndex * 3 + 2].positionAndTexcoordU.xyz;

                float3 edge1 = v1 - v0;
//              float3 edge1 = v1 - v0;
                float3 edge2 = v2 - v0;
//              float3 edge2 = v2 - v0;
                float3 rayCrossEdge2 = cross(direction, edge2);
//              float3 rayCrossEdge2 = cross(direction, edge2);
                float determinant = dot(edge1, rayCrossEdge2);
//              float determinant = dot(edge1, rayCrossEdge2);

                if (abs(determinant) > 1.0e-7) {
//              if (abs(determinant) > 1.0e-7) {
                    float inverseDeterminant = 1.0 / determinant;
//                  float inverseDeterminant = 1.0 / determinant;
                    float3 originToVertex0 = origin - v0;
//                  float3 originToVertex0 = origin - v0;
                    float u = dot(originToVertex0, rayCrossEdge2) * inverseDeterminant;
//                  float u = dot(originToVertex0, rayCrossEdge2) * inverseDeterminant;
                    if (u >= 0.0 && u <= 1.0) {
//                  if (u >= 0.0 && u <= 1.0) {
                        float3 originCrossEdge1 = cross(originToVertex0, edge1);
//                      float3 originCrossEdge1 = cross(originToVertex0, edge1);
                        float v = dot(direction, originCrossEdge1) * inverseDeterminant;
//                      float v = dot(direction, originCrossEdge1) * inverseDeterminant;
                        if (v >= 0.0 && (u + v) <= 1.0) {
//                      if (v >= 0.0 && (u + v) <= 1.0) {
                            float hitDist = dot(edge2, originCrossEdge1) * inverseDeterminant;
//                          float hitDist = dot(edge2, originCrossEdge1) * inverseDeterminant;
                            if (hitDist > 0.001 && hitDist < closestDist) {
//                          if (hitDist > 0.001 && hitDist < closestDist) {
                                closestDist = hitDist;
//                              closestDist = hitDist;
                                hitTriangle = triangleIndex;
//                              hitTriangle = triangleIndex;
                                bestU = u;
//                              bestU = u;
                                bestV = v;
//                              bestV = v;
                            }
//                          }
                        }
//                      }
                    }
//                  }
                }
//              }
                bool foundNext = false;
//              bool foundNext = false;
                while (stackPointer > 0) {
//              while (stackPointer > 0) {
                    stackPointer--;
//                  stackPointer--;
                    if (distStack[stackPointer] < closestDist) {
//                  if (distStack[stackPointer] < closestDist) {
                        nodeIndex = stack[stackPointer];
//                      nodeIndex = stack[stackPointer];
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

            // Near-first: walk the nearer child directly and push only the farther one when it can beat closestDist.
//          // Near-first: walk the nearer child directly and push only the farther one when it can beat closestDist.
            int leftChildIndex = int(node.aabbMinAndLeftChild.w);
//          int leftChildIndex = int(node.aabbMinAndLeftChild.w);
            int rightChildIndex = int(node.aabbMaxAndRightChild.w);
//          int rightChildIndex = int(node.aabbMaxAndRightChild.w);
            Node leftChild = nodes[leftChildIndex];
//          Node leftChild = nodes[leftChildIndex];
            Node rightChild = nodes[rightChildIndex];
//          Node rightChild = nodes[rightChildIndex];
            float leftChildDistance = aabbEntryDistance(origin, invDir, leftChild.aabbMinAndLeftChild.xyz, leftChild.aabbMaxAndRightChild.xyz, closestDist);
//          float leftChildDistance = aabbEntryDistance(origin, invDir, leftChild.aabbMinAndLeftChild.xyz, leftChild.aabbMaxAndRightChild.xyz, closestDist);
            float rightChildDistance = aabbEntryDistance(origin, invDir, rightChild.aabbMinAndLeftChild.xyz, rightChild.aabbMaxAndRightChild.xyz, closestDist);
//          float rightChildDistance = aabbEntryDistance(origin, invDir, rightChild.aabbMinAndLeftChild.xyz, rightChild.aabbMaxAndRightChild.xyz, closestDist);
            bool isLeftNearer = leftChildDistance < rightChildDistance;
//          bool isLeftNearer = leftChildDistance < rightChildDistance;
            float farChildDistance = isLeftNearer ? rightChildDistance : leftChildDistance;
//          float farChildDistance = isLeftNearer ? rightChildDistance : leftChildDistance;
            float nearChildDistance = isLeftNearer ? leftChildDistance : rightChildDistance;
//          float nearChildDistance = isLeftNearer ? leftChildDistance : rightChildDistance;
            int nearChildIndex = isLeftNearer ? leftChildIndex : rightChildIndex;
//          int nearChildIndex = isLeftNearer ? leftChildIndex : rightChildIndex;
            int farChildIndex = isLeftNearer ? rightChildIndex : leftChildIndex;
//          int farChildIndex = isLeftNearer ? rightChildIndex : leftChildIndex;
            if (nearChildDistance < closestDist) {
//          if (nearChildDistance < closestDist) {
                if (farChildDistance < closestDist && stackPointer < 32) {
//              if (farChildDistance < closestDist && stackPointer < 32) {
                    stack[stackPointer] = farChildIndex;
//                  stack[stackPointer] = farChildIndex;
                    distStack[stackPointer] = farChildDistance;
//                  distStack[stackPointer] = farChildDistance;
                    stackPointer++;
//                  stackPointer++;
                }
//              }
                nodeIndex = nearChildIndex;
//              nodeIndex = nearChildIndex;
            } else {
//          } else {
                bool foundNext = false;
//              bool foundNext = false;
                while (stackPointer > 0) {
//              while (stackPointer > 0) {
                    stackPointer--;
//                  stackPointer--;
                    if (distStack[stackPointer] < closestDist) {
//                  if (distStack[stackPointer] < closestDist) {
                        nodeIndex = stack[stackPointer];
//                      nodeIndex = stack[stackPointer];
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

        outTriangleIndex = hitTriangle;
//      outTriangleIndex = hitTriangle;
        outTexcoord = float2(0.0);
//      outTexcoord = float2(0.0);
        outDistance = closestDist;
//      outDistance = closestDist;

        if (hitTriangle != -1) {
//      if (hitTriangle != -1) {
            outHitPoint = origin + direction * closestDist;
//          outHitPoint = origin + direction * closestDist;
            float3 n0 = vertices[hitTriangle * 3 + 0].normalAndTexcoordV.xyz;
//          float3 n0 = vertices[hitTriangle * 3 + 0].normalAndTexcoordV.xyz;
            float3 n1 = vertices[hitTriangle * 3 + 1].normalAndTexcoordV.xyz;
//          float3 n1 = vertices[hitTriangle * 3 + 1].normalAndTexcoordV.xyz;
            float3 n2 = vertices[hitTriangle * 3 + 2].normalAndTexcoordV.xyz;
//          float3 n2 = vertices[hitTriangle * 3 + 2].normalAndTexcoordV.xyz;
            // Texcoords ride in the w channels of the two position/normal vec4s, barycentric
//          // Texcoords ride in the w channels of the two position/normal vec4s, barycentric
            // interpolated with the same weights as the shading normal above.
//          // interpolated with the same weights as the shading normal above.
            float2 t0 = float2(vertices[hitTriangle * 3 + 0].positionAndTexcoordU.w, vertices[hitTriangle * 3 + 0].normalAndTexcoordV.w);
//          float2 t0 = float2(vertices[hitTriangle * 3 + 0].positionAndTexcoordU.w, vertices[hitTriangle * 3 + 0].normalAndTexcoordV.w);
            float2 t1 = float2(vertices[hitTriangle * 3 + 1].positionAndTexcoordU.w, vertices[hitTriangle * 3 + 1].normalAndTexcoordV.w);
//          float2 t1 = float2(vertices[hitTriangle * 3 + 1].positionAndTexcoordU.w, vertices[hitTriangle * 3 + 1].normalAndTexcoordV.w);
            float2 t2 = float2(vertices[hitTriangle * 3 + 2].positionAndTexcoordU.w, vertices[hitTriangle * 3 + 2].normalAndTexcoordV.w);
//          float2 t2 = float2(vertices[hitTriangle * 3 + 2].positionAndTexcoordU.w, vertices[hitTriangle * 3 + 2].normalAndTexcoordV.w);
            outTexcoord = (1.0 - bestU - bestV) * t0 + bestU * t1 + bestV * t2;
//          outTexcoord = (1.0 - bestU - bestV) * t0 + bestU * t1 + bestV * t2;
            float3 interpolatedNormal = (1.0 - bestU - bestV) * n0 + bestU * n1 + bestV * n2;
//          float3 interpolatedNormal = (1.0 - bestU - bestV) * n0 + bestU * n1 + bestV * n2;
            if (dot(interpolatedNormal, interpolatedNormal) > 1.0e-6) {
//          if (dot(interpolatedNormal, interpolatedNormal) > 1.0e-6) {
                float3 smoothNormal = normalize(interpolatedNormal);
//              float3 smoothNormal = normalize(interpolatedNormal);
                outNormal = (dot(smoothNormal, -direction) > 0.0) ? smoothNormal : -smoothNormal;
//              outNormal = (dot(smoothNormal, -direction) > 0.0) ? smoothNormal : -smoothNormal;
            } else {
//          } else {
                float3 gv0 = vertices[hitTriangle * 3 + 0].positionAndTexcoordU.xyz;
//              float3 gv0 = vertices[hitTriangle * 3 + 0].positionAndTexcoordU.xyz;
                float3 gv1 = vertices[hitTriangle * 3 + 1].positionAndTexcoordU.xyz;
//              float3 gv1 = vertices[hitTriangle * 3 + 1].positionAndTexcoordU.xyz;
                float3 gv2 = vertices[hitTriangle * 3 + 2].positionAndTexcoordU.xyz;
//              float3 gv2 = vertices[hitTriangle * 3 + 2].positionAndTexcoordU.xyz;
                float3 geomCross = cross(gv1 - gv0, gv2 - gv0);
//              float3 geomCross = cross(gv1 - gv0, gv2 - gv0);
                float geomLenSq = dot(geomCross, geomCross);
//              float geomLenSq = dot(geomCross, geomCross);
                float3 geomNorm = (geomLenSq > 1.0e-12) ? (geomCross * rsqrt(geomLenSq)) : float3(0.0, 1.0, 0.0);
//              float3 geomNorm = (geomLenSq > 1.0e-12) ? (geomCross * rsqrt(geomLenSq)) : float3(0.0, 1.0, 0.0);
                outNormal = (dot(geomNorm, -direction) > 0.0) ? geomNorm : -geomNorm;
//              outNormal = (dot(geomNorm, -direction) > 0.0) ? geomNorm : -geomNorm;
            }
//          }
            return true;
//          return true;
        }
//      }
        return false;
//      return false;
    }
//  }

    // Single-light direct illumination estimate at a surface point, using the same principled BSDF the
//  // Single-light direct illumination estimate at a surface point, using the same principled BSDF the
    // shading pass evaluates the cache with (principled_bsdf.slang). A Lambert-only lobe here would train
//  // shading pass evaluates the cache with (principled_bsdf.slang). A Lambert-only lobe here would train
    // the network on a target the renderer never asks for on anything glossy.
//  // the network on a target the renderer never asks for on anything glossy.
    //
//  //
    // The light is sampled analytically rather than stochastically: hybrid_shading_cs.slang samples the
//  // The light is sampled analytically rather than stochastically: hybrid_shading_cs.slang samples the
    // facing hemisphere (area 2*PI*r*r) and weights by cos at the light, whose expectation over that
//  // facing hemisphere (area 2*PI*r*r) and weights by cos at the light, whose expectation over that
    // hemisphere is 1/2, so the projected area PI*r*r used here is the same estimator with less variance.
//  // hemisphere is 1/2, so the projected area PI*r*r used here is the same estimator with less variance.
    // Texture-resolved surface parameters at a hit, mirroring scatterPrincipled in
//  // Texture-resolved surface parameters at a hit, mirroring scatterPrincipled in
    // hybrid_shading_cs.slang term for term: same packed-ORM channel assignment, same sRGB decode on
//  // hybrid_shading_cs.slang term for term: same packed-ORM channel assignment, same sRGB decode on
    // albedo and emissive, same distance-derived LOD, same MIN_ROUGHNESS floor. The two have to agree,
//  // albedo and emissive, same distance-derived LOD, same MIN_ROUGHNESS floor. The two have to agree,
    // because the network is trained here and evaluated there; a divergence would make it regress a
//  // because the network is trained here and evaluated there; a divergence would make it regress a
    // target the renderer never asks for, and would be invisible in either file on its own.
//  // target the renderer never asks for, and would be invisible in either file on its own.
    //
//  //
    // The only term deliberately not mirrored is the roughness anneal: pathRoughnessFloor is a
//  // The only term deliberately not mirrored is the roughness anneal: pathRoughnessFloor is a
    // property of the camera path being traced, and this pass traces its own short paths.
//  // property of the camera path being traced, and this pass traces its own short paths.
    void resolveSurfaceMaterial(Material material, float2 texcoord, float hitDistance,
//  void resolveSurfaceMaterial(Material material, float2 texcoord, float hitDistance,
                                out float3 outAlbedo, out float outRoughness, out float outMetallic,
//                              out float3 outAlbedo, out float outRoughness, out float outMetallic,
                                out float outTransmission, out float3 outEmission) {
//                              out float outTransmission, out float3 outEmission) {
        outAlbedo = material.albedo.rgb;
//      outAlbedo = material.albedo.rgb;
        outRoughness = material.roughness;
//      outRoughness = material.roughness;
        outMetallic = material.metallic;
//      outMetallic = material.metallic;
        outTransmission = material.transmission;
//      outTransmission = material.transmission;

        float textureLodLevel = max(0.0, log2(max(hitDistance * 0.1, 1.0e-6)));
//      float textureLodLevel = max(0.0, log2(max(hitDistance * 0.1, 1.0e-6)));
        float2 scaledTexcoord = texcoord * material.uvScale;
//      float2 scaledTexcoord = texcoord * material.uvScale;

        if (material.textureIndexAlbedo > -0.5) {
//      if (material.textureIndexAlbedo > -0.5) {
            outAlbedo *= pow(uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexAlbedo), textureLodLevel).rgb, float3(2.2));
//          outAlbedo *= pow(uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexAlbedo), textureLodLevel).rgb, float3(2.2));
        }
//      }
        float sampledOrmLayer = -10.0;
//      float sampledOrmLayer = -10.0;
        float4 cachedOrm = float4(0.0);
//      float4 cachedOrm = float4(0.0);
        if (material.textureIndexRoughness > -0.5) {
//      if (material.textureIndexRoughness > -0.5) {
            sampledOrmLayer = material.textureIndexRoughness;
//          sampledOrmLayer = material.textureIndexRoughness;
            cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
//          cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
            outRoughness = cachedOrm.r;
//          outRoughness = cachedOrm.r;
        }
//      }
        if (material.textureIndexMetallic > -0.5) {
//      if (material.textureIndexMetallic > -0.5) {
            if (abs(material.textureIndexMetallic - sampledOrmLayer) >= 0.25) {
//          if (abs(material.textureIndexMetallic - sampledOrmLayer) >= 0.25) {
                sampledOrmLayer = material.textureIndexMetallic;
//              sampledOrmLayer = material.textureIndexMetallic;
                cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
//              cachedOrm = uSceneTextureArray.SampleLevel(float3(scaledTexcoord, sampledOrmLayer), textureLodLevel);
            }
//          }
            outMetallic = cachedOrm.g;
//          outMetallic = cachedOrm.g;
        }
//      }
        if (material.textureIndexTransmission > -0.5) {
//      if (material.textureIndexTransmission > -0.5) {
            float transTex = (abs(material.textureIndexTransmission - sampledOrmLayer) < 0.25)
//          float transTex = (abs(material.textureIndexTransmission - sampledOrmLayer) < 0.25)
                ? cachedOrm.b
//              ? cachedOrm.b
                : uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexTransmission), textureLodLevel).b;
//              : uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexTransmission), textureLodLevel).b;
            outTransmission *= transTex;
//          outTransmission *= transTex;
        }
//      }
        outRoughness = max(outRoughness, MIN_ROUGHNESS);
//      outRoughness = max(outRoughness, MIN_ROUGHNESS);

        if (material.textureIndexEmissive > -0.5) {
//      if (material.textureIndexEmissive > -0.5) {
            outEmission = material.emissive * pow(uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexEmissive), textureLodLevel).rgb, float3(2.2));
//          outEmission = material.emissive * pow(uSceneTextureArray.SampleLevel(float3(scaledTexcoord, material.textureIndexEmissive), textureLodLevel).rgb, float3(2.2));
        } else {
//      } else {
            outEmission = material.emissive * outAlbedo;
//          outEmission = material.emissive * outAlbedo;
        }
//      }
    }
//  }

    float3 estimateDirectLighting(float3 surfacePoint, float3 surfaceNormal, float3 incomingDirection,
//  float3 estimateDirectLighting(float3 surfacePoint, float3 surfaceNormal, float3 incomingDirection,
                                float3 albedo, float roughness, float metallic, float transmission) {
//                              float3 albedo, float roughness, float metallic, float transmission) {
        if (uPointLightCount <= 0) return float3(0.0);
//      if (uPointLightCount <= 0) return float3(0.0);

        float lightRand = randFloat();
//      float lightRand = randFloat();
        int lightIndex = max(0, uPointLightCount - 1);
//      int lightIndex = max(0, uPointLightCount - 1);
        for (int i = 0; i < uPointLightCount; i++) {
//      for (int i = 0; i < uPointLightCount; i++) {
            if (lightRand <= uPointLights[i].cdf) {
//          if (lightRand <= uPointLights[i].cdf) {
                lightIndex = i;
//              lightIndex = i;
                break;
//              break;
            }
//          }
        }
//      }

        float3 lightPos = uPointLights[lightIndex].position;
//      float3 lightPos = uPointLights[lightIndex].position;
        float lightRadius = uPointLights[lightIndex].radius;
//      float lightRadius = uPointLights[lightIndex].radius;
        float3 toLight = lightPos - surfacePoint;
//      float3 toLight = lightPos - surfacePoint;
        float distToLight = length(toLight);
//      float distToLight = length(toLight);
        float3 lightDir = toLight / max(distToLight, 1.0e-4);
//      float3 lightDir = toLight / max(distToLight, 1.0e-4);

        float cosTheta = max(0.0, dot(surfaceNormal, lightDir));
//      float cosTheta = max(0.0, dot(surfaceNormal, lightDir));
        if (cosTheta <= 0.0) return float3(0.0);
//      if (cosTheta <= 0.0) return float3(0.0);
        if (traverseShadowRay(surfacePoint + surfaceNormal * EPSILON_OFFSET, lightDir, distToLight)) return float3(0.0);
//      if (traverseShadowRay(surfacePoint + surfaceNormal * EPSILON_OFFSET, lightDir, distToLight)) return float3(0.0);

        float lightPdf = max(uPointLights[lightIndex].pdf, 1.0e-4);
//      float lightPdf = max(uPointLights[lightIndex].pdf, 1.0e-4);
        float lightProjectedArea = PI * lightRadius * lightRadius;
//      float lightProjectedArea = PI * lightRadius * lightRadius;
        float clampedDist = max(distToLight, lightRadius + 0.05);
//      float clampedDist = max(distToLight, lightRadius + 0.05);
        float distSq = clampedDist * clampedDist;
//      float distSq = clampedDist * clampedDist;

        float unusedPdf;
//      float unusedPdf;
        float3 bsdfValue = evalPrincipledBSDFAndPDF(incomingDirection, lightDir, surfaceNormal,
//      float3 bsdfValue = evalPrincipledBSDFAndPDF(incomingDirection, lightDir, surfaceNormal,
                                                  albedo, roughness, metallic, transmission, unusedPdf);
//                                                albedo, roughness, metallic, transmission, unusedPdf);
        float shadowTransmittance = estimateMediumTransmittance<GatherRandom>(surfacePoint + surfaceNormal * EPSILON_OFFSET, lightDir, distToLight);
//      float shadowTransmittance = estimateMediumTransmittance<GatherRandom>(surfacePoint + surfaceNormal * EPSILON_OFFSET, lightDir, distToLight);
        return bsdfValue * uPointLights[lightIndex].color * lightProjectedArea * (cosTheta / distSq) / lightPdf * shadowTransmittance;
//      return bsdfValue * uPointLights[lightIndex].color * lightProjectedArea * (cosTheta / distSq) / lightPdf * shadowTransmittance;
    }
//  }

    float3 estimateMediumDirectLighting(float3 scatterPoint, float3 incomingDirection, float mediumAnisotropy) {
//  float3 estimateMediumDirectLighting(float3 scatterPoint, float3 incomingDirection, float mediumAnisotropy) {
        if (uPointLightCount <= 0) return float3(0.0);
//      if (uPointLightCount <= 0) return float3(0.0);

        float lightRand = randFloat();
//      float lightRand = randFloat();
        int lightIndex = max(0, uPointLightCount - 1);
//      int lightIndex = max(0, uPointLightCount - 1);
        for (int i = 0; i < uPointLightCount; i++) {
//      for (int i = 0; i < uPointLightCount; i++) {
            if (lightRand <= uPointLights[i].cdf) {
//          if (lightRand <= uPointLights[i].cdf) {
                lightIndex = i;
//              lightIndex = i;
                break;
//              break;
            }
//          }
        }
//      }

        float3 lightPos = uPointLights[lightIndex].position;
//      float3 lightPos = uPointLights[lightIndex].position;
        float lightRadius = uPointLights[lightIndex].radius;
//      float lightRadius = uPointLights[lightIndex].radius;
        float3 toLight = lightPos - scatterPoint;
//      float3 toLight = lightPos - scatterPoint;
        float distToLight = length(toLight);
//      float distToLight = length(toLight);
        float3 lightDir = toLight / max(distToLight, 1.0e-4);
//      float3 lightDir = toLight / max(distToLight, 1.0e-4);
        if (traverseShadowRay(scatterPoint, lightDir, distToLight)) return float3(0.0);
//      if (traverseShadowRay(scatterPoint, lightDir, distToLight)) return float3(0.0);

        float lightPdf = max(uPointLights[lightIndex].pdf, 1.0e-4);
//      float lightPdf = max(uPointLights[lightIndex].pdf, 1.0e-4);
        float lightProjectedArea = PI * lightRadius * lightRadius;
//      float lightProjectedArea = PI * lightRadius * lightRadius;
        float clampedDist = max(distToLight, lightRadius + 0.05);
//      float clampedDist = max(distToLight, lightRadius + 0.05);
        float distSq = clampedDist * clampedDist;
//      float distSq = clampedDist * clampedDist;
        float phaseValue = henyeyGreenstein(dot(incomingDirection, lightDir), mediumAnisotropy);
//      float phaseValue = henyeyGreenstein(dot(incomingDirection, lightDir), mediumAnisotropy);
        float shadowTransmittance = estimateMediumTransmittance<GatherRandom>(scatterPoint, lightDir, distToLight);
//      float shadowTransmittance = estimateMediumTransmittance<GatherRandom>(scatterPoint, lightDir, distToLight);
        return uPointLights[lightIndex].color * phaseValue * lightProjectedArea / distSq / lightPdf * shadowTransmittance;
//      return uPointLights[lightIndex].color * phaseValue * lightProjectedArea / distSq / lightPdf * shadowTransmittance;
    }
//  }

    float3 sampleGatherGGX(float3 normal, float roughness) {
//  float3 sampleGatherGGX(float3 normal, float roughness) {
        float randomAzimuth = randFloat();
//      float randomAzimuth = randFloat();
        float randomElevation = clamp(randFloat(), 0.0, 0.99999994);
//      float randomElevation = clamp(randFloat(), 0.0, 0.99999994);
        float alphaRoughness = roughness * roughness;
//      float alphaRoughness = roughness * roughness;
        float azimuthAngle = TWO_PI * randomAzimuth;
//      float azimuthAngle = TWO_PI * randomAzimuth;
        float cosElevation = sqrt((1.0 - randomElevation) / (1.0 + (alphaRoughness * alphaRoughness - 1.0) * randomElevation));
//      float cosElevation = sqrt((1.0 - randomElevation) / (1.0 + (alphaRoughness * alphaRoughness - 1.0) * randomElevation));
        float sinElevation = sqrt(max(0.0, 1.0 - cosElevation * cosElevation));
//      float sinElevation = sqrt(max(0.0, 1.0 - cosElevation * cosElevation));
        float3 basisHelper = (abs(normal.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
//      float3 basisHelper = (abs(normal.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
        float3 tangentAxis = normalize(cross(basisHelper, normal));
//      float3 tangentAxis = normalize(cross(basisHelper, normal));
        float3 bitangentAxis = cross(normal, tangentAxis);
//      float3 bitangentAxis = cross(normal, tangentAxis);
        return normalize(tangentAxis * (sinElevation * cos(azimuthAngle)) + bitangentAxis * (sinElevation * sin(azimuthAngle)) + normal * cosElevation);
//      return normalize(tangentAxis * (sinElevation * cos(azimuthAngle)) + bitangentAxis * (sinElevation * sin(azimuthAngle)) + normal * cosElevation);
    }
//  }

    // Estimate of the outgoing radiance leaving a surface point, and the regression target for the
//  // Estimate of the outgoing radiance leaving a surface point, and the regression target for the
    // network: direct illumination at this vertex, plus one Principled BSDF bounce that tracks
//  // network: direct illumination at this vertex, plus one Principled BSDF bounce that tracks
    // participating media and terminates at the first cacheable vertex with a bootstrap read of the
//  // participating media and terminates at the first cacheable vertex with a bootstrap read of the
    // current cache. The network learns L_out, so callers add the result as-is without re-applying
//  // current cache. The network learns L_out, so callers add the result as-is without re-applying
    // the surface albedo.
//  // the surface albedo.
    //
//  //
    // No next event estimation runs at surface bounce vertices, and that is deliberate: the cache
//  // No next event estimation runs at surface bounce vertices, and that is deliberate: the cache
    // already represents the full outgoing radiance at a surface vertex (direct light included), so
//  // already represents the full outgoing radiance at a surface vertex (direct light included), so
    // an explicit direct-lighting estimate there would count one bounce of direct light twice.
//  // an explicit direct-lighting estimate there would count one bounce of direct light twice.
    // Medium scatter points are not cached, so they run medium NEE and continue via phase sampling.
//  // Medium scatter points are not cached, so they run medium NEE and continue via phase sampling.
    float3 computeTrainingTarget(float3 surfacePoint, float3 surfaceNormal, float3 incomingDirection,
//  float3 computeTrainingTarget(float3 surfacePoint, float3 surfaceNormal, float3 incomingDirection,
                               float3 albedo, float roughness, float metallic, float transmission) {
//                             float3 albedo, float roughness, float metallic, float transmission) {
        float3 targetRadiance = estimateDirectLighting(surfacePoint, surfaceNormal, incomingDirection,
//      float3 targetRadiance = estimateDirectLighting(surfacePoint, surfaceNormal, incomingDirection,
                                                     albedo, roughness, metallic, transmission);
//                                                   albedo, roughness, metallic, transmission);

        // With a cosine-weighted pdf the (albedo / PI) * cos / pdf factor collapses to a bare albedo.
//      // With a cosine-weighted pdf the (albedo / PI) * cos / pdf factor collapses to a bare albedo.
        float3 throughput = albedo;
//      float3 throughput = albedo;
        float3 rayOrigin = surfacePoint + surfaceNormal * EPSILON_OFFSET;
//      float3 rayOrigin = surfacePoint + surfaceNormal * EPSILON_OFFSET;
        float3 bounceDirUnnormalized = surfaceNormal + randomUnitVector();
//      float3 bounceDirUnnormalized = surfaceNormal + randomUnitVector();
        float3 rayDirection = (dot(bounceDirUnnormalized, bounceDirUnnormalized) > 1.0e-6)
//      float3 rayDirection = (dot(bounceDirUnnormalized, bounceDirUnnormalized) > 1.0e-6)
                          ? normalize(bounceDirUnnormalized) : surfaceNormal;
//                        ? normalize(bounceDirUnnormalized) : surfaceNormal;

        for (uint bounce = 0u; bounce < 4u; bounce++) {
//      for (uint bounce = 0u; bounce < 4u; bounce++) {
            float3 nextHitPoint;
//          float3 nextHitPoint;
            float3 nextHitNormal;
//          float3 nextHitNormal;
            int nextTriangleIndex;
//          int nextTriangleIndex;
            float2 nextTexcoord;
//          float2 nextTexcoord;
            float nextDistance;
//          float nextDistance;
            bool hitSurface = traverseClosestHit(rayOrigin, rayDirection, INF, nextHitPoint, nextHitNormal, nextTriangleIndex, nextTexcoord, nextDistance);
//          bool hitSurface = traverseClosestHit(rayOrigin, rayDirection, INF, nextHitPoint, nextHitNormal, nextTriangleIndex, nextTexcoord, nextDistance);

            float mediumScatterDistance;
//          float mediumScatterDistance;
            int mediumVolumeIndex;
//          int mediumVolumeIndex;
            float mediumSegmentEnd = hitSurface ? nextDistance : INF;
//          float mediumSegmentEnd = hitSurface ? nextDistance : INF;
            if (sampleMediumScattering<GatherRandom>(rayOrigin, rayDirection, mediumSegmentEnd, mediumScatterDistance, mediumVolumeIndex)) {
//          if (sampleMediumScattering<GatherRandom>(rayOrigin, rayDirection, mediumSegmentEnd, mediumScatterDistance, mediumVolumeIndex)) {
                float3 scatterPoint = rayOrigin + rayDirection * mediumScatterDistance;
//              float3 scatterPoint = rayOrigin + rayDirection * mediumScatterDistance;
                float mediumAnisotropy = uMediumVolumes[mediumVolumeIndex].anisotropy;
//              float mediumAnisotropy = uMediumVolumes[mediumVolumeIndex].anisotropy;
                throughput *= uMediumVolumes[mediumVolumeIndex].albedo;
//              throughput *= uMediumVolumes[mediumVolumeIndex].albedo;
                targetRadiance += throughput * estimateMediumDirectLighting(scatterPoint, rayDirection, mediumAnisotropy);
//              targetRadiance += throughput * estimateMediumDirectLighting(scatterPoint, rayDirection, mediumAnisotropy);
                rayOrigin = scatterPoint;
//              rayOrigin = scatterPoint;
                rayDirection = sampleHenyeyGreenstein(rayDirection, mediumAnisotropy, randFloat(), randFloat());
//              rayDirection = sampleHenyeyGreenstein(rayDirection, mediumAnisotropy, randFloat(), randFloat());
                if (bounce > 0u && bounce + 1u < 4u) {
//              if (bounce > 0u && bounce + 1u < 4u) {
                    float survivalProbability = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 1.0);
//                  float survivalProbability = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 1.0);
                    if (randFloat() > survivalProbability) break;
//                  if (randFloat() > survivalProbability) break;
                    throughput /= survivalProbability;
//                  throughput /= survivalProbability;
                }
//              }
                continue;
//              continue;
            }
//          }

            if (!hitSurface) {
//          if (!hitSurface) {
                // Escaped the geometry: the radiance left along this direction is the environment.
//              // Escaped the geometry: the radiance left along this direction is the environment.
                targetRadiance += throughput * getSkyColor(rayDirection);
//              targetRadiance += throughput * getSkyColor(rayDirection);
                break;
//              break;
            }
//          }
            if (nextTriangleIndex < 0) break;
//          if (nextTriangleIndex < 0) break;

            int hitMaterialIndex = int(vertices[nextTriangleIndex * 3].tangentAndMaterialIndex.w);
//          int hitMaterialIndex = int(vertices[nextTriangleIndex * 3].tangentAndMaterialIndex.w);
            Material hitMaterial = materials[hitMaterialIndex];
//          Material hitMaterial = materials[hitMaterialIndex];

            float3 hitAlbedo;
//          float3 hitAlbedo;
            float hitRoughness;
//          float hitRoughness;
            float hitMetallic;
//          float hitMetallic;
            float hitTransmission;
//          float hitTransmission;
            float3 hitEmission;
//          float3 hitEmission;
            resolveSurfaceMaterial(hitMaterial, nextTexcoord, nextDistance,
//          resolveSurfaceMaterial(hitMaterial, nextTexcoord, nextDistance,
                                   hitAlbedo, hitRoughness, hitMetallic, hitTransmission, hitEmission);
//                                 hitAlbedo, hitRoughness, hitMetallic, hitTransmission, hitEmission);

            if (hitEmission.r > 0.0 || hitEmission.g > 0.0 || hitEmission.b > 0.0) {
//          if (hitEmission.r > 0.0 || hitEmission.g > 0.0 || hitEmission.b > 0.0) {
                targetRadiance += throughput * hitEmission;
//              targetRadiance += throughput * hitEmission;
                break;
//              break;
            }
//          }

            // Match hybrid_shading_cs.slang's nrcTerminatesPath predicate so training and inference agree on every surface.
//          // Match hybrid_shading_cs.slang's nrcTerminatesPath predicate so training and inference agree on every surface.
            bool isCacheableVertex = (hitMetallic < 0.99 && hitTransmission < 0.01 && hitRoughness >= 0.05);
//          bool isCacheableVertex = (hitMetallic < 0.99 && hitTransmission < 0.01 && hitRoughness >= 0.05);
            if (isCacheableVertex) {
//          if (isCacheableVertex) {
                targetRadiance += throughput * evaluateNeuralRadianceCache(nextHitPoint, nextHitNormal);
//              targetRadiance += throughput * evaluateNeuralRadianceCache(nextHitPoint, nextHitNormal);
                break;
//              break;
            }
//          }

            // Mirror or glass: the cache is view dependent there, so carry the path on instead.
//          // Mirror or glass: the cache is view dependent there, so carry the path on instead.
            if (hitTransmission > 0.5) {
//          if (hitTransmission > 0.5) {
                throughput *= hitAlbedo;
//              throughput *= hitAlbedo;
                rayOrigin = nextHitPoint - nextHitNormal * EPSILON_OFFSET;
//              rayOrigin = nextHitPoint - nextHitNormal * EPSILON_OFFSET;
            } else if (hitMetallic >= 0.99 || hitRoughness < 0.05) {
//          } else if (hitMetallic >= 0.99 || hitRoughness < 0.05) {
                // Sample rough/smooth metal reflection with the same GGX microfacet model as hybrid_shading_cs.slang
//              // Sample rough/smooth metal reflection with the same GGX microfacet model as hybrid_shading_cs.slang
                // so rough metals (e.g. ceiling frames, metallic furniture) do not bounce with lossless mirror energy.
//              // so rough metals (e.g. ceiling frames, metallic furniture) do not bounce with lossless mirror energy.
                float3 microfacetNormal = sampleGatherGGX(nextHitNormal, hitRoughness);
//              float3 microfacetNormal = sampleGatherGGX(nextHitNormal, hitRoughness);
                float3 reflectedDir = reflect(rayDirection, microfacetNormal);
//              float3 reflectedDir = reflect(rayDirection, microfacetNormal);
                if (dot(reflectedDir, nextHitNormal) <= 0.0) {
//              if (dot(reflectedDir, nextHitNormal) <= 0.0) {
                    break;
//                  break;
                }
//              }
                float bouncePdf;
//              float bouncePdf;
                float3 bounceBsdf = evalPrincipledBSDFAndPDF(rayDirection, reflectedDir, nextHitNormal,
//              float3 bounceBsdf = evalPrincipledBSDFAndPDF(rayDirection, reflectedDir, nextHitNormal,
                                                             hitAlbedo, hitRoughness, hitMetallic, hitTransmission, bouncePdf);
//                                                           hitAlbedo, hitRoughness, hitMetallic, hitTransmission, bouncePdf);
                float cosOutBounce = max(dot(nextHitNormal, reflectedDir), 0.0);
//              float cosOutBounce = max(dot(nextHitNormal, reflectedDir), 0.0);
                throughput *= min(bounceBsdf * cosOutBounce / max(bouncePdf, EPSILON_MATH), float3(1.0));
//              throughput *= min(bounceBsdf * cosOutBounce / max(bouncePdf, EPSILON_MATH), float3(1.0));
                rayOrigin = nextHitPoint + nextHitNormal * EPSILON_OFFSET;
//              rayOrigin = nextHitPoint + nextHitNormal * EPSILON_OFFSET;
                rayDirection = reflectedDir;
//              rayDirection = reflectedDir;
            } else {
//          } else {
                throughput *= hitAlbedo;
//              throughput *= hitAlbedo;
                rayOrigin = nextHitPoint + nextHitNormal * EPSILON_OFFSET;
//              rayOrigin = nextHitPoint + nextHitNormal * EPSILON_OFFSET;
                float3 continueDirUnnormalized = nextHitNormal + randomUnitVector();
//              float3 continueDirUnnormalized = nextHitNormal + randomUnitVector();
                rayDirection = (dot(continueDirUnnormalized, continueDirUnnormalized) > 1.0e-6)
//              rayDirection = (dot(continueDirUnnormalized, continueDirUnnormalized) > 1.0e-6)
                             ? normalize(continueDirUnnormalized) : nextHitNormal;
//                           ? normalize(continueDirUnnormalized) : nextHitNormal;
            }
//          }

            if (bounce > 0u && bounce + 1u < 4u) {
//          if (bounce > 0u && bounce + 1u < 4u) {
                float survivalProbability = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 1.0);
//              float survivalProbability = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 1.0);
                if (randFloat() > survivalProbability) break;
//              if (randFloat() > survivalProbability) break;
                throughput /= survivalProbability;
//              throughput /= survivalProbability;
            }
//          }
        }
//      }

        return targetRadiance;
//      return targetRadiance;
    }
//  }


    [shader("compute")]
//  [shader("compute")]
    [numthreads(64, 1, 1)]
//  [numthreads(64, 1, 1)]
    void computeMain(uint3 globalInvocationID : SV_DispatchThreadID, uint localInvocationIndex : SV_GroupIndex) {
//  void computeMain(uint3 globalInvocationID : SV_DispatchThreadID, uint localInvocationIndex : SV_GroupIndex) {
        // Stage the NRC EMA weights in shared memory before any early return, so that every
//      // Stage the NRC EMA weights in shared memory before any early return, so that every
        // invocation in the workgroup reaches barrier().
//      // invocation in the workgroup reaches barrier().
        // The EMA copy, staged as float4 segments of the network (see neural_radiance_cache.slang).
//      // The EMA copy, staged as float4 segments of the network (see neural_radiance_cache.slang).
        for (uint segment = localInvocationIndex; segment < NRC_NETWORK_FLOAT4_COUNT; segment += 64u) {
//      for (uint segment = localInvocationIndex; segment < NRC_NETWORK_FLOAT4_COUNT; segment += 64u) {
            float4 segmentWeights = float4(0.0);
//          float4 segmentWeights = float4(0.0);
            [ForceUnroll]
//          [ForceUnroll]
            for (uint lane = 0u; lane < 4u; lane++) {
//          for (uint lane = 0u; lane < 4u; lane++) {
                if (segment * 4u + lane < NRC_NETWORK_FLOAT_COUNT) {
//              if (segment * 4u + lane < NRC_NETWORK_FLOAT_COUNT) {
                    segmentWeights[lane] = neuralNetworkWeights[NRC_EMA_WEIGHTS_OFFSET + segment * 4u + lane];
//                  segmentWeights[lane] = neuralNetworkWeights[NRC_EMA_WEIGHTS_OFFSET + segment * 4u + lane];
                }
//              }
            }
//          }
            nrcStoreSharedWeights(segment, segmentWeights);
//          nrcStoreSharedWeights(segment, segmentWeights);
        }
//      }
        GroupMemoryBarrierWithGroupSync();
//      GroupMemoryBarrierWithGroupSync();

        gRngState = globalInvocationID.x + uTrainingStep * 1000000u + 1337u;
//      gRngState = globalInvocationID.x + uTrainingStep * 1000000u + 1337u;
        randUint();
//      randUint();

        // Start from a random primary-visible surface taken out of the G-Buffer.
//      // Start from a random primary-visible surface taken out of the G-Buffer.
        int2 pixelCoord = int2(
//      int2 pixelCoord = int2(
            clamp(int(randFloat() * float(uResolution.x)), 0, uResolution.x - 1),
//          clamp(int(randFloat() * float(uResolution.x)), 0, uResolution.x - 1),
            clamp(int(randFloat() * float(uResolution.y)), 0, uResolution.y - 1)
//          clamp(int(randFloat() * float(uResolution.y)), 0, uResolution.y - 1)
        );
//      );

        float4 posSample = textureGeometryGlobalPosition.Load(int3(pixelCoord, 0));
//      float4 posSample = textureGeometryGlobalPosition.Load(int3(pixelCoord, 0));
        if (posSample.w == 0.0 || any(isnan(posSample.xyz)) || any(isinf(posSample.xyz))) return;
//      if (posSample.w == 0.0 || any(isnan(posSample.xyz)) || any(isinf(posSample.xyz))) return;

        int triangleIndex = int(posSample.w) - 1;
//      int triangleIndex = int(posSample.w) - 1;
        if (triangleIndex < 0) return;
//      if (triangleIndex < 0) return;

        float4 normSample = textureGeometryGlobalNormal.Load(int3(pixelCoord, 0));
//      float4 normSample = textureGeometryGlobalNormal.Load(int3(pixelCoord, 0));
        if (any(isnan(normSample.xyz)) || any(isinf(normSample.xyz)) || dot(normSample.xyz, normSample.xyz) < 1.0e-6) return;
//      if (any(isnan(normSample.xyz)) || any(isinf(normSample.xyz)) || dot(normSample.xyz, normSample.xyz) < 1.0e-6) return;

        float4 tangentSample = textureGeometryGlobalTangent.Load(int3(pixelCoord, 0));
//      float4 tangentSample = textureGeometryGlobalTangent.Load(int3(pixelCoord, 0));

        float3 currentPoint = posSample.xyz;
//      float3 currentPoint = posSample.xyz;
        float3 currentNormal = normalize(normSample.xyz);
//      float3 currentNormal = normalize(normSample.xyz);
        int currentTriangle = triangleIndex;
//      int currentTriangle = triangleIndex;
        float3 toSurface = currentPoint - uCameraGlobalPosition;
//      float3 toSurface = currentPoint - uCameraGlobalPosition;
        float currentDistance = length(toSurface);
//      float currentDistance = length(toSurface);
        float3 currentIncomingDir = (dot(toSurface, toSurface) > 1.0e-12) ? normalize(toSurface) : -currentNormal;
//      float3 currentIncomingDir = (dot(toSurface, toSurface) > 1.0e-12) ? normalize(toSurface) : -currentNormal;
        if (dot(currentIncomingDir, currentNormal) >= 0.0) {
//      if (dot(currentIncomingDir, currentNormal) >= 0.0) {
            currentNormal = -currentNormal;
//          currentNormal = -currentNormal;
        }
//      }
        // U and V are packed into the w channels of the normal and tangent targets, matching the
//      // U and V are packed into the w channels of the normal and tangent targets, matching the
        // reconstruction hybrid_shading_cs.slang does for its own depth-0 vertex.
//      // reconstruction hybrid_shading_cs.slang does for its own depth-0 vertex.
        float2 currentTexcoord = float2(normSample.w, tangentSample.w);
//      float2 currentTexcoord = float2(normSample.w, tangentSample.w);
        // The albedo target already holds the resolved, sRGB-decoded base colour for this pixel, and
//      // The albedo target already holds the resolved, sRGB-decoded base colour for this pixel, and
        // the shading pass shades depth 0 from exactly this value, so prefer it over a re-fetch.
//      // the shading pass shades depth 0 from exactly this value, so prefer it over a re-fetch.
        float3 currentAlbedo = textureGeometryAlbedo.Load(int3(pixelCoord, 0)).rgb;
//      float3 currentAlbedo = textureGeometryAlbedo.Load(int3(pixelCoord, 0)).rgb;

        // Walk the path and record a single training vertex along it. Recording at deeper vertices is what
//      // Walk the path and record a single training vertex along it. Recording at deeper vertices is what
        // keeps the training distribution aligned with where hybrid_shading_cs.slang queries the cache,
//      // keeps the training distribution aligned with where hybrid_shading_cs.slang queries the cache,
        // which is at secondary bounces that are frequently not visible from the camera at all.
//      // which is at secondary bounces that are frequently not visible from the camera at all.
        for (uint bounce = 0u; bounce < 6u; bounce++) {
//      for (uint bounce = 0u; bounce < 6u; bounce++) {
            int materialIndex = int(vertices[currentTriangle * 3].tangentAndMaterialIndex.w);
//          int materialIndex = int(vertices[currentTriangle * 3].tangentAndMaterialIndex.w);
            Material material = materials[materialIndex];
//          Material material = materials[materialIndex];

            // The same maps the shading pass shades this surface with, so the recorded vertex is
//          // The same maps the shading pass shades this surface with, so the recorded vertex is
            // classified and its target built from the material the renderer will actually query about.
//          // classified and its target built from the material the renderer will actually query about.
            // The primary vertex already has its G-Buffer albedo, so skip the redundant albedo texture fetch and pow(2.2).
//          // The primary vertex already has its G-Buffer albedo, so skip the redundant albedo texture fetch and pow(2.2).
            if (bounce == 0u) {
//          if (bounce == 0u) {
                material.albedo = float4(currentAlbedo, 1.0);
//              material.albedo = float4(currentAlbedo, 1.0);
                material.textureIndexAlbedo = -1.0;
//              material.textureIndexAlbedo = -1.0;
            }
//          }
            float3 resolvedAlbedo;
//          float3 resolvedAlbedo;
            float effectiveRoughness;
//          float effectiveRoughness;
            float effectiveMetallic;
//          float effectiveMetallic;
            float effectiveTransmission;
//          float effectiveTransmission;
            float3 resolvedEmission;
//          float3 resolvedEmission;
            resolveSurfaceMaterial(material, currentTexcoord, currentDistance,
//          resolveSurfaceMaterial(material, currentTexcoord, currentDistance,
                                   resolvedAlbedo, effectiveRoughness, effectiveMetallic,
//                                 resolvedAlbedo, effectiveRoughness, effectiveMetallic,
                                   effectiveTransmission, resolvedEmission);
//                                 effectiveTransmission, resolvedEmission);
            if (bounce > 0u) {
//          if (bounce > 0u) {
                currentAlbedo = resolvedAlbedo;
//              currentAlbedo = resolvedAlbedo;
            }
//          }

            // Emitters are seen directly by the path tracer; caching them would double count. Tested on
//          // Emitters are seen directly by the path tracer; caching them would double count. Tested on
            // the resolved emission, so an emissive map that is black here no longer disqualifies the
//          // the resolved emission, so an emissive map that is black here no longer disqualifies the
            // whole material -- the same test scatterPrincipled applies before it refuses to scatter.
//          // whole material -- the same test scatterPrincipled applies before it refuses to scatter.
            if (resolvedEmission.r > 0.0 || resolvedEmission.g > 0.0 || resolvedEmission.b > 0.0) break;
//          if (resolvedEmission.r > 0.0 || resolvedEmission.g > 0.0 || resolvedEmission.b > 0.0) break;

            // Only cache surfaces matching hybrid_shading_cs.slang's nrcTerminatesPath predicate; mirrors and glass stay uncached.
//          // Only cache surfaces matching hybrid_shading_cs.slang's nrcTerminatesPath predicate; mirrors and glass stay uncached.
            bool isCacheable = (effectiveMetallic < 0.99 && effectiveTransmission < 0.01 && effectiveRoughness >= 0.05);
//          bool isCacheable = (effectiveMetallic < 0.99 && effectiveTransmission < 0.01 && effectiveRoughness >= 0.05);

            if (isCacheable) {
//          if (isCacheable) {
                float acceptanceProb = 1.0;
//              float acceptanceProb = 1.0;

                if (bounce == 0u) {
//              if (bounce == 0u) {
                    // Material-aware adaptive sampling (independent of the noisy single-sample targetRadiance so
//                  // Material-aware adaptive sampling (independent of the noisy single-sample targetRadiance so
                    // acceptance never introduces positive selection bias into the unweighted L2 regression target).
//                  // acceptance never introduces positive selection bias into the unweighted L2 regression target).
                    acceptanceProb = lerp(0.80, 0.25, effectiveRoughness);
//                  acceptanceProb = lerp(0.80, 0.25, effectiveRoughness);
                }
//              }

                // Stratified sampling (adaptive Russian-roulette acceptance): deciding before computing the
//              // Stratified sampling (adaptive Russian-roulette acceptance): deciding before computing the
                // target avoids tracing shadow/bounce rays for rejected bounce-0 vertices.
//              // target avoids tracing shadow/bounce rays for rejected bounce-0 vertices.
                if (randFloat() < acceptanceProb) {
//              if (randFloat() < acceptanceProb) {
                    float3 targetRadiance = computeTrainingTarget(currentPoint, currentNormal, currentIncomingDir,
//                  float3 targetRadiance = computeTrainingTarget(currentPoint, currentNormal, currentIncomingDir,
                                                                currentAlbedo, effectiveRoughness, effectiveMetallic,
//                                                              currentAlbedo, effectiveRoughness, effectiveMetallic,
                                                                effectiveTransmission);
//                                                              effectiveTransmission);
                    if (any(isnan(targetRadiance)) || any(isinf(targetRadiance))) {
//                  if (any(isnan(targetRadiance)) || any(isinf(targetRadiance))) {
                        break;
//                      break;
                    }
//                  }
                    targetRadiance = clamp(targetRadiance, float3(0.0), float3(15.0));
//                  targetRadiance = clamp(targetRadiance, float3(0.0), float3(15.0));

                    // Capacity invariant: this pass is dispatched as 128 workgroups of 64 invocations
//                  // Capacity invariant: this pass is dispatched as 128 workgroups of 64 invocations
                    // (8192 total) and each invocation stores at most one record before breaking out of
//                  // (8192 total) and each invocation stores at most one record before breaking out of
                    // the path loop, so storeIndex never reaches the 8192-record capacity of
//                  // the path loop, so storeIndex never reaches the 8192-record capacity of
                    // nrcTrainingRecords. The bounds check below is the guard that keeps that true if
//                  // nrcTrainingRecords. The bounds check below is the guard that keeps that true if
                    // the dispatch size in hybrid_renderer.py is ever raised without resizing the buffer.
//                  // the dispatch size in hybrid_renderer.py is ever raised without resizing the buffer.
                    uint storeIndex = trainingRecordCounter[0].add(1u);
//                  uint storeIndex = trainingRecordCounter[0].add(1u);

                    if (storeIndex < 8192u) {
//                  if (storeIndex < 8192u) {
                        uint baseOffset = storeIndex * 9u;
//                      uint baseOffset = storeIndex * 9u;
                        nrcTrainingRecords[baseOffset + 0u] = currentPoint.x;
//                      nrcTrainingRecords[baseOffset + 0u] = currentPoint.x;
                        nrcTrainingRecords[baseOffset + 1u] = currentPoint.y;
//                      nrcTrainingRecords[baseOffset + 1u] = currentPoint.y;
                        nrcTrainingRecords[baseOffset + 2u] = currentPoint.z;
//                      nrcTrainingRecords[baseOffset + 2u] = currentPoint.z;
                        nrcTrainingRecords[baseOffset + 3u] = currentNormal.x;
//                      nrcTrainingRecords[baseOffset + 3u] = currentNormal.x;
                        nrcTrainingRecords[baseOffset + 4u] = currentNormal.y;
//                      nrcTrainingRecords[baseOffset + 4u] = currentNormal.y;
                        nrcTrainingRecords[baseOffset + 5u] = currentNormal.z;
//                      nrcTrainingRecords[baseOffset + 5u] = currentNormal.z;
                        nrcTrainingRecords[baseOffset + 6u] = targetRadiance.x;
//                      nrcTrainingRecords[baseOffset + 6u] = targetRadiance.x;
                        nrcTrainingRecords[baseOffset + 7u] = targetRadiance.y;
//                      nrcTrainingRecords[baseOffset + 7u] = targetRadiance.y;
                        nrcTrainingRecords[baseOffset + 8u] = targetRadiance.z;
//                      nrcTrainingRecords[baseOffset + 8u] = targetRadiance.z;
                    }
//                  }
                    break; // One record per path
//                  break; // One record per path
                }
//              }
            }
//          }

            // Continue the path: transmit through glass, reflect off mirrors, cosine-bounce off diffuse/rough surfaces.
//          // Continue the path: transmit through glass, reflect off mirrors, cosine-bounce off diffuse/rough surfaces.
            float3 continueOrigin;
//          float3 continueOrigin;
            float3 continueDir;
//          float3 continueDir;
            if (effectiveTransmission > 0.5) {
//          if (effectiveTransmission > 0.5) {
                continueOrigin = currentPoint - currentNormal * EPSILON_OFFSET;
//              continueOrigin = currentPoint - currentNormal * EPSILON_OFFSET;
                continueDir = currentIncomingDir;
//              continueDir = currentIncomingDir;
            } else if (effectiveMetallic >= 0.99 || effectiveRoughness < 0.05) {
//          } else if (effectiveMetallic >= 0.99 || effectiveRoughness < 0.05) {
                continueOrigin = currentPoint + currentNormal * EPSILON_OFFSET;
//              continueOrigin = currentPoint + currentNormal * EPSILON_OFFSET;
                continueDir = normalize(reflect(currentIncomingDir, currentNormal));
//              continueDir = normalize(reflect(currentIncomingDir, currentNormal));
            } else {
//          } else {
                continueOrigin = currentPoint + currentNormal * EPSILON_OFFSET;
//              continueOrigin = currentPoint + currentNormal * EPSILON_OFFSET;
                float3 continueDirUnnormalized = currentNormal + randomUnitVector();
//              float3 continueDirUnnormalized = currentNormal + randomUnitVector();
                continueDir = (dot(continueDirUnnormalized, continueDirUnnormalized) > 1.0e-6) ? normalize(continueDirUnnormalized) : currentNormal;
//              continueDir = (dot(continueDirUnnormalized, continueDirUnnormalized) > 1.0e-6) ? normalize(continueDirUnnormalized) : currentNormal;
            }
//          }

            float3 nextPoint;
//          float3 nextPoint;
            float3 nextNormal;
//          float3 nextNormal;
            int nextTriangle;
//          int nextTriangle;
            float2 nextTexcoord;
//          float2 nextTexcoord;
            float nextDistance;
//          float nextDistance;
            if (!traverseClosestHit(continueOrigin, continueDir, INF, nextPoint, nextNormal, nextTriangle, nextTexcoord, nextDistance)) break;
//          if (!traverseClosestHit(continueOrigin, continueDir, INF, nextPoint, nextNormal, nextTriangle, nextTexcoord, nextDistance)) break;
            if (nextTriangle < 0) break;
//          if (nextTriangle < 0) break;

            currentPoint = nextPoint;
//          currentPoint = nextPoint;
            currentNormal = nextNormal;
//          currentNormal = nextNormal;
            currentTriangle = nextTriangle;
//          currentTriangle = nextTriangle;
            currentIncomingDir = continueDir;
//          currentIncomingDir = continueDir;
            currentTexcoord = nextTexcoord;
//          currentTexcoord = nextTexcoord;
            currentDistance = nextDistance;
//          currentDistance = nextDistance;
        }
//      }
    }
//  }
