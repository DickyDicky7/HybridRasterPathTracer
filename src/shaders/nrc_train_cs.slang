    // Memory Layout for the NRC weights buffer (4556 floats total):
//  // Memory Layout for the NRC weights buffer (4556 floats total):
    // [0, 1138]:       Active weights being trained
//  // [0, 1138]:       Active weights being trained
    // [1139, 2277]:    Exponential Moving Average (EMA) weights for inference
//  // [1139, 2277]:    Exponential Moving Average (EMA) weights for inference
    // [2278, 3416]:    Adam Optimizer Momentum (m)
//  // [2278, 3416]:    Adam Optimizer Momentum (m)
    // [3417, 4555]:    Adam Optimizer Velocity (v)
//  // [3417, 4555]:    Adam Optimizer Velocity (v)
    //
//  //
    // The network layout, its float4 workgroup copy, the input encoding and the forward layers live in
//  // The network layout, its float4 workgroup copy, the input encoding and the forward layers live in
    // neural_radiance_cache.slang, shared with the passes that evaluate the network.
//  // neural_radiance_cache.slang, shared with the passes that evaluate the network.
    //
//  //
    // Training runs as a single workgroup (every step depends on the one before), so it occupies one SM. To keep that
//  // Training runs as a single workgroup (every step depends on the one before), so it occupies one SM. To keep that
    // SM busy, each record of the mini-batch is shared by a quad of four neighbouring subgroup lanes: lane q of the
//  // SM busy, each record of the mini-batch is shared by a quad of four neighbouring subgroup lanes: lane q of the
    // quad owns units 4q..4q+3 of every 16-wide layer, and the quad trades the rest of each layer through subgroup
//  // quad owns units 4q..4q+3 of every 16-wide layer, and the quad trades the rest of each layer through subgroup
    // shuffles. That is four times the warps of one-record-per-thread for the same work, which hides the shared-memory
//  // shuffles. That is four times the warps of one-record-per-thread for the same work, which hides the shared-memory
    // and FMA latency the per-record dependency chains used to stall on, and stages each record four times faster.
//  // and FMA latency the per-record dependency chains used to stall on, and stages each record four times faster.
    // Every unit is still summed in the same order as the scalar version, so the arithmetic is unchanged.
//  // Every unit is still summed in the same order as the scalar version, so the arithmetic is unchanged.
    import neural_radiance_cache;
//  import neural_radiance_cache;

    RWStructuredBuffer<float> neuralNetworkWeights;
//  RWStructuredBuffer<float> neuralNetworkWeights;

    StructuredBuffer<float> nrcTrainingRecords;
//  StructuredBuffer<float> nrcTrainingRecords;

    RWStructuredBuffer<uint> trainingRecordCounter;
//  RWStructuredBuffer<uint> trainingRecordCounter;

    uniform uint uTrainingStep;
//  uniform uint uTrainingStep;
    // The NRC input-domain normalisation (uNRCPositionOffset / uNRCPositionScale) is a parameter of neural_radiance_cache.
//  // The NRC input-domain normalisation (uNRCPositionOffset / uNRCPositionScale) is a parameter of neural_radiance_cache.
    static const uint BATCH_SIZE = 256u; // records per mini-batch step
//  static const uint BATCH_SIZE = 256u; // records per mini-batch step
    static const uint LANES_PER_RECORD = 4u; // one quad of subgroup lanes per record, each owning four units of a layer
//  static const uint LANES_PER_RECORD = 4u; // one quad of subgroup lanes per record, each owning four units of a layer
    static const uint THREAD_COUNT = BATCH_SIZE * LANES_PER_RECORD;
//  static const uint THREAD_COUNT = BATCH_SIZE * LANES_PER_RECORD;
    static const uint TRAINING_STEPS = 32u;
//  static const uint TRAINING_STEPS = 32u;
    static const uint MAX_TRAINING_RECORDS = 8192u;
//  static const uint MAX_TRAINING_RECORDS = 8192u;
    // Records staged to shared memory per round of the gradient reduction. 16 keeps the staging buffers inside WebGPU's
//  // Records staged to shared memory per round of the gradient reduction. 16 keeps the staging buffers inside WebGPU's
    // default 16 KiB of workgroup storage; the reduction adds each chunk's partial sum in turn.
//  // default 16 KiB of workgroup storage; the reduction adds each chunk's partial sum in turn.
    static const uint RECORDS_PER_CHUNK = 16u;
//  static const uint RECORDS_PER_CHUNK = 16u;
    static const uint CHUNK_COUNT = BATCH_SIZE / RECORDS_PER_CHUNK;
//  static const uint CHUNK_COUNT = BATCH_SIZE / RECORDS_PER_CHUNK;
    // Float4 segments of the network: threads 0..255 (warps 0..7) own the four hidden weight matrices (64 segments each),
//  // Float4 segments of the network: threads 0..255 (warps 0..7) own the four hidden weight matrices (64 segments each),
    // threads 256..271 (warp 8) own the hidden biases (16), threads 288..299 (warp 9) own the output weights (12),
//  // threads 256..271 (warp 8) own the hidden biases (16), threads 288..299 (warp 9) own the output weights (12),
    // and thread 320 (warp 10) owns the output biases (1) so every reduction warp is uniform with zero divergence.
//  // and thread 320 (warp 10) owns the output biases (1) so every reduction warp is uniform with zero divergence.
    static const uint MAIN_SEGMENT_COUNT = 256u;
//  static const uint MAIN_SEGMENT_COUNT = 256u;
    static const uint HIDDEN_BIAS_THREAD_BASE = 256u;
//  static const uint HIDDEN_BIAS_THREAD_BASE = 256u;
    static const uint HIDDEN_BIAS_SEGMENT_COUNT = 16u;
//  static const uint HIDDEN_BIAS_SEGMENT_COUNT = 16u;
    static const uint OUTPUT_WEIGHT_THREAD_BASE = 288u;
//  static const uint OUTPUT_WEIGHT_THREAD_BASE = 288u;
    static const uint OUTPUT_WEIGHT_SEGMENT_COUNT = 12u;
//  static const uint OUTPUT_WEIGHT_SEGMENT_COUNT = 12u;
    static const uint OUTPUT_BIAS_THREAD = 320u;
//  static const uint OUTPUT_BIAS_THREAD = 320u;
    // Helper warps 12..19 and 20..27 split the 256 hidden weight reductions 3-way across each chunk's 16 records
//  // Helper warps 12..19 and 20..27 split the 256 hidden weight reductions 3-way across each chunk's 16 records
    // (records 0..5 on warps 0..7, 6..10 on warps 12..19, 11..15 on warps 20..27) and merge into warps 0..7 once
//  // (records 0..5 on warps 0..7, 6..10 on warps 12..19, 11..15 on warps 20..27) and merge into warps 0..7 once
    // per step via the then-idle staging buffers (zero extra shared memory).
//  // per step via the then-idle staging buffers (zero extra shared memory).
    static const uint MAIN_HELPER1_THREAD_BASE = 384u;
//  static const uint MAIN_HELPER1_THREAD_BASE = 384u;
    static const uint MAIN_HELPER2_THREAD_BASE = 640u;
//  static const uint MAIN_HELPER2_THREAD_BASE = 640u;

    // Staged chunk of records. Activations as float4 quads: [layer input (0 = features, 1..4 = hidden 1..4)][record][quad].
//  // Staged chunk of records. Activations as float4 quads: [layer input (0 = features, 1..4 = hidden 1..4)][record][quad].
    groupshared float4 batch_activations[5u * RECORDS_PER_CHUNK * 4u];
//  groupshared float4 batch_activations[5u * RECORDS_PER_CHUNK * 4u];
    // Back-propagated gradients as float4 quads: hidden layer l at [(l * RECORDS_PER_CHUNK + record) * 4 + quad], output at [OUTPUT_GRADIENT_OFFSET + record].
//  // Back-propagated gradients as float4 quads: hidden layer l at [(l * RECORDS_PER_CHUNK + record) * 4 + quad], output at [OUTPUT_GRADIENT_OFFSET + record].
    groupshared float4 batch_gradients[4u * RECORDS_PER_CHUNK * 4u + RECORDS_PER_CHUNK];
//  groupshared float4 batch_gradients[4u * RECORDS_PER_CHUNK * 4u + RECORDS_PER_CHUNK];
    groupshared uint shared_max_records;
//  groupshared uint shared_max_records;
    groupshared uint shared_effective_steps;
//  groupshared uint shared_effective_steps;
    groupshared uint shared_record_offset;
//  groupshared uint shared_record_offset;
    groupshared uint shared_record_stride;
//  groupshared uint shared_record_stride;
    groupshared uint shared_base_adam_step;
//  groupshared uint shared_base_adam_step;
    groupshared uint shared_trained_frames;
//  groupshared uint shared_trained_frames;

    static const uint OUTPUT_GRADIENT_OFFSET = 4u * RECORDS_PER_CHUNK * 4u;
//  static const uint OUTPUT_GRADIENT_OFFSET = 4u * RECORDS_PER_CHUNK * 4u;

    // Value of another lane of this subgroup. Slang's WaveReadLaneAt hands WGSL's subgroupShuffle a signed lane index,
//  // Value of another lane of this subgroup. Slang's WaveReadLaneAt hands WGSL's subgroupShuffle a signed lane index,
    // which this wgpu's WGSL front end (naga) rejects, so the WGSL target spells the call out with the unsigned index.
//  // which this wgpu's WGSL front end (naga) rejects, so the WGSL target spells the call out with the unsigned index.
    float4 readSubgroupLane(float4 value, uint lane) {
//  float4 readSubgroupLane(float4 value, uint lane) {
        __target_switch {
//      __target_switch {
        case wgsl: __intrinsic_asm "subgroupShuffle($0, $1)";
//      case wgsl: __intrinsic_asm "subgroupShuffle($0, $1)";
        default: return WaveReadLaneAt(value, lane);
//      default: return WaveReadLaneAt(value, lane);
        }
//      }
    }
//  }

    // Reassembles a full 16-wide vector from the four quads the lanes of this thread's quad each hold.
//  // Reassembles a full 16-wide vector from the four quads the lanes of this thread's quad each hold.
    [ForceInline]
//  [ForceInline]
    void gatherQuadVector(float4 ownQuad, uint quadFirstLane, out float vector[16]) {
//  void gatherQuadVector(float4 ownQuad, uint quadFirstLane, out float vector[16]) {
        [ForceUnroll]
//      [ForceUnroll]
        for (uint quad = 0u; quad < 4u; quad++) {
//      for (uint quad = 0u; quad < 4u; quad++) {
            float4 quadValues = readSubgroupLane(ownQuad, quadFirstLane + quad);
//          float4 quadValues = readSubgroupLane(ownQuad, quadFirstLane + quad);
            vector[quad * 4u + 0u] = quadValues.x;
//          vector[quad * 4u + 0u] = quadValues.x;
            vector[quad * 4u + 1u] = quadValues.y;
//          vector[quad * 4u + 1u] = quadValues.y;
            vector[quad * 4u + 2u] = quadValues.z;
//          vector[quad * 4u + 2u] = quadValues.z;
            vector[quad * 4u + 3u] = quadValues.w;
//          vector[quad * 4u + 3u] = quadValues.w;
        }
//      }
    }
//  }

    // Units 4 * quad .. 4 * quad + 3 of a 16-wide vector, picked with selects rather than a dynamically indexed array
//  // Units 4 * quad .. 4 * quad + 3 of a 16-wide vector, picked with selects rather than a dynamically indexed array
    // (which would push the whole array out of registers).
//  // (which would push the whole array out of registers).
    [ForceInline]
//  [ForceInline]
    float4 pickQuad(float vector[16], uint quad) {
//  float4 pickQuad(float vector[16], uint quad) {
        float4 picked = float4(vector[0], vector[1], vector[2], vector[3]);
//      float4 picked = float4(vector[0], vector[1], vector[2], vector[3]);
        picked = (quad == 1u) ? float4(vector[4], vector[5], vector[6], vector[7]) : picked;
//      picked = (quad == 1u) ? float4(vector[4], vector[5], vector[6], vector[7]) : picked;
        picked = (quad == 2u) ? float4(vector[8], vector[9], vector[10], vector[11]) : picked;
//      picked = (quad == 2u) ? float4(vector[8], vector[9], vector[10], vector[11]) : picked;
        picked = (quad == 3u) ? float4(vector[12], vector[13], vector[14], vector[15]) : picked;
//      picked = (quad == 3u) ? float4(vector[12], vector[13], vector[14], vector[15]) : picked;
        return picked;
//      return picked;
    }
//  }

    // This lane's four units of a hidden layer's forward pass with ReLU (nrcForwardHiddenLayer, one quad of it).
//  // This lane's four units of a hidden layer's forward pass with ReLU (nrcForwardHiddenLayer, one quad of it).
    // Rotates the four float4 weight-column reads by `quad` so the 4 lanes of a quad hit distinct shared-memory banks
//  // Rotates the four float4 weight-column reads by `quad` so the 4 lanes of a quad hit distinct shared-memory banks
    // instead of serializing on a 4-way bank conflict, while keeping layerInput 100% in registers.
//  // instead of serializing on a 4-way bank conflict, while keeping layerInput 100% in registers.
    [ForceInline]
//  [ForceInline]
    float4 forwardHiddenQuad(uint layer, uint quad, float layerInput[16]) {
//  float4 forwardHiddenQuad(uint layer, uint quad, float layerInput[16]) {
        uint layerFloat4Offset = layer * NRC_HIDDEN_LAYER_FLOAT4_STRIDE;
//      uint layerFloat4Offset = layer * NRC_HIDDEN_LAYER_FLOAT4_STRIDE;
        float4 bias = nrcLoadSharedWeights(layerFloat4Offset + NRC_HIDDEN_BIAS_FLOAT4_OFFSET + quad);
//      float4 bias = nrcLoadSharedWeights(layerFloat4Offset + NRC_HIDDEN_BIAS_FLOAT4_OFFSET + quad);
        float4 in0 = float4(layerInput[0], layerInput[1], layerInput[2], layerInput[3]);
//      float4 in0 = float4(layerInput[0], layerInput[1], layerInput[2], layerInput[3]);
        float4 in1 = float4(layerInput[4], layerInput[5], layerInput[6], layerInput[7]);
//      float4 in1 = float4(layerInput[4], layerInput[5], layerInput[6], layerInput[7]);
        float4 in2 = float4(layerInput[8], layerInput[9], layerInput[10], layerInput[11]);
//      float4 in2 = float4(layerInput[8], layerInput[9], layerInput[10], layerInput[11]);
        float4 in3 = float4(layerInput[12], layerInput[13], layerInput[14], layerInput[15]);
//      float4 in3 = float4(layerInput[12], layerInput[13], layerInput[14], layerInput[15]);
        float4 rotIn0 = (quad == 0u) ? in0 : ((quad == 1u) ? in1 : ((quad == 2u) ? in2 : in3));
//      float4 rotIn0 = (quad == 0u) ? in0 : ((quad == 1u) ? in1 : ((quad == 2u) ? in2 : in3));
        float4 rotIn1 = (quad == 0u) ? in1 : ((quad == 1u) ? in2 : ((quad == 2u) ? in3 : in0));
//      float4 rotIn1 = (quad == 0u) ? in1 : ((quad == 1u) ? in2 : ((quad == 2u) ? in3 : in0));
        float4 rotIn2 = (quad == 0u) ? in2 : ((quad == 1u) ? in3 : ((quad == 2u) ? in0 : in1));
//      float4 rotIn2 = (quad == 0u) ? in2 : ((quad == 1u) ? in3 : ((quad == 2u) ? in0 : in1));
        float4 rotIn3 = (quad == 0u) ? in3 : ((quad == 1u) ? in0 : ((quad == 2u) ? in1 : in2));
//      float4 rotIn3 = (quad == 0u) ? in3 : ((quad == 1u) ? in0 : ((quad == 2u) ? in1 : in2));
        uint col0 = quad;
//      uint col0 = quad;
        uint col1 = (quad + 1u) & 3u;
//      uint col1 = (quad + 1u) & 3u;
        uint col2 = (quad + 2u) & 3u;
//      uint col2 = (quad + 2u) & 3u;
        uint col3 = (quad + 3u) & 3u;
//      uint col3 = (quad + 3u) & 3u;
        float4 layerOutput;
//      float4 layerOutput;
        [ForceUnroll]
//      [ForceUnroll]
        for (uint lane = 0u; lane < 4u; lane++) {
//      for (uint lane = 0u; lane < 4u; lane++) {
            uint rowBase = layerFloat4Offset + (quad * 4u + lane) * 4u;
//          uint rowBase = layerFloat4Offset + (quad * 4u + lane) * 4u;
            float sum = bias[lane];
//          float sum = bias[lane];
            sum += dot(rotIn0, nrcLoadSharedWeights(rowBase + col0));
//          sum += dot(rotIn0, nrcLoadSharedWeights(rowBase + col0));
            sum += dot(rotIn1, nrcLoadSharedWeights(rowBase + col1));
//          sum += dot(rotIn1, nrcLoadSharedWeights(rowBase + col1));
            sum += dot(rotIn2, nrcLoadSharedWeights(rowBase + col2));
//          sum += dot(rotIn2, nrcLoadSharedWeights(rowBase + col2));
            sum += dot(rotIn3, nrcLoadSharedWeights(rowBase + col3));
//          sum += dot(rotIn3, nrcLoadSharedWeights(rowBase + col3));
            layerOutput[lane] = max(0.0, sum);
//          layerOutput[lane] = max(0.0, sum);
        }
//      }
        return layerOutput;
//      return layerOutput;
    }
//  }

    // This lane's four units of the gradient back-propagated through ROWS rows of weights:
//  // This lane's four units of the gradient back-propagated through ROWS rows of weights:
    // gradientInput[i] = sum_j gradientOutput[j] * W[j][i] (ascending j), masked by the ReLU derivative of the
//  // gradientInput[i] = sum_j gradientOutput[j] * W[j][i] (ascending j), masked by the ReLU derivative of the
    // activation the row consumed. Column quad `quad` of each row is one float4 load.
//  // activation the row consumed. Column quad `quad` of each row is one float4 load.
    [ForceInline]
//  [ForceInline]
    float4 backwardQuad<let ROWS : uint>(uint weightsFloat4Offset, uint quad, float gradientOutput[ROWS], float4 activationQuad) {
//  float4 backwardQuad<let ROWS : uint>(uint weightsFloat4Offset, uint quad, float gradientOutput[ROWS], float4 activationQuad) {
        float4 sums = float4(0.0);
//      float4 sums = float4(0.0);
        [ForceUnroll]
//      [ForceUnroll]
        for (uint row = 0u; row < ROWS; row++) {
//      for (uint row = 0u; row < ROWS; row++) {
            sums += gradientOutput[row] * nrcLoadSharedWeights(weightsFloat4Offset + row * 4u + quad);
//          sums += gradientOutput[row] * nrcLoadSharedWeights(weightsFloat4Offset + row * 4u + quad);
        }
//      }
        return select(activationQuad > float4(0.0), sums, float4(0.0));
//      return select(activationQuad > float4(0.0), sums, float4(0.0));
    }
//  }

    [ForceInline]
//  [ForceInline]
    void stageHiddenGradientQuad(uint layer, uint record, uint quad, float4 gradientQuad) {
//  void stageHiddenGradientQuad(uint layer, uint record, uint quad, float4 gradientQuad) {
        batch_gradients[(layer * RECORDS_PER_CHUNK + record) * 4u + quad] = gradientQuad;
//      batch_gradients[(layer * RECORDS_PER_CHUNK + record) * 4u + quad] = gradientQuad;
    }
//  }

    // Float4 segment of the network a thread owns in the gradient reduction and the Adam step.
//  // Float4 segment of the network a thread owns in the gradient reduction and the Adam step.
    uint mainSegment(uint threadIndex) {
//  uint mainSegment(uint threadIndex) {
        return (threadIndex / 64u) * NRC_HIDDEN_LAYER_FLOAT4_STRIDE + threadIndex % 64u;
//      return (threadIndex / 64u) * NRC_HIDDEN_LAYER_FLOAT4_STRIDE + threadIndex % 64u;
    }
//  }

    uint hiddenBiasSegment(uint biasIndex) {
//  uint hiddenBiasSegment(uint biasIndex) {
        return (biasIndex / 4u) * NRC_HIDDEN_LAYER_FLOAT4_STRIDE + NRC_HIDDEN_BIAS_FLOAT4_OFFSET + biasIndex % 4u;
//      return (biasIndex / 4u) * NRC_HIDDEN_LAYER_FLOAT4_STRIDE + NRC_HIDDEN_BIAS_FLOAT4_OFFSET + biasIndex % 4u;
    }
//  }

    // Gradient of a hidden weight segment summed over a sub-range [recordBegin, recordEnd) of the staged chunk.
//  // Gradient of a hidden weight segment summed over a sub-range [recordBegin, recordEnd) of the staged chunk.
    float4 reduceMainSegmentRange<let RECORD_BEGIN : uint, let RECORD_END : uint>(uint segmentIndex) {
//  float4 reduceMainSegmentRange<let RECORD_BEGIN : uint, let RECORD_END : uint>(uint segmentIndex) {
        uint layer = segmentIndex / 64u;
//      uint layer = segmentIndex / 64u;
        uint row = (segmentIndex % 64u) / 4u;
//      uint row = (segmentIndex % 64u) / 4u;
        uint rowQuad = row >> 2u;
//      uint rowQuad = row >> 2u;
        uint rowLane = row & 3u;
//      uint rowLane = row & 3u;
        uint quad = segmentIndex % 4u;
//      uint quad = segmentIndex % 4u;
        float4 partialGradient = float4(0.0);
//      float4 partialGradient = float4(0.0);
        [ForceUnroll]
//      [ForceUnroll]
        for (uint record = RECORD_BEGIN; record < RECORD_END; record++) {
//      for (uint record = RECORD_BEGIN; record < RECORD_END; record++) {
            float4 gradQuad = batch_gradients[(layer * RECORDS_PER_CHUNK + record) * 4u + rowQuad];
//          float4 gradQuad = batch_gradients[(layer * RECORDS_PER_CHUNK + record) * 4u + rowQuad];
            float rowGradient = (rowLane == 0u) ? gradQuad.x : ((rowLane == 1u) ? gradQuad.y : ((rowLane == 2u) ? gradQuad.z : gradQuad.w));
//          float rowGradient = (rowLane == 0u) ? gradQuad.x : ((rowLane == 1u) ? gradQuad.y : ((rowLane == 2u) ? gradQuad.z : gradQuad.w));
            partialGradient += rowGradient * batch_activations[(layer * RECORDS_PER_CHUNK + record) * 4u + quad];
//          partialGradient += rowGradient * batch_activations[(layer * RECORDS_PER_CHUNK + record) * 4u + quad];
        }
//      }
        return partialGradient;
//      return partialGradient;
    }
//  }

    float4 reduceHiddenBiasSegment(uint biasIndex) {
//  float4 reduceHiddenBiasSegment(uint biasIndex) {
        uint layer = biasIndex / 4u;
//      uint layer = biasIndex / 4u;
        uint quad = biasIndex % 4u;
//      uint quad = biasIndex % 4u;
        float4 partialGradient = float4(0.0);
//      float4 partialGradient = float4(0.0);
        [ForceUnroll]
//      [ForceUnroll]
        for (uint record = 0u; record < RECORDS_PER_CHUNK; record++) {
//      for (uint record = 0u; record < RECORDS_PER_CHUNK; record++) {
            partialGradient += batch_gradients[(layer * RECORDS_PER_CHUNK + record) * 4u + quad];
//          partialGradient += batch_gradients[(layer * RECORDS_PER_CHUNK + record) * 4u + quad];
        }
//      }
        return partialGradient;
//      return partialGradient;
    }
//  }

    float4 reduceOutputWeightSegment(uint outWeightIndex) {
//  float4 reduceOutputWeightSegment(uint outWeightIndex) {
        uint row = outWeightIndex / 4u;
//      uint row = outWeightIndex / 4u;
        uint quad = outWeightIndex % 4u;
//      uint quad = outWeightIndex % 4u;
        float4 partialGradient = float4(0.0);
//      float4 partialGradient = float4(0.0);
        [ForceUnroll]
//      [ForceUnroll]
        for (uint record = 0u; record < RECORDS_PER_CHUNK; record++) {
//      for (uint record = 0u; record < RECORDS_PER_CHUNK; record++) {
            float4 outGrad = batch_gradients[OUTPUT_GRADIENT_OFFSET + record];
//          float4 outGrad = batch_gradients[OUTPUT_GRADIENT_OFFSET + record];
            float rowGradient = (row == 0u) ? outGrad.x : ((row == 1u) ? outGrad.y : outGrad.z);
//          float rowGradient = (row == 0u) ? outGrad.x : ((row == 1u) ? outGrad.y : outGrad.z);
            partialGradient += rowGradient * batch_activations[(4u * RECORDS_PER_CHUNK + record) * 4u + quad];
//          partialGradient += rowGradient * batch_activations[(4u * RECORDS_PER_CHUNK + record) * 4u + quad];
        }
//      }
        return partialGradient;
//      return partialGradient;
    }
//  }

    float4 reduceOutputBiasSegment() {
//  float4 reduceOutputBiasSegment() {
        float4 partialGradient = float4(0.0);
//      float4 partialGradient = float4(0.0);
        [ForceUnroll]
//      [ForceUnroll]
        for (uint record = 0u; record < RECORDS_PER_CHUNK; record++) {
//      for (uint record = 0u; record < RECORDS_PER_CHUNK; record++) {
            partialGradient += batch_gradients[OUTPUT_GRADIENT_OFFSET + record];
//          partialGradient += batch_gradients[OUTPUT_GRADIENT_OFFSET + record];
        }
//      }
        return partialGradient;
//      return partialGradient;
    }
//  }

    // Adam step for one float4 segment of the network; momentum and velocity stay in registers across the
//  // Adam step for one float4 segment of the network; momentum and velocity stay in registers across the
    // mini-batch loop (loaded once before and written back once after) instead of hitting global memory every step.
//  // mini-batch loop (loaded once before and written back once after) instead of hitting global memory every step.
    void applyAdamSegment(uint segment, float4 accumulatedGradient, float biasCorrection1, float biasCorrection2, inout float4 momentum, inout float4 velocity) {
//  void applyAdamSegment(uint segment, float4 accumulatedGradient, float biasCorrection1, float biasCorrection2, inout float4 momentum, inout float4 velocity) {
        float4 segmentWeights = nrcLoadSharedWeights(segment);
//      float4 segmentWeights = nrcLoadSharedWeights(segment);
        float4 averagedGradient = clamp(accumulatedGradient * (1.0 / float(BATCH_SIZE)), float4(-1.0), float4(1.0));
//      float4 averagedGradient = clamp(accumulatedGradient * (1.0 / float(BATCH_SIZE)), float4(-1.0), float4(1.0));
        momentum = momentum * 0.9 + 0.1 * averagedGradient;
//      momentum = momentum * 0.9 + 0.1 * averagedGradient;
        velocity = velocity * 0.99 + 0.01 * averagedGradient * averagedGradient;
//      velocity = velocity * 0.99 + 0.01 * averagedGradient * averagedGradient;
        float learningRate = 0.002;
//      float learningRate = 0.002;
        float4 update = learningRate * (momentum / biasCorrection1) / (sqrt(velocity / biasCorrection2) + 1.0e-8);
//      float4 update = learningRate * (momentum / biasCorrection1) / (sqrt(velocity / biasCorrection2) + 1.0e-8);
        segmentWeights -= update;
//      segmentWeights -= update;
        nrcStoreSharedWeights(segment, segmentWeights);
//      nrcStoreSharedWeights(segment, segmentWeights);
    }
//  }

    [shader("compute")]
//  [shader("compute")]
    [numthreads(1024, 1, 1)]
//  [numthreads(1024, 1, 1)]
    void computeMain(uint3 globalInvocationID : SV_DispatchThreadID, uint localInvocationIndex : SV_GroupIndex) {
//  void computeMain(uint3 globalInvocationID : SV_DispatchThreadID, uint localInvocationIndex : SV_GroupIndex) {
        uint localIndex = localInvocationIndex;
//      uint localIndex = localInvocationIndex;

        if (localIndex == 0u) {
//      if (localIndex == 0u) {
            uint count = min(trainingRecordCounter[0], MAX_TRAINING_RECORDS);
//          uint count = min(trainingRecordCounter[0], MAX_TRAINING_RECORDS);
            shared_max_records = count;
//          shared_max_records = count;
            shared_effective_steps = (count > 0u) ? min(TRAINING_STEPS, (count + BATCH_SIZE - 1u) / BATCH_SIZE) : 0u;
//          shared_effective_steps = (count > 0u) ? min(TRAINING_STEPS, (count + BATCH_SIZE - 1u) / BATCH_SIZE) : 0u;
            // Per-frame coprime bijection over [0, count) so mini-batches are decorrelated across frames
//          // Per-frame coprime bijection over [0, count) so mini-batches are decorrelated across frames
            // instead of walking records in fixed atomic-append order.
//          // instead of walking records in fixed atomic-append order.
            uint frameHash = uTrainingStep * 747796405u + 2891336453u;
//          uint frameHash = uTrainingStep * 747796405u + 2891336453u;
            frameHash = ((frameHash >> ((frameHash >> 28u) + 4u)) ^ frameHash) * 277803737u;
//          frameHash = ((frameHash >> ((frameHash >> 28u) + 4u)) ^ frameHash) * 277803737u;
            frameHash = (frameHash >> 22u) ^ frameHash;
//          frameHash = (frameHash >> 22u) ^ frameHash;
            shared_record_offset = (count > 0u) ? (frameHash % count) : 0u;
//          shared_record_offset = (count > 0u) ? (frameHash % count) : 0u;
            uint stride = 1u;
//          uint stride = 1u;
            if (count > 1u) {
//          if (count > 1u) {
                stride = ((frameHash >> 11u) % (count - 1u)) + 1u;
//              stride = ((frameHash >> 11u) % (count - 1u)) + 1u;
                bool foundCoprime = false;
//              bool foundCoprime = false;
                for (uint attempt = 0u; attempt < 32u; attempt++) {
//              for (uint attempt = 0u; attempt < 32u; attempt++) {
                    uint a = stride;
//                  uint a = stride;
                    uint b = count;
//                  uint b = count;
                    while (b != 0u) {
//                  while (b != 0u) {
                        uint rem = a % b;
//                      uint rem = a % b;
                        a = b;
//                      a = b;
                        b = rem;
//                      b = rem;
                    }
//                  }
                    if (a == 1u) {
//                  if (a == 1u) {
                        foundCoprime = true;
//                      foundCoprime = true;
                        break;
//                      break;
                    }
//                  }
                    stride = (stride + 1u) % count;
//                  stride = (stride + 1u) % count;
                    if (stride == 0u) stride = 1u;
//                  if (stride == 0u) stride = 1u;
                }
//              }
                if (!foundCoprime) stride = 1u;
//              if (!foundCoprime) stride = 1u;
            }
//          }
            shared_record_stride = stride;
//          shared_record_stride = stride;
            shared_base_adam_step = trainingRecordCounter[1];
//          shared_base_adam_step = trainingRecordCounter[1];
            shared_trained_frames = trainingRecordCounter[2];
//          shared_trained_frames = trainingRecordCounter[2];
        }
//      }

        // Load Active training weights into shared memory
//      // Load Active training weights into shared memory
        for (uint segment = localIndex; segment < NRC_NETWORK_FLOAT4_COUNT; segment += THREAD_COUNT) {
//      for (uint segment = localIndex; segment < NRC_NETWORK_FLOAT4_COUNT; segment += THREAD_COUNT) {
            float4 segmentWeights = float4(0.0);
//          float4 segmentWeights = float4(0.0);
            [ForceUnroll]
//          [ForceUnroll]
            for (uint lane = 0u; lane < 4u; lane++) {
//          for (uint lane = 0u; lane < 4u; lane++) {
                if (segment * 4u + lane < NRC_NETWORK_FLOAT_COUNT) {
//              if (segment * 4u + lane < NRC_NETWORK_FLOAT_COUNT) {
                    segmentWeights[lane] = neuralNetworkWeights[segment * 4u + lane];
//                  segmentWeights[lane] = neuralNetworkWeights[segment * 4u + lane];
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

        uint maxRecords = shared_max_records;
//      uint maxRecords = shared_max_records;
        uint effectiveSteps = shared_effective_steps;
//      uint effectiveSteps = shared_effective_steps;
        uint recordOffset = shared_record_offset;
//      uint recordOffset = shared_record_offset;
        uint recordStride = shared_record_stride;
//      uint recordStride = shared_record_stride;
        uint baseAdamStep = shared_base_adam_step;
//      uint baseAdamStep = shared_base_adam_step;
        uint trainedFrames = shared_trained_frames;
//      uint trainedFrames = shared_trained_frames;
        // No records gathered: there is nothing to train on, and the network and its EMA copy stay exactly as they are.
//      // No records gathered: there is nothing to train on, and the network and its EMA copy stay exactly as they are.
        // maxRecords comes from shared memory, so this exit is uniform across the workgroup.
//      // maxRecords comes from shared memory, so this exit is uniform across the workgroup.
        if (maxRecords == 0u) {
//      if (maxRecords == 0u) {
            if (localIndex == 0u) {
//          if (localIndex == 0u) {
                trainingRecordCounter[0] = 0u;
//              trainingRecordCounter[0] = 0u;
            }
//          }
            return;
//          return;
        }
//      }

        // A 1D workgroup fills its subgroups with consecutive invocations, so the four invocations of a record are
//      // A 1D workgroup fills its subgroups with consecutive invocations, so the four invocations of a record are
        // also four consecutive lanes of one subgroup, starting at a multiple of four.
//      // also four consecutive lanes of one subgroup, starting at a multiple of four.
        uint record = localIndex / LANES_PER_RECORD;
//      uint record = localIndex / LANES_PER_RECORD;
        uint quad = localIndex % LANES_PER_RECORD;
//      uint quad = localIndex % LANES_PER_RECORD;
        uint quadFirstLane = WaveGetLaneIndex() & ~(LANES_PER_RECORD - 1u);
//      uint quadFirstLane = WaveGetLaneIndex() & ~(LANES_PER_RECORD - 1u);
        bool ownsMainSegment = localIndex < MAIN_SEGMENT_COUNT;
//      bool ownsMainSegment = localIndex < MAIN_SEGMENT_COUNT;
        bool ownsHiddenBias = localIndex >= HIDDEN_BIAS_THREAD_BASE && localIndex < HIDDEN_BIAS_THREAD_BASE + HIDDEN_BIAS_SEGMENT_COUNT;
//      bool ownsHiddenBias = localIndex >= HIDDEN_BIAS_THREAD_BASE && localIndex < HIDDEN_BIAS_THREAD_BASE + HIDDEN_BIAS_SEGMENT_COUNT;
        bool ownsOutputWeight = localIndex >= OUTPUT_WEIGHT_THREAD_BASE && localIndex < OUTPUT_WEIGHT_THREAD_BASE + OUTPUT_WEIGHT_SEGMENT_COUNT;
//      bool ownsOutputWeight = localIndex >= OUTPUT_WEIGHT_THREAD_BASE && localIndex < OUTPUT_WEIGHT_THREAD_BASE + OUTPUT_WEIGHT_SEGMENT_COUNT;
        bool ownsOutputBias = localIndex == OUTPUT_BIAS_THREAD;
//      bool ownsOutputBias = localIndex == OUTPUT_BIAS_THREAD;
        bool isMainHelper1 = localIndex >= MAIN_HELPER1_THREAD_BASE && localIndex < MAIN_HELPER1_THREAD_BASE + MAIN_SEGMENT_COUNT;
//      bool isMainHelper1 = localIndex >= MAIN_HELPER1_THREAD_BASE && localIndex < MAIN_HELPER1_THREAD_BASE + MAIN_SEGMENT_COUNT;
        bool isMainHelper2 = localIndex >= MAIN_HELPER2_THREAD_BASE && localIndex < MAIN_HELPER2_THREAD_BASE + MAIN_SEGMENT_COUNT;
//      bool isMainHelper2 = localIndex >= MAIN_HELPER2_THREAD_BASE && localIndex < MAIN_HELPER2_THREAD_BASE + MAIN_SEGMENT_COUNT;
        bool ownsAnySegment = ownsMainSegment || ownsHiddenBias || ownsOutputWeight || ownsOutputBias;
//      bool ownsAnySegment = ownsMainSegment || ownsHiddenBias || ownsOutputWeight || ownsOutputBias;
        uint ownedSegment = 0u;
//      uint ownedSegment = 0u;
        if (ownsMainSegment) {
//      if (ownsMainSegment) {
            ownedSegment = mainSegment(localIndex);
//          ownedSegment = mainSegment(localIndex);
        } else if (ownsHiddenBias) {
//      } else if (ownsHiddenBias) {
            ownedSegment = hiddenBiasSegment(localIndex - HIDDEN_BIAS_THREAD_BASE);
//          ownedSegment = hiddenBiasSegment(localIndex - HIDDEN_BIAS_THREAD_BASE);
        } else if (ownsOutputWeight) {
//      } else if (ownsOutputWeight) {
            ownedSegment = NRC_OUTPUT_WEIGHTS_FLOAT4_OFFSET + (localIndex - OUTPUT_WEIGHT_THREAD_BASE);
//          ownedSegment = NRC_OUTPUT_WEIGHTS_FLOAT4_OFFSET + (localIndex - OUTPUT_WEIGHT_THREAD_BASE);
        } else if (ownsOutputBias) {
//      } else if (ownsOutputBias) {
            ownedSegment = NRC_OUTPUT_BIAS_FLOAT4_OFFSET;
//          ownedSegment = NRC_OUTPUT_BIAS_FLOAT4_OFFSET;
        }
//      }

        float4 ownedMomentum = float4(0.0);
//      float4 ownedMomentum = float4(0.0);
        float4 ownedVelocity = float4(0.0);
//      float4 ownedVelocity = float4(0.0);
        if (ownsAnySegment) {
//      if (ownsAnySegment) {
            [ForceUnroll]
//          [ForceUnroll]
            for (uint lane = 0u; lane < 4u; lane++) {
//          for (uint lane = 0u; lane < 4u; lane++) {
                uint parameterIndex = ownedSegment * 4u + lane;
//              uint parameterIndex = ownedSegment * 4u + lane;
                if (parameterIndex < NRC_NETWORK_FLOAT_COUNT) {
//              if (parameterIndex < NRC_NETWORK_FLOAT_COUNT) {
                    ownedMomentum[lane] = neuralNetworkWeights[2278u + parameterIndex];
//                  ownedMomentum[lane] = neuralNetworkWeights[2278u + parameterIndex];
                    ownedVelocity[lane] = neuralNetworkWeights[3417u + parameterIndex];
//                  ownedVelocity[lane] = neuralNetworkWeights[3417u + parameterIndex];
                }
//              }
            }
//          }
        }
//      }

        // Mini-batch SGD (up to 32 steps of batch size 256, capped to 1 epoch when fewer records were gathered)
//      // Mini-batch SGD (up to 32 steps of batch size 256, capped to 1 epoch when fewer records were gathered)
        for (uint step = 0u; step < effectiveSteps; step++) {
//      for (uint step = 0u; step < effectiveSteps; step++) {
            uint linearIdx = step * BATCH_SIZE + record;
//          uint linearIdx = step * BATCH_SIZE + record;
            uint recordIndex = (recordOffset + (linearIdx % maxRecords) * recordStride) % maxRecords;
//          uint recordIndex = (recordOffset + (linearIdx % maxRecords) * recordStride) % maxRecords;

            uint baseOffset = recordIndex * 9u;
//          uint baseOffset = recordIndex * 9u;
            float3 targetRadiance = float3(nrcTrainingRecords[baseOffset + 6u], nrcTrainingRecords[baseOffset + 7u], nrcTrainingRecords[baseOffset + 8u]);
//          float3 targetRadiance = float3(nrcTrainingRecords[baseOffset + 6u], nrcTrainingRecords[baseOffset + 7u], nrcTrainingRecords[baseOffset + 8u]);
            float3 position = float3(nrcTrainingRecords[baseOffset + 0u], nrcTrainingRecords[baseOffset + 1u], nrcTrainingRecords[baseOffset + 2u]);
//          float3 position = float3(nrcTrainingRecords[baseOffset + 0u], nrcTrainingRecords[baseOffset + 1u], nrcTrainingRecords[baseOffset + 2u]);
            float3 normal = float3(nrcTrainingRecords[baseOffset + 3u], nrcTrainingRecords[baseOffset + 4u], nrcTrainingRecords[baseOffset + 5u]);
//          float3 normal = float3(nrcTrainingRecords[baseOffset + 3u], nrcTrainingRecords[baseOffset + 4u], nrcTrainingRecords[baseOffset + 5u]);

            // Reconstruct 16 Input Features (every lane of the quad encodes the whole record; it is cheaper than a shuffle)
//          // Reconstruct 16 Input Features (every lane of the quad encodes the whole record; it is cheaper than a shuffle)
            float layerInput[16];
//          float layerInput[16];
            nrcEncodeInput(position, normal, layerInput);
//          nrcEncodeInput(position, normal, layerInput);
            float4 inputQuad = pickQuad(layerInput, quad);
//          float4 inputQuad = pickQuad(layerInput, quad);

            // Forward Pass: each lane computes its quad of a layer, then the quad trades quads for the next layer's input.
//          // Forward Pass: each lane computes its quad of a layer, then the quad trades quads for the next layer's input.
            float4 hidden1Quad = forwardHiddenQuad(0u, quad, layerInput);
//          float4 hidden1Quad = forwardHiddenQuad(0u, quad, layerInput);
            gatherQuadVector(hidden1Quad, quadFirstLane, layerInput);
//          gatherQuadVector(hidden1Quad, quadFirstLane, layerInput);
            float4 hidden2Quad = forwardHiddenQuad(1u, quad, layerInput);
//          float4 hidden2Quad = forwardHiddenQuad(1u, quad, layerInput);
            gatherQuadVector(hidden2Quad, quadFirstLane, layerInput);
//          gatherQuadVector(hidden2Quad, quadFirstLane, layerInput);
            float4 hidden3Quad = forwardHiddenQuad(2u, quad, layerInput);
//          float4 hidden3Quad = forwardHiddenQuad(2u, quad, layerInput);
            gatherQuadVector(hidden3Quad, quadFirstLane, layerInput);
//          gatherQuadVector(hidden3Quad, quadFirstLane, layerInput);
            float4 hidden4Quad = forwardHiddenQuad(3u, quad, layerInput);
//          float4 hidden4Quad = forwardHiddenQuad(3u, quad, layerInput);
            gatherQuadVector(hidden4Quad, quadFirstLane, layerInput);
//          gatherQuadVector(hidden4Quad, quadFirstLane, layerInput);

            // Output Error Calculation (L2 Loss Gradient), evaluated by every lane of the quad
//          // Output Error Calculation (L2 Loss Gradient), evaluated by every lane of the quad
            float localGradOutput[3];
//          float localGradOutput[3];
            [ForceUnroll]
//          [ForceUnroll]
            for (uint i = 0u; i < 3u; i++) {
//          for (uint i = 0u; i < 3u; i++) {
                float sum = nrcOutputChannel(i, layerInput);
//              float sum = nrcOutputChannel(i, layerInput);
                // Target radiance is already capped to 15.0 in nrc_gather_cs and the averaged batch gradient is clamped
//              // Target radiance is already capped to 15.0 in nrc_gather_cs and the averaged batch gradient is clamped
                // to [-1, 1] before Adam. Keeping this per-sample guard above the target range avoids asymmetric Huber
//              // to [-1, 1] before Adam. Keeping this per-sample guard above the target range avoids asymmetric Huber
                // clipping on high-radiance emitter hits, which otherwise biases the L2 mean strictly downward.
//              // clipping on high-radiance emitter hits, which otherwise biases the L2 mean strictly downward.
                float rawGrad = sum - targetRadiance[int(i)];
//              float rawGrad = sum - targetRadiance[int(i)];
                localGradOutput[i] = (isnan(rawGrad) || isinf(rawGrad)) ? 0.0 : clamp(rawGrad, -20.0, 20.0);
//              localGradOutput[i] = (isnan(rawGrad) || isinf(rawGrad)) ? 0.0 : clamp(rawGrad, -20.0, 20.0);
            }
//          }

            // Backward Pass (Backpropagation with ReLU derivatives), one quad of each gradient per lane
//          // Backward Pass (Backpropagation with ReLU derivatives), one quad of each gradient per lane
            float layerGradient[16];
//          float layerGradient[16];
            float4 gradHidden4Quad = backwardQuad<3u>(NRC_OUTPUT_WEIGHTS_FLOAT4_OFFSET, quad, localGradOutput, hidden4Quad);
//          float4 gradHidden4Quad = backwardQuad<3u>(NRC_OUTPUT_WEIGHTS_FLOAT4_OFFSET, quad, localGradOutput, hidden4Quad);
            gatherQuadVector(gradHidden4Quad, quadFirstLane, layerGradient);
//          gatherQuadVector(gradHidden4Quad, quadFirstLane, layerGradient);
            float4 gradHidden3Quad = backwardQuad<16u>(3u * NRC_HIDDEN_LAYER_FLOAT4_STRIDE, quad, layerGradient, hidden3Quad);
//          float4 gradHidden3Quad = backwardQuad<16u>(3u * NRC_HIDDEN_LAYER_FLOAT4_STRIDE, quad, layerGradient, hidden3Quad);
            gatherQuadVector(gradHidden3Quad, quadFirstLane, layerGradient);
//          gatherQuadVector(gradHidden3Quad, quadFirstLane, layerGradient);
            float4 gradHidden2Quad = backwardQuad<16u>(2u * NRC_HIDDEN_LAYER_FLOAT4_STRIDE, quad, layerGradient, hidden2Quad);
//          float4 gradHidden2Quad = backwardQuad<16u>(2u * NRC_HIDDEN_LAYER_FLOAT4_STRIDE, quad, layerGradient, hidden2Quad);
            gatherQuadVector(gradHidden2Quad, quadFirstLane, layerGradient);
//          gatherQuadVector(gradHidden2Quad, quadFirstLane, layerGradient);
            float4 gradHidden1Quad = backwardQuad<16u>(1u * NRC_HIDDEN_LAYER_FLOAT4_STRIDE, quad, layerGradient, hidden1Quad);
//          float4 gradHidden1Quad = backwardQuad<16u>(1u * NRC_HIDDEN_LAYER_FLOAT4_STRIDE, quad, layerGradient, hidden1Quad);

            // Collaborative Gradient Accumulation via Shared Memory: the batch is staged RECORDS_PER_CHUNK records at
//          // Collaborative Gradient Accumulation via Shared Memory: the batch is staged RECORDS_PER_CHUNK records at
            // a time (each lane writing its own quads), and each owning thread adds the chunk's partial sum in turn.
//          // a time (each lane writing its own quads), and each owning thread adds the chunk's partial sum in turn.
            float4 accumulatedGradient = float4(0.0);
//          float4 accumulatedGradient = float4(0.0);

            for (uint chunk = 0u; chunk < CHUNK_COUNT; chunk++) {
//          for (uint chunk = 0u; chunk < CHUNK_COUNT; chunk++) {
                if (record / RECORDS_PER_CHUNK == chunk) {
//              if (record / RECORDS_PER_CHUNK == chunk) {
                    uint chunkRecord = record % RECORDS_PER_CHUNK;
//                  uint chunkRecord = record % RECORDS_PER_CHUNK;
                    batch_activations[(0u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = inputQuad;
//                  batch_activations[(0u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = inputQuad;
                    batch_activations[(1u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = hidden1Quad;
//                  batch_activations[(1u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = hidden1Quad;
                    batch_activations[(2u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = hidden2Quad;
//                  batch_activations[(2u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = hidden2Quad;
                    batch_activations[(3u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = hidden3Quad;
//                  batch_activations[(3u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = hidden3Quad;
                    batch_activations[(4u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = hidden4Quad;
//                  batch_activations[(4u * RECORDS_PER_CHUNK + chunkRecord) * 4u + quad] = hidden4Quad;
                    stageHiddenGradientQuad(0u, chunkRecord, quad, gradHidden1Quad);
//                  stageHiddenGradientQuad(0u, chunkRecord, quad, gradHidden1Quad);
                    stageHiddenGradientQuad(1u, chunkRecord, quad, gradHidden2Quad);
//                  stageHiddenGradientQuad(1u, chunkRecord, quad, gradHidden2Quad);
                    stageHiddenGradientQuad(2u, chunkRecord, quad, gradHidden3Quad);
//                  stageHiddenGradientQuad(2u, chunkRecord, quad, gradHidden3Quad);
                    stageHiddenGradientQuad(3u, chunkRecord, quad, gradHidden4Quad);
//                  stageHiddenGradientQuad(3u, chunkRecord, quad, gradHidden4Quad);
                    if (quad == 0u) {
//                  if (quad == 0u) {
                        batch_gradients[OUTPUT_GRADIENT_OFFSET + chunkRecord] = float4(localGradOutput[0], localGradOutput[1], localGradOutput[2], 0.0);
//                      batch_gradients[OUTPUT_GRADIENT_OFFSET + chunkRecord] = float4(localGradOutput[0], localGradOutput[1], localGradOutput[2], 0.0);
                    }
//                  }
                }
//              }
                GroupMemoryBarrierWithGroupSync();
//              GroupMemoryBarrierWithGroupSync();

                if (ownsMainSegment) {
//              if (ownsMainSegment) {
                    accumulatedGradient += reduceMainSegmentRange<0u, 6u>(localIndex);
//                  accumulatedGradient += reduceMainSegmentRange<0u, 6u>(localIndex);
                } else if (isMainHelper1) {
//              } else if (isMainHelper1) {
                    accumulatedGradient += reduceMainSegmentRange<6u, 11u>(localIndex - MAIN_HELPER1_THREAD_BASE);
//                  accumulatedGradient += reduceMainSegmentRange<6u, 11u>(localIndex - MAIN_HELPER1_THREAD_BASE);
                } else if (isMainHelper2) {
//              } else if (isMainHelper2) {
                    accumulatedGradient += reduceMainSegmentRange<11u, 16u>(localIndex - MAIN_HELPER2_THREAD_BASE);
//                  accumulatedGradient += reduceMainSegmentRange<11u, 16u>(localIndex - MAIN_HELPER2_THREAD_BASE);
                } else if (ownsHiddenBias) {
//              } else if (ownsHiddenBias) {
                    accumulatedGradient += reduceHiddenBiasSegment(localIndex - HIDDEN_BIAS_THREAD_BASE);
//                  accumulatedGradient += reduceHiddenBiasSegment(localIndex - HIDDEN_BIAS_THREAD_BASE);
                } else if (ownsOutputWeight) {
//              } else if (ownsOutputWeight) {
                    accumulatedGradient += reduceOutputWeightSegment(localIndex - OUTPUT_WEIGHT_THREAD_BASE);
//                  accumulatedGradient += reduceOutputWeightSegment(localIndex - OUTPUT_WEIGHT_THREAD_BASE);
                } else if (ownsOutputBias) {
//              } else if (ownsOutputBias) {
                    accumulatedGradient += reduceOutputBiasSegment();
//                  accumulatedGradient += reduceOutputBiasSegment();
                }
//              }
                GroupMemoryBarrierWithGroupSync();
//              GroupMemoryBarrierWithGroupSync();
            }
//          }

            // Combine the 3-way partial hidden weight sums into warps 0..7 reusing the now-idle staging arrays.
//          // Combine the 3-way partial hidden weight sums into warps 0..7 reusing the now-idle staging arrays.
            if (isMainHelper1) {
//          if (isMainHelper1) {
                batch_activations[localIndex - MAIN_HELPER1_THREAD_BASE] = accumulatedGradient;
//              batch_activations[localIndex - MAIN_HELPER1_THREAD_BASE] = accumulatedGradient;
            } else if (isMainHelper2) {
//          } else if (isMainHelper2) {
                batch_gradients[localIndex - MAIN_HELPER2_THREAD_BASE] = accumulatedGradient;
//              batch_gradients[localIndex - MAIN_HELPER2_THREAD_BASE] = accumulatedGradient;
            }
//          }
            GroupMemoryBarrierWithGroupSync();
//          GroupMemoryBarrierWithGroupSync();
            if (ownsMainSegment) {
//          if (ownsMainSegment) {
                accumulatedGradient += batch_activations[localIndex] + batch_gradients[localIndex];
//              accumulatedGradient += batch_activations[localIndex] + batch_gradients[localIndex];
            }
//          }

            // Apply Adam Optimizer step for all aggregated parameters
//          // Apply Adam Optimizer step for all aggregated parameters
            // Track actual cumulative GPU Adam steps so adaptive step counts and empty frames stay synchronized with m/v.
//          // Track actual cumulative GPU Adam steps so adaptive step counts and empty frames stay synchronized with m/v.
            float globalTrainingStep = min(float(baseAdamStep + step) + 1.0, 50000.0);
//          float globalTrainingStep = min(float(baseAdamStep + step) + 1.0, 50000.0);
            float biasCorrection1 = 1.0 - pow(0.9, globalTrainingStep);
//          float biasCorrection1 = 1.0 - pow(0.9, globalTrainingStep);
            float biasCorrection2 = 1.0 - pow(0.99, globalTrainingStep);
//          float biasCorrection2 = 1.0 - pow(0.99, globalTrainingStep);
            if (ownsAnySegment) {
//          if (ownsAnySegment) {
                applyAdamSegment(ownedSegment, accumulatedGradient, biasCorrection1, biasCorrection2, ownedMomentum, ownedVelocity);
//              applyAdamSegment(ownedSegment, accumulatedGradient, biasCorrection1, biasCorrection2, ownedMomentum, ownedVelocity);
            }
//          }
            GroupMemoryBarrierWithGroupSync();
//          GroupMemoryBarrierWithGroupSync();
        }
//      }

        // Write back register-resident Adam optimizer state once per frame.
//      // Write back register-resident Adam optimizer state once per frame.
        if (ownsAnySegment) {
//      if (ownsAnySegment) {
            [ForceUnroll]
//          [ForceUnroll]
            for (uint lane = 0u; lane < 4u; lane++) {
//          for (uint lane = 0u; lane < 4u; lane++) {
                uint parameterIndex = ownedSegment * 4u + lane;
//              uint parameterIndex = ownedSegment * 4u + lane;
                if (parameterIndex < NRC_NETWORK_FLOAT_COUNT) {
//              if (parameterIndex < NRC_NETWORK_FLOAT_COUNT) {
                    neuralNetworkWeights[2278u + parameterIndex] = ownedMomentum[lane];
//                  neuralNetworkWeights[2278u + parameterIndex] = ownedMomentum[lane];
                    neuralNetworkWeights[3417u + parameterIndex] = ownedVelocity[lane];
//                  neuralNetworkWeights[3417u + parameterIndex] = ownedVelocity[lane];
                }
//              }
            }
//          }
        }
//      }

        // Store trained active weights and update Exponential Moving Average (EMA) weights.
//      // Store trained active weights and update Exponential Moving Average (EMA) weights.
        // Warmup-adaptive blend (1/(trainedFrames+1) floored at 0.05) avoids lag after reset and stays warm across empty frames.
//      // Warmup-adaptive blend (1/(trainedFrames+1) floored at 0.05) avoids lag after reset and stays warm across empty frames.
        float emaBlend = max(0.05, 1.0 / float(trainedFrames + 1u));
//      float emaBlend = max(0.05, 1.0 / float(trainedFrames + 1u));
        float emaDecay = 1.0 - emaBlend;
//      float emaDecay = 1.0 - emaBlend;
        for (uint segment = localIndex; segment < NRC_NETWORK_FLOAT4_COUNT; segment += THREAD_COUNT) {
//      for (uint segment = localIndex; segment < NRC_NETWORK_FLOAT4_COUNT; segment += THREAD_COUNT) {
            float4 segmentWeights = nrcLoadSharedWeights(segment);
//          float4 segmentWeights = nrcLoadSharedWeights(segment);
            [ForceUnroll]
//          [ForceUnroll]
            for (uint lane = 0u; lane < 4u; lane++) {
//          for (uint lane = 0u; lane < 4u; lane++) {
                uint parameterIndex = segment * 4u + lane;
//              uint parameterIndex = segment * 4u + lane;
                if (parameterIndex < NRC_NETWORK_FLOAT_COUNT) {
//              if (parameterIndex < NRC_NETWORK_FLOAT_COUNT) {
                    neuralNetworkWeights[parameterIndex] = segmentWeights[lane];
//                  neuralNetworkWeights[parameterIndex] = segmentWeights[lane];
                    neuralNetworkWeights[NRC_EMA_WEIGHTS_OFFSET + parameterIndex] = emaDecay * neuralNetworkWeights[NRC_EMA_WEIGHTS_OFFSET + parameterIndex] + emaBlend * segmentWeights[lane];
//                  neuralNetworkWeights[NRC_EMA_WEIGHTS_OFFSET + parameterIndex] = emaDecay * neuralNetworkWeights[NRC_EMA_WEIGHTS_OFFSET + parameterIndex] + emaBlend * segmentWeights[lane];
                }
//              }
            }
//          }
        }
//      }

        if (localIndex == 0u) {
//      if (localIndex == 0u) {
            trainingRecordCounter[0] = 0u;
//          trainingRecordCounter[0] = 0u;
            trainingRecordCounter[1] = min(baseAdamStep + effectiveSteps, 50000u);
//          trainingRecordCounter[1] = min(baseAdamStep + effectiveSteps, 50000u);
            trainingRecordCounter[2] = min(trainedFrames + 1u, 100000u);
//          trainingRecordCounter[2] = min(trainedFrames + 1u, 100000u);
        }
//      }
    }
//  }
