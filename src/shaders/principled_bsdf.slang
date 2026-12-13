    // ============================================================================
//  // ============================================================================
    // Shared Principled BSDF evaluation.
//  // Shared Principled BSDF evaluation.
    //
//  //
    // Extracted verbatim out of hybrid_shading_cs.slang so that nrc_gather_cs.slang trains the Neural
//  // Extracted verbatim out of hybrid_shading_cs.slang so that nrc_gather_cs.slang trains the Neural
    // Radiance Cache against exactly the BSDF the shading pass later evaluates the cache with. Keeping
//  // Radiance Cache against exactly the BSDF the shading pass later evaluates the cache with. Keeping
    // one copy is the point: a divergent diffuse lobe here would make the network regress a target the
//  // one copy is the point: a divergent diffuse lobe here would make the network regress a target the
    // renderer never asks for, and the error would be invisible in both files on their own.
//  // renderer never asks for, and the error would be invisible in both files on their own.
    //
//  //
    // Owns the BSDF tuning constants, so both passes shade (and train) with identical values.
//  // Owns the BSDF tuning constants, so both passes shade (and train) with identical values.
    // ============================================================================
//  // ============================================================================
    module principled_bsdf;
//  module principled_bsdf;

    import math_constants;
//  import math_constants;

    // Dielectric reflectance at normal incidence, and the numeric guards of the BSDF / PDF divisions.
//  // Dielectric reflectance at normal incidence, and the numeric guards of the BSDF / PDF divisions.
    public static const float F0_DEFAULT = 0.04;
//  public static const float F0_DEFAULT = 0.04;
    public static const float EPSILON_MATH = 0.0001;
//  public static const float EPSILON_MATH = 0.0001;
    public static const float EPSILON_DOT = 0.001;
//  public static const float EPSILON_DOT = 0.001;
    // Roughness floor scatterPrincipled (hybrid_shading_cs.slang) and resolveSurfaceMaterial (nrc_gather_cs.slang) clamp sampled roughness to.
//  // Roughness floor scatterPrincipled (hybrid_shading_cs.slang) and resolveSurfaceMaterial (nrc_gather_cs.slang) clamp sampled roughness to.
    public static const float MIN_ROUGHNESS = 0.04;
//  public static const float MIN_ROUGHNESS = 0.04;

    public float3 schlickFresnel(float cosineIncidentAngle, float3 reflectanceAtNormalIncidence) {
//  public float3 schlickFresnel(float cosineIncidentAngle, float3 reflectanceAtNormalIncidence) {
        float oneMinusCosine = 1.0 - cosineIncidentAngle;
//      float oneMinusCosine = 1.0 - cosineIncidentAngle;
        float oneMinusCosinePow2 = oneMinusCosine * oneMinusCosine;
//      float oneMinusCosinePow2 = oneMinusCosine * oneMinusCosine;
        float oneMinusCosinePow4 = oneMinusCosinePow2 * oneMinusCosinePow2;
//      float oneMinusCosinePow4 = oneMinusCosinePow2 * oneMinusCosinePow2;
        float oneMinusCosinePow5 = oneMinusCosinePow4 * oneMinusCosine;
//      float oneMinusCosinePow5 = oneMinusCosinePow4 * oneMinusCosine;
        return reflectanceAtNormalIncidence + (1.0 - reflectanceAtNormalIncidence) * oneMinusCosinePow5;
//      return reflectanceAtNormalIncidence + (1.0 - reflectanceAtNormalIncidence) * oneMinusCosinePow5;
    }
//  }

    // Dielectric Schlick Fresnel for both entering (exitingIor <= 1.0) and exiting (exitingIor > 1.0)
//  // Dielectric Schlick Fresnel for both entering (exitingIor <= 1.0) and exiting (exitingIor > 1.0)
    // interfaces. When exiting a denser medium, evaluating Schlick at the transmitted cosine makes
//  // interfaces. When exiting a denser medium, evaluating Schlick at the transmitted cosine makes
    // reflectance rise smoothly to 1.0 at the critical angle and stay 1.0 across total internal reflection.
//  // reflectance rise smoothly to 1.0 at the critical angle and stay 1.0 across total internal reflection.
    public float3 evalDielectricFresnel(float cosineIncidentAngle, float3 reflectanceAtNormalIncidence, float exitingIor) {
//  public float3 evalDielectricFresnel(float cosineIncidentAngle, float3 reflectanceAtNormalIncidence, float exitingIor) {
        if (exitingIor > 1.0) {
//      if (exitingIor > 1.0) {
            float sinTransmittedSquared = max(0.0, 1.0 - cosineIncidentAngle * cosineIncidentAngle) * (exitingIor * exitingIor);
//          float sinTransmittedSquared = max(0.0, 1.0 - cosineIncidentAngle * cosineIncidentAngle) * (exitingIor * exitingIor);
            if (sinTransmittedSquared >= 1.0) {
//          if (sinTransmittedSquared >= 1.0) {
                return float3(1.0);
//              return float3(1.0);
            }
//          }
            return schlickFresnel(sqrt(1.0 - sinTransmittedSquared), reflectanceAtNormalIncidence);
//          return schlickFresnel(sqrt(1.0 - sinTransmittedSquared), reflectanceAtNormalIncidence);
        }
//      }
        return schlickFresnel(cosineIncidentAngle, reflectanceAtNormalIncidence);
//      return schlickFresnel(cosineIncidentAngle, reflectanceAtNormalIncidence);
    }
//  }

    public float3 evalDisneyDiffuse(float3 surfaceNormal, float3 viewDirection, float3 lightDirection, float3 albedo, float roughness) {
//  public float3 evalDisneyDiffuse(float3 surfaceNormal, float3 viewDirection, float3 lightDirection, float3 albedo, float roughness) {
        float3 halfVectorUnnormalized = viewDirection + lightDirection;
//      float3 halfVectorUnnormalized = viewDirection + lightDirection;
        float3 halfVector;
//      float3 halfVector;
        if (dot(halfVectorUnnormalized, halfVectorUnnormalized) > EPSILON_MATH) {
//      if (dot(halfVectorUnnormalized, halfVectorUnnormalized) > EPSILON_MATH) {
            halfVector = normalize(halfVectorUnnormalized);
//          halfVector = normalize(halfVectorUnnormalized);
        } else {
//      } else {
            halfVector = surfaceNormal;
//          halfVector = surfaceNormal;
        }
//      }
        float normalDotLight = max(dot(surfaceNormal, lightDirection), 0.0);
//      float normalDotLight = max(dot(surfaceNormal, lightDirection), 0.0);
        float normalDotView = max(dot(surfaceNormal, viewDirection), 0.0);
//      float normalDotView = max(dot(surfaceNormal, viewDirection), 0.0);
        float lightDotHalf = max(dot(lightDirection, halfVector), 0.0);
//      float lightDotHalf = max(dot(lightDirection, halfVector), 0.0);

        // Schlick weight for grazing angles
//      // Schlick weight for grazing angles
        float fresnelDiffuse90 = 0.5 + 2.0 * roughness * lightDotHalf * lightDotHalf;
//      float fresnelDiffuse90 = 0.5 + 2.0 * roughness * lightDotHalf * lightDotHalf;

        float oneMinusNormalDotLight = 1.0 - normalDotLight;
//      float oneMinusNormalDotLight = 1.0 - normalDotLight;
        float oneMinusNormalDotLightPow2 = oneMinusNormalDotLight * oneMinusNormalDotLight;
//      float oneMinusNormalDotLightPow2 = oneMinusNormalDotLight * oneMinusNormalDotLight;
        float oneMinusNormalDotLightPow5 = oneMinusNormalDotLightPow2 * oneMinusNormalDotLightPow2 * oneMinusNormalDotLight;
//      float oneMinusNormalDotLightPow5 = oneMinusNormalDotLightPow2 * oneMinusNormalDotLightPow2 * oneMinusNormalDotLight;
        float lightScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNormalDotLightPow5;
//      float lightScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNormalDotLightPow5;

        float oneMinusNormalDotView = 1.0 - normalDotView;
//      float oneMinusNormalDotView = 1.0 - normalDotView;
        float oneMinusNormalDotViewPow2 = oneMinusNormalDotView * oneMinusNormalDotView;
//      float oneMinusNormalDotViewPow2 = oneMinusNormalDotView * oneMinusNormalDotView;
        float oneMinusNormalDotViewPow5 = oneMinusNormalDotViewPow2 * oneMinusNormalDotViewPow2 * oneMinusNormalDotView;
//      float oneMinusNormalDotViewPow5 = oneMinusNormalDotViewPow2 * oneMinusNormalDotViewPow2 * oneMinusNormalDotView;
        float viewScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNormalDotViewPow5;
//      float viewScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNormalDotViewPow5;

        return (albedo / PI) * lightScatterFactor * viewScatterFactor;
//      return (albedo / PI) * lightScatterFactor * viewScatterFactor;
    }
//  }

    public float3 evalOrenNayarDiffuse(float3 surfaceNormal, float3 viewDirection, float3 lightDirection, float3 albedo, float roughness) {
//  public float3 evalOrenNayarDiffuse(float3 surfaceNormal, float3 viewDirection, float3 lightDirection, float3 albedo, float roughness) {
        float normalDotLight = max(dot(surfaceNormal, lightDirection), 0.0);
//      float normalDotLight = max(dot(surfaceNormal, lightDirection), 0.0);
        float normalDotView = max(dot(surfaceNormal, viewDirection), 0.0);
//      float normalDotView = max(dot(surfaceNormal, viewDirection), 0.0);

        float lightDotView = dot(lightDirection, viewDirection);
//      float lightDotView = dot(lightDirection, viewDirection);
        float geometricNumerator = lightDotView - normalDotLight * normalDotView;
//      float geometricNumerator = lightDotView - normalDotLight * normalDotView;
        float geometricDenominator = lerp(1.0, max(normalDotLight, normalDotView), step(0.0, geometricNumerator));
//      float geometricDenominator = lerp(1.0, max(normalDotLight, normalDotView), step(0.0, geometricNumerator));

        float sigmaSquared = roughness * roughness;
//      float sigmaSquared = roughness * roughness;
        float orenNayarTermA = 1.0 - 0.5 * (sigmaSquared / (sigmaSquared + 0.33));
//      float orenNayarTermA = 1.0 - 0.5 * (sigmaSquared / (sigmaSquared + 0.33));
        float orenNayarTermB = 0.45 * (sigmaSquared / (sigmaSquared + 0.09));
//      float orenNayarTermB = 0.45 * (sigmaSquared / (sigmaSquared + 0.09));

        return (albedo / PI) * (orenNayarTermA + orenNayarTermB * (geometricNumerator / (geometricDenominator + EPSILON_MATH)));
//      return (albedo / PI) * (orenNayarTermA + orenNayarTermB * (geometricNumerator / (geometricDenominator + EPSILON_MATH)));
    }
//  }

    public float3 evalLambertDiffuse(float3 albedo) {
//  public float3 evalLambertDiffuse(float3 albedo) {
        return albedo / PI;
//      return albedo / PI;
    }
//  }

    public float3 evalPrincipledBSDFAndPDF(float3 incomingDirection, float3 outgoingDirection, float3 normal, float3 albedo, float roughness, float metallic, float transmission, out float outPdf, float exitingIor = 0.0) {
//  public float3 evalPrincipledBSDFAndPDF(float3 incomingDirection, float3 outgoingDirection, float3 normal, float3 albedo, float roughness, float metallic, float transmission, out float outPdf, float exitingIor = 0.0) {
        outPdf = 0.0;
//      outPdf = 0.0;
        roughness = max(roughness, MIN_ROUGHNESS);
//      roughness = max(roughness, MIN_ROUGHNESS);
        float3 surfaceNormal = normal;
//      float3 surfaceNormal = normal;
        float3 viewDirection = -incomingDirection;
//      float3 viewDirection = -incomingDirection;
        float3 lightDirection = outgoingDirection;
//      float3 lightDirection = outgoingDirection;

        float normalDotLight = max(dot(surfaceNormal, lightDirection), 0.0);
//      float normalDotLight = max(dot(surfaceNormal, lightDirection), 0.0);
        float normalDotView = max(dot(surfaceNormal, viewDirection), 0.0);
//      float normalDotView = max(dot(surfaceNormal, viewDirection), 0.0);

        if (normalDotLight <= 0.0 || normalDotView <= 0.0) return float3(0.0);
//      if (normalDotLight <= 0.0 || normalDotView <= 0.0) return float3(0.0);

        float3 halfVectorUnnormalized = viewDirection + lightDirection;
//      float3 halfVectorUnnormalized = viewDirection + lightDirection;
        float halfLenSq = dot(halfVectorUnnormalized, halfVectorUnnormalized);
//      float halfLenSq = dot(halfVectorUnnormalized, halfVectorUnnormalized);
        bool hasValidHalfVector = halfLenSq > 1.0e-12;
//      bool hasValidHalfVector = halfLenSq > 1.0e-12;
        float3 halfVector = hasValidHalfVector ? (halfVectorUnnormalized * rsqrt(halfLenSq)) : surfaceNormal;
//      float3 halfVector = hasValidHalfVector ? (halfVectorUnnormalized * rsqrt(halfLenSq)) : surfaceNormal;

        float3 reflectanceAtNormalIncidence = lerp(float3(F0_DEFAULT), albedo, metallic);
//      float3 reflectanceAtNormalIncidence = lerp(float3(F0_DEFAULT), albedo, metallic);
        // BSDF energy split uses Fresnel at the half-vector angle
//      // BSDF energy split uses Fresnel at the half-vector angle
        float halfDotView = hasValidHalfVector ? max(dot(halfVector, viewDirection), 0.0) : 0.0;
//      float halfDotView = hasValidHalfVector ? max(dot(halfVector, viewDirection), 0.0) : 0.0;
        float3 fresnelReflectance = evalDielectricFresnel(halfDotView, reflectanceAtNormalIncidence, exitingIor);
//      float3 fresnelReflectance = evalDielectricFresnel(halfDotView, reflectanceAtNormalIncidence, exitingIor);

        // Diffuse (inlined Disney diffuse reuses halfDotView, normalDotLight, normalDotView and pow5(1 - N.V))
//      // Diffuse (inlined Disney diffuse reuses halfDotView, normalDotLight, normalDotView and pow5(1 - N.V))
        float3 specularWeight = fresnelReflectance;
//      float3 specularWeight = fresnelReflectance;
        float3 diffuseWeight = (float3(1.0) - specularWeight) * (1.0 - metallic);
//      float3 diffuseWeight = (float3(1.0) - specularWeight) * (1.0 - metallic);

        float fresnelDiffuse90 = 0.5 + 2.0 * roughness * halfDotView * halfDotView;
//      float fresnelDiffuse90 = 0.5 + 2.0 * roughness * halfDotView * halfDotView;
        float oneMinusNormalDotLight = 1.0 - normalDotLight;
//      float oneMinusNormalDotLight = 1.0 - normalDotLight;
        float oneMinusNormalDotLightPow2 = oneMinusNormalDotLight * oneMinusNormalDotLight;
//      float oneMinusNormalDotLightPow2 = oneMinusNormalDotLight * oneMinusNormalDotLight;
        float oneMinusNormalDotLightPow5 = oneMinusNormalDotLightPow2 * oneMinusNormalDotLightPow2 * oneMinusNormalDotLight;
//      float oneMinusNormalDotLightPow5 = oneMinusNormalDotLightPow2 * oneMinusNormalDotLightPow2 * oneMinusNormalDotLight;
        float lightScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNormalDotLightPow5;
//      float lightScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNormalDotLightPow5;

        float oneMinusNormalDotView = 1.0 - normalDotView;
//      float oneMinusNormalDotView = 1.0 - normalDotView;
        float oneMinusNormalDotViewPow2 = oneMinusNormalDotView * oneMinusNormalDotView;
//      float oneMinusNormalDotViewPow2 = oneMinusNormalDotView * oneMinusNormalDotView;
        float oneMinusNormalDotViewPow5 = oneMinusNormalDotViewPow2 * oneMinusNormalDotViewPow2 * oneMinusNormalDotView;
//      float oneMinusNormalDotViewPow5 = oneMinusNormalDotViewPow2 * oneMinusNormalDotViewPow2 * oneMinusNormalDotView;
        float viewScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNormalDotViewPow5;
//      float viewScatterFactor = 1.0 + (fresnelDiffuse90 - 1.0) * oneMinusNormalDotViewPow5;

        float3 diffuseContribution = diffuseWeight * (albedo * (1.0 / PI)) * lightScatterFactor * viewScatterFactor * (1.0 - transmission);
//      float3 diffuseContribution = diffuseWeight * (albedo * (1.0 / PI)) * lightScatterFactor * viewScatterFactor * (1.0 - transmission);

        // Specular (GGX distribution D is shared between the BSDF value and the specular PDF)
//      // Specular (GGX distribution D is shared between the BSDF value and the specular PDF)
        float ggxAlpha = roughness * roughness;
//      float ggxAlpha = roughness * roughness;
        float ggxAlphaSquared = ggxAlpha * ggxAlpha;
//      float ggxAlphaSquared = ggxAlpha * ggxAlpha;
        float normalDotHalf = hasValidHalfVector ? max(dot(surfaceNormal, halfVector), 0.0) : 0.0;
//      float normalDotHalf = hasValidHalfVector ? max(dot(surfaceNormal, halfVector), 0.0) : 0.0;
        // Cancellation-free GGX denominator: (1 - ndh^2) + ndh^2 * alpha^2 stays >= alpha^2 near ndh == 1.0
//      // Cancellation-free GGX denominator: (1 - ndh^2) + ndh^2 * alpha^2 stays >= alpha^2 near ndh == 1.0
        float ndhSquared = normalDotHalf * normalDotHalf;
//      float ndhSquared = normalDotHalf * normalDotHalf;
        float distributionDenominator = max(1.0 - ndhSquared, 0.0) + ndhSquared * ggxAlphaSquared;
//      float distributionDenominator = max(1.0 - ndhSquared, 0.0) + ndhSquared * ggxAlphaSquared;
        float normalDistribution = hasValidHalfVector ? (ggxAlphaSquared / (PI * distributionDenominator * distributionDenominator)) : 0.0;
//      float normalDistribution = hasValidHalfVector ? (ggxAlphaSquared / (PI * distributionDenominator * distributionDenominator)) : 0.0;

        float smithGeometryK = ggxAlpha * 0.5;
//      float smithGeometryK = ggxAlpha * 0.5;
        // Optimize G term calculation by factoring out normalDotView and normalDotLight
//      // Optimize G term calculation by factoring out normalDotView and normalDotLight
        float geometryViewTerm = normalDotView * (1.0 - smithGeometryK) + smithGeometryK;
//      float geometryViewTerm = normalDotView * (1.0 - smithGeometryK) + smithGeometryK;
        float geometryLightTerm = normalDotLight * (1.0 - smithGeometryK) + smithGeometryK;
//      float geometryLightTerm = normalDotLight * (1.0 - smithGeometryK) + smithGeometryK;

        float3 specularContribution = (normalDistribution * fresnelReflectance) / (4.0 * geometryViewTerm * geometryLightTerm + EPSILON_MATH);
//      float3 specularContribution = (normalDistribution * fresnelReflectance) / (4.0 * geometryViewTerm * geometryLightTerm + EPSILON_MATH);

        // PDF: the lobe-selection probability uses Fresnel at the view angle (reusing oneMinusNormalDotViewPow5)
//      // PDF: the lobe-selection probability uses Fresnel at the view angle (reusing oneMinusNormalDotViewPow5)
        float diffusePdf = normalDotLight * (1.0 / PI);
//      float diffusePdf = normalDotLight * (1.0 / PI);
        float specularPdf = (normalDistribution * normalDotHalf) / (4.0 * halfDotView + EPSILON_DOT);
//      float specularPdf = (normalDistribution * normalDotHalf) / (4.0 * halfDotView + EPSILON_DOT);
        float3 lobeSelectionFresnel = (exitingIor > 1.0)
//      float3 lobeSelectionFresnel = (exitingIor > 1.0)
            ? evalDielectricFresnel(normalDotView, reflectanceAtNormalIncidence, exitingIor)
//          ? evalDielectricFresnel(normalDotView, reflectanceAtNormalIncidence, exitingIor)
            : (reflectanceAtNormalIncidence + (1.0 - reflectanceAtNormalIncidence) * oneMinusNormalDotViewPow5);
//          : (reflectanceAtNormalIncidence + (1.0 - reflectanceAtNormalIncidence) * oneMinusNormalDotViewPow5);
        float averageFresnel = (lobeSelectionFresnel.r + lobeSelectionFresnel.g + lobeSelectionFresnel.b) * (1.0 / 3.0);
//      float averageFresnel = (lobeSelectionFresnel.r + lobeSelectionFresnel.g + lobeSelectionFresnel.b) * (1.0 / 3.0);
        float specularSelectionProbability = max(lerp(averageFresnel, 1.0, metallic), 0.15);
//      float specularSelectionProbability = max(lerp(averageFresnel, 1.0, metallic), 0.15);
        if (exitingIor > 1.0 && metallic < 1.0) {
//      if (exitingIor > 1.0 && metallic < 1.0) {
            specularSelectionProbability = min(specularSelectionProbability, 0.95);
//          specularSelectionProbability = min(specularSelectionProbability, 0.95);
        }
//      }
        outPdf = lerp(diffusePdf * (1.0 - transmission), specularPdf, specularSelectionProbability);
//      outPdf = lerp(diffusePdf * (1.0 - transmission), specularPdf, specularSelectionProbability);

        return diffuseContribution + specularContribution;
//      return diffuseContribution + specularContribution;
    }
//  }
