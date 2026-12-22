<div align="center"><h1>HybridRasterPathTracer</h1></div>
<!--
<div align="center"><h1>HybridRasterPathTracer</h1></div>
-->

<div align="center"><p>An experimental real-time hybrid renderer leveraging a traditional rasterization pipeline for primary visibility alongside a Monte Carlo path-tracing compute pipeline for global illumination and advanced shading.</p></div>
<!--
<div align="center"><p>An experimental real-time hybrid renderer leveraging a traditional rasterization pipeline for primary visibility alongside a Monte Carlo path-tracing compute pipeline for global illumination and advanced shading.</p></div>
-->

<div align="center">

[![Demo Video](https://img.youtube.com/vi/lNo-WZ8jKRc/maxresdefault.jpg)](https://www.youtube.com/watch?v=lNo-WZ8jKRc)

[![Demo Video](https://img.youtube.com/vi/hwP4Qbc7ths/maxresdefault.jpg)](https://www.youtube.com/watch?v=hwP4Qbc7ths)

[![Demo Video](https://img.youtube.com/vi/NZQR-cDmdLo/maxresdefault.jpg)](https://www.youtube.com/watch?v=NZQR-cDmdLo)

[![Demo Video](https://img.youtube.com/vi/ZeWaznWu4kk/maxresdefault.jpg)](https://www.youtube.com/watch?v=ZeWaznWu4kk)

[![Demo Video](https://img.youtube.com/vi/Hsf3Nuc_vFw/maxresdefault.jpg)](https://www.youtube.com/watch?v=Hsf3Nuc_vFw)

[![Demo Video](https://img.youtube.com/vi/KTGqz3egw4k/maxresdefault.jpg)](https://www.youtube.com/watch?v=KTGqz3egw4k)

</div>
<!--
<div align="center">

[![Demo Video](https://img.youtube.com/vi/lNo-WZ8jKRc/maxresdefault.jpg)](https://www.youtube.com/watch?v=lNo-WZ8jKRc)

[![Demo Video](https://img.youtube.com/vi/hwP4Qbc7ths/maxresdefault.jpg)](https://www.youtube.com/watch?v=hwP4Qbc7ths)

[![Demo Video](https://img.youtube.com/vi/NZQR-cDmdLo/maxresdefault.jpg)](https://www.youtube.com/watch?v=NZQR-cDmdLo)

[![Demo Video](https://img.youtube.com/vi/ZeWaznWu4kk/maxresdefault.jpg)](https://www.youtube.com/watch?v=ZeWaznWu4kk)

[![Demo Video](https://img.youtube.com/vi/Hsf3Nuc_vFw/maxresdefault.jpg)](https://www.youtube.com/watch?v=Hsf3Nuc_vFw)

[![Demo Video](https://img.youtube.com/vi/KTGqz3egw4k/maxresdefault.jpg)](https://www.youtube.com/watch?v=KTGqz3egw4k)

</div>
-->

<div align="center"><h2>Architecture & Pipeline</h2></div>
<!--
<div align="center"><h2>Architecture & Pipeline</h2></div>
-->

<div align="center">
  <p>The renderer implements a 6-stage hybrid graphics pipeline powered by <b>wgpu</b> (WebGPU), with every shader written in <b>Slang</b> and compiled to WGSL at start-up. In computer graphics, rendering 3D scenes generally falls into two primary paradigms: <b>Rasterization</b> and <b>Ray Tracing</b>. A hybrid approach seeks to unify the strengths of both methodologies.</p>
  <p><b>Rasterization</b> is exceptionally fast, though its lighting and shading models rely on fundamental approximations. While advanced techniques—such as Disney's BRDF/BSDF models and texture sampling—enable rasterization to achieve Physically Based Rendering (PBR), reflections, refractions, and transmission, it cannot inherently compute Global Illumination (GI). Achieving GI in a purely rasterized pipeline necessitates precomputed lighting methods (e.g., Lightmaps, Light Probes, Irradiance Volumes, Voxel Cone Tracing, Radiosity) or screen-space approximations like Screen Space Global Illumination (SSGI).</p>
  <p><b>Ray Tracing</b>, conversely, models the physical behavior of light more accurately. By simulating the trajectory of light rays, ray tracing naturally achieves GI alongside numerous physically accurate optical effects. Advancing beyond basic ray tracing introduces <b>Spectral Rendering</b>, an even more precise simulation of light physics. This project synthesizes the performance of rasterization for primary visibility with the physical accuracy of ray tracing for illumination.</p>
</div>
<!--
<div align="center">
  <p>The renderer implements a 6-stage hybrid graphics pipeline powered by <b>wgpu</b> (WebGPU), with every shader written in <b>Slang</b> and compiled to WGSL at start-up. In computer graphics, rendering 3D scenes generally falls into two primary paradigms: <b>Rasterization</b> and <b>Ray Tracing</b>. A hybrid approach seeks to unify the strengths of both methodologies.</p>
  <p><b>Rasterization</b> is exceptionally fast, though its lighting and shading models rely on fundamental approximations. While advanced techniques—such as Disney's BRDF/BSDF models and texture sampling—enable rasterization to achieve Physically Based Rendering (PBR), reflections, refractions, and transmission, it cannot inherently compute Global Illumination (GI). Achieving GI in a purely rasterized pipeline necessitates precomputed lighting methods (e.g., Lightmaps, Light Probes, Irradiance Volumes, Voxel Cone Tracing, Radiosity) or screen-space approximations like Screen Space Global Illumination (SSGI).</p>
  <p><b>Ray Tracing</b>, conversely, models the physical behavior of light more accurately. By simulating the trajectory of light rays, ray tracing naturally achieves GI alongside numerous physically accurate optical effects. Advancing beyond basic ray tracing introduces <b>Spectral Rendering</b>, an even more precise simulation of light physics. This project synthesizes the performance of rasterization for primary visibility with the physical accuracy of ray tracing for illumination.</p>
</div>
-->

<div align="center">
  <ul>
    <li><b>1. Geometry Pass (Rasterization):</b> Rather than calculating primary ray intersections—a computationally expensive process—standard rasterization is employed to efficiently render the scene into a <b>G-Buffer</b> (Geometry Buffer). This G-Buffer functions as a multi-layered render target, storing precise surface attributes such as Global Position, Normal vectors, Albedo (base color), and Tangents, instead of final pixel colors.</li>
    <li><b>2. Neural Radiance Cache Training (Compute):</b> A small neural network is trained online, every frame, to predict the light leaving any surface point. A gather pass traces a batch of training paths through the scene, and a training pass fits the network to them with the Adam optimizer, entirely on the GPU.</li>
    <li><b>3. ReSTIR Direct Lighting Pass (Compute):</b> For every pixel, <b>ReSTIR DI</b> picks a good light sample by combining fresh candidates with one sample reused from the previous frame and three reused from neighboring pixels, weighted with Multiple Importance Sampling (MIS) to keep the result unbiased.</li>
    <li><b>4. Shading Pass (Compute Shader Ray Tracing):</b> Leveraging the surface data preserved in the G-Buffer, <b>Monte Carlo Ray Tracing</b> is utilized to compute scene illumination. Rays are traced through the environment using a Shader Storage Buffer Object (SSBO)-backed Bounding Volume Hierarchy (BVH). The first hit takes its direct light from ReSTIR, and suitable later bounces can end early by reading the Neural Radiance Cache. While the camera remains stationary, the renderer accumulates sequential jittered frames, which resolves soft shadows, reflections, and global illumination and also anti-aliases the image.</li>
    <li><b>5. Post-Processing Pass:</b> To emulate real-world optical characteristics, several effects are applied in order. <b>Gran Turismo Tonemapping</b>, with a physically based camera exposure, compresses the High Dynamic Range (HDR) lighting into a standard display color space. <b>Fast Approximate Anti-Aliasing (FXAA)</b> then smooths remaining jagged edges, <b>Chromatic Aberration</b> simulates lens color fringing, and a <b>Vignette</b> darkens the corners.</li>
    <li><b>6. Composite Pass:</b> The finalized, post-processed frame is subsequently presented to the display.</li>
  </ul>
</div>
<!--
<div align="center">
  <ul>
    <li><b>1. Geometry Pass (Rasterization):</b> Rather than calculating primary ray intersections—a computationally expensive process—standard rasterization is employed to efficiently render the scene into a <b>G-Buffer</b> (Geometry Buffer). This G-Buffer functions as a multi-layered render target, storing precise surface attributes such as Global Position, Normal vectors, Albedo (base color), and Tangents, instead of final pixel colors.</li>
    <li><b>2. Neural Radiance Cache Training (Compute):</b> A small neural network is trained online, every frame, to predict the light leaving any surface point. A gather pass traces a batch of training paths through the scene, and a training pass fits the network to them with the Adam optimizer, entirely on the GPU.</li>
    <li><b>3. ReSTIR Direct Lighting Pass (Compute):</b> For every pixel, <b>ReSTIR DI</b> picks a good light sample by combining fresh candidates with one sample reused from the previous frame and three reused from neighboring pixels, weighted with Multiple Importance Sampling (MIS) to keep the result unbiased.</li>
    <li><b>4. Shading Pass (Compute Shader Ray Tracing):</b> Leveraging the surface data preserved in the G-Buffer, <b>Monte Carlo Ray Tracing</b> is utilized to compute scene illumination. Rays are traced through the environment using a Shader Storage Buffer Object (SSBO)-backed Bounding Volume Hierarchy (BVH). The first hit takes its direct light from ReSTIR, and suitable later bounces can end early by reading the Neural Radiance Cache. While the camera remains stationary, the renderer accumulates sequential jittered frames, which resolves soft shadows, reflections, and global illumination and also anti-aliases the image.</li>
    <li><b>5. Post-Processing Pass:</b> To emulate real-world optical characteristics, several effects are applied in order. <b>Gran Turismo Tonemapping</b>, with a physically based camera exposure, compresses the High Dynamic Range (HDR) lighting into a standard display color space. <b>Fast Approximate Anti-Aliasing (FXAA)</b> then smooths remaining jagged edges, <b>Chromatic Aberration</b> simulates lens color fringing, and a <b>Vignette</b> darkens the corners.</li>
    <li><b>6. Composite Pass:</b> The finalized, post-processed frame is subsequently presented to the display.</li>
  </ul>
</div>
-->

<div align="center"><h2>Features & Technical Details</h2></div>
<!--
<div align="center"><h2>Features & Technical Details</h2></div>
-->

<div align="center">
  <ul>
    <li><b>Advanced PBR Shading:</b> The renderer implements a <b>Principled BSDF</b> material model (inspired by Disney's shading research) to accurately simulate light-matter interactions. This Physically Based Rendering (PBR) approach ensures that materials react realistically to lighting based on intuitive parameters such as Roughness, Metallic, Transmission (for dielectrics like glass), and Emissivity.</li>
    <li><b>Lighting System:</b> Scenes are illuminated using a combination of analytic <b>Point Lights</b> and image-based <b>HDRI Environment Maps</b>. To optimize performance, the engine employs <i>Importance Sampling</i>. By calculating Probability Density and Cumulative Distribution Functions (PDF/CDF), the renderer prioritizes ray allocation toward dominant light sources, significantly reducing variance and computation time.</li>
    <li><b>ReSTIR DI &amp; Neural Radiance Cache:</b> Two techniques cut noise at low sample counts, and both can be toggled at runtime. <b>ReSTIR DI</b> reuses light samples across frames and pixels for direct lighting. The <b>Neural Radiance Cache (NRC)</b> is a compact network (four hidden layers of 16 neurons) that learns the scene's lighting while it runs and stands in for the rest of a light path. NRC trades some accuracy for less noise, so turn it off for reference-quality path tracing.</li>
    <li><b>Volumetric Rendering:</b> Two kinds of participating media are supported. A <b>volumetric sky cloud layer</b> is ray marched through a spherical shell of Perlin-Worley cumulus (in the style of Guerrilla's Nubis), lit with an energy-conserving integration, a dual-lobe Henyey-Greenstein phase function and multiple-scattering octaves; directly visible sky is marched live at full resolution, while every secondary bounce and the Neural Radiance Cache read a baked equirectangular copy. <b>In-scene fog and cloud volumes</b> are path traced as true scattering events: free-flight distances are sampled with delta tracking, shadow rays estimate transmittance with ratio tracking, and each scattering vertex performs next event estimation weighted against phase sampling with MIS, so volumes cast soft shadows and receive full global illumination. Both share a tileable 3D noise volume generated once on the GPU.</li>
    <li><b>Acceleration Structure (Binned SAH BVH):</b> As evaluating ray intersections against every triangle is computationally prohibitive for real-time applications, the scene is organized into a <b>Bounding Volume Hierarchy (BVH)</b>. It is built on the CPU with the <b>binned Surface Area Heuristic (SAH)</b>, which picks the splits that minimize the expected cost of tracing a ray. The GPU then traverses the tree to skip most ray-triangle intersection tests.</li>
    <li><b>Scene & Geometry Processing:</b> The engine leverages <code>PyAssimp</code> for parsing standard 3D asset formats (e.g., FBX, OBJ). The ingestion pipeline automatically transforms meshes into world-space, computes missing Tangent vectors (essential for detailed normal mapping), and packs the geometry into an interleaved, <code>std430</code>-aligned Shader Storage Buffer Object (SSBO) for optimal GPU memory access.</li>
    <li><b>AI-Powered High-Quality Denoising:</b> The real-time view has no denoising filter: noise is reduced by ReSTIR, the Neural Radiance Cache, and frame accumulation. For a clean still image, users can invoke <b>Intel Open Image Denoise (OIDN)</b> on demand. This integration feeds the noisy HDR image—supplemented with Albedo and Normal feature buffers—into a machine learning model and shows the result in a separate window.</li>
    <li><b>Hardware Optimizations:</b> On Windows systems equipped with hybrid graphics architectures (e.g., NVIDIA Optimus), Python applications frequently default to the integrated GPU. To circumvent this, the engine explicitly interfaces with the <code>nvapi64.dll</code> driver, heuristically prompting the operating system to allocate the high-performance discrete NVIDIA GPU.</li>
  </ul>
</div>
<!--
<div align="center">
  <ul>
    <li><b>Advanced PBR Shading:</b> The renderer implements a <b>Principled BSDF</b> material model (inspired by Disney's shading research) to accurately simulate light-matter interactions. This Physically Based Rendering (PBR) approach ensures that materials react realistically to lighting based on intuitive parameters such as Roughness, Metallic, Transmission (for dielectrics like glass), and Emissivity.</li>
    <li><b>Lighting System:</b> Scenes are illuminated using a combination of analytic <b>Point Lights</b> and image-based <b>HDRI Environment Maps</b>. To optimize performance, the engine employs <i>Importance Sampling</i>. By calculating Probability Density and Cumulative Distribution Functions (PDF/CDF), the renderer prioritizes ray allocation toward dominant light sources, significantly reducing variance and computation time.</li>
    <li><b>ReSTIR DI &amp; Neural Radiance Cache:</b> Two techniques cut noise at low sample counts, and both can be toggled at runtime. <b>ReSTIR DI</b> reuses light samples across frames and pixels for direct lighting. The <b>Neural Radiance Cache (NRC)</b> is a compact network (four hidden layers of 16 neurons) that learns the scene's lighting while it runs and stands in for the rest of a light path. NRC trades some accuracy for less noise, so turn it off for reference-quality path tracing.</li>
    <li><b>Volumetric Rendering:</b> Two kinds of participating media are supported. A <b>volumetric sky cloud layer</b> is ray marched through a spherical shell of Perlin-Worley cumulus (in the style of Guerrilla's Nubis), lit with an energy-conserving integration, a dual-lobe Henyey-Greenstein phase function and multiple-scattering octaves; directly visible sky is marched live at full resolution, while every secondary bounce and the Neural Radiance Cache read a baked equirectangular copy. <b>In-scene fog and cloud volumes</b> are path traced as true scattering events: free-flight distances are sampled with delta tracking, shadow rays estimate transmittance with ratio tracking, and each scattering vertex performs next event estimation weighted against phase sampling with MIS, so volumes cast soft shadows and receive full global illumination. Both share a tileable 3D noise volume generated once on the GPU.</li>
    <li><b>Acceleration Structure (Binned SAH BVH):</b> As evaluating ray intersections against every triangle is computationally prohibitive for real-time applications, the scene is organized into a <b>Bounding Volume Hierarchy (BVH)</b>. It is built on the CPU with the <b>binned Surface Area Heuristic (SAH)</b>, which picks the splits that minimize the expected cost of tracing a ray. The GPU then traverses the tree to skip most ray-triangle intersection tests.</li>
    <li><b>Scene & Geometry Processing:</b> The engine leverages <code>PyAssimp</code> for parsing standard 3D asset formats (e.g., FBX, OBJ). The ingestion pipeline automatically transforms meshes into world-space, computes missing Tangent vectors (essential for detailed normal mapping), and packs the geometry into an interleaved, <code>std430</code>-aligned Shader Storage Buffer Object (SSBO) for optimal GPU memory access.</li>
    <li><b>AI-Powered High-Quality Denoising:</b> The real-time view has no denoising filter: noise is reduced by ReSTIR, the Neural Radiance Cache, and frame accumulation. For a clean still image, users can invoke <b>Intel Open Image Denoise (OIDN)</b> on demand. This integration feeds the noisy HDR image—supplemented with Albedo and Normal feature buffers—into a machine learning model and shows the result in a separate window.</li>
    <li><b>Hardware Optimizations:</b> On Windows systems equipped with hybrid graphics architectures (e.g., NVIDIA Optimus), Python applications frequently default to the integrated GPU. To circumvent this, the engine explicitly interfaces with the <code>nvapi64.dll</code> driver, heuristically prompting the operating system to allocate the high-performance discrete NVIDIA GPU.</li>
  </ul>
</div>
-->

<div align="center"><h2>Controls</h2></div>
<!--
<div align="center"><h2>Controls</h2></div>
-->

<div align="center">
  <ul>
    <li><b>W, A, S, D, Q, E:</b> Move Camera</li>
    <li><b>Arrow Keys:</b> Rotate Camera</li>
    <li><b>0:</b> Path Tracing Mode (Default)</li>
    <li><b>1-4:</b> G-Buffer Debug Modes (Albedo, Normal, Position, Tangent)</li>
    <li><b>I:</b> Denoise current frame with Intel OIDN</li>
    <li><b>Tab:</b> Switch to the next scene (Office, Cornell Box, Showcase)</li>
    <li><b>N:</b> Toggle the Neural Radiance Cache (NRC)</li>
    <li><b>R:</b> Toggle ReSTIR direct lighting</li>
    <li><b>C:</b> Toggle the volumetric sky cloud layer</li>
    <li><b>M:</b> Toggle in-scene participating media (fog / cloud volumes)</li>
    <li><b>F11:</b> Toggle fullscreen</li>
    <li><b>Esc:</b> Quit</li>
  </ul>
</div>
<!--
<div align="center">
  <ul>
    <li><b>W, A, S, D, Q, E:</b> Move Camera</li>
    <li><b>Arrow Keys:</b> Rotate Camera</li>
    <li><b>0:</b> Path Tracing Mode (Default)</li>
    <li><b>1-4:</b> G-Buffer Debug Modes (Albedo, Normal, Position, Tangent)</li>
    <li><b>I:</b> Denoise current frame with Intel OIDN</li>
    <li><b>Tab:</b> Switch to the next scene (Office, Cornell Box, Showcase)</li>
    <li><b>N:</b> Toggle the Neural Radiance Cache (NRC)</li>
    <li><b>R:</b> Toggle ReSTIR direct lighting</li>
    <li><b>C:</b> Toggle the volumetric sky cloud layer</li>
    <li><b>M:</b> Toggle in-scene participating media (fog / cloud volumes)</li>
    <li><b>F11:</b> Toggle fullscreen</li>
    <li><b>Esc:</b> Quit</li>
  </ul>
</div>
-->

<div align="center"><h2>Requirements</h2></div>
<!--
<div align="center"><h2>Requirements</h2></div>
-->

<div align="center">
  <ul>
    <li>Python 3.10+</li>
    <li>wgpu, rendercanvas, glfw, NumPy, Pyrr, OpenCV, PyOIDN, PyAssimp</li>
    <li>Slang compiler (<code>slangc</code>), expected at <code>D:\slangexe\bin\slangc.exe</code> or set via the <code>SLANGC</code> environment variable</li>
  </ul>
</div>
<!--
<div align="center">
  <ul>
    <li>Python 3.10+</li>
    <li>wgpu, rendercanvas, glfw, NumPy, Pyrr, OpenCV, PyOIDN, PyAssimp</li>
    <li>Slang compiler (<code>slangc</code>), expected at <code>D:\slangexe\bin\slangc.exe</code> or set via the <code>SLANGC</code> environment variable</li>
  </ul>
</div>
-->