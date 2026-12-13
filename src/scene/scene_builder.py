import wgpu # type: ignore[import-untyped]
import wgpu
import numpy as np
import numpy as np
import numpy.typing as npt
import numpy.typing as npt
import pyrr as rr # type: ignore[import-untyped]
import pyrr as rr
import pyassimp   # type: ignore[import-untyped]
import pyassimp
from src.scene import bvh
from src.scene import bvh
from src.core.common_types import vec2f32, vec3f32, vec4f32, Material
from src.core.common_types import vec2f32, vec3f32, vec4f32, Material
from src.renderer.shader_compiler import RenderProgram
from src.renderer.shader_compiler import RenderProgram

class SceneBuilder:
    # The SceneBuilder is the central coordinator for preparing geometry for the Hybrid Renderer.
#   # The SceneBuilder is the central coordinator for preparing geometry for the Hybrid Renderer.
    # It has two main outputs:
#   # It has two main outputs:
    # 1. Rasterization Resources: A unified VBO containing the global interleaved vertex buffer.
#   # 1. Rasterization Resources: A unified VBO containing the global interleaved vertex buffer.
    # 2. Ray Tracing Resources: The same VBO bound as an SSBO, plus BVH and Material data.
#   # 2. Ray Tracing Resources: The same VBO bound as an SSBO, plus BVH and Material data.
    def __init__(self, device: wgpu.GPUDevice, program_geometry: RenderProgram, materials: list[Material] | None = None) -> None:
#   def __init__(self, device: wgpu.GPUDevice, program_geometry: RenderProgram, materials: list[Material] | None = None) -> None:
        self.device: wgpu.GPUDevice = device
#       self.device: wgpu.GPUDevice = device
        self.program_geometry: RenderProgram = program_geometry
#       self.program_geometry: RenderProgram = program_geometry
        self.materials: list[Material] = materials if materials is not None else []
#       self.materials: list[Material] = materials if materials is not None else []
        self.cube_instance_data: list[npt.NDArray[np.float32]] = []
#       self.cube_instance_data: list[npt.NDArray[np.float32]] = []
        self.plane_instance_data: list[npt.NDArray[np.float32]] = []
#       self.plane_instance_data: list[npt.NDArray[np.float32]] = []
        # Scene geometry is stored as CHUNKS: each list entry is a whole-mesh/instance array of
#       # Scene geometry is stored as CHUNKS: each list entry is a whole-mesh/instance array of
        # (K, 3, 3) triangles (or (K, 3, 2) UVs / (K,) material indices) instead of one tiny array
#       # (K, 3, 3) triangles (or (K, 3, 2) UVs / (K,) material indices) instead of one tiny array
        # per triangle. This removes hundreds of thousands of small numpy objects (huge Python
#       # per triangle. This removes hundreds of thousands of small numpy objects (huge Python
        # memory overhead) and lets build() concatenate and pack everything fully vectorized.
#       # memory overhead) and lets build() concatenate and pack everything fully vectorized.
        self.scene_triangles: list[npt.NDArray[np.float32]] = []
#       self.scene_triangles: list[npt.NDArray[np.float32]] = []
        self.scene_uvs: list[npt.NDArray[np.float32]] = []
#       self.scene_uvs: list[npt.NDArray[np.float32]] = []
        self.scene_material_indices: list[npt.NDArray[np.int32]] = []
#       self.scene_material_indices: list[npt.NDArray[np.int32]] = []
        self.scene_normals: list[npt.NDArray[np.float32]] = []
#       self.scene_normals: list[npt.NDArray[np.float32]] = []
        self.scene_tangents: list[npt.NDArray[np.float32]] = []
#       self.scene_tangents: list[npt.NDArray[np.float32]] = []

    def calculate_triangle_tangent(self, v0: vec3f32, v1: vec3f32, v2: vec3f32, uv0: vec2f32, uv1: vec2f32, uv2: vec2f32) -> vec3f32:
#   def calculate_triangle_tangent(self, v0: vec3f32, v1: vec3f32, v2: vec3f32, uv0: vec2f32, uv1: vec2f32, uv2: vec2f32) -> vec3f32:
        # We need to find a vector 'T' (Tangent) such that T aligns with the U-axis of the texture map.
#       # We need to find a vector 'T' (Tangent) such that T aligns with the U-axis of the texture map.
        # This allows us to construct a TBN matrix (Tangent-Bitangent-Normal) per pixel for Normal Mapping.
#       # This allows us to construct a TBN matrix (Tangent-Bitangent-Normal) per pixel for Normal Mapping.

        # Calculate the edges of the triangle in position space (E1, E2)
#       # Calculate the edges of the triangle in position space (E1, E2)
        edge1 = np.array(v1) - np.array(v0)
#       edge1 = np.array(v1) - np.array(v0)
        edge2 = np.array(v2) - np.array(v0)
#       edge2 = np.array(v2) - np.array(v0)

        # Calculate the edges of the triangle in texture space (deltaUV1, deltaUV2)
#       # Calculate the edges of the triangle in texture space (deltaUV1, deltaUV2)
        deltaUV1 = np.array(uv1) - np.array(uv0)
#       deltaUV1 = np.array(uv1) - np.array(uv0)
        deltaUV2 = np.array(uv2) - np.array(uv0)
#       deltaUV2 = np.array(uv2) - np.array(uv0)

        # Calculate the fractional part of the equation (inverse determinant of the UV matrix)
#       # Calculate the fractional part of the equation (inverse determinant of the UV matrix)
        # This factor accounts for the area distortion between texture space and object space.
#       # This factor accounts for the area distortion between texture space and object space.
        # f = 1.0 / (du1 * dv2 - du2 * dv1)
#       # f = 1.0 / (du1 * dv2 - du2 * dv1)
        det = deltaUV1[0] * deltaUV2[1] - deltaUV2[0] * deltaUV1[1]
#       det = deltaUV1[0] * deltaUV2[1] - deltaUV2[0] * deltaUV1[1]
        f = 1.0 / det if abs(det) > 1e-6 else 0.0
#       f = 1.0 / det if abs(det) > 1e-6 else 0.0

        # Solve for the tangent vector (T)
#       # Solve for the tangent vector (T)
        # T = f * (dv2 * E1 - dv1 * E2)
#       # T = f * (dv2 * E1 - dv1 * E2)
        tangent = np.array([
#       tangent = np.array([
            f * (deltaUV2[1] * edge1[0] - deltaUV1[1] * edge2[0]),
#           f * (deltaUV2[1] * edge1[0] - deltaUV1[1] * edge2[0]),
            f * (deltaUV2[1] * edge1[1] - deltaUV1[1] * edge2[1]),
#           f * (deltaUV2[1] * edge1[1] - deltaUV1[1] * edge2[1]),
            f * (deltaUV2[1] * edge1[2] - deltaUV1[1] * edge2[2])
#           f * (deltaUV2[1] * edge1[2] - deltaUV1[1] * edge2[2])
        ], dtype=np.float32)
#       ], dtype=np.float32)

        norm = np.linalg.norm(tangent)
#       norm = np.linalg.norm(tangent)
        if norm > 1e-6:
#       if norm > 1e-6:
            tangent = tangent / norm
#           tangent = tangent / norm
        else:
#       else:
            tangent = np.array([1.0, 0.0, 0.0], dtype=np.float32)
#           tangent = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return (tangent[0], tangent[1], tangent[2])
#       return (tangent[0], tangent[1], tangent[2])

    def _rotation_matrix(self, rotation: vec3f32) -> rr.Matrix44:
#   def _rotation_matrix(self, rotation: vec3f32) -> rr.Matrix44:
        # pyrr.Matrix44.from_eulers takes (pitch=X, roll=Z, yaw=Y), while callers pass Euler angles as (rx, ry, rz).
#       # pyrr.Matrix44.from_eulers takes (pitch=X, roll=Z, yaw=Y), while callers pass Euler angles as (rx, ry, rz).
        return rr.Matrix44.from_eulers((rotation[0], rotation[2], rotation[1]))
#       return rr.Matrix44.from_eulers((rotation[0], rotation[2], rotation[1]))

    def add_cube(self, position: vec3f32, rotation: vec3f32, scale: vec3f32, material_index: int) -> None:
#   def add_cube(self, position: vec3f32, rotation: vec3f32, scale: vec3f32, material_index: int) -> None:
        if material_index < 0 or material_index >= len(self.materials):
#       if material_index < 0 or material_index >= len(self.materials):
            raise IndexError(f"Material index {material_index} out of range (0..{len(self.materials) - 1})")
#           raise IndexError(f"Material index {material_index} out of range (0..{len(self.materials) - 1})")
        matrix_translation: rr.Matrix44 = rr.Matrix44.from_translation(position)
#       matrix_translation: rr.Matrix44 = rr.Matrix44.from_translation(position)
        matrix_rotation: rr.Matrix44 = self._rotation_matrix(rotation)
#       matrix_rotation: rr.Matrix44 = self._rotation_matrix(rotation)
        matrix_scale: rr.Matrix44 = rr.Matrix44.from_scale(scale)
#       matrix_scale: rr.Matrix44 = rr.Matrix44.from_scale(scale)
        matrix: npt.NDArray[np.float32] = (matrix_translation * matrix_rotation * matrix_scale).astype(dtype=np.float32)
#       matrix: npt.NDArray[np.float32] = (matrix_translation * matrix_rotation * matrix_scale).astype(dtype=np.float32)
        albedo: vec3f32 = self.materials[material_index]["albedo"]
#       albedo: vec3f32 = self.materials[material_index]["albedo"]
        if len(albedo) == 4: albedo = albedo[:3]
#       if len(albedo) == 4: albedo = albedo[:3]
        data: npt.NDArray[np.float32] = np.concatenate([matrix.flatten(), albedo, [float(material_index)]]).astype(dtype=np.float32)
#       data: npt.NDArray[np.float32] = np.concatenate([matrix.flatten(), albedo, [float(material_index)]]).astype(dtype=np.float32)
        self.cube_instance_data.append(data)
#       self.cube_instance_data.append(data)

    def add_plane(self, position: vec3f32, rotation: vec3f32, scale: vec3f32, material_index: int) -> None:
#   def add_plane(self, position: vec3f32, rotation: vec3f32, scale: vec3f32, material_index: int) -> None:
        if material_index < 0 or material_index >= len(self.materials):
#       if material_index < 0 or material_index >= len(self.materials):
            raise IndexError(f"Material index {material_index} out of range (0..{len(self.materials) - 1})")
#           raise IndexError(f"Material index {material_index} out of range (0..{len(self.materials) - 1})")
        matrix_translation: rr.Matrix44 = rr.Matrix44.from_translation(position)
#       matrix_translation: rr.Matrix44 = rr.Matrix44.from_translation(position)
        matrix_rotation: rr.Matrix44 = self._rotation_matrix(rotation)
#       matrix_rotation: rr.Matrix44 = self._rotation_matrix(rotation)
        matrix_scale: rr.Matrix44 = rr.Matrix44.from_scale(scale)
#       matrix_scale: rr.Matrix44 = rr.Matrix44.from_scale(scale)
        matrix: npt.NDArray[np.float32] = (matrix_translation * matrix_rotation * matrix_scale).astype(dtype=np.float32)
#       matrix: npt.NDArray[np.float32] = (matrix_translation * matrix_rotation * matrix_scale).astype(dtype=np.float32)
        albedo: vec3f32 = self.materials[material_index]["albedo"]
#       albedo: vec3f32 = self.materials[material_index]["albedo"]
        if len(albedo) == 4: albedo = albedo[:3]
#       if len(albedo) == 4: albedo = albedo[:3]
        data: npt.NDArray[np.float32] = np.concatenate([matrix.flatten(), albedo, [float(material_index)]]).astype(dtype=np.float32)
#       data: npt.NDArray[np.float32] = np.concatenate([matrix.flatten(), albedo, [float(material_index)]]).astype(dtype=np.float32)
        self.plane_instance_data.append(data)
#       self.plane_instance_data.append(data)

    def load_model(self, path: str, position: vec3f32, rotation: vec3f32, scale: vec3f32, material_indices: list[int] | int) -> None:
#   def load_model(self, path: str, position: vec3f32, rotation: vec3f32, scale: vec3f32, material_indices: list[int] | int) -> None:
        if isinstance(material_indices, list) and len(material_indices) == 0:
#       if isinstance(material_indices, list) and len(material_indices) == 0:
            raise ValueError(f"material_indices must not be empty when loading model: {path}")
#           raise ValueError(f"material_indices must not be empty when loading model: {path}")
        # Construct the Model Matrix (T * R * S) to transform vertices from local to world space
#       # Construct the Model Matrix (T * R * S) to transform vertices from local to world space
        matrix_translation: rr.Matrix44 = rr.Matrix44.from_translation(position)
#       matrix_translation: rr.Matrix44 = rr.Matrix44.from_translation(position)
        matrix_rotation: rr.Matrix44 = self._rotation_matrix(rotation)
#       matrix_rotation: rr.Matrix44 = self._rotation_matrix(rotation)
        matrix_scale: rr.Matrix44 = rr.Matrix44.from_scale(scale)
#       matrix_scale: rr.Matrix44 = rr.Matrix44.from_scale(scale)
        model_matrix: npt.NDArray[np.float32] = (matrix_translation * matrix_rotation * matrix_scale).astype(dtype=np.float32)
#       model_matrix: npt.NDArray[np.float32] = (matrix_translation * matrix_rotation * matrix_scale).astype(dtype=np.float32)

        # Calculate Normal Matrix to correctly transform normals (handles non-uniform scaling)
#       # Calculate Normal Matrix to correctly transform normals (handles non-uniform scaling)
        # If we scale a sphere by (1, 0.5, 1), normals pointing "up" would flatten if multiplied by the Model Matrix directly.
#       # If we scale a sphere by (1, 0.5, 1), normals pointing "up" would flatten if multiplied by the Model Matrix directly.
        # The Normal Matrix is the Transpose of the Inverse of the upper 3x3 model matrix
#       # The Normal Matrix is the Transpose of the Inverse of the upper 3x3 model matrix
        # This restores their perpendicularity to the surface ("Covariant" vs "Contravariant" vector transformation).
#       # This restores their perpendicularity to the surface ("Covariant" vs "Contravariant" vector transformation).
        m33 = model_matrix[:3, :3]
#       m33 = model_matrix[:3, :3]
        try:
#       try:
            m33_inv = np.linalg.inv(m33)
#           m33_inv = np.linalg.inv(m33)
            normal_matrix = m33_inv.T
#           normal_matrix = m33_inv.T
        except np.linalg.LinAlgError:
#       except np.linalg.LinAlgError:
            normal_matrix = np.eye(3, dtype=np.float32)
#           normal_matrix = np.eye(3, dtype=np.float32)

        try:
#       try:
            # Load the model using Assimp with extensive post-processing for optimization and standardization
#           # Load the model using Assimp with extensive post-processing for optimization and standardization
            # - aiProcess_Triangulate: Ensure all geometry is triangles (no quads/polys).
#           # - aiProcess_Triangulate: Ensure all geometry is triangles (no quads/polys).
            # - aiProcess_CalcTangentSpace: specific method to generate tangents for normal mapping.
#           # - aiProcess_CalcTangentSpace: specific method to generate tangents for normal mapping.
            # - aiProcess_GenSmoothNormals: generate vertex normals if missing.
#           # - aiProcess_GenSmoothNormals: generate vertex normals if missing.
            # - aiProcess_PreTransformVertices: bake the scene graph hierarchy into the vertices (simplifies rendering).
#           # - aiProcess_PreTransformVertices: bake the scene graph hierarchy into the vertices (simplifies rendering).
            #   This creates a static World Space mesh, which is essential for our simplified LBVH builder (no TLAS/BLAS yet).
#           #   This creates a static World Space mesh, which is essential for our simplified LBVH builder (no TLAS/BLAS yet).
            # Avoid aiProcess_FixInfacingNormals (flips thin open glass panes inside-out so G-buffer back-face culling drops them)
#           # Avoid aiProcess_FixInfacingNormals (flips thin open glass panes inside-out so G-buffer back-face culling drops them)
            # and skip graph/animation/vertex-cache passes made redundant by aiProcess_PreTransformVertices and our unindexed BVH stream.
#           # and skip graph/animation/vertex-cache passes made redundant by aiProcess_PreTransformVertices and our unindexed BVH stream.
            with pyassimp.load(filename=path, processing=
#           with pyassimp.load(filename=path, processing=
                pyassimp.postprocess.aiProcess_Triangulate |
#               pyassimp.postprocess.aiProcess_Triangulate |
                pyassimp.postprocess.aiProcess_SortByPType |
#               pyassimp.postprocess.aiProcess_SortByPType |
                pyassimp.postprocess.aiProcess_CalcTangentSpace |
#               pyassimp.postprocess.aiProcess_CalcTangentSpace |
                pyassimp.postprocess.aiProcess_GenSmoothNormals |
#               pyassimp.postprocess.aiProcess_GenSmoothNormals |
                pyassimp.postprocess.aiProcess_JoinIdenticalVertices |
#               pyassimp.postprocess.aiProcess_JoinIdenticalVertices |
                pyassimp.postprocess.aiProcess_OptimizeMeshes |
#               pyassimp.postprocess.aiProcess_OptimizeMeshes |
                pyassimp.postprocess.aiProcess_PreTransformVertices
#               pyassimp.postprocess.aiProcess_PreTransformVertices
            ) as scene:
#           ) as scene:

                # Iterate over all meshes in the loaded scene
#               # Iterate over all meshes in the loaded scene
                for mesh in scene.meshes:
#               for mesh in scene.meshes:
                    # Determine the correct material index for this mesh, handling potential mismatches with the provided indices
#                   # Determine the correct material index for this mesh, handling potential mismatches with the provided indices
                    current_material_index: int = 0
#                   current_material_index: int = 0
                    if isinstance(material_indices, int):
#                   if isinstance(material_indices, int):
                        current_material_index = material_indices
#                       current_material_index = material_indices
                    elif isinstance(material_indices, list):
#                   elif isinstance(material_indices, list):
                        # Ensure we don't access an out-of-bounds index if the mesh's material index is unexpected
#                       # Ensure we don't access an out-of-bounds index if the mesh's material index is unexpected
                        if mesh.materialindex < len(material_indices):
#                       if mesh.materialindex < len(material_indices):
                            current_material_index = material_indices[mesh.materialindex]
#                           current_material_index = material_indices[mesh.materialindex]
                        else:
#                       else:
                            print(f"Warning: Mesh material index {mesh.materialindex} out of bounds for provided list.")
#                           print(f"Warning: Mesh material index {mesh.materialindex} out of bounds for provided list.")
                            current_material_index = material_indices[0] # Fallback
#                           current_material_index = material_indices[0] # Fallback
                    if current_material_index < 0 or current_material_index >= len(self.materials):
#                   if current_material_index < 0 or current_material_index >= len(self.materials):
                        raise IndexError(f"Material index {current_material_index} out of range (0..{len(self.materials) - 1})")
#                       raise IndexError(f"Material index {current_material_index} out of range (0..{len(self.materials) - 1})")

                    # Skip non-triangle point/line submeshes produced by SortByPType or empty meshes
#                   # Skip non-triangle point/line submeshes produced by SortByPType or empty meshes
                    faces_array = np.asarray(mesh.faces)
#                   faces_array = np.asarray(mesh.faces)
                    if faces_array.ndim != 2 or faces_array.shape[0] == 0 or faces_array.shape[1] != 3:
#                   if faces_array.ndim != 2 or faces_array.shape[0] == 0 or faces_array.shape[1] != 3:
                        continue
#                       continue

                    # Flatten the mesh indices for processing
#                   # Flatten the mesh indices for processing
                    # Assimp might provide indices per face (e.g., list of 3 ints), so we flatten them into a single 1D array
#                   # Assimp might provide indices per face (e.g., list of 3 ints), so we flatten them into a single 1D array
                    indices = faces_array.reshape(-1)
#                   indices = faces_array.reshape(-1)

                    # Extract Vertices using the flattened indices
#                   # Extract Vertices using the flattened indices
                    vertices = mesh.vertices[indices]
#                   vertices = mesh.vertices[indices]

                    # Extract Normals
#                   # Extract Normals
                    normals = mesh.normals[indices]
#                   normals = mesh.normals[indices]

                    # Extract Tangents (needed for normal mapping)
#                   # Extract Tangents (needed for normal mapping)
                    if hasattr(mesh, 'tangents') and len(mesh.tangents) > 0:
#                   if hasattr(mesh, 'tangents') and len(mesh.tangents) > 0:
                        tangents = mesh.tangents[indices]
#                       tangents = mesh.tangents[indices]
                    else:
#                   else:
                        # Fallback: No tangents found in the mesh source.
#                       # Fallback: No tangents found in the mesh source.
                        # Assign a default tangent vector (1, 0, 0) to ensure the shader receives valid data.
#                       # Assign a default tangent vector (1, 0, 0) to ensure the shader receives valid data.
                        # In a production pipeline, MikkTSpace generation should be preferred here.
#                       # In a production pipeline, MikkTSpace generation should be preferred here.
                        tangents = np.zeros_like(vertices)
#                       tangents = np.zeros_like(vertices)
                        tangents[:, 0] = 1.0
#                       tangents[:, 0] = 1.0

                    # Extract Texture Coordinates (UVs)
#                   # Extract Texture Coordinates (UVs)
                    # Assimp supports multiple UV channels (layers). We typically use channel 0 for albedo/normal maps.
#                   # Assimp supports multiple UV channels (layers). We typically use channel 0 for albedo/normal maps.
                    # The raw data is (N, 3), but we only need (u, v), so we slice the first two components.
#                   # The raw data is (N, 3), but we only need (u, v), so we slice the first two components.
                    if hasattr(mesh, 'texturecoords') and len(mesh.texturecoords) > 0:
#                   if hasattr(mesh, 'texturecoords') and len(mesh.texturecoords) > 0:
                        uvs_raw = mesh.texturecoords[0][indices] # (N, 3)
#                       uvs_raw = mesh.texturecoords[0][indices] # (N, 3)
                        uvs = uvs_raw[:, :2] # (N, 2)
#                       uvs = uvs_raw[:, :2] # (N, 2)
                    else:
#                   else:
                        uvs = np.zeros((len(vertices), 2), dtype=np.float32)
#                       uvs = np.zeros((len(vertices), 2), dtype=np.float32)

                    # Transform Geometry to World Space and Append to Scene Arrays
#                   # Transform Geometry to World Space and Append to Scene Arrays

                    # Transform Vertices by the Model Matrix
#                   # Transform Vertices by the Model Matrix
                    ones = np.ones((len(vertices), 1), dtype=np.float32)
#                   ones = np.ones((len(vertices), 1), dtype=np.float32)
                    vertices_h = np.hstack([vertices, ones])
#                   vertices_h = np.hstack([vertices, ones])
                    transformed_vertices_h = vertices_h @ model_matrix # (N, 4)
#                   transformed_vertices_h = vertices_h @ model_matrix # (N, 4)
                    transformed_vertices = transformed_vertices_h[:, :3] # (N, 3)
#                   transformed_vertices = transformed_vertices_h[:, :3] # (N, 3)

                    # Transform Normals by the Normal Matrix (inverse transpose of upper 3x3)
#                   # Transform Normals by the Normal Matrix (inverse transpose of upper 3x3)
                    transformed_normals = normals @ normal_matrix # (N, 3)
#                   transformed_normals = normals @ normal_matrix # (N, 3)
                    # Re-normalize normals after transformation to correct for potential scaling
#                   # Re-normalize normals after transformation to correct for potential scaling
                    norms = np.linalg.norm(transformed_normals, axis=1, keepdims=True)
#                   norms = np.linalg.norm(transformed_normals, axis=1, keepdims=True)
                    # Avoid division by zero for degenerate normals
#                   # Avoid division by zero for degenerate normals
                    valid_norms = norms > 1e-6
#                   valid_norms = norms > 1e-6
                    transformed_normals[valid_norms.flatten()] /= norms[valid_norms.flatten()]
#                   transformed_normals[valid_norms.flatten()] /= norms[valid_norms.flatten()]
                    transformed_normals[(~valid_norms).flatten()] = [0.0, 1.0, 0.0]
#                   transformed_normals[(~valid_norms).flatten()] = [0.0, 1.0, 0.0]

                    # Transform Tangents
#                   # Transform Tangents
                    # Tangents generally rotate with the model. We use the upper 3x3 of the model matrix (linear part).
#                   # Tangents generally rotate with the model. We use the upper 3x3 of the model matrix (linear part).
                    # Note: For non-uniform scaling, using the Normal Matrix might be more correct for orthogonality,
#                   # Note: For non-uniform scaling, using the Normal Matrix might be more correct for orthogonality,
                    # but using the linear part is a standard approximation if the mesh is reasonably behaved.
#                   # but using the linear part is a standard approximation if the mesh is reasonably behaved.
                    transformed_tangents = tangents @ model_matrix[:3, :3] # (N, 3)
#                   transformed_tangents = tangents @ model_matrix[:3, :3] # (N, 3)
                    # Re-normalize tangents
#                   # Re-normalize tangents
                    tan_norms = np.linalg.norm(transformed_tangents, axis=1, keepdims=True)
#                   tan_norms = np.linalg.norm(transformed_tangents, axis=1, keepdims=True)
                    valid_tan_norms = tan_norms > 1e-6
#                   valid_tan_norms = tan_norms > 1e-6
                    transformed_tangents[valid_tan_norms.flatten()] /= tan_norms[valid_tan_norms.flatten()]
#                   transformed_tangents[valid_tan_norms.flatten()] /= tan_norms[valid_tan_norms.flatten()]
                    transformed_tangents[(~valid_tan_norms).flatten()] = [1.0, 0.0, 0.0]
#                   transformed_tangents[(~valid_tan_norms).flatten()] = [1.0, 0.0, 0.0]

                    # Reshape geometry into triangle primitives (N_triangles, 3 vertices, components) and
#                   # Reshape geometry into triangle primitives (N_triangles, 3 vertices, components) and
                    # append the whole mesh as ONE chunk (the old per-triangle Python loop dominated
#                   # append the whole mesh as ONE chunk (the old per-triangle Python loop dominated
                    # model loading time and memory for large meshes)
#                   # model loading time and memory for large meshes)
                    n_triangles = len(vertices) // 3
#                   n_triangles = len(vertices) // 3

                    self.scene_triangles.append(transformed_vertices.reshape((n_triangles, 3, 3)).astype(dtype=np.float32))
#                   self.scene_triangles.append(transformed_vertices.reshape((n_triangles, 3, 3)).astype(dtype=np.float32))
                    self.scene_normals.append(transformed_normals.reshape((n_triangles, 3, 3)).astype(dtype=np.float32))
#                   self.scene_normals.append(transformed_normals.reshape((n_triangles, 3, 3)).astype(dtype=np.float32))
                    self.scene_tangents.append(transformed_tangents.reshape((n_triangles, 3, 3)).astype(dtype=np.float32))
#                   self.scene_tangents.append(transformed_tangents.reshape((n_triangles, 3, 3)).astype(dtype=np.float32))
                    self.scene_uvs.append(uvs.reshape((n_triangles, 3, 2)).astype(dtype=np.float32))
#                   self.scene_uvs.append(uvs.reshape((n_triangles, 3, 2)).astype(dtype=np.float32))
                    self.scene_material_indices.append(np.full(n_triangles, current_material_index, dtype=np.int32))
#                   self.scene_material_indices.append(np.full(n_triangles, current_material_index, dtype=np.int32))

        except Exception as e:
#       except Exception as e:
            print(f"Failed to load model {path}: {e}")
#           print(f"Failed to load model {path}: {e}")
            return
#           return

    def append_transformed_triangles(
#   def append_transformed_triangles(
        self,
#       self,
        instance_data_list: list[npt.NDArray[np.float32]],
#       instance_data_list: list[npt.NDArray[np.float32]],
        base_triangles: list[npt.NDArray[np.float32]],
#       base_triangles: list[npt.NDArray[np.float32]],
        base_normals: list[npt.NDArray[np.float32]],
#       base_normals: list[npt.NDArray[np.float32]],
        base_uvs: list[npt.NDArray[np.float32]],
#       base_uvs: list[npt.NDArray[np.float32]],
        base_tangents: list[npt.NDArray[np.float32]]
#       base_tangents: list[npt.NDArray[np.float32]]
    ) -> None:
#   ) -> None:
        # Iterate over all instances of this geometry to bake them into world space for the BVH.
#       # Iterate over all instances of this geometry to bake them into world space for the BVH.
        # Unlike Rasterization which uses a small VBO + Instance Transform Buffer,
#       # Unlike Rasterization which uses a small VBO + Instance Transform Buffer,
        # Ray Tracing (currently) needs all geometry explicitly in World Space for the LBVH construction.
#       # Ray Tracing (currently) needs all geometry explicitly in World Space for the LBVH construction.
        # All triangles of an instance are transformed in a single vectorized batch and appended as one chunk.
#       # All triangles of an instance are transformed in a single vectorized batch and appended as one chunk.
        base_triangles_array: npt.NDArray[np.float32] = np.stack(base_triangles).astype(dtype=np.float32)
#       base_triangles_array: npt.NDArray[np.float32] = np.stack(base_triangles).astype(dtype=np.float32)
        base_normals_array: npt.NDArray[np.float32] = np.stack(base_normals).astype(dtype=np.float32)
#       base_normals_array: npt.NDArray[np.float32] = np.stack(base_normals).astype(dtype=np.float32)
        base_tangents_array: npt.NDArray[np.float32] = np.stack(base_tangents).astype(dtype=np.float32)
#       base_tangents_array: npt.NDArray[np.float32] = np.stack(base_tangents).astype(dtype=np.float32)
        base_uvs_array: npt.NDArray[np.float32] = np.stack(base_uvs).astype(dtype=np.float32)
#       base_uvs_array: npt.NDArray[np.float32] = np.stack(base_uvs).astype(dtype=np.float32)
        triangle_count: int = len(base_triangles_array)
#       triangle_count: int = len(base_triangles_array)

        for instance_data in instance_data_list:
#       for instance_data in instance_data_list:
            # Reconstruct the 4x4 Model Matrix from the flattened instance data (stored in column-major order)
#           # Reconstruct the 4x4 Model Matrix from the flattened instance data (stored in column-major order)
            model_matrix_flat: npt.NDArray[np.float32] = instance_data[:16]
#           model_matrix_flat: npt.NDArray[np.float32] = instance_data[:16]
            model_matrix: npt.NDArray[np.float32] = model_matrix_flat.reshape((4, 4), order='F')
#           model_matrix: npt.NDArray[np.float32] = model_matrix_flat.reshape((4, 4), order='F')

            # Retrieve material parameters using the material index stored in the instance data (float at index 19)
#           # Retrieve material parameters using the material index stored in the instance data (float at index 19)
            material_index = int(instance_data[19])
#           material_index = int(instance_data[19])

            # Positions: v' = M33 @ v + translation, applied to every vertex of the instance at once
#           # Positions: v' = M33 @ v + translation, applied to every vertex of the instance at once
            m33 = model_matrix[:3, :3]
#           m33 = model_matrix[:3, :3]
            flat_positions: npt.NDArray[np.float32] = base_triangles_array.reshape((-1, 3))
#           flat_positions: npt.NDArray[np.float32] = base_triangles_array.reshape((-1, 3))
            transformed_positions: npt.NDArray[np.float32] = flat_positions @ m33.T + model_matrix[:3, 3]
#           transformed_positions: npt.NDArray[np.float32] = flat_positions @ m33.T + model_matrix[:3, 3]
            self.scene_triangles.append(transformed_positions.reshape((triangle_count, 3, 3)).astype(dtype=np.float32))
#           self.scene_triangles.append(transformed_positions.reshape((triangle_count, 3, 3)).astype(dtype=np.float32))
            self.scene_material_indices.append(np.full(triangle_count, material_index, dtype=np.int32))
#           self.scene_material_indices.append(np.full(triangle_count, material_index, dtype=np.int32))
            # Append UVs (no transformation needed usually for simple mapping)
#           # Append UVs (no transformation needed usually for simple mapping)
            self.scene_uvs.append(base_uvs_array)
#           self.scene_uvs.append(base_uvs_array)

            # Calculate Normal Matrix (Transpose of Inverse) to handle non-uniform scaling
#           # Calculate Normal Matrix (Transpose of Inverse) to handle non-uniform scaling
            # Normals are directions, not positions. Using the Model Matrix directly on normals would cause distortion
#           # Normals are directions, not positions. Using the Model Matrix directly on normals would cause distortion
            # if the scale is non-uniform (e.g. stretching a sphere). The Inverse-Transpose cancels this out.
#           # if the scale is non-uniform (e.g. stretching a sphere). The Inverse-Transpose cancels this out.
            try:
#           try:
                m33_inv = np.linalg.inv(m33)
#               m33_inv = np.linalg.inv(m33)
                normal_matrix = m33_inv.T
#               normal_matrix = m33_inv.T
            except np.linalg.LinAlgError:
#           except np.linalg.LinAlgError:
                normal_matrix = np.eye(3, dtype=np.float32)
#               normal_matrix = np.eye(3, dtype=np.float32)

            # Normals: n' = normalize(NormalMatrix @ n) batched; degenerate results fall back to +Y
#           # Normals: n' = normalize(NormalMatrix @ n) batched; degenerate results fall back to +Y
            flat_normals: npt.NDArray[np.float32] = base_normals_array.reshape((-1, 3)) @ normal_matrix.T
#           flat_normals: npt.NDArray[np.float32] = base_normals_array.reshape((-1, 3)) @ normal_matrix.T
            normal_lengths: npt.NDArray[np.float32] = np.linalg.norm(flat_normals, axis=1, keepdims=True)
#           normal_lengths: npt.NDArray[np.float32] = np.linalg.norm(flat_normals, axis=1, keepdims=True)
            flat_normals = np.where(normal_lengths > 1e-6, flat_normals / np.maximum(normal_lengths, 1e-12), np.array([0.0, 1.0, 0.0], dtype=np.float32))
#           flat_normals = np.where(normal_lengths > 1e-6, flat_normals / np.maximum(normal_lengths, 1e-12), np.array([0.0, 1.0, 0.0], dtype=np.float32))
            self.scene_normals.append(flat_normals.reshape((triangle_count, 3, 3)).astype(dtype=np.float32))
#           self.scene_normals.append(flat_normals.reshape((triangle_count, 3, 3)).astype(dtype=np.float32))

            # Tangents (Transform with model rotation): t' = normalize(M33 @ t) batched; fallback +X
#           # Tangents (Transform with model rotation): t' = normalize(M33 @ t) batched; fallback +X
            flat_tangents: npt.NDArray[np.float32] = base_tangents_array.reshape((-1, 3)) @ m33.T
#           flat_tangents: npt.NDArray[np.float32] = base_tangents_array.reshape((-1, 3)) @ m33.T
            tangent_lengths: npt.NDArray[np.float32] = np.linalg.norm(flat_tangents, axis=1, keepdims=True)
#           tangent_lengths: npt.NDArray[np.float32] = np.linalg.norm(flat_tangents, axis=1, keepdims=True)
            flat_tangents = np.where(tangent_lengths > 1e-6, flat_tangents / np.maximum(tangent_lengths, 1e-12), np.array([1.0, 0.0, 0.0], dtype=np.float32))
#           flat_tangents = np.where(tangent_lengths > 1e-6, flat_tangents / np.maximum(tangent_lengths, 1e-12), np.array([1.0, 0.0, 0.0], dtype=np.float32))
            self.scene_tangents.append(flat_tangents.reshape((triangle_count, 3, 3)).astype(dtype=np.float32))
#           self.scene_tangents.append(flat_tangents.reshape((triangle_count, 3, 3)).astype(dtype=np.float32))

    def build(self) -> tuple[int, bytes, bytes, bytes]:
#   def build(self) -> tuple[int, bytes, bytes, bytes]:
        def get_triangle_vertices(vertex0: vec3f32, vertex1: vec3f32, vertex2: vec3f32) -> npt.NDArray[np.float32]:
#       def get_triangle_vertices(vertex0: vec3f32, vertex1: vec3f32, vertex2: vec3f32) -> npt.NDArray[np.float32]:
            return np.array([vertex0, vertex1, vertex2], dtype=np.float32)
#           return np.array([vertex0, vertex1, vertex2], dtype=np.float32)

        def get_triangle_normals(normal0: vec3f32, normal1: vec3f32, normal2: vec3f32) -> npt.NDArray[np.float32]:
#       def get_triangle_normals(normal0: vec3f32, normal1: vec3f32, normal2: vec3f32) -> npt.NDArray[np.float32]:
            return np.array([normal0, normal1, normal2], dtype=np.float32)
#           return np.array([normal0, normal1, normal2], dtype=np.float32)

        def get_triangle_uvs(uv0: vec2f32, uv1: vec2f32, uv2: vec2f32) -> npt.NDArray[np.float32]:
#       def get_triangle_uvs(uv0: vec2f32, uv1: vec2f32, uv2: vec2f32) -> npt.NDArray[np.float32]:
            return np.array([uv0, uv1, uv2], dtype=np.float32)
#           return np.array([uv0, uv1, uv2], dtype=np.float32)

        def get_triangle_tangents(t0: vec3f32, t1: vec3f32, t2: vec3f32) -> npt.NDArray[np.float32]:
#       def get_triangle_tangents(t0: vec3f32, t1: vec3f32, t2: vec3f32) -> npt.NDArray[np.float32]:
            return np.array([t0, t1, t2], dtype=np.float32)
#           return np.array([t0, t1, t2], dtype=np.float32)

        # Create Cube Batch
#       # Create Cube Batch
        if self.cube_instance_data:
#       if self.cube_instance_data:
            cube_point0: vec3f32 = (-0.5, -0.5, 0.5)
#           cube_point0: vec3f32 = (-0.5, -0.5, 0.5)
            cube_point1: vec3f32 = (0.5, -0.5, 0.5)
#           cube_point1: vec3f32 = (0.5, -0.5, 0.5)
            cube_point2: vec3f32 = (0.5, 0.5, 0.5)
#           cube_point2: vec3f32 = (0.5, 0.5, 0.5)
            cube_point3: vec3f32 = (-0.5, 0.5, 0.5)
#           cube_point3: vec3f32 = (-0.5, 0.5, 0.5)
            cube_point4: vec3f32 = (-0.5, -0.5, -0.5)
#           cube_point4: vec3f32 = (-0.5, -0.5, -0.5)
            cube_point5: vec3f32 = (0.5, -0.5, -0.5)
#           cube_point5: vec3f32 = (0.5, -0.5, -0.5)
            cube_point6: vec3f32 = (0.5, 0.5, -0.5)
#           cube_point6: vec3f32 = (0.5, 0.5, -0.5)
            cube_point7: vec3f32 = (-0.5, 0.5, -0.5)
#           cube_point7: vec3f32 = (-0.5, 0.5, -0.5)

            cube_base_triangles: list[npt.NDArray[np.float32]] = []
#           cube_base_triangles: list[npt.NDArray[np.float32]] = []
            # Front (z+)
#           # Front (z+)
            cube_base_triangles.append(get_triangle_vertices(cube_point0, cube_point1, cube_point2))
#           cube_base_triangles.append(get_triangle_vertices(cube_point0, cube_point1, cube_point2))
            cube_base_triangles.append(get_triangle_vertices(cube_point0, cube_point2, cube_point3))
#           cube_base_triangles.append(get_triangle_vertices(cube_point0, cube_point2, cube_point3))
            # Back (z-)
#           # Back (z-)
            cube_base_triangles.append(get_triangle_vertices(cube_point5, cube_point4, cube_point7))
#           cube_base_triangles.append(get_triangle_vertices(cube_point5, cube_point4, cube_point7))
            cube_base_triangles.append(get_triangle_vertices(cube_point5, cube_point7, cube_point6))
#           cube_base_triangles.append(get_triangle_vertices(cube_point5, cube_point7, cube_point6))
            # Left (x-)
#           # Left (x-)
            cube_base_triangles.append(get_triangle_vertices(cube_point4, cube_point0, cube_point3))
#           cube_base_triangles.append(get_triangle_vertices(cube_point4, cube_point0, cube_point3))
            cube_base_triangles.append(get_triangle_vertices(cube_point4, cube_point3, cube_point7))
#           cube_base_triangles.append(get_triangle_vertices(cube_point4, cube_point3, cube_point7))
            # Right (x+)
#           # Right (x+)
            cube_base_triangles.append(get_triangle_vertices(cube_point1, cube_point5, cube_point6))
#           cube_base_triangles.append(get_triangle_vertices(cube_point1, cube_point5, cube_point6))
            cube_base_triangles.append(get_triangle_vertices(cube_point1, cube_point6, cube_point2))
#           cube_base_triangles.append(get_triangle_vertices(cube_point1, cube_point6, cube_point2))
            # Top (y+)
#           # Top (y+)
            cube_base_triangles.append(get_triangle_vertices(cube_point3, cube_point2, cube_point6))
#           cube_base_triangles.append(get_triangle_vertices(cube_point3, cube_point2, cube_point6))
            cube_base_triangles.append(get_triangle_vertices(cube_point3, cube_point6, cube_point7))
#           cube_base_triangles.append(get_triangle_vertices(cube_point3, cube_point6, cube_point7))
            # Bottom (y-)
#           # Bottom (y-)
            cube_base_triangles.append(get_triangle_vertices(cube_point4, cube_point5, cube_point1))
#           cube_base_triangles.append(get_triangle_vertices(cube_point4, cube_point5, cube_point1))
            cube_base_triangles.append(get_triangle_vertices(cube_point4, cube_point1, cube_point0))
#           cube_base_triangles.append(get_triangle_vertices(cube_point4, cube_point1, cube_point0))

            # Cube UVs
#           # Cube UVs
            cube_uv00: vec2f32 = (0.0, 0.0)
#           cube_uv00: vec2f32 = (0.0, 0.0)
            cube_uv10: vec2f32 = (1.0, 0.0)
#           cube_uv10: vec2f32 = (1.0, 0.0)
            cube_uv11: vec2f32 = (1.0, 1.0)
#           cube_uv11: vec2f32 = (1.0, 1.0)
            cube_uv01: vec2f32 = (0.0, 1.0)
#           cube_uv01: vec2f32 = (0.0, 1.0)

            # Map faces to 0-1 range
#           # Map faces to 0-1 range
            cube_base_uvs: list[npt.NDArray[np.float32]] = []
#           cube_base_uvs: list[npt.NDArray[np.float32]] = []
            # Front (z+)
#           # Front (z+)
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11))
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11))
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01))
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01))
            # Back (z-)
#           # Back (z-)
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point5, 4, 7
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point5, 4, 7
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point5, 7, 6
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point5, 7, 6
            # Left (x-)
#           # Left (x-)
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point4, 0, 3
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point4, 0, 3
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point4, 3, 7
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point4, 3, 7
            # Right (x+)
#           # Right (x+)
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point1, 5, 6
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point1, 5, 6
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point1, 6, 2
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point1, 6, 2
            # Top (y+)
#           # Top (y+)
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point3, 2, 6
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point3, 2, 6
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point3, 6, 7
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point3, 6, 7
            # Bottom (y-)
#           # Bottom (y-)
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point4, 5, 1
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv10, cube_uv11)) # Point4, 5, 1
            cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point4, 1, 0
#           cube_base_uvs.append(get_triangle_uvs(cube_uv00, cube_uv11, cube_uv01)) # Point4, 1, 0

            # Cube Normals (Face Normals for now)
#           # Cube Normals (Face Normals for now)
            cube_n_front: vec3f32 = (0.0, 0.0, 1.0)
#           cube_n_front: vec3f32 = (0.0, 0.0, 1.0)
            cube_n_back: vec3f32 = (0.0, 0.0, -1.0)
#           cube_n_back: vec3f32 = (0.0, 0.0, -1.0)
            cube_n_left: vec3f32 = (-1.0, 0.0, 0.0)
#           cube_n_left: vec3f32 = (-1.0, 0.0, 0.0)
            cube_n_right: vec3f32 = (1.0, 0.0, 0.0)
#           cube_n_right: vec3f32 = (1.0, 0.0, 0.0)
            cube_n_top: vec3f32 = (0.0, 1.0, 0.0)
#           cube_n_top: vec3f32 = (0.0, 1.0, 0.0)
            cube_n_bottom: vec3f32 = (0.0, -1.0, 0.0)
#           cube_n_bottom: vec3f32 = (0.0, -1.0, 0.0)

            cube_base_normals: list[npt.NDArray[np.float32]] = []
#           cube_base_normals: list[npt.NDArray[np.float32]] = []
            # Front (z+)
#           # Front (z+)
            cube_base_normals.append(get_triangle_normals(cube_n_front, cube_n_front, cube_n_front))
#           cube_base_normals.append(get_triangle_normals(cube_n_front, cube_n_front, cube_n_front))
            cube_base_normals.append(get_triangle_normals(cube_n_front, cube_n_front, cube_n_front))
#           cube_base_normals.append(get_triangle_normals(cube_n_front, cube_n_front, cube_n_front))
            # Back (z-)
#           # Back (z-)
            cube_base_normals.append(get_triangle_normals(cube_n_back, cube_n_back, cube_n_back))
#           cube_base_normals.append(get_triangle_normals(cube_n_back, cube_n_back, cube_n_back))
            cube_base_normals.append(get_triangle_normals(cube_n_back, cube_n_back, cube_n_back))
#           cube_base_normals.append(get_triangle_normals(cube_n_back, cube_n_back, cube_n_back))
            # Left (x-)
#           # Left (x-)
            cube_base_normals.append(get_triangle_normals(cube_n_left, cube_n_left, cube_n_left))
#           cube_base_normals.append(get_triangle_normals(cube_n_left, cube_n_left, cube_n_left))
            cube_base_normals.append(get_triangle_normals(cube_n_left, cube_n_left, cube_n_left))
#           cube_base_normals.append(get_triangle_normals(cube_n_left, cube_n_left, cube_n_left))
            # Right (x+)
#           # Right (x+)
            cube_base_normals.append(get_triangle_normals(cube_n_right, cube_n_right, cube_n_right))
#           cube_base_normals.append(get_triangle_normals(cube_n_right, cube_n_right, cube_n_right))
            cube_base_normals.append(get_triangle_normals(cube_n_right, cube_n_right, cube_n_right))
#           cube_base_normals.append(get_triangle_normals(cube_n_right, cube_n_right, cube_n_right))
            # Top (y+)
#           # Top (y+)
            cube_base_normals.append(get_triangle_normals(cube_n_top, cube_n_top, cube_n_top))
#           cube_base_normals.append(get_triangle_normals(cube_n_top, cube_n_top, cube_n_top))
            cube_base_normals.append(get_triangle_normals(cube_n_top, cube_n_top, cube_n_top))
#           cube_base_normals.append(get_triangle_normals(cube_n_top, cube_n_top, cube_n_top))
            # Bottom (y-)
#           # Bottom (y-)
            cube_base_normals.append(get_triangle_normals(cube_n_bottom, cube_n_bottom, cube_n_bottom))
#           cube_base_normals.append(get_triangle_normals(cube_n_bottom, cube_n_bottom, cube_n_bottom))
            cube_base_normals.append(get_triangle_normals(cube_n_bottom, cube_n_bottom, cube_n_bottom))
#           cube_base_normals.append(get_triangle_normals(cube_n_bottom, cube_n_bottom, cube_n_bottom))

            cube_base_tangents: list[npt.NDArray[np.float32]] = []
#           cube_base_tangents: list[npt.NDArray[np.float32]] = []
            for i in range(len(cube_base_triangles)):
#           for i in range(len(cube_base_triangles)):
                tri = cube_base_triangles[i]
#               tri = cube_base_triangles[i]
                uvs = cube_base_uvs[i]
#               uvs = cube_base_uvs[i]
                tan = self.calculate_triangle_tangent(
#               tan = self.calculate_triangle_tangent(
                    tri[0], tri[1], tri[2],
#                   tri[0], tri[1], tri[2],
                    uvs[0], uvs[1], uvs[2]
#                   uvs[0], uvs[1], uvs[2]
                )
#               )
                cube_base_tangents.append(get_triangle_tangents(tan, tan, tan))
#               cube_base_tangents.append(get_triangle_tangents(tan, tan, tan))

            self.append_transformed_triangles(instance_data_list=self.cube_instance_data, base_triangles=cube_base_triangles, base_normals=cube_base_normals, base_uvs=cube_base_uvs, base_tangents=cube_base_tangents)
#           self.append_transformed_triangles(instance_data_list=self.cube_instance_data, base_triangles=cube_base_triangles, base_normals=cube_base_normals, base_uvs=cube_base_uvs, base_tangents=cube_base_tangents)

        # Create Plane Batch
#       # Create Plane Batch
        if self.plane_instance_data:
#       if self.plane_instance_data:
            plane_point0: vec3f32 = (-0.5, 0.0, 0.5)
#           plane_point0: vec3f32 = (-0.5, 0.0, 0.5)
            plane_point1: vec3f32 = (0.5, 0.0, 0.5)
#           plane_point1: vec3f32 = (0.5, 0.0, 0.5)
            plane_point2: vec3f32 = (0.5, 0.0, -0.5)
#           plane_point2: vec3f32 = (0.5, 0.0, -0.5)
            plane_point3: vec3f32 = (-0.5, 0.0, -0.5)
#           plane_point3: vec3f32 = (-0.5, 0.0, -0.5)

            plane_base_triangles: list[npt.NDArray[np.float32]] = []
#           plane_base_triangles: list[npt.NDArray[np.float32]] = []
            plane_base_triangles.append(get_triangle_vertices(plane_point0, plane_point1, plane_point2))
#           plane_base_triangles.append(get_triangle_vertices(plane_point0, plane_point1, plane_point2))
            plane_base_triangles.append(get_triangle_vertices(plane_point0, plane_point2, plane_point3))
#           plane_base_triangles.append(get_triangle_vertices(plane_point0, plane_point2, plane_point3))

            # Plane UVs (tiled 1x1, controlled by material now)
#           # Plane UVs (tiled 1x1, controlled by material now)
            tiling = 1.0
#           tiling = 1.0
            plane_uv0: vec2f32 = (0.0, 0.0)
#           plane_uv0: vec2f32 = (0.0, 0.0)
            plane_uv1: vec2f32 = (tiling, 0.0)
#           plane_uv1: vec2f32 = (tiling, 0.0)
            plane_uv2: vec2f32 = (tiling, tiling)
#           plane_uv2: vec2f32 = (tiling, tiling)
            plane_uv3: vec2f32 = (0.0, tiling)
#           plane_uv3: vec2f32 = (0.0, tiling)

            plane_base_uvs: list[npt.NDArray[np.float32]] = []
#           plane_base_uvs: list[npt.NDArray[np.float32]] = []
            plane_base_uvs.append(get_triangle_uvs(plane_uv0, plane_uv1, plane_uv2))
#           plane_base_uvs.append(get_triangle_uvs(plane_uv0, plane_uv1, plane_uv2))
            plane_base_uvs.append(get_triangle_uvs(plane_uv0, plane_uv2, plane_uv3))
#           plane_base_uvs.append(get_triangle_uvs(plane_uv0, plane_uv2, plane_uv3))

            plane_n: vec3f32 = (0.0, 1.0, 0.0)
#           plane_n: vec3f32 = (0.0, 1.0, 0.0)
            plane_base_normals: list[npt.NDArray[np.float32]] = []
#           plane_base_normals: list[npt.NDArray[np.float32]] = []
            plane_base_normals.append(get_triangle_normals(plane_n, plane_n, plane_n))
#           plane_base_normals.append(get_triangle_normals(plane_n, plane_n, plane_n))
            plane_base_normals.append(get_triangle_normals(plane_n, plane_n, plane_n))
#           plane_base_normals.append(get_triangle_normals(plane_n, plane_n, plane_n))

            plane_base_tangents: list[npt.NDArray[np.float32]] = []
#           plane_base_tangents: list[npt.NDArray[np.float32]] = []
            for i in range(len(plane_base_triangles)):
#           for i in range(len(plane_base_triangles)):
                tri = plane_base_triangles[i]
#               tri = plane_base_triangles[i]
                uvs = plane_base_uvs[i]
#               uvs = plane_base_uvs[i]
                tan = self.calculate_triangle_tangent(
#               tan = self.calculate_triangle_tangent(
                    tri[0], tri[1], tri[2],
#                   tri[0], tri[1], tri[2],
                    uvs[0], uvs[1], uvs[2]
#                   uvs[0], uvs[1], uvs[2]
                )
#               )
                plane_base_tangents.append(get_triangle_tangents(tan, tan, tan))
#               plane_base_tangents.append(get_triangle_tangents(tan, tan, tan))

            self.append_transformed_triangles(instance_data_list=self.plane_instance_data, base_triangles=plane_base_triangles, base_normals=plane_base_normals, base_uvs=plane_base_uvs, base_tangents=plane_base_tangents)
#           self.append_transformed_triangles(instance_data_list=self.plane_instance_data, base_triangles=plane_base_triangles, base_normals=plane_base_normals, base_uvs=plane_base_uvs, base_tangents=plane_base_tangents)

        # Consolidate all scene geometry chunks into single contiguous world-space arrays, then release chunks immediately to cut peak RAM
#       # Consolidate all scene geometry chunks into single contiguous world-space arrays, then release chunks immediately to cut peak RAM
        world_triangles: npt.NDArray[np.float32] = np.concatenate(self.scene_triangles, axis=0) if self.scene_triangles else np.zeros((0, 3, 3), dtype=np.float32)
#       world_triangles: npt.NDArray[np.float32] = np.concatenate(self.scene_triangles, axis=0) if self.scene_triangles else np.zeros((0, 3, 3), dtype=np.float32)
        world_uvs: npt.NDArray[np.float32] = np.concatenate(self.scene_uvs, axis=0) if self.scene_uvs else np.zeros((0, 3, 2), dtype=np.float32)
#       world_uvs: npt.NDArray[np.float32] = np.concatenate(self.scene_uvs, axis=0) if self.scene_uvs else np.zeros((0, 3, 2), dtype=np.float32)
        world_normals: npt.NDArray[np.float32] = np.concatenate(self.scene_normals, axis=0) if self.scene_normals else np.zeros((0, 3, 3), dtype=np.float32)
#       world_normals: npt.NDArray[np.float32] = np.concatenate(self.scene_normals, axis=0) if self.scene_normals else np.zeros((0, 3, 3), dtype=np.float32)
        world_tangents: npt.NDArray[np.float32] = np.concatenate(self.scene_tangents, axis=0) if self.scene_tangents else np.zeros((0, 3, 3), dtype=np.float32)
#       world_tangents: npt.NDArray[np.float32] = np.concatenate(self.scene_tangents, axis=0) if self.scene_tangents else np.zeros((0, 3, 3), dtype=np.float32)
        world_material_indices: npt.NDArray[np.float32] = np.concatenate(self.scene_material_indices, axis=0).astype(dtype=np.float32) if self.scene_material_indices else np.zeros(0, dtype=np.float32)
#       world_material_indices: npt.NDArray[np.float32] = np.concatenate(self.scene_material_indices, axis=0).astype(dtype=np.float32) if self.scene_material_indices else np.zeros(0, dtype=np.float32)
        self.scene_triangles.clear()
#       self.scene_triangles.clear()
        self.scene_uvs.clear()
#       self.scene_uvs.clear()
        self.scene_normals.clear()
#       self.scene_normals.clear()
        self.scene_tangents.clear()
#       self.scene_tangents.clear()
        self.scene_material_indices.clear()
#       self.scene_material_indices.clear()
        self.cube_instance_data.clear()
#       self.cube_instance_data.clear()
        self.plane_instance_data.clear()
#       self.plane_instance_data.clear()
        # Strip non-finite or zero-area / degenerate triangles so the BVH never sees Inf/NaN or un-intersectable primitives
#       # Strip non-finite or zero-area / degenerate triangles so the BVH never sees Inf/NaN or un-intersectable primitives
        if len(world_triangles) > 0:
#       if len(world_triangles) > 0:
            edge1_vec: npt.NDArray[np.float32] = world_triangles[:, 1, :] - world_triangles[:, 0, :]
#           edge1_vec: npt.NDArray[np.float32] = world_triangles[:, 1, :] - world_triangles[:, 0, :]
            edge2_vec: npt.NDArray[np.float32] = world_triangles[:, 2, :] - world_triangles[:, 0, :]
#           edge2_vec: npt.NDArray[np.float32] = world_triangles[:, 2, :] - world_triangles[:, 0, :]
            cross_vec: npt.NDArray[np.float32] = np.cross(edge1_vec, edge2_vec)
#           cross_vec: npt.NDArray[np.float32] = np.cross(edge1_vec, edge2_vec)
            valid_tri_mask: npt.NDArray[np.bool_] = np.all(np.isfinite(world_triangles), axis=(1, 2)) & (np.sum(cross_vec * cross_vec, axis=1) > 1.0e-14)
#           valid_tri_mask: npt.NDArray[np.bool_] = np.all(np.isfinite(world_triangles), axis=(1, 2)) & (np.sum(cross_vec * cross_vec, axis=1) > 1.0e-14)
            if not bool(np.all(valid_tri_mask)):
#           if not bool(np.all(valid_tri_mask)):
                world_triangles = np.ascontiguousarray(world_triangles[valid_tri_mask])
#               world_triangles = np.ascontiguousarray(world_triangles[valid_tri_mask])
                world_uvs = np.ascontiguousarray(world_uvs[valid_tri_mask])
#               world_uvs = np.ascontiguousarray(world_uvs[valid_tri_mask])
                world_normals = np.ascontiguousarray(world_normals[valid_tri_mask])
#               world_normals = np.ascontiguousarray(world_normals[valid_tri_mask])
                world_tangents = np.ascontiguousarray(world_tangents[valid_tri_mask])
#               world_tangents = np.ascontiguousarray(world_tangents[valid_tri_mask])
                world_material_indices = np.ascontiguousarray(world_material_indices[valid_tri_mask])
#               world_material_indices = np.ascontiguousarray(world_material_indices[valid_tri_mask])
        num_triangles = len(world_triangles)
#       num_triangles = len(world_triangles)

        # Build the Bounding Volume Hierarchy (BVH) for the scene
#       # Build the Bounding Volume Hierarchy (BVH) for the scene
        # This acceleration structure is essential for efficient ray-triangle intersection tests
#       # This acceleration structure is essential for efficient ray-triangle intersection tests
        # Binned SAH rather than LBVH: same GPU node layout, but the tree is 40-55% cheaper to traverse, which cuts
#       # Binned SAH rather than LBVH: same GPU node layout, but the tree is 40-55% cheaper to traverse, which cuts
        # the shading pass by ~15-40% depending on the scene, for a few hundred ms of extra build time per load.
#       # the shading pass by ~15-40% depending on the scene, for a few hundred ms of extra build time per load.
        sah_bvh: bvh.BinnedSAHBVH = bvh.BinnedSAHBVH(world_triangles)
#       sah_bvh: bvh.BinnedSAHBVH = bvh.BinnedSAHBVH(world_triangles)
        bvh_data: bytes = sah_bvh.build()
#       bvh_data: bytes = sah_bvh.build()

        # Interleave vertices for the unified Global Geometry Buffer
#       # Interleave vertices for the unified Global Geometry Buffer
        # Each vertex packs into 3 vec4s to match std430 alignment constraints optimally
#       # Each vertex packs into 3 vec4s to match std430 alignment constraints optimally
        # [px, py, pz, u, nx, ny, nz, v, tx, ty, tz, material_index]
#       # [px, py, pz, u, nx, ny, nz, v, tx, ty, tz, material_index]
        # Fully vectorized slice assignment: the old per-vertex Python list cost seconds of load
#       # Fully vectorized slice assignment: the old per-vertex Python list cost seconds of load
        # time and hundreds of MB of transient memory on large scenes.
#       # time and hundreds of MB of transient memory on large scenes.
        if num_triangles > 0:
#       if num_triangles > 0:
            packed_vertices: npt.NDArray[np.float32] = np.empty((num_triangles, 3, 3, 4), dtype=np.float32)
#           packed_vertices: npt.NDArray[np.float32] = np.empty((num_triangles, 3, 3, 4), dtype=np.float32)
            packed_vertices[:, :, 0, :3] = world_triangles
#           packed_vertices[:, :, 0, :3] = world_triangles
            packed_vertices[:, :, 0, 3] = world_uvs[:, :, 0]
#           packed_vertices[:, :, 0, 3] = world_uvs[:, :, 0]
            packed_vertices[:, :, 1, :3] = world_normals
#           packed_vertices[:, :, 1, :3] = world_normals
            packed_vertices[:, :, 1, 3] = world_uvs[:, :, 1]
#           packed_vertices[:, :, 1, 3] = world_uvs[:, :, 1]
            packed_vertices[:, :, 2, :3] = world_tangents
#           packed_vertices[:, :, 2, :3] = world_tangents
            packed_vertices[:, :, 2, 3] = world_material_indices[:, None]
#           packed_vertices[:, :, 2, 3] = world_material_indices[:, None]
            world_vertices: npt.NDArray[np.float32] = packed_vertices
#           world_vertices: npt.NDArray[np.float32] = packed_vertices
        else:
#       else:
            # Keep one zeroed degenerate triangle so WebGPU storage / vertex bindings satisfy minBindingSize on empty scenes.
#           # Keep one zeroed degenerate triangle so WebGPU storage / vertex bindings satisfy minBindingSize on empty scenes.
            world_vertices = np.zeros((1, 3, 3, 4), dtype=np.float32)
#           world_vertices = np.zeros((1, 3, 3, 4), dtype=np.float32)

        packed_materials = []
#       packed_materials = []
        for material in self.materials:
#       for material in self.materials:
            # Prepare Material Data for the SSBO
#           # Prepare Material Data for the SSBO
            # The layout must match the 'Material' struct definition in the shader (std430 alignment)
#           # The layout must match the 'Material' struct definition in the shader (std430 alignment)
            # struct Material {
#           # struct Material {
            #     vec4 albedo; // .w is unused/padding
#           #     vec4 albedo; // .w is unused/padding
            #     float roughness;
#           #     float roughness;
            #     float metallic;
#           #     float metallic;
            #     float transmission;
#           #     float transmission;
            #     float ior;
#           #     float ior;
            #     float texture_index_albedo;
#           #     float texture_index_albedo;
            #     float texture_index_roughness;
#           #     float texture_index_roughness;
            #     float texture_index_metallic;
#           #     float texture_index_metallic;
            #     float texture_index_normal;
#           #     float texture_index_normal;
            #     float emissive;
#           #     float emissive;
            #     float texture_index_emissive;
#           #     float texture_index_emissive;
            #     float texture_index_transmission;
#           #     float texture_index_transmission;
            #     float padding002;
#           #     float padding002;
            #     vec2 uvScale;
#           #     vec2 uvScale;
            #     vec2 padding003;
#           #     vec2 padding003;
            # };
#           # };
            # Data Layout: [r, g, b, pad, roughness, metallic, transmission, ior, texture_index_albedo, texture_index_roughness, texture_index_metallic, texture_index_normal, emissive, texture_index_emissive, texture_index_transmission, pad, uvScale_u, uvScale_v, pad, pad]
#           # Data Layout: [r, g, b, pad, roughness, metallic, transmission, ior, texture_index_albedo, texture_index_roughness, texture_index_metallic, texture_index_normal, emissive, texture_index_emissive, texture_index_transmission, pad, uvScale_u, uvScale_v, pad, pad]
            albedo = (*material["albedo"], 0.0) if len(material["albedo"]) == 3 else material["albedo"]
#           albedo = (*material["albedo"], 0.0) if len(material["albedo"]) == 3 else material["albedo"]
            packed_materials.append(np.array([
#           packed_materials.append(np.array([
                albedo[0], albedo[1], albedo[2], 0.0,
#               albedo[0], albedo[1], albedo[2], 0.0,
                material["roughness"],
#               material["roughness"],
                material["metallic"],
#               material["metallic"],
                material["transmission"],
#               material["transmission"],
                material["ior"],
#               material["ior"],
                material["texture_index_albedo"],
#               material["texture_index_albedo"],
                material["texture_index_roughness"],
#               material["texture_index_roughness"],
                material["texture_index_metallic"],
#               material["texture_index_metallic"],
                material["texture_index_normal"],
#               material["texture_index_normal"],
                material["emissive"],
#               material["emissive"],
                material["texture_index_emissive"],
#               material["texture_index_emissive"],
                material["texture_index_transmission"],
#               material["texture_index_transmission"],
                0.0,
#               0.0,
                material["uv_scale"][0],
#               material["uv_scale"][0],
                material["uv_scale"][1],
#               material["uv_scale"][1],
                0.0,
#               0.0,
                0.0,
#               0.0,
            ], dtype=np.float32))
#           ], dtype=np.float32))

        world_materials: npt.NDArray[np.float32] = np.array(packed_materials, dtype=np.float32) if packed_materials else np.zeros((1, 20), dtype=np.float32)
#       world_materials: npt.NDArray[np.float32] = np.array(packed_materials, dtype=np.float32) if packed_materials else np.zeros((1, 20), dtype=np.float32)

        # Both arrays are already C-contiguous, so .tobytes() avoids the redundant .flatten() full-buffer copies.
#       # Both arrays are already C-contiguous, so .tobytes() avoids the redundant .flatten() full-buffer copies.
        return num_triangles, bvh_data, world_vertices.tobytes(), world_materials.tobytes()
#       return num_triangles, bvh_data, world_vertices.tobytes(), world_materials.tobytes()
