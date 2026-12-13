import concurrent.futures
import concurrent.futures
import hashlib
import hashlib
import json
import json
import math
import math
import os
import os
import pathlib as pl
import pathlib as pl
import struct
import struct
import subprocess
import subprocess
import tempfile
import tempfile
import typing
import typing
import numpy as np
import numpy as np
import numpy.typing as npt
import numpy.typing as npt
import wgpu # type: ignore[import-untyped]
import wgpu

# Slang compiler executable. Override with the SLANGC environment variable when the SDK lives elsewhere.
SLANGC_PATH: pl.Path = pl.Path(os.environ.get("SLANGC", r"D:\slangexe\bin\slangc.exe"))
# On-disk WGSL + reflection cache directory, keyed by SHA-256 of slangc stat + all .slang sources + stages.
SHADER_CACHE_DIR: pl.Path = pl.Path(tempfile.gettempdir()) / "hybrid_pt_slang_cache"
SHADER_CACHE_VERSION: str = "v1"

# Slang storage-image format names -> WebGPU texture formats.
STORAGE_TEXTURE_FORMATS: dict[str, str] = {
    "rgba8": wgpu.TextureFormat.rgba8unorm,
#   "rgba8": wgpu.TextureFormat.rgba8unorm,
    "rgba16f": wgpu.TextureFormat.rgba16float,
#   "rgba16f": wgpu.TextureFormat.rgba16float,
    "rgba32f": wgpu.TextureFormat.rgba32float,
#   "rgba32f": wgpu.TextureFormat.rgba32float,
    "r32f": wgpu.TextureFormat.r32float,
#   "r32f": wgpu.TextureFormat.r32float,
    "r32ui": wgpu.TextureFormat.r32uint,
#   "r32ui": wgpu.TextureFormat.r32uint,
}

# Slang reflection scalar names -> numpy dtypes used to pack uniform values.
UNIFORM_SCALAR_DTYPES: dict[str, type[np.generic]] = {
    "float32": np.float32,
#   "float32": np.float32,
    "int32": np.int32,
#   "int32": np.int32,
    "uint32": np.uint32,
#   "uint32": np.uint32,
}

# Slang reflection scalar names -> struct format characters for fast scalar/vector uniform packing.
UNIFORM_SCALAR_FORMATS: dict[str, str] = {
    "float32": "f",
#   "float32": "f",
    "int32": "i",
#   "int32": "i",
    "uint32": "I",
#   "uint32": "I",
}

class UniformField(typing.NamedTuple):
    # One leaf of the global uniform block: byte offset, numpy scalar type, component count, and struct formats.
#   # One leaf of the global uniform block: byte offset, numpy scalar type, component count, and struct formats.
    offset: int
#   offset: int
    dtype: type[np.generic]
#   dtype: type[np.generic]
    component_count: int
#   component_count: int
    scalar_format: str
#   scalar_format: str
    pack_format: str
#   pack_format: str

class ResourceBinding(typing.NamedTuple):
    # One non-uniform shader parameter: its binding slot and the bind group layout entry describing it.
#   # One non-uniform shader parameter: its binding slot and the bind group layout entry describing it.
    # Combined texture-samplers (Sampler2D, Sampler3D, ...) lower to a texture plus a sampler in the
#   # Combined texture-samplers (Sampler2D, Sampler3D, ...) lower to a texture plus a sampler in the
    # next binding slot, which sampler_binding records.
#   # next binding slot, which sampler_binding records.
    binding: int
#   binding: int
    layout_entry: dict[str, typing.Any]
#   layout_entry: dict[str, typing.Any]
    view_dimension: str | None
#   view_dimension: str | None
    sampler_binding: int | None
#   sampler_binding: int | None

class SlangShader(typing.NamedTuple):
    # Output of a slangc invocation: the WGSL module plus its reflection, flattened for the host side.
#   # Output of a slangc invocation: the WGSL module plus its reflection, flattened for the host side.
    wgsl_code: str
#   wgsl_code: str
    uniform_binding: int | None
#   uniform_binding: int | None
    uniform_size: int
#   uniform_size: int
    uniform_fields: dict[str, UniformField]
#   uniform_fields: dict[str, UniformField]
    resource_bindings: dict[str, ResourceBinding]
#   resource_bindings: dict[str, ResourceBinding]

def flatten_uniform_fields(name: str, type_layout: dict[str, typing.Any], offset: int, fields: dict[str, UniformField]) -> None:
    """
    Recursively expands a reflected uniform type into leaf fields addressed the way moderngl named them:
#   Recursively expands a reflected uniform type into leaf fields addressed the way moderngl named them:
    "uPointLights[3].position", "uMediumVolumes[0].kind", "uTransformView", ...
#   "uPointLights[3].position", "uMediumVolumes[0].kind", "uTransformView", ...
    """
    kind: str = type_layout["kind"]
#   kind: str = type_layout["kind"]
    if kind == "scalar":
#   if kind == "scalar":
        scalar_type: str = type_layout["scalarType"]
#       scalar_type: str = type_layout["scalarType"]
        scalar_format: str = UNIFORM_SCALAR_FORMATS[scalar_type]
#       scalar_format: str = UNIFORM_SCALAR_FORMATS[scalar_type]
        fields[name] = UniformField(offset=offset, dtype=UNIFORM_SCALAR_DTYPES[scalar_type], component_count=1, scalar_format=scalar_format, pack_format=f"<{scalar_format}")
#       fields[name] = UniformField(offset=offset, dtype=UNIFORM_SCALAR_DTYPES[scalar_type], component_count=1, scalar_format=scalar_format, pack_format=f"<{scalar_format}")
    elif kind == "vector":
#   elif kind == "vector":
        scalar_type = type_layout["elementType"]["scalarType"]
#       scalar_type = type_layout["elementType"]["scalarType"]
        scalar_format = UNIFORM_SCALAR_FORMATS[scalar_type]
#       scalar_format = UNIFORM_SCALAR_FORMATS[scalar_type]
        element_count: int = type_layout["elementCount"]
#       element_count: int = type_layout["elementCount"]
        fields[name] = UniformField(offset=offset, dtype=UNIFORM_SCALAR_DTYPES[scalar_type], component_count=element_count, scalar_format=scalar_format, pack_format=f"<{element_count}{scalar_format}")
#       fields[name] = UniformField(offset=offset, dtype=UNIFORM_SCALAR_DTYPES[scalar_type], component_count=element_count, scalar_format=scalar_format, pack_format=f"<{element_count}{scalar_format}")
    elif kind == "matrix":
#   elif kind == "matrix":
        # std140 4x4 float matrices are four contiguous vec4 columns, so the raw 64 bytes upload unchanged.
#       # std140 4x4 float matrices are four contiguous vec4 columns, so the raw 64 bytes upload unchanged.
        if type_layout["rowCount"] != 4 or type_layout["columnCount"] != 4:
#       if type_layout["rowCount"] != 4 or type_layout["columnCount"] != 4:
            raise NotImplementedError(f"Only 4x4 uniform matrices are supported: {name}")
#           raise NotImplementedError(f"Only 4x4 uniform matrices are supported: {name}")
        scalar_type = type_layout["elementType"]["scalarType"]
#       scalar_type = type_layout["elementType"]["scalarType"]
        scalar_format = UNIFORM_SCALAR_FORMATS[scalar_type]
#       scalar_format = UNIFORM_SCALAR_FORMATS[scalar_type]
        fields[name] = UniformField(offset=offset, dtype=UNIFORM_SCALAR_DTYPES[scalar_type], component_count=16, scalar_format=scalar_format, pack_format=f"<16{scalar_format}")
#       fields[name] = UniformField(offset=offset, dtype=UNIFORM_SCALAR_DTYPES[scalar_type], component_count=16, scalar_format=scalar_format, pack_format=f"<16{scalar_format}")
    elif kind == "array":
#   elif kind == "array":
        element_stride: int = type_layout["uniformStride"]
#       element_stride: int = type_layout["uniformStride"]
        for element_index in range(type_layout["elementCount"]):
#       for element_index in range(type_layout["elementCount"]):
            flatten_uniform_fields(name=f"{name}[{element_index}]", type_layout=type_layout["elementType"], offset=offset + element_index * element_stride, fields=fields)
#           flatten_uniform_fields(name=f"{name}[{element_index}]", type_layout=type_layout["elementType"], offset=offset + element_index * element_stride, fields=fields)
    elif kind == "struct":
#   elif kind == "struct":
        for struct_field in type_layout["fields"]:
#       for struct_field in type_layout["fields"]:
            flatten_uniform_fields(name=f"{name}.{struct_field['name']}", type_layout=struct_field["type"], offset=offset + struct_field["binding"]["offset"], fields=fields)
#           flatten_uniform_fields(name=f"{name}.{struct_field['name']}", type_layout=struct_field["type"], offset=offset + struct_field["binding"]["offset"], fields=fields)
    else:
#   else:
        raise NotImplementedError(f"Unsupported uniform type '{kind}' for {name}")
#       raise NotImplementedError(f"Unsupported uniform type '{kind}' for {name}")
    pass
#   pass

def describe_resource(parameter: dict[str, typing.Any]) -> tuple[dict[str, typing.Any], str | None]:
    """
    Translates one reflected resource parameter into a WebGPU bind group layout entry (without
#   Translates one reflected resource parameter into a WebGPU bind group layout entry (without
    binding / visibility, which the program fills in) plus the texture view dimension it expects.
#   binding / visibility, which the program fills in) plus the texture view dimension it expects.
    """
    type_layout: dict[str, typing.Any] = parameter["type"]
#   type_layout: dict[str, typing.Any] = parameter["type"]
    kind: str = type_layout["kind"]
#   kind: str = type_layout["kind"]
    if kind == "samplerState":
#   if kind == "samplerState":
        return {"sampler": {"type": wgpu.SamplerBindingType.filtering}}, None
#       return {"sampler": {"type": wgpu.SamplerBindingType.filtering}}, None
    if kind != "resource":
#   if kind != "resource":
        raise NotImplementedError(f"Unsupported shader parameter '{parameter['name']}' of kind '{kind}'")
#       raise NotImplementedError(f"Unsupported shader parameter '{parameter['name']}' of kind '{kind}'")
    base_shape: str = type_layout["baseShape"]
#   base_shape: str = type_layout["baseShape"]
    access: str = type_layout.get("access", "read")
#   access: str = type_layout.get("access", "read")
    if base_shape == "structuredBuffer":
#   if base_shape == "structuredBuffer":
        buffer_type: str = wgpu.BufferBindingType.storage if access == "readWrite" else wgpu.BufferBindingType.read_only_storage
#       buffer_type: str = wgpu.BufferBindingType.storage if access == "readWrite" else wgpu.BufferBindingType.read_only_storage
        return {"buffer": {"type": buffer_type}}, None
#       return {"buffer": {"type": buffer_type}}, None
    view_dimension: str
#   view_dimension: str
    if base_shape == "texture2D":
#   if base_shape == "texture2D":
        view_dimension = wgpu.TextureViewDimension.d2_array if type_layout.get("array", False) else wgpu.TextureViewDimension.d2
#       view_dimension = wgpu.TextureViewDimension.d2_array if type_layout.get("array", False) else wgpu.TextureViewDimension.d2
    elif base_shape == "texture3D":
#   elif base_shape == "texture3D":
        view_dimension = wgpu.TextureViewDimension.d3
#       view_dimension = wgpu.TextureViewDimension.d3
    else:
#   else:
        raise NotImplementedError(f"Unsupported texture shape '{base_shape}' for {parameter['name']}")
#       raise NotImplementedError(f"Unsupported texture shape '{base_shape}' for {parameter['name']}")
    if access == "read":
#   if access == "read":
        return {"texture": {"sample_type": wgpu.TextureSampleType.float, "view_dimension": view_dimension}}, view_dimension
#       return {"texture": {"sample_type": wgpu.TextureSampleType.float, "view_dimension": view_dimension}}, view_dimension
    storage_access: str = wgpu.StorageTextureAccess.write_only if access == "write" else wgpu.StorageTextureAccess.read_write
#   storage_access: str = wgpu.StorageTextureAccess.write_only if access == "write" else wgpu.StorageTextureAccess.read_write
    return {"storage_texture": {"access": storage_access, "format": STORAGE_TEXTURE_FORMATS[parameter["format"]], "view_dimension": view_dimension}}, view_dimension
#   return {"storage_texture": {"access": storage_access, "format": STORAGE_TEXTURE_FORMATS[parameter["format"]], "view_dimension": view_dimension}}, view_dimension

def compute_stages(file_name: str) -> list[tuple[str, str, str]]:
    # The (file name, entry point, stage) list of a compute program (see ComputeProgram).
#   # The (file name, entry point, stage) list of a compute program (see ComputeProgram).
    return [(file_name, "computeMain", "compute")]
#   return [(file_name, "computeMain", "compute")]

def render_stages(vertex_file_name: str, fragment_file_name: str) -> list[tuple[str, str, str]]:
    # The (file name, entry point, stage) list of a vertex + fragment program (see RenderProgram).
#   # The (file name, entry point, stage) list of a vertex + fragment program (see RenderProgram).
    return [(vertex_file_name, "vertexMain", "vertex"), (fragment_file_name, "fragmentMain", "fragment")]
#   return [(vertex_file_name, "vertexMain", "vertex"), (fragment_file_name, "fragmentMain", "fragment")]

# slangc runs started ahead of time by prefetch_slang, keyed by (shader_dir, stages), until compile_slang collects them.
prefetched_shaders: dict[tuple[str, tuple[tuple[str, str, str], ...]], concurrent.futures.Future[SlangShader]] = {}

def compute_shader_cache_key(shader_dir: pl.Path, stages: list[tuple[str, str, str]]) -> str:
    # Content hash of slangc binary metadata, stage list, and every .slang file in shader_dir so edits to any imported module invalidate cleanly.
#   # Content hash of slangc binary metadata, stage list, and every .slang file in shader_dir so edits to any imported module invalidate cleanly.
    hasher = hashlib.sha256()
#   hasher = hashlib.sha256()
    hasher.update(SHADER_CACHE_VERSION.encode("utf-8"))
#   hasher.update(SHADER_CACHE_VERSION.encode("utf-8"))
    hasher.update(str(SLANGC_PATH).encode("utf-8"))
#   hasher.update(str(SLANGC_PATH).encode("utf-8"))
    try:
#   try:
        slangc_stat = SLANGC_PATH.stat()
#       slangc_stat = SLANGC_PATH.stat()
        hasher.update(f":{slangc_stat.st_size}:{slangc_stat.st_mtime_ns}".encode("utf-8"))
#       hasher.update(f":{slangc_stat.st_size}:{slangc_stat.st_mtime_ns}".encode("utf-8"))
    except OSError:
#   except OSError:
        pass
#       pass
    hasher.update(json.dumps(stages).encode("utf-8"))
#   hasher.update(json.dumps(stages).encode("utf-8"))
    for slang_file in sorted(shader_dir.glob("*.slang"), key=lambda path_item: path_item.name):
#   for slang_file in sorted(shader_dir.glob("*.slang"), key=lambda path_item: path_item.name):
        hasher.update(b"\0")
#       hasher.update(b"\0")
        hasher.update(slang_file.name.encode("utf-8"))
#       hasher.update(slang_file.name.encode("utf-8"))
        hasher.update(b"\0")
#       hasher.update(b"\0")
        hasher.update(slang_file.read_bytes())
#       hasher.update(slang_file.read_bytes())
    return hasher.hexdigest()
#   return hasher.hexdigest()

def build_slang_shader(wgsl_code: str, reflection: dict[str, typing.Any]) -> SlangShader:
    # Loose global "uniform" declarations are gathered by Slang into one constant buffer, whose slot
#   # Loose global "uniform" declarations are gathered by Slang into one constant buffer, whose slot
    # globalScope reports; every other parameter carries its own binding slot.
#   # globalScope reports; every other parameter carries its own binding slot.
    uniform_fields: dict[str, UniformField] = {}
#   uniform_fields: dict[str, UniformField] = {}
    resource_bindings: dict[str, ResourceBinding] = {}
#   resource_bindings: dict[str, ResourceBinding] = {}
    uniform_size: int = 0
#   uniform_size: int = 0
    for parameter in reflection["parameters"]:
#   for parameter in reflection["parameters"]:
        parameter_binding: dict[str, typing.Any] = parameter["binding"]
#       parameter_binding: dict[str, typing.Any] = parameter["binding"]
        if parameter_binding["kind"] == "uniform":
#       if parameter_binding["kind"] == "uniform":
            flatten_uniform_fields(name=parameter["name"], type_layout=parameter["type"], offset=parameter_binding["offset"], fields=uniform_fields)
#           flatten_uniform_fields(name=parameter["name"], type_layout=parameter["type"], offset=parameter_binding["offset"], fields=uniform_fields)
            uniform_size = max(uniform_size, parameter_binding["offset"] + parameter_binding["size"])
#           uniform_size = max(uniform_size, parameter_binding["offset"] + parameter_binding["size"])
        else:
#       else:
            layout_entry, view_dimension = describe_resource(parameter=parameter)
#           layout_entry, view_dimension = describe_resource(parameter=parameter)
            sampler_binding: int | None = parameter_binding["index"] + 1 if parameter["type"].get("combined", False) else None
#           sampler_binding: int | None = parameter_binding["index"] + 1 if parameter["type"].get("combined", False) else None
            resource_bindings[parameter["name"]] = ResourceBinding(binding=parameter_binding["index"], layout_entry=layout_entry, view_dimension=view_dimension, sampler_binding=sampler_binding)
#           resource_bindings[parameter["name"]] = ResourceBinding(binding=parameter_binding["index"], layout_entry=layout_entry, view_dimension=view_dimension, sampler_binding=sampler_binding)
    uniform_binding: int | None = None
#   uniform_binding: int | None = None
    if uniform_fields:
#   if uniform_fields:
        uniform_binding = reflection["globalScope"]["binding"]["index"]
#       uniform_binding = reflection["globalScope"]["binding"]["index"]
    # Uniform buffer bindings must be a multiple of 16 bytes.
#   # Uniform buffer bindings must be a multiple of 16 bytes.
    uniform_size = (uniform_size + 15) // 16 * 16
#   uniform_size = (uniform_size + 15) // 16 * 16

    return SlangShader(
#   return SlangShader(
        wgsl_code=wgsl_code,
#       wgsl_code=wgsl_code,
        uniform_binding=uniform_binding,
#       uniform_binding=uniform_binding,
        uniform_size=uniform_size,
#       uniform_size=uniform_size,
        uniform_fields=uniform_fields,
#       uniform_fields=uniform_fields,
        resource_bindings=resource_bindings,
#       resource_bindings=resource_bindings,
    )
#   )

def prefetch_slang(shader_dir: pl.Path, programs: list[list[tuple[str, str, str]]]) -> None:
    """
    Starts slangc for every listed program at once, each on its own background thread. Every compile is a separate
#   Starts slangc for every listed program at once, each on its own background thread. Every compile is a separate
    slangc process, so they run in parallel and start-up pays for the slowest program instead of the sum of all of
#   slangc process, so they run in parallel and start-up pays for the slowest program instead of the sum of all of
    them -- and the caller keeps creating the device and window meanwhile. compile_slang picks the results up.
#   them -- and the caller keeps creating the device and window meanwhile. compile_slang picks the results up.
    """
    resolved_dir_key: str = str(shader_dir.resolve())
#   resolved_dir_key: str = str(shader_dir.resolve())
    executor: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(programs)), thread_name_prefix="slangc")
#   executor: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(programs)), thread_name_prefix="slangc")
    for stages in programs:
#   for stages in programs:
        prefetch_key: tuple[str, tuple[tuple[str, str, str], ...]] = (resolved_dir_key, tuple(stages))
#       prefetch_key: tuple[str, tuple[tuple[str, str, str], ...]] = (resolved_dir_key, tuple(stages))
        if prefetch_key not in prefetched_shaders:
#       if prefetch_key not in prefetched_shaders:
            prefetched_shaders[prefetch_key] = executor.submit(run_slangc, shader_dir, stages)
#           prefetched_shaders[prefetch_key] = executor.submit(run_slangc, shader_dir, stages)
    executor.shutdown(wait=False)
#   executor.shutdown(wait=False)
    pass
#   pass

def compile_slang(shader_dir: pl.Path, stages: list[tuple[str, str, str]]) -> SlangShader:
    """
    Compiles one shader program to WGSL with slangc, or collects the result prefetch_slang already started for it
#   Compiles one shader program to WGSL with slangc, or collects the result prefetch_slang already started for it
    (re-raising its compile error, if any). Each stage is (file name, entry point, stage).
#   (re-raising its compile error, if any). Each stage is (file name, entry point, stage).
    """
    prefetched_shader: concurrent.futures.Future[SlangShader] | None = prefetched_shaders.pop((str(shader_dir.resolve()), tuple(stages)), None)
#   prefetched_shader: concurrent.futures.Future[SlangShader] | None = prefetched_shaders.pop((str(shader_dir.resolve()), tuple(stages)), None)
    if prefetched_shader is not None:
#   if prefetched_shader is not None:
        return prefetched_shader.result()
#       return prefetched_shader.result()
    return run_slangc(shader_dir=shader_dir, stages=stages)
#   return run_slangc(shader_dir=shader_dir, stages=stages)

def run_slangc(shader_dir: pl.Path, stages: list[tuple[str, str, str]]) -> SlangShader:
    """
    Compiles one shader program to WGSL with slangc. Each stage is (file name, entry point, stage);
#   Compiles one shader program to WGSL with slangc. Each stage is (file name, entry point, stage);
    a vertex and fragment file are compiled together so they share one parameter layout.
#   a vertex and fragment file are compiled together so they share one parameter layout.
    "import module_name;" declarations resolve module_name.slang against shader_dir.
#   "import module_name;" declarations resolve module_name.slang against shader_dir.
    """
    cache_path: pl.Path | None = None
#   cache_path: pl.Path | None = None
    try:
#   try:
        cache_key: str = compute_shader_cache_key(shader_dir=shader_dir, stages=stages)
#       cache_key: str = compute_shader_cache_key(shader_dir=shader_dir, stages=stages)
        cache_path = SHADER_CACHE_DIR / f"{cache_key}.json"
#       cache_path = SHADER_CACHE_DIR / f"{cache_key}.json"
        if cache_path.is_file():
#       if cache_path.is_file():
            cached_payload: dict[str, typing.Any] = json.loads(cache_path.read_text(encoding="utf-8"))
#           cached_payload: dict[str, typing.Any] = json.loads(cache_path.read_text(encoding="utf-8"))
            return build_slang_shader(wgsl_code=cached_payload["wgsl"], reflection=cached_payload["reflection"])
#           return build_slang_shader(wgsl_code=cached_payload["wgsl"], reflection=cached_payload["reflection"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
#   except (OSError, json.JSONDecodeError, KeyError, TypeError):
        pass
#       pass

    with tempfile.TemporaryDirectory() as temporary_dir:
#   with tempfile.TemporaryDirectory() as temporary_dir:
        wgsl_path: pl.Path = pl.Path(temporary_dir) / "program.wgsl"
#       wgsl_path: pl.Path = pl.Path(temporary_dir) / "program.wgsl"
        reflection_path: pl.Path = pl.Path(temporary_dir) / "program.json"
#       reflection_path: pl.Path = pl.Path(temporary_dir) / "program.json"
        command: list[str] = [str(SLANGC_PATH)]
#       command: list[str] = [str(SLANGC_PATH)]
        command += [str(shader_dir / file_name) for file_name, _, _ in stages]
#       command += [str(shader_dir / file_name) for file_name, _, _ in stages]
        for _, entry_point, stage in stages:
#       for _, entry_point, stage in stages:
            command += ["-entry", entry_point, "-stage", stage]
#           command += ["-entry", entry_point, "-stage", stage]
        # Warning 41018 (out parameter left unset on an early return) is disabled: the shaders keep the
#       # Warning 41018 (out parameter left unset on an early return) is disabled: the shaders keep the
        # GLSL convention of leaving out parameters undefined on the paths whose callers never read them.
#       # GLSL convention of leaving out parameters undefined on the paths whose callers never read them.
        command += ["-target", "wgsl", "-I", str(shader_dir), "-warnings-disable", "41018", "-o", str(wgsl_path), "-reflection-json", str(reflection_path)]
#       command += ["-target", "wgsl", "-I", str(shader_dir), "-warnings-disable", "41018", "-o", str(wgsl_path), "-reflection-json", str(reflection_path)]
        completed: subprocess.CompletedProcess[str] = subprocess.run(command, capture_output=True, text=True)
#       completed: subprocess.CompletedProcess[str] = subprocess.run(command, capture_output=True, text=True)
        diagnostics: str = (completed.stdout + completed.stderr).strip()
#       diagnostics: str = (completed.stdout + completed.stderr).strip()
        if completed.returncode != 0:
#       if completed.returncode != 0:
            raise RuntimeError(f"slangc failed for {[file_name for file_name, _, _ in stages]}:\n{diagnostics}")
#           raise RuntimeError(f"slangc failed for {[file_name for file_name, _, _ in stages]}:\n{diagnostics}")
        if diagnostics:
#       if diagnostics:
            print(f"[SLANG] {[file_name for file_name, _, _ in stages]}:\n{diagnostics}")
#           print(f"[SLANG] {[file_name for file_name, _, _ in stages]}:\n{diagnostics}")
        wgsl_code: str = wgsl_path.read_text(encoding="utf-8")
#       wgsl_code: str = wgsl_path.read_text(encoding="utf-8")
        # Slang opens a program that uses subgroup (wave) operations with the standard "enable subgroups;" directive,
#       # Slang opens a program that uses subgroup (wave) operations with the standard "enable subgroups;" directive,
        # which this wgpu's WGSL front end (naga) does not parse yet. naga gates the same builtins on the device's
#       # which this wgpu's WGSL front end (naga) does not parse yet. naga gates the same builtins on the device's
        # "subgroup" feature instead, so the directive is dropped and the operations themselves are left untouched.
#       # "subgroup" feature instead, so the directive is dropped and the operations themselves are left untouched.
        wgsl_code = wgsl_code.replace("enable subgroups;\n", "", 1)
#       wgsl_code = wgsl_code.replace("enable subgroups;\n", "", 1)
        reflection: dict[str, typing.Any] = json.loads(reflection_path.read_text(encoding="utf-8"))
#       reflection: dict[str, typing.Any] = json.loads(reflection_path.read_text(encoding="utf-8"))

    if cache_path is not None:
#   if cache_path is not None:
        try:
#       try:
            SHADER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
#           SHADER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            temp_fd, temp_name = tempfile.mkstemp(dir=str(SHADER_CACHE_DIR), suffix=".tmp")
#           temp_fd, temp_name = tempfile.mkstemp(dir=str(SHADER_CACHE_DIR), suffix=".tmp")
            try:
#           try:
                with os.fdopen(temp_fd, "w", encoding="utf-8") as temp_file:
#               with os.fdopen(temp_fd, "w", encoding="utf-8") as temp_file:
                    json.dump({"wgsl": wgsl_code, "reflection": reflection}, temp_file)
#                   json.dump({"wgsl": wgsl_code, "reflection": reflection}, temp_file)
                os.replace(temp_name, cache_path)
#               os.replace(temp_name, cache_path)
            except BaseException:
#           except BaseException:
                if os.path.exists(temp_name):
#               if os.path.exists(temp_name):
                    os.unlink(temp_name)
#                   os.unlink(temp_name)
                raise
#               raise
        except OSError:
#       except OSError:
            pass
#           pass

    return build_slang_shader(wgsl_code=wgsl_code, reflection=reflection)
#   return build_slang_shader(wgsl_code=wgsl_code, reflection=reflection)

class ShaderProgram:
    # A compiled Slang program and its single bind group layout (group 0). Global uniforms are staged
#   # A compiled Slang program and its single bind group layout (group 0). Global uniforms are staged
    # on the CPU through program["uName"] = value, exactly like moderngl, and uploaded when the program
#   # on the CPU through program["uName"] = value, exactly like moderngl, and uploaded when the program
    # records its work. Resources are bound by their shader names from a name -> GPU object mapping.
#   # records its work. Resources are bound by their shader names from a name -> GPU object mapping.
    # Bind groups kept per program before the cache is reset (a frame uses at most a handful).
#   # Bind groups kept per program before the cache is reset (a frame uses at most a handful).
    bind_group_cache_limit: int = 32
#   bind_group_cache_limit: int = 32

    def __init__(self, device: wgpu.GPUDevice, shader_dir: pl.Path, stages: list[tuple[str, str, str]], label: str) -> None:
#   def __init__(self, device: wgpu.GPUDevice, shader_dir: pl.Path, stages: list[tuple[str, str, str]], label: str) -> None:
        self.device: wgpu.GPUDevice = device
#       self.device: wgpu.GPUDevice = device
        self.label: str = label
#       self.label: str = label
        self.shader: SlangShader = compile_slang(shader_dir=shader_dir, stages=stages)
#       self.shader: SlangShader = compile_slang(shader_dir=shader_dir, stages=stages)
        self.shader_module: wgpu.GPUShaderModule = device.create_shader_module(label=label, code=self.shader.wgsl_code)
#       self.shader_module: wgpu.GPUShaderModule = device.create_shader_module(label=label, code=self.shader.wgsl_code)
        self.is_compute: bool = any(stage == "compute" for _, _, stage in stages)
#       self.is_compute: bool = any(stage == "compute" for _, _, stage in stages)

        layout_entries: list[dict[str, typing.Any]] = []
#       layout_entries: list[dict[str, typing.Any]] = []
        if self.shader.uniform_binding is not None:
#       if self.shader.uniform_binding is not None:
            layout_entries.append({
#           layout_entries.append({
                "binding": self.shader.uniform_binding,
#               "binding": self.shader.uniform_binding,
                "visibility": self.get_visibility(layout_entry={"buffer": {"type": wgpu.BufferBindingType.uniform}}),
#               "visibility": self.get_visibility(layout_entry={"buffer": {"type": wgpu.BufferBindingType.uniform}}),
                "buffer": {"type": wgpu.BufferBindingType.uniform},
#               "buffer": {"type": wgpu.BufferBindingType.uniform},
            })
#           })
        for resource_binding in self.shader.resource_bindings.values():
#       for resource_binding in self.shader.resource_bindings.values():
            layout_entries.append({
#           layout_entries.append({
                "binding": resource_binding.binding,
#               "binding": resource_binding.binding,
                "visibility": self.get_visibility(layout_entry=resource_binding.layout_entry),
#               "visibility": self.get_visibility(layout_entry=resource_binding.layout_entry),
                **resource_binding.layout_entry,
#               **resource_binding.layout_entry,
            })
#           })
            if resource_binding.sampler_binding is not None:
#           if resource_binding.sampler_binding is not None:
                layout_entries.append({
#               layout_entries.append({
                    "binding": resource_binding.sampler_binding,
#                   "binding": resource_binding.sampler_binding,
                    "visibility": self.get_visibility(layout_entry=resource_binding.layout_entry),
#                   "visibility": self.get_visibility(layout_entry=resource_binding.layout_entry),
                    "sampler": {"type": wgpu.SamplerBindingType.filtering},
#                   "sampler": {"type": wgpu.SamplerBindingType.filtering},
                })
#               })
        self.bind_group_layout: wgpu.GPUBindGroupLayout = device.create_bind_group_layout(label=label, entries=layout_entries)
#       self.bind_group_layout: wgpu.GPUBindGroupLayout = device.create_bind_group_layout(label=label, entries=layout_entries)
        self.pipeline_layout: wgpu.GPUPipelineLayout = device.create_pipeline_layout(label=label, bind_group_layouts=[self.bind_group_layout])
#       self.pipeline_layout: wgpu.GPUPipelineLayout = device.create_pipeline_layout(label=label, bind_group_layouts=[self.bind_group_layout])

        self.uniform_data: bytearray = bytearray(self.shader.uniform_size)
#       self.uniform_data: bytearray = bytearray(self.shader.uniform_size)
        self.uniforms_dirty: bool = True
#       self.uniforms_dirty: bool = True
        self.uniform_buffer: wgpu.GPUBuffer | None = None
#       self.uniform_buffer: wgpu.GPUBuffer | None = None
        if self.shader.uniform_binding is not None:
#       if self.shader.uniform_binding is not None:
            self.uniform_buffer = device.create_buffer(label=label, size=self.shader.uniform_size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
#           self.uniform_buffer = device.create_buffer(label=label, size=self.shader.uniform_size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        # Bind groups already built, keyed by the identity of the objects they bind (see create_bind_group).
#       # Bind groups already built, keyed by the identity of the objects they bind (see create_bind_group).
        self.bind_group_cache: dict[tuple[int, ...], tuple[wgpu.GPUBindGroup, list[typing.Any]]] = {}
#       self.bind_group_cache: dict[tuple[int, ...], tuple[wgpu.GPUBindGroup, list[typing.Any]]] = {}
        pass
#       pass

    def get_visibility(self, layout_entry: dict[str, typing.Any]) -> int:
#   def get_visibility(self, layout_entry: dict[str, typing.Any]) -> int:
        if self.is_compute:
#       if self.is_compute:
            return int(wgpu.ShaderStage.COMPUTE)
#           return int(wgpu.ShaderStage.COMPUTE)
        # Vertex shaders may not access writable storage, so those stay fragment-only.
#       # Vertex shaders may not access writable storage, so those stay fragment-only.
        is_writable_storage: bool = layout_entry.get("buffer", {}).get("type") == wgpu.BufferBindingType.storage or "storage_texture" in layout_entry
#       is_writable_storage: bool = layout_entry.get("buffer", {}).get("type") == wgpu.BufferBindingType.storage or "storage_texture" in layout_entry
        if is_writable_storage:
#       if is_writable_storage:
            return int(wgpu.ShaderStage.FRAGMENT)
#           return int(wgpu.ShaderStage.FRAGMENT)
        return int(wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT)
#       return int(wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT)

    def __contains__(self, name: str) -> bool:
#   def __contains__(self, name: str) -> bool:
        return name in self.shader.uniform_fields
#       return name in self.shader.uniform_fields

    def __setitem__(self, name: str, value: typing.Any) -> None:
#   def __setitem__(self, name: str, value: typing.Any) -> None:
        # Booleans pack as 0 / 1 into the int uniforms that stand in for GLSL bool (WGSL forbids bool in uniform buffers).
#       # Booleans pack as 0 / 1 into the int uniforms that stand in for GLSL bool (WGSL forbids bool in uniform buffers).
        # Fast-path scalar and small tuple/list uniforms through struct.pack_into to avoid per-field numpy array allocations.
#       # Fast-path scalar and small tuple/list uniforms through struct.pack_into to avoid per-field numpy array allocations.
        field: UniformField = self.shader.uniform_fields[name]
#       field: UniformField = self.shader.uniform_fields[name]
        if field.component_count == 1 and isinstance(value, (int, float, bool, np.number, np.bool_)):
#       if field.component_count == 1 and isinstance(value, (int, float, bool, np.number, np.bool_)):
            if field.scalar_format == "f":
#           if field.scalar_format == "f":
                struct.pack_into("<f", self.uniform_data, field.offset, float(value))
#               struct.pack_into("<f", self.uniform_data, field.offset, float(value))
            elif field.scalar_format == "i":
#           elif field.scalar_format == "i":
                struct.pack_into("<i", self.uniform_data, field.offset, int(value))
#               struct.pack_into("<i", self.uniform_data, field.offset, int(value))
            else:
#           else:
                struct.pack_into("<I", self.uniform_data, field.offset, int(value) & 0xFFFFFFFF)
#               struct.pack_into("<I", self.uniform_data, field.offset, int(value) & 0xFFFFFFFF)
            self.uniforms_dirty = True
#           self.uniforms_dirty = True
            return
#           return
        if field.component_count <= 4 and isinstance(value, (tuple, list)) and len(value) == field.component_count:
#       if field.component_count <= 4 and isinstance(value, (tuple, list)) and len(value) == field.component_count:
            if field.scalar_format == "f":
#           if field.scalar_format == "f":
                struct.pack_into(field.pack_format, self.uniform_data, field.offset, *value)
#               struct.pack_into(field.pack_format, self.uniform_data, field.offset, *value)
            elif field.scalar_format == "i":
#           elif field.scalar_format == "i":
                struct.pack_into(field.pack_format, self.uniform_data, field.offset, *(int(component) for component in value))
#               struct.pack_into(field.pack_format, self.uniform_data, field.offset, *(int(component) for component in value))
            else:
#           else:
                struct.pack_into(field.pack_format, self.uniform_data, field.offset, *(int(component) & 0xFFFFFFFF for component in value))
#               struct.pack_into(field.pack_format, self.uniform_data, field.offset, *(int(component) & 0xFFFFFFFF for component in value))
            self.uniforms_dirty = True
#           self.uniforms_dirty = True
            return
#           return
        if isinstance(value, np.ndarray) and value.size == field.component_count and value.dtype == field.dtype:
#       if isinstance(value, np.ndarray) and value.size == field.component_count and value.dtype == field.dtype:
            if field.offset + value.nbytes > len(self.uniform_data):
#           if field.offset + value.nbytes > len(self.uniform_data):
                raise ValueError(f"{self.label}: uniform '{name}' exceeds uniform buffer bounds")
#               raise ValueError(f"{self.label}: uniform '{name}' exceeds uniform buffer bounds")
            self.uniform_data[field.offset:field.offset + value.nbytes] = value.tobytes()
#           self.uniform_data[field.offset:field.offset + value.nbytes] = value.tobytes()
            self.uniforms_dirty = True
#           self.uniforms_dirty = True
            return
#           return
        packed: npt.NDArray[typing.Any] = np.asarray(value, dtype=field.dtype).reshape(-1)
#       packed: npt.NDArray[typing.Any] = np.asarray(value, dtype=field.dtype).reshape(-1)
        if packed.size != field.component_count:
#       if packed.size != field.component_count:
            raise ValueError(f"{self.label}: uniform '{name}' expects {field.component_count} components, got {packed.size}")
#           raise ValueError(f"{self.label}: uniform '{name}' expects {field.component_count} components, got {packed.size}")
        if field.offset + packed.nbytes > len(self.uniform_data):
#       if field.offset + packed.nbytes > len(self.uniform_data):
            raise ValueError(f"{self.label}: uniform '{name}' exceeds uniform buffer bounds")
#           raise ValueError(f"{self.label}: uniform '{name}' exceeds uniform buffer bounds")
        self.uniform_data[field.offset:field.offset + packed.nbytes] = packed.tobytes()
#       self.uniform_data[field.offset:field.offset + packed.nbytes] = packed.tobytes()
        self.uniforms_dirty = True
#       self.uniforms_dirty = True
        pass
#       pass

    def write(self, name: str, data: bytes) -> None:
#   def write(self, name: str, data: bytes) -> None:
        # Raw byte upload, the counterpart of moderngl's Uniform.write (used for matrices).
#       # Raw byte upload, the counterpart of moderngl's Uniform.write (used for matrices).
        field: UniformField = self.shader.uniform_fields[name]
#       field: UniformField = self.shader.uniform_fields[name]
        if len(data) != field.component_count * 4:
#       if len(data) != field.component_count * 4:
            raise ValueError(f"{self.label}: uniform '{name}' expects {field.component_count * 4} bytes, got {len(data)}")
#           raise ValueError(f"{self.label}: uniform '{name}' expects {field.component_count * 4} bytes, got {len(data)}")
        if field.offset + len(data) > len(self.uniform_data):
#       if field.offset + len(data) > len(self.uniform_data):
            raise ValueError(f"{self.label}: uniform '{name}' exceeds uniform buffer bounds")
#           raise ValueError(f"{self.label}: uniform '{name}' exceeds uniform buffer bounds")
        self.uniform_data[field.offset:field.offset + len(data)] = data
#       self.uniform_data[field.offset:field.offset + len(data)] = data
        self.uniforms_dirty = True
#       self.uniforms_dirty = True
        pass
#       pass

    def upload_uniforms(self) -> None:
#   def upload_uniforms(self) -> None:
        # queue.write_buffer is ordered before the next submit, so a program recorded at most once per
#       # queue.write_buffer is ordered before the next submit, so a program recorded at most once per
        # submission always sees the values staged for it. Unchanged blocks skip the upload.
#       # submission always sees the values staged for it. Unchanged blocks skip the upload.
        if self.uniform_buffer is not None and self.uniforms_dirty:
#       if self.uniform_buffer is not None and self.uniforms_dirty:
            self.device.queue.write_buffer(self.uniform_buffer, 0, self.uniform_data)
#           self.device.queue.write_buffer(self.uniform_buffer, 0, self.uniform_data)
            self.uniforms_dirty = False
#           self.uniforms_dirty = False
        pass
#       pass

    def clear_bind_group_cache(self) -> None:
#   def clear_bind_group_cache(self) -> None:
        # Drops cached bind groups and the GPU resource references they pin (called on scene switches).
#       # Drops cached bind groups and the GPU resource references they pin (called on scene switches).
        self.bind_group_cache.clear()
#       self.bind_group_cache.clear()
        pass
#       pass

    def create_bind_group(self, resources: dict[str, typing.Any]) -> wgpu.GPUBindGroup:
#   def create_bind_group(self, resources: dict[str, typing.Any]) -> wgpu.GPUBindGroup:
        # Picks every resource the program declares out of the shared name -> object mapping. Textures
#       # Picks every resource the program declares out of the shared name -> object mapping. Textures
        # may be given as GPUTexture; a view of the dimension the shader expects is created for them.
#       # may be given as GPUTexture; a view of the dimension the shader expects is created for them.
        # Combined texture-samplers take a (texture, sampler) pair. A plain texture also accepts such a
#       # Combined texture-samplers take a (texture, sampler) pair. A plain texture also accepts such a
        # pair (its sampler is ignored), so one mapping serves passes that sample and passes that load.
#       # pair (its sampler is ignored), so one mapping serves passes that sample and passes that load.
        #
#       #
        # What a pass binds rarely changes from one frame to the next (only the ping-pong pairs alternate, and a scene
#       # What a pass binds rarely changes from one frame to the next (only the ping-pong pairs alternate, and a scene
        # switch replaces the scene buffers), so bind groups -- and the texture views inside them -- are reused, keyed by
#       # switch replaces the scene buffers), so bind groups -- and the texture views inside them -- are reused, keyed by
        # the identity of the bound objects. A cache entry keeps those objects referenced, so no id() in a live key can
#       # the identity of the bound objects. A cache entry keeps those objects referenced, so no id() in a live key can
        # be recycled for a different object; the cache is simply dropped if scene switches ever grow it past the limit.
#       # be recycled for a different object; the cache is simply dropped if scene switches ever grow it past the limit.
        bound_objects: list[typing.Any] = []
#       bound_objects: list[typing.Any] = []
        for name in self.shader.resource_bindings:
#       for name in self.shader.resource_bindings:
            bound_resource: typing.Any = resources.get(name)
#           bound_resource: typing.Any = resources.get(name)
            if isinstance(bound_resource, tuple):
#           if isinstance(bound_resource, tuple):
                bound_objects.extend(bound_resource)
#               bound_objects.extend(bound_resource)
            else:
#           else:
                bound_objects.append(bound_resource)
#               bound_objects.append(bound_resource)
        cache_key: tuple[int, ...] = tuple(id(bound_object) for bound_object in bound_objects)
#       cache_key: tuple[int, ...] = tuple(id(bound_object) for bound_object in bound_objects)
        cached_bind_group: tuple[wgpu.GPUBindGroup, list[typing.Any]] | None = self.bind_group_cache.get(cache_key)
#       cached_bind_group: tuple[wgpu.GPUBindGroup, list[typing.Any]] | None = self.bind_group_cache.get(cache_key)
        if cached_bind_group is not None:
#       if cached_bind_group is not None:
            return cached_bind_group[0]
#           return cached_bind_group[0]

        entries: list[dict[str, typing.Any]] = []
#       entries: list[dict[str, typing.Any]] = []
        if self.uniform_buffer is not None:
#       if self.uniform_buffer is not None:
            entries.append({"binding": self.shader.uniform_binding, "resource": {"buffer": self.uniform_buffer, "offset": 0, "size": self.uniform_buffer.size}})
#           entries.append({"binding": self.shader.uniform_binding, "resource": {"buffer": self.uniform_buffer, "offset": 0, "size": self.uniform_buffer.size}})
        for name, resource_binding in self.shader.resource_bindings.items():
#       for name, resource_binding in self.shader.resource_bindings.items():
            if resources.get(name) is None:
#           if resources.get(name) is None:
                raise RuntimeError(f"{self.label}: no resource bound for shader parameter '{name}'")
#               raise RuntimeError(f"{self.label}: no resource bound for shader parameter '{name}'")
            resource: typing.Any = resources[name]
#           resource: typing.Any = resources[name]
            if resource_binding.sampler_binding is not None:
#           if resource_binding.sampler_binding is not None:
                texture, sampler = resource
#               texture, sampler = resource
                entries.append({"binding": resource_binding.sampler_binding, "resource": sampler})
#               entries.append({"binding": resource_binding.sampler_binding, "resource": sampler})
                resource = texture
#               resource = texture
            elif isinstance(resource, tuple):
#           elif isinstance(resource, tuple):
                resource = resource[0]
#               resource = resource[0]
            if isinstance(resource, wgpu.GPUBuffer):
#           if isinstance(resource, wgpu.GPUBuffer):
                resource = {"buffer": resource, "offset": 0, "size": resource.size}
#               resource = {"buffer": resource, "offset": 0, "size": resource.size}
            elif isinstance(resource, wgpu.GPUTexture):
#           elif isinstance(resource, wgpu.GPUTexture):
                resource = resource.create_view(dimension=resource_binding.view_dimension)
#               resource = resource.create_view(dimension=resource_binding.view_dimension)
            entries.append({"binding": resource_binding.binding, "resource": resource})
#           entries.append({"binding": resource_binding.binding, "resource": resource})
        bind_group: wgpu.GPUBindGroup = self.device.create_bind_group(label=self.label, layout=self.bind_group_layout, entries=entries)
#       bind_group: wgpu.GPUBindGroup = self.device.create_bind_group(label=self.label, layout=self.bind_group_layout, entries=entries)
        if len(self.bind_group_cache) >= self.bind_group_cache_limit:
#       if len(self.bind_group_cache) >= self.bind_group_cache_limit:
            self.bind_group_cache.clear()
#           self.bind_group_cache.clear()
        self.bind_group_cache[cache_key] = (bind_group, bound_objects)
#       self.bind_group_cache[cache_key] = (bind_group, bound_objects)
        return bind_group
#       return bind_group

class ComputeProgram(ShaderProgram):
    # Compute counterpart of moderngl's ComputeShader. run() records one dispatch into the frame's
#   # Compute counterpart of moderngl's ComputeShader. run() records one dispatch into the frame's
    # command encoder; WebGPU inserts the memory barriers between passes that GL needed explicitly.
#   # command encoder; WebGPU inserts the memory barriers between passes that GL needed explicitly.
    def __init__(self, device: wgpu.GPUDevice, shader_dir: pl.Path, file_name: str) -> None:
#   def __init__(self, device: wgpu.GPUDevice, shader_dir: pl.Path, file_name: str) -> None:
        super().__init__(device=device, shader_dir=shader_dir, stages=compute_stages(file_name=file_name), label=file_name)
#       super().__init__(device=device, shader_dir=shader_dir, stages=compute_stages(file_name=file_name), label=file_name)
        self.pipeline: wgpu.GPUComputePipeline = device.create_compute_pipeline(
#       self.pipeline: wgpu.GPUComputePipeline = device.create_compute_pipeline(
            label=file_name,
#           label=file_name,
            layout=self.pipeline_layout,
#           layout=self.pipeline_layout,
            compute={"module": self.shader_module, "entry_point": "computeMain"},
#           compute={"module": self.shader_module, "entry_point": "computeMain"},
        )
#       )
        pass
#       pass

    def run(self, command_encoder: wgpu.GPUCommandEncoder, resources: dict[str, typing.Any], group_x: int = 1, group_y: int = 1, group_z: int = 1) -> None:
#   def run(self, command_encoder: wgpu.GPUCommandEncoder, resources: dict[str, typing.Any], group_x: int = 1, group_y: int = 1, group_z: int = 1) -> None:
        self.upload_uniforms()
#       self.upload_uniforms()
        bind_group: wgpu.GPUBindGroup = self.create_bind_group(resources=resources)
#       bind_group: wgpu.GPUBindGroup = self.create_bind_group(resources=resources)
        compute_pass: wgpu.GPUComputePassEncoder = command_encoder.begin_compute_pass(label=self.label)
#       compute_pass: wgpu.GPUComputePassEncoder = command_encoder.begin_compute_pass(label=self.label)
        compute_pass.set_pipeline(self.pipeline)
#       compute_pass.set_pipeline(self.pipeline)
        compute_pass.set_bind_group(0, bind_group)
#       compute_pass.set_bind_group(0, bind_group)
        compute_pass.dispatch_workgroups(group_x, group_y, group_z)
#       compute_pass.dispatch_workgroups(group_x, group_y, group_z)
        compute_pass.end()
#       compute_pass.end()
        pass
#       pass

class RenderProgram(ShaderProgram):
    # Vertex + fragment program (the vertexMain / fragmentMain entry points of two .slang files)
#   # Vertex + fragment program (the vertexMain / fragmentMain entry points of two .slang files)
    # baked into a render pipeline for fixed vertex buffer layouts and attachment formats.
#   # baked into a render pipeline for fixed vertex buffer layouts and attachment formats.
    def __init__(
#   def __init__(
        self,
#       self,
        device: wgpu.GPUDevice,
#       device: wgpu.GPUDevice,
        shader_dir: pl.Path,
#       shader_dir: pl.Path,
        vertex_file_name: str,
#       vertex_file_name: str,
        fragment_file_name: str,
#       fragment_file_name: str,
        vertex_buffers: list[dict[str, typing.Any]],
#       vertex_buffers: list[dict[str, typing.Any]],
        color_formats: list[str],
#       color_formats: list[str],
        primitive: dict[str, typing.Any],
#       primitive: dict[str, typing.Any],
        depth_stencil: dict[str, typing.Any] | None = None,
#       depth_stencil: dict[str, typing.Any] | None = None,
    ) -> None:
#   ) -> None:
        stages: list[tuple[str, str, str]] = render_stages(vertex_file_name=vertex_file_name, fragment_file_name=fragment_file_name)
#       stages: list[tuple[str, str, str]] = render_stages(vertex_file_name=vertex_file_name, fragment_file_name=fragment_file_name)
        super().__init__(device=device, shader_dir=shader_dir, stages=stages, label=vertex_file_name)
#       super().__init__(device=device, shader_dir=shader_dir, stages=stages, label=vertex_file_name)
        self.pipeline: wgpu.GPURenderPipeline = device.create_render_pipeline(
#       self.pipeline: wgpu.GPURenderPipeline = device.create_render_pipeline(
            label=vertex_file_name,
#           label=vertex_file_name,
            layout=self.pipeline_layout,
#           layout=self.pipeline_layout,
            vertex={"module": self.shader_module, "entry_point": "vertexMain", "buffers": vertex_buffers},
#           vertex={"module": self.shader_module, "entry_point": "vertexMain", "buffers": vertex_buffers},
            primitive=primitive,
#           primitive=primitive,
            depth_stencil=depth_stencil,
#           depth_stencil=depth_stencil,
            multisample={"count": 1, "mask": 0xFFFFFFFF, "alpha_to_coverage_enabled": False},
#           multisample={"count": 1, "mask": 0xFFFFFFFF, "alpha_to_coverage_enabled": False},
            fragment={"module": self.shader_module, "entry_point": "fragmentMain", "targets": [{"format": color_format} for color_format in color_formats]},
#           fragment={"module": self.shader_module, "entry_point": "fragmentMain", "targets": [{"format": color_format} for color_format in color_formats]},
        )
#       )
        pass
#       pass

    def render(
#   def render(
        self,
#       self,
        command_encoder: wgpu.GPUCommandEncoder,
#       command_encoder: wgpu.GPUCommandEncoder,
        resources: dict[str, typing.Any],
#       resources: dict[str, typing.Any],
        color_attachments: list[dict[str, typing.Any]],
#       color_attachments: list[dict[str, typing.Any]],
        vertex_buffer: wgpu.GPUBuffer,
#       vertex_buffer: wgpu.GPUBuffer,
        vertex_count: int,
#       vertex_count: int,
        depth_stencil_attachment: dict[str, typing.Any] | None = None,
#       depth_stencil_attachment: dict[str, typing.Any] | None = None,
    ) -> None:
#   ) -> None:
        # Records one render pass drawing vertex_count non-indexed vertices from vertex_buffer, the
#       # Records one render pass drawing vertex_count non-indexed vertices from vertex_buffer, the
        # counterpart of moderngl's framebuffer.use() + vao.render().
#       # counterpart of moderngl's framebuffer.use() + vao.render().
        self.upload_uniforms()
#       self.upload_uniforms()
        bind_group: wgpu.GPUBindGroup = self.create_bind_group(resources=resources)
#       bind_group: wgpu.GPUBindGroup = self.create_bind_group(resources=resources)
        render_pass: wgpu.GPURenderPassEncoder = command_encoder.begin_render_pass(
#       render_pass: wgpu.GPURenderPassEncoder = command_encoder.begin_render_pass(
            label=self.label,
#           label=self.label,
            color_attachments=color_attachments,
#           color_attachments=color_attachments,
            depth_stencil_attachment=depth_stencil_attachment,
#           depth_stencil_attachment=depth_stencil_attachment,
        )
#       )
        render_pass.set_pipeline(self.pipeline)
#       render_pass.set_pipeline(self.pipeline)
        render_pass.set_bind_group(0, bind_group)
#       render_pass.set_bind_group(0, bind_group)
        render_pass.set_vertex_buffer(0, vertex_buffer)
#       render_pass.set_vertex_buffer(0, vertex_buffer)
        render_pass.draw(vertex_count)
#       render_pass.draw(vertex_count)
        render_pass.end()
#       render_pass.end()
        pass
#       pass
