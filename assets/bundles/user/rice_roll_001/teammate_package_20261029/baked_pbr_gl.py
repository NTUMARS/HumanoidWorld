"""One-pass baked PBR/clear-coat shading for the local Newton GL viewer.

The specialization is process-local; no installed Newton file is modified.
Blender's lower-left UV convention and OpenGL (+Y) tangent normal maps are
preserved. Base and coat normal maps have independent strengths and lobes.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
from PIL import Image


def load_material(asset_root: Path, manifest_path: Path | None = None):
    asset_root = Path(asset_root).resolve()
    path = manifest_path or asset_root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    settings = {
        "base_ior": 1.45, "normal_strength": 1.0,
        "coat_weight": 1.0, "coat_ior": 1.46,
        "coat_normal_strength": 1.0, "coat_roughness": .10,
    }
    for section in ("shader", "pbr", "material", "material_settings", "newton_material"):
        values = manifest.get(section)
        if isinstance(values, dict):
            settings.update({k: v for k, v in values.items() if isinstance(v, (int, float))})
    textures = manifest.get("textures", {})
    paths = {}
    for key in ("basecolor", "normal", "roughness", "coat_normal", "coat_roughness"):
        value = textures.get(key, f"textures/{key}.png") if isinstance(textures, dict) else f"textures/{key}.png"
        if isinstance(value, dict):
            value = value.get("path", f"textures/{key}.png")
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = asset_root / candidate
        if not candidate.is_file():
            if key in ("basecolor", "normal", "roughness"):
                raise FileNotFoundError(f"Missing baked PBR map: {candidate}")
            paths[key] = None
        else:
            paths[key] = candidate.resolve()
    return {"asset_root": asset_root, "manifest": path, "settings": settings, "textures": paths}


def install_shader():
    """Add a tangent normal lobe and independent clear-coat lobe to Newton GGX."""
    from newton._src.viewer.gl import shaders
    source = shaders.shape_fragment_shader
    if "uniform bool rice_pbr_enabled" in source:
        return
    uniforms = """
uniform bool rice_pbr_enabled;
uniform sampler2D rice_normal_map;
uniform sampler2D rice_roughness_map;
uniform sampler2D rice_coat_normal_map;
uniform sampler2D rice_coat_roughness_map;
uniform float rice_normal_strength;
uniform float rice_coat_normal_strength;
uniform float rice_base_ior;
uniform float rice_coat_ior;
uniform float rice_coat_weight;

mat3 rice_tangent_frame(vec3 N, vec3 p, vec2 uv)
{
    vec3 dp1 = dFdx(p);
    vec3 dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(max(dot(T,T), dot(B,B)), 1e-20));
    return mat3(T * invmax, B * invmax, N);
}
vec3 rice_mapped_normal(mat3 basis, vec3 encoded, float strength)
{
    vec3 tangent_normal = encoded * 2.0 - 1.0;
    tangent_normal.xy *= strength;
    tangent_normal.z = max(tangent_normal.z, 0.025);
    return normalize(basis * normalize(tangent_normal));
}
"""
    marker = "uniform sampler2D albedo_map;"
    if marker not in source:
        raise RuntimeError("Unexpected Newton GL shader: albedo marker missing")
    source = source.replace(marker, marker + uniforms, 1)
    old = "float roughness = clamp(Material.x, 0.0, 1.0);"
    source = source.replace(old, """float roughness = clamp(Material.x, 0.0, 1.0);
    if (rice_pbr_enabled) roughness = clamp(texture(rice_roughness_map, TexCoord).r, 0.035, 1.0);""", 1)
    old = "vec3 F0 = mix(vec3(0.04), albedo, metallic);"
    source = source.replace(old, """float rice_base_f0 = pow((rice_base_ior - 1.0) / max(rice_base_ior + 1.0, 1e-4), 2.0);
    vec3 F0 = mix(vec3(rice_pbr_enabled ? rice_base_f0 : 0.04), albedo, metallic);""", 1)
    old = """vec3 N = normalize(Normal);
    vec3 V = normalize(-camera_to_fragment);
    // Flip normal for backfacing triangles
    if (!gl_FrontFacing) N = -N;"""
    new = """vec3 geometryN = normalize(Normal);
    if (!gl_FrontFacing) geometryN = -geometryN;
    vec3 N = geometryN;
    vec3 coatN = geometryN;
    if (rice_pbr_enabled)
    {
        mat3 basis = rice_tangent_frame(geometryN, camera_to_fragment, TexCoord);
        N = rice_mapped_normal(basis, texture(rice_normal_map, TexCoord).rgb, rice_normal_strength);
        coatN = rice_mapped_normal(basis, texture(rice_coat_normal_map, TexCoord).rgb, rice_coat_normal_strength);
    }
    vec3 V = normalize(-camera_to_fragment);"""
    if old not in source:
        raise RuntimeError("Unexpected Newton GL shader: normal block missing")
    source = source.replace(old, new, 1)
    old = "color += env_spec * metallic;"
    new = old + """
    if (rice_pbr_enabled && rice_coat_weight > 0.0)
    {
        float coatRoughness = clamp(texture(rice_coat_roughness_map, TexCoord).r, 0.035, 0.8);
        float cNl = max(dot(coatN, L), 0.0);
        float cNv = max(dot(coatN, V), 0.001);
        float cNh = max(dot(coatN, H), 0.0);
        float cF0 = pow((rice_coat_ior - 1.0) / (rice_coat_ior + 1.0), 2.0);
        float cF = cF0 + (1.0 - cF0) * pow(1.0 - HdotV, 5.0);
        float ca = coatRoughness * coatRoughness;
        float ca2 = ca * ca;
        float cdenom = cNh * cNh * (ca2 - 1.0) + 1.0;
        float cD = ca2 / max(PI * cdenom * cdenom, 1e-6);
        float ck = (coatRoughness + 1.0) * (coatRoughness + 1.0) / 8.0;
        float cG = cNv / (cNv * (1.0 - ck) + ck) * cNl / max(cNl * (1.0 - ck) + ck, 1e-5);
        float cSpec = cD * cG * cF / max(4.0 * cNv * cNl, 1e-4);
        float cViewF = cF0 + (1.0 - cF0) * pow(1.0 - cNv, 5.0);
        vec3 cReflection = reflect(-V, coatN);
        vec3 cEnv = pow(sample_env_map(cReflection, coatRoughness * 8.0), vec3(2.2));
        float coatWeight = clamp(rice_coat_weight, 0.0, 1.0);
        color *= 1.0 - coatWeight * cViewF;
        color += coatWeight * ((1.0 - shadow) * spotAttenuation * cSpec * light_color * cNl * 3.0
                 + cEnv * cViewF * env_intensity);
    }
"""
    if old not in source:
        raise RuntimeError("Unexpected Newton GL shader: lighting block missing")
    source = source.replace(old, new, 1)
    shaders.shape_fragment_shader = source


class BakedMaterialBinding:
    """Bind cached maps only while the rice mesh is drawn; no per-frame images."""

    def __init__(self, renderer, mesh, material):
        from newton._src.viewer.gl.opengl import _upload_texture_from_file
        from pyglet import gl
        self.renderer, self.mesh, self.gl = renderer, mesh, gl
        self.material = material
        self.texture_ids = []
        self.uniforms = {}
        shader = renderer._shape_shader
        program = shader.shader_program.id
        names = ["rice_pbr_enabled", "rice_normal_map", "rice_roughness_map", "rice_coat_normal_map", "rice_coat_roughness_map",
                 "rice_normal_strength", "rice_coat_normal_strength", "rice_base_ior", "rice_coat_ior", "rice_coat_weight"]
        for name in names:
            self.uniforms[name] = gl.glGetUniformLocation(program, name.encode("ascii"))
        for key in ("normal", "roughness", "coat_normal", "coat_roughness"):
            path = material["textures"][key]
            if path is not None:
                pixels = np.asarray(Image.open(path).convert("RGB"))
            elif key == "coat_normal":
                pixels = np.array([[[128, 128, 255]]], dtype=np.uint8)
            else:
                shade = int(np.clip(material["settings"]["coat_roughness"], 0, 1) * 255)
                pixels = np.full((1, 1, 3), shade, dtype=np.uint8)
            self.texture_ids.append(_upload_texture_from_file(gl, pixels))
        with shader:
            gl.glUniform1i(self.uniforms["rice_pbr_enabled"], 0)
            for unit, name in enumerate(("rice_normal_map", "rice_roughness_map", "rice_coat_normal_map", "rice_coat_roughness_map"), start=3):
                gl.glUniform1i(self.uniforms[name], unit)
            for key in ("normal_strength", "coat_normal_strength", "base_ior", "coat_ior", "coat_weight"):
                gl.glUniform1f(self.uniforms["rice_" + key], float(material["settings"][key]))
        self.original_render = mesh.render

        def draw():
            if renderer.draw_shadows:
                active = gl.GLint()
                gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM, active)
                if active.value != program:
                    return self.original_render()
            gl.glUniform1i(self.uniforms["rice_pbr_enabled"], 1)
            for unit, texture_id in enumerate(self.texture_ids, start=3):
                gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
                gl.glBindTexture(gl.GL_TEXTURE_2D, texture_id)
            try:
                self.original_render()
            finally:
                gl.glUniform1i(self.uniforms["rice_pbr_enabled"], 0)
        mesh.render = draw

    def close(self):
        gl = self.gl
        if self.texture_ids:
            ids = (gl.GLuint * len(self.texture_ids))(*self.texture_ids)
            gl.glDeleteTextures(len(self.texture_ids), ids)
            self.texture_ids.clear()
