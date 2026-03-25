"""
PyroWatch – Blender Realistic Wildfire Scene
=============================================
Run in Blender 3.6+: Scripting tab → Open → Run Script
Builds a photorealistic wildfire scene with:
  - Fractalized terrain (multi-octave noise displacement)
  - Mantaflow fire & smoke for each hotspot
  - Santa Ana wind effector
  - Nishita sunset sky
  - Ember particle system
  - Cinematic camera flyover (150 frames)

GPU recommended: Edit > Preferences > System > Cycles Render Devices
"""

import bpy
import math
import random
from mathutils import Vector

random.seed(42)

# ── Hotspot data (from NASA FIRMS) ──────────────────────────────────────────
HOTSPOTS = [
    {"name": "Phoenix_AZ",      "lat": 33.45,  "lon": -112.07, "frp": 112.4, "risk": 92.1},
    {"name": "LA_CA",           "lat": 34.05,  "lon": -118.24, "frp":  85.2, "risk": 88.7},
    {"name": "Las_Vegas_NV",    "lat": 36.17,  "lon": -115.14, "frp": 101.5, "risk": 85.3},
    {"name": "Sacramento_CA",   "lat": 38.58,  "lon": -121.49, "frp":  94.3, "risk": 82.6},
    {"name": "Bakersfield_CA",  "lat": 35.37,  "lon": -119.02, "frp":  49.7, "risk": 61.4},
]

WIND_DIRECTION = Vector((1.0, 0.3, 0.0)).normalized()
WIND_SPEED     = 40.0  # km/h

# ── Clear & Setup ────────────────────────────────────────────────────────────
def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.data.orphans_purge(do_recursive=True)

def set_render_settings():
    s = bpy.context.scene
    s.render.engine               = "CYCLES"
    s.cycles.device               = "GPU"
    s.cycles.samples              = 256
    s.cycles.use_denoising        = True
    s.cycles.denoiser             = "OPENIMAGEDENOISE"
    s.render.resolution_x         = 1920
    s.render.resolution_y         = 1080
    s.render.fps                  = 24
    s.frame_start                 = 1
    s.frame_end                   = 150
    # Bloom
    s.view_settings.look           = "High Contrast"
    s.view_settings.exposure       = 0.3
    s.eevee.use_bloom              = True

# ── Terrain ──────────────────────────────────────────────────────────────────
def build_terrain():
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    bpy.ops.object.subdivision_set(level=7)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=2)
    bpy.ops.object.mode_set(mode="OBJECT")

    terrain = bpy.context.active_object
    terrain.name = "Terrain"

    # Multi-layer displacement for realism
    def add_displace(name, strength, scale):
        tex = bpy.data.textures.new(name, type="CLOUDS")
        tex.noise_scale = scale
        tex.noise_depth = 6
        mod = terrain.modifiers.new(name, type="DISPLACE")
        mod.texture      = tex
        mod.strength     = strength
        mod.texture_coords = "LOCAL"

    add_displace("Mountains", 2.8, 2.0)
    add_displace("Hills",     1.0, 0.8)
    add_displace("Detail",    0.3, 0.2)
    bpy.ops.object.modifier_apply(modifier="Mountains")
    bpy.ops.object.modifier_apply(modifier="Hills")
    bpy.ops.object.modifier_apply(modifier="Detail")

    # Material: dry earthy terrain
    mat = bpy.data.materials.new("Terrain_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.38, 0.25, 0.10, 1.0)
    bsdf.inputs["Roughness"].default_value  = 0.95
    bsdf.inputs["Specular IOR Level"].default_value = 0.02
    terrain.data.materials.append(mat)
    return terrain

# ── Fire Simulation per Hotspot ───────────────────────────────────────────────
def add_fire(hotspot, terrain):
    frp  = hotspot["frp"]
    risk = hotspot["risk"]
    # Map lat/lon to scene coords (simplified for demo region)
    x = (hotspot["lon"] + 120) * 0.5 - 7
    y = (hotspot["lat"] - 34) * 0.5

    # Fire domain
    domain_sz = frp / 40.0
    bpy.ops.mesh.primitive_cube_add(
        size=1,
        location=(x, y, domain_sz * 0.5 + 1)
    )
    domain = bpy.context.active_object
    domain.name        = f"FDomain_{hotspot['name']}"
    domain.scale       = (domain_sz, domain_sz, domain_sz * 2)
    domain.display_type = "WIRE"

    bpy.ops.object.quick_smoke()
    mod = domain.modifiers["Fluid"]
    settings = mod.domain_settings
    settings.resolution_max      = 64
    settings.use_adaptive_domain = True
    settings.alpha               = -0.001
    settings.beta                = 1.2
    settings.burning_rate        = 0.85 + (risk / 100) * 0.15

    # Flow emitter (fire source)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.3, location=(x, y, 0.8))
    emitter = bpy.context.active_object
    emitter.name = f"Emitter_{hotspot['name']}"
    bpy.ops.object.quick_smoke()
    flow_mod = emitter.modifiers["Fluid"]
    flow_mod.flow_settings.flow_type          = "FIRE"
    flow_mod.flow_settings.temperature        = 2.0 + (frp / 100)
    flow_mod.flow_settings.fuel_amount        = 1.5
    flow_mod.flow_settings.surface_distance   = 0.5

    # Wind effector
    bpy.ops.object.effector_add(type="WIND", location=(x - 3, y, 1.5))
    wind = bpy.context.active_object
    wind.name = f"Wind_{hotspot['name']}"
    wind.rotation_euler = (math.radians(90), 0, math.atan2(WIND_DIRECTION.y, WIND_DIRECTION.x))
    wind.field.strength = WIND_SPEED / 10.0
    wind.field.noise    = 0.3

    # Ember particles
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, location=(x, y, 0.8))
    ember_src = bpy.context.active_object
    ember_src.name = f"Embers_{hotspot['name']}"
    psys = ember_src.modifiers.new("Embers", type="PARTICLE_SYSTEM")
    ps   = ember_src.particle_systems[0].settings
    ps.count              = int(frp * 5)
    ps.lifetime           = 60
    ps.emit_from          = "VERT"
    ps.physics_type       = "NEWTON"
    ps.effector_weights.wind = 1.5

    return domain

# ── Sky & Lighting ────────────────────────────────────────────────────────────
def setup_sky():
    world = bpy.context.scene.world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg  = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type      = "NISHITA"
    sky.sun_elevation = math.radians(10)
    sky.sun_rotation  = math.radians(220)
    sky.dust_density  = 4.0    # smoky haze
    sky.air_density   = 1.0
    sky.sun_disc      = True
    bg.inputs["Strength"].default_value = 1.2
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Sun light
    bpy.ops.object.light_add(type="SUN", location=(5, -10, 8))
    sun = bpy.context.active_object
    sun.name = "GoldenSun"
    sun.data.energy = 5.0
    sun.data.color  = (1.0, 0.78, 0.45)
    sun.rotation_euler = (math.radians(30), 0, math.radians(45))

# ── Camera Flyover ────────────────────────────────────────────────────────────
def setup_camera():
    bpy.ops.object.camera_add(location=(0, -22, 14))
    cam = bpy.context.active_object
    cam.name = "CinematicCam"
    cam.rotation_euler = (math.radians(52), 0, 0)
    cam.data.lens         = 35
    cam.data.dof.use_dof  = True
    cam.data.dof.aperture_fstop = 2.8

    bpy.context.scene.camera = cam

    # Animate: slow forward push
    cam.keyframe_insert("location", frame=1)
    cam.location = (0, -12, 10)
    cam.keyframe_insert("location", frame=150)
    return cam

# ── Main ──────────────────────────────────────────────────────────────────────
print("=== PyroWatch: Building Realistic Wildfire Scene ===")
clear_scene()
set_render_settings()
setup_sky()
terrain = build_terrain()

for hs in HOTSPOTS:
    print(f"  Adding fire: {hs['name']} (FRP={hs['frp']}, Risk={hs['risk']})")
    add_fire(hs, terrain)

setup_camera()

print("\n=== SCENE READY ===")
print("Next steps:")
print("  1. Press Numpad 0 → camera view")
print("  2. Physics > Cache > Bake All (8-15 min on HP Victus GPU)")
print("  3. Press F12 to render frame")
print("  4. Press Ctrl+F12 to render full animation (150 frames)")
