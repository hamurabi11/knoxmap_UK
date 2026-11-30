"""Blender side of uk_trees_bake.py: render one species and size's frames at the game's camera.

    blender -b -P uk_trees_blender.py -- <job.json>

The job (written by uk_trees_bake.py) holds each tree (uk_trees.Tree: skeleton segments, leaf clumps,
willow strands), the palettes and a list of frames: which tree, which wood (full, treetop, stump,
burnt), snow or not, and the season's leaves. Wood is tapered tubes, bark brown-grey with a fine
bump, snow a white cap on whatever faces up; leaves are alpha cards (the species' leaf, uk_trees.SHAPES)
in clusters of varied size over each clump, slightly translucent with a little sheen. The camera is
orthographic at the game's 2:1 view, 64 px a metre across and up as uk_trees.proj draws; one sun
from the screen's top left, warm, and a cool sky. Each frame is written at SS times the frame.
"""
import bpy, bmesh, colorsys, json, math, os, random, sys
from mathutils import Vector, Matrix

J = json.load(open(sys.argv[sys.argv.index("--") + 1:][0]))
fw, fh = J["frame"]
SS = J["ss"]
PX = J["px"]
ZS = 1 / math.cos(math.radians(30))     # a metre up drawn as 64 px (uk_trees.proj), the camera sees cos 30
CUT = 1.2


def W(p):
    return Vector((p[1], p[0], p[2] * ZS))


def lin(c):
    return [max(0.0, (v / 255.0)) ** 2.2 for v in c]


bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


# ---- materials ----------------------------------------------------------------------------------
def bark_mat(name, rgb, snow=False, burnt=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    pb = nt.nodes["Principled BSDF"]
    base = lin(rgb)
    pb.inputs["Base Color"].default_value = (*base, 1)
    pb.inputs["Roughness"].default_value = 0.92
    try:
        pb.inputs["Specular IOR Level"].default_value = 0.15
    except KeyError:
        pass
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 45
    noise.inputs["Detail"].default_value = 6
    mapn = nt.nodes.new("ShaderNodeMapping")
    mapn.inputs["Scale"].default_value = (1.6, 1.6, 0.12)        # streaks up the trunk
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Object"], mapn.inputs["Vector"])
    nt.links.new(mapn.outputs["Vector"], noise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.0 if burnt else 0.55
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], pb.inputs["Normal"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")                     # tone variation in the bark
    ramp.color_ramp.elements[0].color = (*[v * 0.55 for v in base], 1)
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].color = (*[min(1, v * 1.35) for v in base], 1)
    ramp.color_ramp.elements[1].position = 0.65
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    col_out = ramp.outputs["Color"]
    if snow:                                                      # white where the surface faces up
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Normal"], sep.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.25
        mr.inputs["From Max"].default_value = 0.45
        nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        nt.links.new(mr.outputs["Result"], mix.inputs[0])
        nt.links.new(col_out, mix.inputs[6])
        mix.inputs[7].default_value = (0.86, 0.90, 0.95, 1)
        col_out = mix.outputs[2]
    nt.links.new(col_out, pb.inputs["Base Color"])
    return m


def solid_mat(name, rgb, rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    pb = m.node_tree.nodes["Principled BSDF"]
    pb.inputs["Base Color"].default_value = (*lin(rgb), 1)
    pb.inputs["Roughness"].default_value = rough
    return m


LEAF_IMG = {}


def leaf_mat(name, rgb, leaf):
    if leaf not in LEAF_IMG:
        LEAF_IMG[leaf] = bpy.data.images.load(os.path.join(J["dir"], f"leaf_{leaf}.png"))
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    pb = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = LEAF_IMG[leaf]
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    mix.inputs[6].default_value = (*lin(rgb), 1)
    nt.links.new(tex.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], pb.inputs["Base Color"])
    pb.inputs["Roughness"].default_value = 0.55                   # a little sheen: lit edges pop
    try:
        pb.inputs["Specular IOR Level"].default_value = 0.3
    except KeyError:
        pass
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    tr.inputs["Color"].default_value = (*[min(1, v * 1.6) for v in lin(rgb)], 1)
    ms = nt.nodes.new("ShaderNodeMixShader")
    ms.inputs[0].default_value = 0.22
    nt.links.new(pb.outputs[0], ms.inputs[1])
    nt.links.new(tr.outputs[0], ms.inputs[2])
    tp = nt.nodes.new("ShaderNodeBsdfTransparent")
    ma = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Alpha"], ma.inputs[0])
    nt.links.new(tp.outputs[0], ma.inputs[1])
    nt.links.new(ms.outputs[0], ma.inputs[2])
    nt.links.new(ma.outputs[0], out.inputs["Surface"])
    return m


# ---- meshes -------------------------------------------------------------------------------------
def tubes(segs, name, mat, keep):
    bm = bmesh.new()
    for a, b, r0, r1, kind in segs:
        k = keep(a, b, r0, r1, kind)
        if k is None:
            continue
        a, b, r0, r1 = k
        A, B = W(a), W(b)
        v = B - A
        if v.length < 1e-5:
            continue
        n = 8 if r0 > 0.08 else (6 if r0 > 0.025 else 4)
        q = v.to_track_quat("Z", "Y")
        ring = []
        for end, r in ((A, max(r0, 0.0035)), (B, max(r1, 0.002))):
            ring.append([bm.verts.new(end + q @ Vector((math.cos(2 * math.pi * i / n) * r, math.sin(2 * math.pi * i / n) * r, 0)))
                         for i in range(n)])
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((ring[0][i], ring[0][j], ring[1][j], ring[1][i]))
        for rg, tip in ((ring[0], A - v.normalized() * min(r0, 0.3) * 0.6), (ring[1], B + v.normalized() * min(r1, 0.3) * 0.6)):
            c = bm.verts.new(tip)                       # a rounded cap: no open tube ends
            for i in range(n):
                bm.faces.new((rg[i], rg[(i + 1) % n], c))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


RMIN = 0.0080          # a twig at least a pixel wide at the game's scale (1/64 m)


def sweep(chs, name, mat, clip=None):
    """Chains as smooth swept tubes (one Bezier spline each, radius per point, capped ends): no bands
    at the joints. clip(pts, rads) -> (pts, rads) or None."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 1.0
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    cu.resolution_u = 4
    for ch in chs:
        pts, rs = ch["pts"], ch["rad"]
        if clip is not None:
            r_ = clip(pts, rs)
            if r_ is None:
                continue
            pts, rs = r_
        if len(pts) < 2:
            continue
        sp_ = cu.splines.new("BEZIER")
        sp_.bezier_points.add(len(pts) - 1)
        n = len(pts)
        for i, (p, r) in enumerate(zip(pts, rs)):
            bp = sp_.bezier_points[i]
            bp.co = W(p)
            bp.handle_left_type = bp.handle_right_type = "AUTO"
            rr = max(r, RMIN)
            if ch.get("tip") and i == n - 1:
                rr = RMIN * 0.45                         # a point, not a stub
            bp.radius = rr
    ob = bpy.data.objects.new(name, cu)
    cu.materials.append(mat)
    sc.collection.objects.link(ob)
    return ob


def cut_poly(keep_below, z):
    """clip for sweep(): the part of a polyline below (or above) height z, the cut point interpolated."""
    def f(pts, rs):
        out_p, out_r = [], []
        for i in range(len(pts)):
            inside = (pts[i][2] <= z) if keep_below else (pts[i][2] >= z)
            if i > 0:
                was = (pts[i - 1][2] <= z) if keep_below else (pts[i - 1][2] >= z)
                if inside != was:
                    a, b = pts[i - 1], pts[i]
                    t_ = (z - a[2]) / (b[2] - a[2] + 1e-12)
                    out_p.append([a[k] + (b[k] - a[k]) * t_ for k in range(3)])
                    out_r.append(rs[i - 1] + (rs[i] - rs[i - 1]) * t_)
            if inside:
                out_p.append(pts[i]); out_r.append(rs[i])
        return (out_p, out_r) if len(out_p) >= 2 else None
    return f


OUTLINE = 0.85 / 64.0       # the wood's dark edge, about a pixel at the game's scale


def outline_mat():
    """An inverted hull: its back faces dark, its front faces see-through - a line round the wood."""
    m = bpy.data.materials.new("outline")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*[(v / 255) ** 2.2 for v in (40, 28, 30)], 1)   # dark brown-purple
    tp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(geo.outputs["Backfacing"], mx.inputs[0])
    nt.links.new(tp.outputs[0], mx.inputs[1])
    nt.links.new(em.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def with_outline(chs, name, mat, clip=None):
    """The wood swept, and its outline hull round it."""
    a = sweep(chs, name, mat, clip)
    grown = [dict(ch, rad=[r + OUTLINE for r in ch["rad"]], tip=False) for ch in chs
             if ch["kind"] != "strand"]          # the willow's whips: too fine to carry an outline
    b = sweep(grown, name + "_o", M["outline"], clip)
    return [a, b]


def snow_caps(segs, name, keep):
    """Snow lying along the top of every limb that is not near upright: a white tube a little above it."""
    capped = []
    for a, b, r0, r1, kind in segs:
        k = keep(a, b, r0, r1, kind)
        if k is None:
            continue
        a, b, r0, r1 = k
        d = [b[i] - a[i] for i in range(3)]
        L = math.sqrt(sum(x * x for x in d)) + 1e-9
        if kind == "trunk" or abs(d[2]) / L > 0.7:
            continue                                   # near upright: snow does not lie
        if random.random() < 0.45:
            continue                                   # in dabs, not a white line
        t0 = random.uniform(0, 0.6)
        t1 = t0 + random.uniform(0.15, 0.4)
        a, b = [a[i] + d[i] * t0 for i in range(3)], [a[i] + d[i] * t1 for i in range(3)]
        r0, r1 = r0 + (r1 - r0) * t0, r0 + (r1 - r0) * t1
        lift = lambda r: [0, 0, r * 0.8 + 0.008]
        ra, rb = max(r0, 0.012) * 0.38 + 0.007, max(r1, 0.01) * 0.38 + 0.007
        capped.append(([a[i] + lift(r0)[i] for i in range(3)], [b[i] + lift(r1)[i] for i in range(3)], ra, rb, kind))
    return tubes(capped, name, M["snow"], lambda a, b, r0, r1, k: (a, b, r0, r1))


def clip_below(z):
    def k(a, b, r0, r1, kind):
        if max(a[2], b[2]) <= z:
            return None
        if a[2] < z:
            f = (z - a[2]) / (b[2] - a[2])
            a = [a[i] + (b[i] - a[i]) * f for i in range(3)]
            r0 = r0 + (r1 - r0) * f
        return a, b, r0, r1
    return k


def clip_above(z, kinds=("trunk",)):
    def k(a, b, r0, r1, kind):
        if kind not in kinds or min(a[2], b[2]) >= z:
            return None
        if max(a[2], b[2]) > z:
            f = (z - a[2]) / (b[2] - a[2])
            b = [a[i] + (b[i] - a[i]) * f for i in range(3)]
            r1 = r0 + (r1 - r0) * f
        return a, b, r0, r1
    return k


def disc(name, centre, r, mat, z):
    bm = bmesh.new()
    vs = [bm.verts.new(W((centre[0] + r * math.cos(t), centre[1] + r * math.sin(t), z)))
          for t in [-2 * math.pi * i / 32 for i in range(32)]]
    f = bm.faces.new(vs)
    bm.normal_update()
    if f.normal.z < 0:
        f.normal_flip()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def leaves(T, season, name, rng):
    sp = J["species"]
    dens = sp["dens"][season]
    pal = sp["pal"][season]
    mats = [leaf_mat(f"{name}_{i}", c, sp["leaf"]) for i, c in enumerate(pal)]
    if season == "autumn":                                        # some leaves still green
        mats += [leaf_mat(f"{name}_g{i}", c, sp["leaf"]) for i, c in enumerate(sp["pal"]["late"])]
    green = sp.get("autumn_green", 0.2) if season == "autumn" else 0
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    H = T["H"]
    sz0 = min(0.13, max(0.04, H * 0.012)) * sp.get("card", 1.0)
    weep = sp["shape"] == "weep"

    def card(p, nrm, sz, spin, mat_i):
        q = nrm.to_track_quat("Z", "Y") @ Matrix.Rotation(spin, 4, "Z").to_quaternion()
        vs = [bm.verts.new(p + q @ Vector((x * sz, y * sz, 0))) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        f = bm.faces.new(vs)
        f.material_index = mat_i
        for lp, (u, v) in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            lp[uv].uv = (u, v)

    def pick():
        if green and rng.random() < green:
            return 3 + rng.choice((0, 1, 1, 2))
        k = rng.random()
        return 0 if k < 0.28 else (1 if k < 0.72 else 2)

    zc = T["zc"]
    for c, rad in T["clumps"]:
        C = W(c)
        if dens < 0.6 and rng.random() > 0.4 + dens:
            continue
        for _ in range(rng.randint(3, 6)):                         # clusters of varied size: a broken outline
            off = Vector((rng.gauss(0, rad * 0.45), rng.gauss(0, rad * 0.45), abs(rng.gauss(0, rad * 0.3)) * ZS))
            sub = C + off
            sr = rad * rng.uniform(0.35, 0.72)
            n = int((sr / sz0) ** 2 * 5.5 * dens * sp.get("ndens", 1.0)) + 3
            for _k in range(n):
                d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
                # a domed cluster: fuller on top, a little flat beneath
                dz = d.z if d.z > 0 else d.z * 0.55
                p = sub + Vector((d.x * sr, d.y * sr, dz * sr * ZS)) * rng.uniform(0.45, 1.0)
                nrm = (d * 0.55 + Vector((0, 0, 0.75))).normalized()
                card(p, nrm, sz0 * rng.uniform(0.8, 1.25), rng.uniform(0, 6.28), pick())
    if weep:                                                       # leaves hung all down the strands
        for st in T["strands"]:
            for i in range(len(st) - 1):
                a, b = W(st[i]), W(st[i + 1])
                L = (b - a).length
                for _k in range(int(L / (sz0 * 0.55) * dens * sp.get("ndens", 1.0)) + 1):
                    p = a + (b - a) * rng.random() + Vector((rng.gauss(0, 0.05), rng.gauss(0, 0.05), 0))
                    nrm = Vector((rng.gauss(0, 1), rng.gauss(0, 1), 0.2)).normalized()
                    card(p, nrm, sz0 * rng.uniform(0.7, 1.0), math.pi / 2 + rng.gauss(0, 0.3), pick())
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


# ---- camera, light, render settings --------------------------------------------------------------
cam_d = bpy.data.cameras.new("cam")
cam_d.type = "ORTHO"
cam = bpy.data.objects.new("cam", cam_d)
sc.collection.objects.link(cam)
cam.rotation_euler = (math.radians(60), 0, math.radians(135))
R3 = cam.rotation_euler.to_matrix()
fwd, up, right = R3 @ Vector((0, 0, -1)), R3 @ Vector((0, 1, 0)), R3 @ Vector((1, 0, 0))
cam_d.ortho_scale = max(fw, fh) / PX
sc.render.resolution_x, sc.render.resolution_y = fw * SS, fh * SS
cam.location = -fwd * 60 + up * ((fh / 2 - J["foot"]) / PX)
sc.camera = cam
Lw = (right * -0.55 + up * 0.50 + (-fwd) * 0.67).normalized()
sun_d = bpy.data.lights.new("sun", "SUN")
sun_d.energy = 6.0
sun_d.color = (1.0, 0.94, 0.84)
sun_d.angle = math.radians(6)
sun = bpy.data.objects.new("sun", sun_d)
sc.collection.objects.link(sun)
sun.rotation_euler = (-Lw).to_track_quat("-Z", "Y").to_euler()
world = bpy.data.worlds.new("w")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.34, 0.38, 0.44, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.1
sc.render.engine = "CYCLES"
sc.cycles.samples = J.get("samples", 28)
sc.cycles.use_denoising = True
sc.cycles.transparent_max_bounces = 48
sc.cycles.max_bounces = 4
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"        # the GPU only: the CPU device would take every core
    sc.cycles.device = "GPU"
    print("cycles device:", [(d.name, d.type) for d in prefs.devices if d.use])
except Exception as e:
    print("gpu?", e)
sc.render.film_transparent = True
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"

# ---- the frames -----------------------------------------------------------------------------------
sp = J["species"]
bark = sp["bark"]
twig = sp.get("twig", bark)
def toon_mat(name, rgb, burnt=False):
    """Painted wood, as vanilla's trunks: three flat tones by the surface's angle to the sun (lit left,
    mid, dark right) with hard steps between, a few coarse dark vertical marks, a darker rim on the
    shadow side. Emission: no specular, no AO, no cast shading."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = tuple(Lw)
    nt.links.new(geo.outputs["Normal"], dot.inputs[0])
    # the rim: the surface turning away from the eye on the shadow side
    view = nt.nodes.new("ShaderNodeVectorMath")
    view.operation = "DOT_PRODUCT"
    nt.links.new(geo.outputs["Normal"], view.inputs[0])
    nt.links.new(geo.outputs["Incoming"], view.inputs[1])
    rim = nt.nodes.new("ShaderNodeMath")
    rim.operation = "LESS_THAN"
    rim.inputs[1].default_value = 0.28
    nt.links.new(view.outputs["Value"], rim.inputs[0])
    shadow = nt.nodes.new("ShaderNodeMath")
    shadow.operation = "LESS_THAN"
    shadow.inputs[1].default_value = 0.15
    nt.links.new(dot.outputs["Value"], shadow.inputs[0])
    rimsh = nt.nodes.new("ShaderNodeMath")
    rimsh.operation = "MULTIPLY"
    nt.links.new(rim.outputs[0], rimsh.inputs[0])
    nt.links.new(shadow.outputs[0], rimsh.inputs[1])
    # coarse dark marks: low-frequency noise stretched up the wood, thresholded
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (18.0, 18.0, 0.8)          # streaks run up the wood
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0
    nz.inputs["Detail"].default_value = 0.0
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    sub = nt.nodes.new("ShaderNodeMath")                   # a contour of the noise: a thin wandering line
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = 0.5
    nt.links.new(nz.outputs["Fac"], sub.inputs[0])
    ab = nt.nodes.new("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    nt.links.new(sub.outputs[0], ab.inputs[0])
    line = nt.nodes.new("ShaderNodeMath")
    line.operation = "LESS_THAN"
    line.inputs[1].default_value = 0.035
    nt.links.new(ab.outputs[0], line.inputs[0])
    kn = nt.nodes.new("ShaderNodeTexNoise")                # a few knots
    kn.inputs["Scale"].default_value = 9.0
    kn.inputs["Detail"].default_value = 0.0
    nt.links.new(tc.outputs["Object"], kn.inputs["Vector"])
    knot = nt.nodes.new("ShaderNodeMath")
    knot.operation = "GREATER_THAN"
    knot.inputs[1].default_value = 0.76
    nt.links.new(kn.outputs["Fac"], knot.inputs[0])
    mark = nt.nodes.new("ShaderNodeMath")
    mark.operation = "MAXIMUM"
    nt.links.new(line.outputs[0], mark.inputs[0])
    nt.links.new(knot.outputs[0], mark.inputs[1])
    # three bands
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    base = [v / 255 for v in rgb]
    tones = [[min(1, v * k) ** 2.2 for v in base] for k in (0.62, 1.0, 1.34)]
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (*tones[0], 1)
    els[1].position, els[1].color = 0.42, (*tones[1], 1)
    e3 = els.new(0.585)
    e3.color = (*tones[2], 1)
    remap = nt.nodes.new("ShaderNodeMapRange")          # the dot (-1..1) onto 0..1
    remap.inputs["From Min"].default_value = -1.0
    remap.inputs["From Max"].default_value = 1.0
    nt.links.new(dot.outputs["Value"], remap.inputs["Value"])
    nt.links.new(remap.outputs["Result"], ramp.inputs["Fac"])
    darkm = nt.nodes.new("ShaderNodeMix")
    darkm.data_type = "RGBA"
    darkm.blend_type = "MULTIPLY"
    nt.links.new(mark.outputs[0], darkm.inputs[0])
    nt.links.new(ramp.outputs["Color"], darkm.inputs[6])
    darkm.inputs[7].default_value = (0.42, 0.42, 0.42, 1)
    rimm = nt.nodes.new("ShaderNodeMix")
    rimm.data_type = "RGBA"
    nt.links.new(rimsh.outputs[0], rimm.inputs[0])
    nt.links.new(darkm.outputs[2], rimm.inputs[6])
    rimm.inputs[7].default_value = (*[min(1, v * 0.42) ** 2.2 for v in base], 1)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(rimm.outputs[2], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


bark_mat = toon_mat       # the wood is painted, not rendered (2026-10-31, the user: trunks too 3D)
M = dict(outline=outline_mat(), bark=bark_mat("bark", bark), twig=bark_mat("twig", twig), burnt=bark_mat("burnt", (40, 35, 32), burnt=True),
         wood=solid_mat("wood", (190, 164, 122)), ring=solid_mat("ring", (160, 132, 96)),
         snow=solid_mat("snow", (232, 238, 244), 0.6))
built = {}


def wood(ti, kind, snow, leafy):
    """The tree's wood as objects for one frame (cached)."""
    key = (ti, kind, snow, leafy)
    if key in built:
        return built[key]
    T = J["trees"][ti]
    segs = T["segs"]
    obs = []
    bm_, tm_ = M["bark"], M["twig"]
    chs = T["chains"]
    if kind in ("full", "treetop"):
        cp = cut_poly(False, CUT) if kind == "treetop" else None
        wood_c = [c for c in chs if c["kind"] in ("trunk", "limb")]
        twig_c = [c for c in chs if c["kind"] == "twig" or (c["kind"] == "strand" and not leafy)]
        if leafy and sp["shape"] == "weep":
            twig_c = [c for c in twig_c if c["kind"] != "strand" and random.random() < 0.3]
        obs += with_outline(wood_c, f"cw{key}", bm_, cp)
        obs += with_outline(twig_c, f"ct{key}", tm_, cp)
        if snow and kind == "full":
            obs.append(disc(f"g{key}", [0, 0], 0.3 + 0.022 * T["H"], M["snow"], 0.004))   # snow round the foot
        if snow:
            clip = clip_below(CUT) if kind == "treetop" else (lambda a, b, r0, r1, k: (a, b, r0, r1))
            obs.append(snow_caps(segs, f"c{key}", lambda a, b, r0, r1, k: None if k in ("fine", "strand", "twig") else clip(a, b, r0, r1, k)))
        built[key] = obs
        return obs
    if kind in ("full", "treetop"):
        clip = clip_below(CUT) if kind == "treetop" else (lambda a, b, r0, r1, k: (a, b, r0, r1))

        def big(a, b, r0, r1, k):
            if k in ("fine", "strand") or (leafy and k == "twig" and sp["shape"] == "weep"):
                return None
            if leafy and k == "twig" and random.random() < 0.15:
                return None
            return clip(a, b, r0, r1, k)

        def small(a, b, r0, r1, k):
            if k == "strand" and not leafy:
                return clip(a, b, r0, r1, k)
            if k != "fine" or (leafy and random.random() < 0.6):
                return None
            return clip(a, b, r0, r1, k)
        obs.append(tubes(segs, f"w{key}", bm_, big))
        obs.append(tubes(segs, f"t{key}", tm_, small))
        if snow:
            obs.append(snow_caps(segs, f"c{key}", lambda a, b, r0, r1, k: None if k in ("fine", "strand") else clip(a, b, r0, r1, k)))
    elif kind == "stump":                              # solid, a flat pale ringed top
        tr = [c for c in chs if c["kind"] == "trunk"]
        obs += with_outline(tr, f"s{key}", bm_, cut_poly(True, CUT))
        main = tr[0]
        cp = cut_poly(True, CUT)(main["pts"], main["rad"])
        c = cp[0][-1] if cp else [0, 0, CUT]
        r = max(cp[1][-1], RMIN) if cp else T["cut"][1]
        obs.append(disc(f"d{key}", c, r * 1.02, M["snow"] if snow else M["wood"], CUT + 0.012))
        if not snow:
            obs.append(disc(f"e{key}", c, r * 0.62, M["ring"], CUT + 0.016))
            obs.append(disc(f"f{key}", c, r * 0.36, M["wood"], CUT + 0.020))
            obs.append(disc(f"h{key}", c, r * 0.12, M["ring"], CUT + 0.024))
        else:
            obs.append(disc(f"g{key}", [0, 0], 0.3 + 0.022 * T["H"], M["snow"], 0.004))
    elif kind == "burnt":
        top = 1.0
        obs += with_outline([c for c in chs if c["kind"] == "trunk"], f"b{key}", M["burnt"], cut_poly(True, top))
        c, r = T["cut"]
        spl = []
        for k in range(6):
            a = 2 * math.pi * k / 6 + 0.4
            o = [c[0] + math.cos(a) * r * 0.55, c[1] + math.sin(a) * r * 0.55, top - 0.03]
            e = [o[0] + math.cos(a) * r * 0.25, o[1] + math.sin(a) * r * 0.25, top + 0.15 + 0.3 * ((k * 37) % 10) / 10]
            spl.append([o, e, r * 0.38, 0.004, "trunk"])
        obs.append(tubes(spl, f"p{key}", M["burnt"], lambda a, b, r0, r1, k: (a, b, r0, r1)))
        if snow:
            obs.append(disc(f"q{key}", c, r * 0.9, M["snow"], top + 0.003))
            obs.append(disc(f"g{key}", [0, 0], 0.3 + 0.022 * T["H"], M["snow"], 0.004))
    built[key] = obs
    return obs


leaf_cache = {}
for fr in J["frames"]:
    random.seed(fr["tree"] * 7 + 1)
    for ob in sc.collection.objects:
        if ob.type in ("MESH", "CURVE"):
            ob.hide_render = True
    leafy = fr["season"] is not None
    for ob in wood(fr["tree"], fr["wood"], fr["snow"], leafy):
        ob.hide_render = False
    if leafy:
        key = (fr["tree"], fr["season"])
        if key not in leaf_cache:
            leaf_cache[key] = leaves(J["trees"][fr["tree"]], fr["season"], f"l{key}", random.Random(fr["tree"] * 31 + 5))
        leaf_cache[key].hide_render = False
    sc.render.filepath = fr["out"]
    bpy.ops.render.render(write_still=True)
    print("frame", fr["out"])
