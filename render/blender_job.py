"""Blender job: render one paired-world layout at several conflict sizes.

Run: blender --background --factory-startup --disable-autoexec SCENE.blend --python blender_job.py -- JOB.json
(render_cell.py writes JOB.json and calls this.)

- World 'b' has the target at the pivot with its full size. For every conflict size r, world 'a<r>' scales the target
  by 1/r about camera 1 (the origin), so camera 1 sees the same pixels and the other cameras do not.
- The camera-1 image is rendered once (world b pose) and shared by every world, so it is bit-identical across worlds;
  each world still gets its own camera-1 truth.
- Other views: every world gets the 'default' orbit; world b and world a2 also get every other set in orbit_sets.
- Scanned-target lighting is baked at the world b pose and shared by all worlds. The target is emissive and invisible
  to shadow/diffuse/glossy/transmission rays, so it casts no shadow or reflection that camera 1 could see.
- A layout is accepted only if 1-spp truth renders show the target (>= 400 px) and the reference object (>= 200 px) in
  every rendered view of every world; both orbit swing directions are tried, then the layout is resampled.

Writes per world and view: RGB PNG and truth npz (camera-z depth, object id: 1 target, 2 reference object,
3 support, 4 everything else) plus layout.json.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

job = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text())
out = Path(job['out_dir']); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261018 + 7919*job['index'] + (0 if job['background'] == 'desk' else 104729))
scene = bpy.context.scene
cm = job.get('colour')  # Italian Flat only
if cm:
    vs = scene.view_settings; vs.view_transform = 'Standard'; vs.look = 'None'; vs.exposure = 0.; vs.gamma = 1.
    k = float(cm['light_scale'])
    for light in bpy.data.lights:
        light.energy *= k
    for tree in [w.node_tree for w in bpy.data.worlds if w.use_nodes] + [m.node_tree for m in bpy.data.materials if m.use_nodes]:
        for n in tree.nodes:
            if n.type in ('BACKGROUND', 'EMISSION'):
                n.inputs['Strength'].default_value *= k
            elif n.type == 'BSDF_PRINCIPLED':
                n.inputs['Emission Strength'].default_value *= k
deps = bpy.context.evaluated_depsgraph_get
ORBIT = [(0., 0.), (8., 0.), (10., 3.), (14., -3.)]  # |delta azimuth|, delta elevation (deg); sign chosen per layout
ORBITS = {'default': ORBIT, 'narrow': [(a/2, e/2) for a, e in ORBIT], 'wide': [(a*2, e*2) for a, e in ORBIT]}
RATIOS = [float(r) for r in job['ratios']]
SETS = list(job['orbit_sets'])
assert 'default' in SETS and 2. in RATIOS
WNAME = lambda r: f'a{r:g}'


def ray(origin, direction, dist=50.):
    hit, loc, normal, _, obj, _ = scene.ray_cast(deps(), Vector(origin), Vector(direction).normalized(), distance=dist)
    return (loc, normal, obj) if hit else None


def import_glb(path, name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    new_names = [o.name for o in new]
    meshes = [o for o in new if o.type == 'MESH']
    for o in meshes:
        mw = o.matrix_world.copy(); o.parent = None; o.matrix_world = mw
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for n in new_names:  # joined meshes no longer exist; remove leftover empties/cameras by name
        if n != obj.name and n in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[n], do_unlink=True)
    vs = np.array([v.co[:] for v in obj.data.vertices])
    lo, hi = vs.min(0), vs.max(0)
    obj.data.transform(Matrix.Translation(Vector(-(lo + hi)/2)))
    obj.name = name
    return obj, float((hi - lo).max())


def emission_material(name, image):
    mat = bpy.data.materials.new(name); mat.use_nodes = True
    nt = mat.node_tree; [nt.nodes.remove(n) for n in list(nt.nodes)]
    o_ = nt.nodes.new('ShaderNodeOutputMaterial'); e_ = nt.nodes.new('ShaderNodeEmission'); t_ = nt.nodes.new('ShaderNodeTexImage')
    t_.image = image; nt.links.new(t_.outputs['Color'], e_.inputs['Color']); nt.links.new(e_.outputs['Emission'], o_.inputs['Surface'])
    mat.cycles.emission_sampling = 'NONE'
    return mat


# ----------------------------------------------------------------- objects, ids
for o in bpy.data.objects:
    o.pass_index = 4
for c in bpy.data.collections:
    if c.name in ('schoolDesk', 'teacherDesk'):
        for o in c.all_objects:
            o.pass_index = 3
desks = [o for o in scene.objects if o.type == 'EMPTY' and o.instance_collection is not None
         and o.instance_collection.name == 'schoolDesk']
ref, ext = import_glb(job['reference_glb'], 'reference_object'); ref.pass_index = 2
rs = .11/ext; ref.scale = (rs,)*3
size_b = float(rng.uniform(.12, .16))  # world-b target extent (a realistic object just above the surface)
tgt, text = import_glb(job['target_glb'], 'target'); base = size_b/text
tgt.pass_index = 1

# ----------------------------------------------------------------- render settings, camera, truth compositor
scene.render.engine = 'CYCLES'
cy = scene.cycles
cy.device = 'CPU'; cy.seed = 0; cy.use_denoising = False; cy.use_adaptive_sampling = False
scene.render.threads_mode = 'FIXED'; scene.render.threads = job['threads']
scene.render.resolution_x = scene.render.resolution_y = job['resolution']; scene.render.resolution_percentage = 100
scene.render.use_motion_blur = False
scene.render.image_settings.file_format = 'PNG'; scene.render.image_settings.color_depth = '8'
cam_data = bpy.data.cameras.new('paired_cam'); cam_data.sensor_fit = 'HORIZONTAL'; cam_data.sensor_width = 36.
cam_data.lens = job['focal_fraction']*36.; cam_data.clip_start = .01; cam_data.clip_end = 100.
cam = bpy.data.objects.new('paired_cam', cam_data); scene.collection.objects.link(cam); scene.camera = cam
vl = scene.view_layers[0]; vl.use_pass_z = True; vl.use_pass_object_index = True
scene.use_nodes = True; scene.render.use_compositing = True; scene.render.use_sequencer = False
nt = scene.node_tree; [nt.nodes.remove(n) for n in list(nt.nodes)]
rl = nt.nodes.new('CompositorNodeRLayers'); comp = nt.nodes.new('CompositorNodeComposite')
fo = nt.nodes.new('CompositorNodeOutputFile'); fo.format.file_format = 'OPEN_EXR'; fo.format.color_depth = '32'
fo.base_path = str(out/'truth_tmp'); fo.file_slots.clear(); fo.file_slots.new('depth'); fo.file_slots.new('index')
nt.links.new(rl.outputs['Image'], comp.inputs['Image'])
OURS = {ref.name, tgt.name, cam.name}


def look_from(eye, target):
    return (Vector(target) - Vector(eye)).normalized().to_track_quat('-Z', 'Y')


def set_pose(world, view):
    eye, rot = view
    cam.location = eye; cam.rotation_mode = 'QUATERNION'; cam.rotation_quaternion = rot
    tgt.location, tgt.scale = POSES[world]


def truth(slots=('depth', 'index')):
    for l in list(nt.links):
        if l.to_node == fo:
            nt.links.remove(l)
    for s in slots:
        nt.links.new(rl.outputs['Depth' if s == 'depth' else 'IndexOB'], fo.inputs[s])
    cy.samples = 1; cy.pixel_filter_type = 'BOX'; cy.filter_width = .01; cy.max_bounces = 0
    scene.render.filepath = str(out/'truth_tmp/_ignored.png'); bpy.ops.render.render(write_still=False)
    arrs = {}
    for s in slots:
        f = sorted((out/'truth_tmp').glob(f'{s}*.exr'))[-1]
        im = bpy.data.images.load(str(f)); w_, h_ = im.size
        arrs[s] = np.array(im.pixels[:], dtype=np.float32).reshape(h_, w_, -1)[::-1, :, 0]
        bpy.data.images.remove(im); f.unlink()
    for l in list(nt.links):
        if l.to_node == fo:
            nt.links.remove(l)
    return arrs


def shift(v):
    for o in list(scene.objects):
        if o.parent is None and o.name not in OURS:
            o.location = o.location + v


# ----------------------------------------------------------------- visibility-aware layout selection
layout = {'index': job['index'], 'background': job['background'], 'target': job['target'], 'size_b_m': size_b}
rejections = {'geometry': 0, 'visibility': 0}
accepted = False
for attempt in range(80):
    if job['background'] == 'support':  # Italian Flat: a named furniture top
        d = bpy.data.objects[job['support_objects'][rng.integers(len(job['support_objects']))]]
        bb = [d.matrix_world @ Vector(c) for c in d.bound_box]
        lo, hi = Vector([min(v[i] for v in bb) for i in range(3)]), Vector([max(v[i] for v in bb) for i in range(3)])
        x, y = rng.uniform(lo.x, hi.x), rng.uniform(lo.y, hi.y)
        h = ray((x, y, hi.z + .5), (0, 0, -1))
        if h is None or h[2].name != d.name or h[1].z < .95:
            rejections['geometry'] += 1; continue
        top = h[0].z; P = Vector((x, y, top + size_b/2 + .04))
        az, el, dist = rng.uniform(0, 2*math.pi), math.radians(rng.uniform(28, 38)), rng.uniform(.8, 1.0)
    elif job['background'] == 'desk':  # Classroom: a school desk
        d = desks[rng.integers(len(desks))]
        x, y = d.matrix_world.translation.x + rng.uniform(-.15, .15), d.matrix_world.translation.y + rng.uniform(-.15, .15)
        h = ray((x, y, 2.5), (0, 0, -1))
        if h is None or not (.6 < h[0].z < .9) or h[1].z < .95:
            rejections['geometry'] += 1; continue
        top = h[0].z; P = Vector((x, y, top + size_b/2 + .04))
        az, el, dist = rng.uniform(0, 2*math.pi), math.radians(rng.uniform(28, 38)), rng.uniform(.8, 1.0)
    else:  # Classroom: in front of the blackboard wall
        x, z = rng.uniform(.1, 1.7), rng.uniform(1.05, 1.5)
        h = ray((x, 0., z), (0, 1, 0))
        if h is None or abs(h[1].y) < .95:
            rejections['geometry'] += 1; continue
        top = None; P = h[0] + Vector((0, -.25, 0))
        az, el, dist = math.radians(270 + rng.uniform(-20, 20)), math.radians(rng.uniform(5, 15)), rng.uniform(.8, 1.0)
    C = P + dist*Vector((math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)))
    if C.z < .3 or C.z > 2.4 or ray(C, P - C, (P - C).length - .02) is not None:
        rejections['geometry'] += 1; continue
    lateral = Vector((-math.sin(az), math.cos(az), 0)).normalized()
    side = 1 if rng.uniform() < .5 else -1
    if job['background'] in ('desk', 'support'):
        spot = P + side*.18*lateral
        if job['background'] == 'desk':
            hh = ray((spot.x, spot.y, 2.5), (0, 0, -1)); bad = hh is None or not (.6 < hh[0].z < .9) or hh[1].z < .95
        else:
            hh = ray((spot.x, spot.y, top + .5), (0, 0, -1)); bad = hh is None or abs(hh[0].z - top) > .03 or hh[1].z < .95
        if bad:
            rejections['geometry'] += 1; continue
        ref_loc = Vector((spot.x, spot.y, hh[0].z + .055))
    else:
        ref_loc = P + side*.18*lateral + Vector((0, .2, -.05))
    if job['background'] == 'support':
        for o in bpy.data.objects:
            if o.pass_index == 3:
                o.pass_index = 4
        d.pass_index = 3
    shift(-C)
    P0 = P - C
    ref.location = ref_loc - C; ref.rotation_euler = (0, 0, float(rng.uniform(0, 2*math.pi)))
    tgt.rotation_euler = (float(rng.uniform(-.3, .3)), float(rng.uniform(-.3, .3)), float(rng.uniform(0, 2*math.pi)))
    tgt.location = P0/2; tgt.scale = (base/2,)*3
    bpy.context.view_layer.update()
    loc_a, scale_a = Vector(tgt.location), Vector(tgt.scale)  # world a at r = 2
    loc_b, scale_b = loc_a*2, scale_a*2
    POSES = {'b': (loc_b, scale_b), **{WNAME(r): (loc_b/r, scale_b/r) for r in RATIOS}}
    aim = (loc_a + loc_b + Vector(ref.location))/3
    for sign in (side, -side):
        vsets = {}
        for s in SETS:
            vs = []
            for k, (daz, del_) in enumerate(ORBITS[s]):
                if k == 0:
                    vs.append((Vector((0, 0, 0)), look_from((0, 0, 0), P0))); continue
                a2, e2 = az + sign*math.radians(daz), el + math.radians(del_)
                eye = P0 + dist*Vector((math.cos(e2)*math.cos(a2), math.cos(e2)*math.sin(a2), math.sin(e2)))
                vs.append((eye, look_from(eye, aim)))
            vsets[s] = vs
        # every (world, view set) pair that is rendered must show the target and the reference object
        PAIRS = [('b', s) for s in SETS] + [(WNAME(r), 'default') for r in RATIOS] + [('a2', s) for s in SETS if s != 'default']
        ok = True
        for w, s in PAIRS:
            for k in range(4):
                set_pose(w, vsets[s][k]); idx = np.rint(truth(('index',))['index'])
                if (idx == 1).sum() < 400 or (idx == 2).sum() < 200:
                    ok = False; break
            if not ok:
                break
        if ok:
            break
    if ok:
        accepted = True; break
    rejections['visibility'] += 1
    shift(C)
if not accepted:
    print('REJECTIONS', json.dumps(rejections)); raise SystemExit('no valid layout')
layout.update({'pivot': list(P), 'camera': list(C), 'azimuth_deg': math.degrees(az), 'elevation_deg': math.degrees(el),
               'distance_m': dist, 'desk_top_z': top, 'attempt': attempt, 'rejections': rejections, 'reference_side': side,
               'orbit_sign': sign, 'desk': d.name if job['background'] in ('desk', 'support') else None,
               'view_sets': {s: [{'eye': list(e), 'quat': list(q)} for e, q in vs] for s, vs in vsets.items()},
               'ratios': RATIOS, 'pairs': PAIRS})

# ----------------------------------------------------------------- bake scene lighting into the scanned target (world b)
set_pose('b', vsets['default'][0])
cy.samples = job['bake_samples']
img = bpy.data.images.new('target_bake', 1024, 1024)
for m in tgt.data.materials:
    node = m.node_tree.nodes.new('ShaderNodeTexImage'); node.image = img; m.node_tree.nodes.active = node
bpy.ops.object.select_all(action='DESELECT'); tgt.select_set(True); bpy.context.view_layer.objects.active = tgt
bpy.ops.object.bake(type='DIFFUSE', pass_filter={'COLOR', 'DIRECT', 'INDIRECT'}, margin=8, use_clear=True)
img.filepath_raw = str(out/'target_bake.png'); img.file_format = 'PNG'; img.save()
mats = [emission_material(f'target_baked_{i}', img) for i in range(len(tgt.data.materials))]
tgt.data.materials.clear()
for m in mats:
    tgt.data.materials.append(m)
for flag in ('diffuse', 'glossy', 'transmission', 'volume_scatter', 'shadow'):
    setattr(tgt, f'visible_{flag}', False)
tgt.visible_camera = True

# ----------------------------------------------------------------- renders
def render(world, view, name):
    set_pose(world, view)
    cy.samples = job['samples']; cy.pixel_filter_type = 'BLACKMAN_HARRIS'; cy.filter_width = 1.5; cy.max_bounces = 8
    scene.render.filepath = str(out/f'rgb-{name}.png'); bpy.ops.render.render(write_still=True)


def save_truth(world, view, name):
    set_pose(world, view); t = truth()
    np.savez_compressed(out/f'truth-{name}.npz', depth_camera_z=t['depth'].astype(np.float64),
                        object_id=np.rint(t['index']).astype(np.int32))


render('b', vsets['default'][0], 'ref')  # one reference image for every world
for w in ['b'] + [WNAME(r) for r in RATIOS]:
    save_truth(w, vsets['default'][0], f'{w}-v0')
for w, s in PAIRS:
    for k in (1, 2, 3):
        render(w, vsets[s][k], f'{w}-{s}-v{k}'); save_truth(w, vsets[s][k], f'{w}-{s}-v{k}')
layout['poses'] = {w: {'loc': list(l), 'scale': list(sc)} for w, (l, sc) in POSES.items()}
(out/'layout.json').write_text(json.dumps(layout, indent=1, default=float) + '\n')
print('REALISM JOB DONE', json.dumps({k: layout[k] for k in ('index', 'background', 'target', 'attempt', 'rejections', 'orbit_sign')}))
