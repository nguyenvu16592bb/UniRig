"""validate_rig.py
Rig quality check for ANY rigged character file (GLB or FBX).
Fresh script, written from the design brief. Does NOT copy any notebook code.

Checks and reports (JSON):
  1. Bones: count + names; flags a missing/empty armature.
  2. Skin weights: verts with NO weight, verts whose weight sum deviates
     from 1.0 (bad sums), and the worst deviation.
  3. Unused bones: bones that control no verts (empty vertex group, or
     no vertex group at all) — dead bones that bloat the rig.
  4. Deformation: for each MAIN bone (hips, chest, head, upper arms,
     thighs) rotate it and measure whether the verts it should drive
     actually move. A bone whose verts do not move is not driving the mesh.
  5. Grounding: mesh min z (feet should rest at z~0) and verts below z=0.
  6. Issues: a plain list of everything found, plus an overall pass/fail.
     PASS = no unweighted verts, no bad weight sums, no unused bones,
     every main bone deforms, min z >= -0.01 m.

Bone mapping is POSITION-based (works on the UniRig 30-bone rig AND the
Mixamo 21-bone rig): head = bone with max head-z; the hips is the chain
bone whose descendant chain reaches the ground (legs); the chest is the
chain bone whose descendant chain stays up (arms).

Usage (Blender 4.2 headless):
    blender -b --python validate_rig.py -- <input.glb|fbx> <output_report.json>
"""
import bpy, math, sys, os, json
from mathutils import Vector

WEIGHT_TOL = 0.01   # weight sums must be within this of 1.0
GROUND_TOL = 0.01   # min z must be >= -this to pass grounding
DEFORM_MIN = 0.001  # a bone must move its verts by at least this (1 mm)

def log(msg):
    print("[VALID] " + str(msg))

def parse_args():
    argv = sys.argv
    args = argv[argv.index('--') + 1:] if '--' in argv else []
    inp = args[0] if len(args) > 0 else ''
    jout = args[1] if len(args) > 1 else ''
    return inp, jout

# ---------- world helpers ----------
def bone_head_world(arm, bone):
    return arm.matrix_world @ bone.head_local

def bone_tail_world(arm, bone):
    return arm.matrix_world @ bone.tail_local

def vert_world(mesh, v):
    return mesh.matrix_world @ v.co

# ---------- import ----------
def import_file(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if path.lower().endswith('.fbx'):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    if not arms:
        raise RuntimeError("No armature found in " + path)
    arm = arms[0]
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    main = None
    for m in meshes:
        if any(mod.type == 'ARMATURE' for mod in m.modifiers):
            if main is None or len(m.data.vertices) > len(main.data.vertices):
                main = m
    if main is None and meshes:
        main = max(meshes, key=lambda m: len(m.data.vertices))
    for pb in arm.pose.bones:
        pb.rotation_mode = 'XYZ'
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    return arm, main

# ---------- orientation ----------
def determine_orientation(arm, mesh):
    mw = mesh.matrix_world
    zs = [(mw @ v.co).z for v in mesh.data.vertices]
    zmin, zmax = min(zs), max(zs)
    height = zmax - zmin
    head_z = zmin + 0.8 * height
    ys = [(mw @ v.co).y for v in mesh.data.vertices if (mw @ v.co).z >= head_z]
    ymean = sum(ys) / len(ys) if ys else 0.0
    front = Vector((0.0, 1.0, 0.0)) if ymean >= 0 else Vector((0.0, -1.0, 0.0))
    up = Vector((0.0, 0.0, 1.0))
    right = front.cross(up)
    return front, right, up, height, zmin

# ---------- bone mapping (position-based, UniRig 30-bone AND Mixamo 21-bone) ----------
def follow_chain(start_bone, max_len):
    chain = [start_bone]
    cur = start_bone
    while len(chain) < max_len:
        children = list(cur.children)
        if not children:
            break
        nxt = max(children, key=lambda b: (b.tail_local - b.head_local).length)
        chain.append(nxt)
        cur = nxt
    return chain

def _chain_min_tail_z(arm, start, height, zmin):
    cur = start
    minz = bone_tail_world(arm, cur).z
    for _ in range(5):
        children = list(cur.children)
        if not children:
            break
        nxt = max(children, key=lambda b: (b.tail_local - b.head_local).length)
        cur = nxt
        minz = min(minz, bone_tail_world(arm, cur).z)
    return minz

def map_bones(arm, front, right, height=1.0, zmin=0.0):
    bones = arm.data.bones
    head_bone = max(bones, key=lambda b: bone_head_world(arm, b).z)
    chain = []
    cur = head_bone
    while cur is not None:
        chain.append(cur)
        cur = cur.parent
    chain.reverse()
    if len(chain) < 2:
        raise RuntimeError("Spine chain too short (%d bones)" % len(chain))
    chain_set = set(b.name for b in chain)
    ground_thresh = zmin + 0.15 * height
    hips = None
    chest = None
    leg_roots = []
    arm_roots = []
    for b in chain:
        kids = [c for c in b.children if c.name not in chain_set]
        for k in kids:
            if _chain_min_tail_z(arm, k, height, zmin) < ground_thresh:
                if hips is None:
                    hips = b
                leg_roots.append(k)
            else:
                chest = b
                arm_roots.append(k)
    if hips is None:
        hips = chain[1] if len(chain) > 2 else chain[0]
    if chest is None:
        chest = chain[-2] if len(chain) > 2 else chain[-1]
    hi = chain.index(hips)
    ci = chain.index(chest)
    spine = chain[hi:ci + 1] if ci >= hi else [hips, chest]
    hips_pos = bone_head_world(arm, hips)
    def side(bone):
        d = bone_head_world(arm, bone) - hips_pos
        return 'R' if d.dot(right) >= 0 else 'L'
    legs = {}
    for r in leg_roots:
        legs[side(r)] = [b.name for b in follow_chain(r, 4)]
    arms = {}
    for r in arm_roots:
        arms[side(r)] = [b.name for b in follow_chain(r, 4)]
    return {
        'root': chain[0].name,
        'hips': hips.name,
        'spine': [b.name for b in spine],
        'chest': chest.name,
        'head': head_bone.name,
        'legs': legs,
        'arms': arms,
    }

# ---------- weight helpers ----------
def vert_weights(mesh, v):
    w = {}
    for g in v.groups:
        w[mesh.vertex_groups[g.group].name] = g.weight
    return w

# ---------- checks ----------
def check_weights(mesh):
    unweighted = 0
    bad_sum = 0
    max_dev = 0.0
    worst_vert = None
    for v in mesh.data.vertices:
        w = vert_weights(mesh, v)
        total = sum(w.values())
        if not w or total <= 0.0:
            unweighted += 1
        dev = abs(total - 1.0)
        if dev > WEIGHT_TOL:
            bad_sum += 1
            if dev > max_dev:
                max_dev = dev
                worst_vert = v.index
    return {
        'vert_count': len(mesh.data.vertices),
        'unweighted_verts': unweighted,
        'bad_weight_sum_verts': bad_sum,
        'max_weight_sum_deviation': round(max_dev, 4),
        'worst_vert_index': worst_vert,
    }

def check_unused_bones(arm, mesh):
    # a bone is "used" if its vertex group has at least one vert with weight > 0
    used = set()
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.weight > 0.0:
                used.add(mesh.vertex_groups[g.group].name)
    unused = []
    no_group = []
    for b in arm.data.bones:
        if b.name not in used:
            g = mesh.vertex_groups.get(b.name)
            if g is None:
                no_group.append(b.name)
            else:
                unused.append(b.name)
    return {
        'unused_bones_empty_group': unused,
        'unused_bones_no_group': no_group,
        'used_bone_count': len(used),
    }

def check_grounding(mesh):
    mw = mesh.matrix_world
    zs = [(mw @ v.co).z for v in mesh.data.vertices]
    min_z = min(zs)
    below = sum(1 for z in zs if z < 0.0)
    return {
        'min_z_m': round(min_z, 5),
        'verts_below_z0': below,
    }

def check_deformation(mesh, arm, mapping):
    """For each MAIN bone, rotate it (0.3 rad, each axis, take the best) and
    measure the mean displacement of the verts it dominates. Returns a dict
    bone -> {verts, mean_disp_m, moved(bool)}."""
    mw = mesh.matrix_world
    # dominant bone per vert
    dom_of = {}
    for v in mesh.data.vertices:
        w = vert_weights(mesh, v)
        if w:
            dom_of[v.index] = max(w, key=lambda k: w[k])
    # main bones to test: hips, chest, head, upper arms, thighs
    targets = []
    targets.append(('hips', mapping['hips']))
    targets.append(('chest', mapping['chest']))
    targets.append(('head', mapping['head']))
    for side, chain in mapping.get('arms', {}).items():
        if chain:
            targets.append(('arm_%s_upper' % side, chain[0]))
    for side, chain in mapping.get('legs', {}).items():
        if chain:
            targets.append(('leg_%s_thigh' % side, chain[0]))
    deps = bpy.context.evaluated_depsgraph_get()
    out = {}
    for label, bname in targets:
        idxs = [i for i, d in dom_of.items() if d == bname]
        if not idxs:
            out[label] = {'bone': bname, 'verts_dominated': 0, 'mean_disp_m': 0.0, 'moved': False,
                          'detail': 'no verts dominated by this bone'}
            continue
        # sample at most 500 verts for speed
        sample = idxs[::max(1, len(idxs) // 500)][:500]
        base = {i: Vector(mw @ mesh.data.vertices[i].co) for i in sample}
        pb = arm.pose.bones[bname]
        pb.rotation_mode = 'XYZ'
        best = 0.0
        for axis_idx in (0, 1, 2):
            r = list(pb.rotation_euler)
            r[axis_idx] = r[axis_idx] + 0.3
            pb.rotation_euler = r
            bpy.context.view_layer.update()
            eval_obj = mesh.evaluated_get(deps)
            eval_data = eval_obj.data
            tot = 0.0
            for i in sample:
                tot += (mw @ eval_data.vertices[i].co - base[i]).length
            mean = tot / len(sample)
            if mean > best:
                best = mean
            pb.rotation_euler = (0.0, 0.0, 0.0)
            bpy.context.view_layer.update()
        out[label] = {
            'bone': bname,
            'verts_dominated': len(idxs),
            'mean_disp_m': round(best, 4),
            'moved': best >= DEFORM_MIN,
        }
    return out

# ---------- main ----------
def main():
    inp, jout = parse_args()
    if not inp:
        print("Usage: blender -b --python validate_rig.py -- <input.glb|fbx> [report.json]")
        return 1
    arm, mesh = import_file(inp)
    log("armature=%s mesh=%s verts=%d bones=%d" % (arm.name, mesh.name, len(mesh.data.vertices), len(arm.data.bones)))
    front, right, up, height, zmin = determine_orientation(arm, mesh)
    mapping = map_bones(arm, front, right, height, zmin)
    log("mapping: " + json.dumps(mapping))
    bones = {
        'bone_count': len(arm.data.bones),
        'bone_names': sorted([b.name for b in arm.data.bones]),
        'mapping': mapping,
    }
    weights = check_weights(mesh)
    unused = check_unused_bones(arm, mesh)
    ground = check_grounding(mesh)
    deform = check_deformation(mesh, arm, mapping)
    # issues (fail-causing) vs warnings (reported, do not fail)
    issues = []
    warnings = []
    if weights['unweighted_verts'] > 0:
        issues.append("%d verts have no skin weight" % weights['unweighted_verts'])
    if weights['bad_weight_sum_verts'] > 0:
        issues.append("%d verts have a weight sum deviating from 1.0 by > %.2f (max dev %.4f)"
                      % (weights['bad_weight_sum_verts'], WEIGHT_TOL, weights['max_weight_sum_deviation']))
    for b in unused['unused_bones_empty_group']:
        issues.append("bone '%s' has an empty vertex group (drives no verts)" % b)
    for b in unused['unused_bones_no_group']:
        issues.append("bone '%s' has no vertex group at all" % b)
    for label, d in deform.items():
        if not d['moved']:
            issues.append("bone '%s' (%s) does not deform the mesh (mean disp %.4f m, %d verts)"
                          % (d['bone'], label, d['mean_disp_m'], d['verts_dominated']))
    if ground['min_z_m'] < -GROUND_TOL:
        issues.append("mesh dips below the ground (min z %.4f m, %d verts below z=0)"
                      % (ground['min_z_m'], ground['verts_below_z0']))
    elif ground['verts_below_z0'] > 0 and ground['min_z_m'] < -0.001:
        warnings.append("%d verts slightly below z=0 (min z %.4f m, within 10 mm)"
                        % (ground['verts_below_z0'], ground['min_z_m']))
    # a min z between -0.001 and 0 is float noise from the GLB round-trip,
    # not a real grounding problem — do not even warn about it.
    report = {
        'file': inp,
        'mesh': mesh.name,
        'armature': arm.name,
        'height_m': round(height, 4),
        'bones': bones,
        'weights': weights,
        'unused_bones': unused,
        'grounding': ground,
        'deformation': deform,
        'issues': issues,
        'warnings': warnings,
        'pass': len(issues) == 0,
    }
    log("issues (%d): %s" % (len(issues), json.dumps(issues)))
    log("warnings (%d): %s" % (len(warnings), json.dumps(warnings)))
    log("PASS" if report['pass'] else "FAIL")
    if jout:
        with open(jout, 'w') as f:
            json.dump(report, f, indent=2)
        log("wrote " + jout)
    print("[VALID_SUMMARY] " + json.dumps(report))
    return 0

if __name__ == '__main__' or True:
    try:
        rc = main()
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[VALID] FAILED: %s" % e)
        raise SystemExit(2)
