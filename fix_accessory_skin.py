"""fix_accessory_skin.py
Post-process a rigged chibi character so ACCESSORIES follow the right bone.
Fresh script, written from the design brief. Does NOT copy any notebook code.

Accessories and their correct bone
  - Helmet / horns / helmet-wings  -> Head bone
  - Tail                            -> Hips bone
  - Braids (hair strands)           -> Head bone (or Neck if the rig has one)

Principle (position / distance based)
  An accessory vert is OUTSIDE the main body region: above the shoulders
  (helmet, horns, wings) or behind the back (tail, braids). For each such
  vert we find its NEAREST bone (point-to-segment distance). If the nearest
  bone is the correct accessory bone (Head / Hips) but the vert's DOMINANT
  weight is on a different bone (typically an arm / shoulder / leg bone
  that happens to be near the accessory), the accessory gets pulled off
  when that limb moves. We re-assign the vert to the correct bone.

Regions
  - Head accessories: world z above the shoulder line.
  - Tail: behind the back (world y behind the hips by > TAIL_BACK_M) and
    at hip height (knee_z <= z <= chest_z).
  - Braids: behind the head (world y behind the head bone) and between
    chest height and head height, near the centre back (|x| small).

Deformation test: rotate the Head bone and check the reassigned
head-accessory verts move with it; rotate the Hips bone and check the
reassigned tail verts move with it. A vert that does not move is
detached (still driven by the wrong bone).

Bone mapping is POSITION-based (works on the UniRig 30-bone rig AND the
Mixamo 21-bone rig): head = bone with max head-z; the hips is the chain
bone whose descendant chain reaches the ground (legs); the chest is the
chain bone whose descendant chain stays up (arms).

Usage (Blender 4.2 headless):
    blender -b --python fix_accessory_skin.py -- <input.glb> <output_fixed.glb> <output_summary.json>
"""
import bpy, math, sys, os, json
from mathutils import Vector

EPS = 0.01
TAIL_BACK_M = 0.12   # a tail sticks out > 12 cm behind the hips centre
BRAID_BACK_M = 0.05  # a braid hangs > 5 cm behind the head bone
BRAID_HALF_WIDTH = 0.10

def log(msg):
    print("[ACC] " + str(msg))

def parse_args():
    argv = sys.argv
    args = argv[argv.index('--') + 1:] if '--' in argv else []
    inp = args[0] if len(args) > 0 else ''
    out = args[1] if len(args) > 1 else ''
    jout = args[2] if len(args) > 2 else ''
    return inp, out, jout

# ---------- world helpers ----------
def bone_head_world(arm, bone):
    return arm.matrix_world @ bone.head_local

def bone_tail_world(arm, bone):
    return arm.matrix_world @ bone.tail_local

def vert_world(mesh, v):
    return mesh.matrix_world @ v.co

def point_segment_dist(p, a, b):
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-12:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return (p - (a + t * ab)).length

def bone_segment_world(arm, bone):
    return (bone_head_world(arm, bone), bone_tail_world(arm, bone))

# ---------- import ----------
def import_glb(path):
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
    for m in list(meshes):
        if m is not main:
            log("Removing stray mesh: %s (%d verts)" % (m.name, len(m.data.vertices)))
            bpy.data.objects.remove(m, do_unlink=True)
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
    log("height=%.3f head_y_mean=%.4f front=%s right=%s" % (height, ymean, tuple(front), tuple(right)))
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
    # neck bone, if the rig has one (Mixamo has Neck; UniRig 30-bone does not).
    # Search the FULL chain (root..head), not just the spine list, because
    # the spine list stops at the chest and the Neck sits between chest and head.
    neck = None
    for b in chain:
        if 'neck' in b.name.lower():
            neck = b.name
            break
    mapping = {
        'root': chain[0].name,
        'hips': hips.name,
        'spine': [b.name for b in spine],
        'chest': chest.name,
        'head': head_bone.name,
        'neck': neck,
        'legs': legs,
        'arms': arms,
    }
    log("mapping: " + json.dumps(mapping))
    return mapping

# ---------- weight helpers ----------
def vert_weights(mesh, v):
    w = {}
    for g in v.groups:
        w[mesh.vertex_groups[g.group].name] = g.weight
    return w

def dominant_bone(mesh, v):
    w = vert_weights(mesh, v)
    if not w:
        return None, 0.0
    name = max(w, key=lambda k: w[k])
    return name, w[name]

def nearest_bone(mesh, arm, p, bone_names):
    """Return (bone_name, distance) of the nearest bone segment to point p."""
    best = None
    for bn in bone_names:
        b = arm.data.bones.get(bn)
        if b is None:
            continue
        a, c = bone_segment_world(arm, b)
        d = point_segment_dist(p, a, c)
        if best is None or d < best[1]:
            best = (bn, d)
    return best

def reassign_vert(mesh, v, target_bone, weight=1.0):
    """Set a vertex to be driven (almost) entirely by target_bone."""
    w = vert_weights(mesh, v)
    for gname in list(w.keys()):
        g = mesh.vertex_groups.get(gname)
        if g is not None:
            try:
                g.remove([v.index])
            except RuntimeError:
                pass
    g = mesh.vertex_groups.get(target_bone)
    if g is None:
        g = mesh.vertex_groups.new(name=target_bone)
    g.add([v.index], weight, 'REPLACE')

# ---------- accessory fix ----------
def fix_accessories(mesh, arm, mapping, front, right, height, zmin):
    mw = mesh.matrix_world
    head_bone = arm.data.bones[mapping['head']]
    hips_bone = arm.data.bones[mapping['hips']]
    chest_bone = arm.data.bones[mapping['chest']]
    head_pos = bone_head_world(arm, head_bone)
    hips_pos = bone_head_world(arm, hips_bone)
    chest_pos = bone_head_world(arm, chest_bone)
    # shoulder line: average head-z of the shoulder (first arm-chain) bones
    shoulder_zs = []
    for side, chain in mapping['arms'].items():
        if chain:
            shoulder_zs.append(bone_head_world(arm, arm.data.bones[chain[0]]).z)
    shoulder_z = sum(shoulder_zs) / len(shoulder_zs) if shoulder_zs else chest_pos.z
    # knee line: shin bone head z (min over sides)
    knee_zs = []
    for side, chain in mapping['legs'].items():
        if len(chain) > 1:
            knee_zs.append(bone_head_world(arm, arm.data.bones[chain[1]]).z)
    knee_z = min(knee_zs) if knee_zs else zmin + 0.28 * height
    # all bone names for nearest-bone search
    all_bones = [b.name for b in arm.data.bones]
    # braid target: Neck if present, else Head
    braid_target = mapping.get('neck') or mapping['head']
    stats = {
        'shoulder_z': round(shoulder_z, 4),
        'knee_z': round(knee_z, 4),
        'head_accessory_reassigned': 0,
        'tail_reassigned': 0,
        'braid_reassigned': 0,
        'head_accessory_verts': [],
        'tail_verts': [],
        'braid_verts': [],
    }
    full = {'head': [], 'tail': [], 'braid': []}
    for v in mesh.data.vertices:
        p = mw @ v.co
        dom, dw = dominant_bone(mesh, v)
        # --- head accessories (helmet / horns / wings): above the shoulders
        if p.z > shoulder_z:
            near = nearest_bone(mesh, arm, p, all_bones)
            if near and near[0] == mapping['head'] and dom != mapping['head']:
                reassign_vert(mesh, v, mapping['head'])
                stats['head_accessory_reassigned'] += 1
                full['head'].append(v.index)
                if len(stats['head_accessory_verts']) < 5:
                    stats['head_accessory_verts'].append(v.index)
                continue
        # --- tail: behind the back at hip height
        # behind = opposite the front direction from the hips centre
        back_offset = (p - hips_pos).dot(-front)
        if knee_z <= p.z <= chest_pos.z and back_offset > TAIL_BACK_M:
            near = nearest_bone(mesh, arm, p, all_bones)
            if near and near[0] == mapping['hips'] and dom != mapping['hips']:
                reassign_vert(mesh, v, mapping['hips'])
                stats['tail_reassigned'] += 1
                full['tail'].append(v.index)
                if len(stats['tail_verts']) < 5:
                    stats['tail_verts'].append(v.index)
                continue
        # --- braids: behind the head, between chest and head height, centre back
        behind_head = (p - head_pos).dot(-front)
        if chest_pos.z <= p.z <= head_pos.z + 0.15 and behind_head > BRAID_BACK_M:
            # near the centre back (small |x| relative to the hips centre)
            if abs((p - hips_pos).dot(right)) < BRAID_HALF_WIDTH:
                near = nearest_bone(mesh, arm, p, all_bones)
                if near and near[0] in (mapping['head'], braid_target) and dom not in (mapping['head'], braid_target):
                    reassign_vert(mesh, v, braid_target)
                    stats['braid_reassigned'] += 1
                    full['braid'].append(v.index)
                    if len(stats['braid_verts']) < 5:
                        stats['braid_verts'].append(v.index)
                    continue
    bpy.context.view_layer.update()
    return stats, full

# ---------- deformation test ----------
def deformation_test(mesh, arm, mapping, front, right, full):
    """Rotate Head and Hips; check the reassigned accessory verts follow.
    Returns a dict. Restores the pose afterwards.
    full = {'head': [vert indices], 'tail': [...], 'braid': [...]}"""
    mw = mesh.matrix_world
    deps = bpy.context.evaluated_depsgraph_get()
    def measure(bone_name, angle_rad, axis_idx, vert_indices):
        if not vert_indices:
            return None
        pb = arm.pose.bones[bone_name]
        pb.rotation_mode = 'XYZ'
        base = {}
        for i in vert_indices:
            base[i] = Vector(mw @ mesh.data.vertices[i].co)
        r = list(pb.rotation_euler)
        r[axis_idx] = r[axis_idx] + angle_rad
        pb.rotation_euler = r
        bpy.context.view_layer.update()
        eval_obj = mesh.evaluated_get(deps)
        eval_data = eval_obj.data
        disps = []
        for i in vert_indices:
            wco = mw @ eval_data.vertices[i].co
            disps.append((wco - base[i]).length)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        if not disps:
            return None
        moved = sum(1 for d in disps if d > 0.005)
        return {
            'verts_tested': len(disps),
            'verts_moved_over_5mm': moved,
            'mean_displacement_m': round(sum(disps) / len(disps), 4),
            'max_displacement_m': round(max(disps), 4),
        }
    out = {}
    # head accessories: rotate Head 0.3 rad around X (pitch)
    out['head_accessory_follow_head'] = measure(mapping['head'], 0.3, 0, full.get('head', []))
    out['tail_follow_hips'] = measure(mapping['hips'], 0.3, 0, full.get('tail', []))
    out['braid_follow_head'] = measure(mapping.get('neck') or mapping['head'], 0.3, 0, full.get('braid', []))
    return out

# ---------- export ----------
def export_glb(mesh, arm, out_path):
    bpy.ops.object.select_all(action='DESELECT')
    mesh.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format='GLB',
        use_selection=True,
        export_apply=True,
    )
    log("exported %s (%d bytes)" % (out_path, os.path.getsize(out_path)))

# ---------- main ----------
def main():
    inp, out, jout = parse_args()
    if not inp or not out:
        print("Usage: blender -b --python fix_accessory_skin.py -- <in.glb> <out_fixed.glb> [summary.json]")
        return 1
    arm, mesh = import_glb(inp)
    log("armature=%s mesh=%s verts=%d bones=%d" % (arm.name, mesh.name, len(mesh.data.vertices), len(arm.data.bones)))
    front, right, up, height, zmin = determine_orientation(arm, mesh)
    mapping = map_bones(arm, front, right, height, zmin)
    # count head-accessory candidates BEFORE the fix (for the report)
    stats, full = fix_accessories(mesh, arm, mapping, front, right, height, zmin)
    deform = deformation_test(mesh, arm, mapping, front, right, full)
    log("ACCESSORY: " + json.dumps(stats))
    log("DEFORM: " + json.dumps(deform))
    export_glb(mesh, arm, out)
    summary = {
        'input': inp,
        'output': out,
        'bone_count': len(arm.data.bones),
        'mapping': mapping,
        'height_m': round(height, 4),
        'accessory_fix': stats,
        'deformation_test': deform,
    }
    if jout:
        with open(jout, 'w') as f:
            json.dump(summary, f, indent=2)
        log("wrote " + jout)
    print("[ACC_SUMMARY] " + json.dumps(summary))
    return 0

if __name__ == '__main__' or True:
    try:
        rc = main()
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[ACC] FAILED: %s" % e)
        raise SystemExit(2)
