"""fix_robe_skin.py
Post-process a UniRig-rigged (or Mixamo-rigged) chibi character to improve
long-robe deformation. Fresh script, written from the design brief.
Does NOT copy any notebook code.

Problem it fixes
  - The long robe hides the legs. Hem verts (below the knee) are often
    weighted to the FOOT/TOE bones, so when the character runs the hem
    follows the foot's rotation, dips below the ground, or splits (a vert
    weighted to BOTH legs gets pulled in two directions when the legs
    separate).
  - A few hem/toe verts rest slightly below z=0 (nhanvat1: min z -0.0065 m).

What it does
  (a) Finds hem verts (world z below the knee line) whose DOMINANT bone is
      a foot or toe bone, and re-weights them to the thigh + shin + hips
      of the SAME side only (inverse-distance, foot/toe excluded), so the
      hem follows the leg smoothly and never splits across the two legs.
  (b) Detects "split" verts (weight > 0.10 on a left-leg bone AND > 0.10 on
      a right-leg bone) and re-assigns them to the nearest single side.
  (c) Clamps any vert resting below z=0 up to z=0 (grounding fix).
  (d) Reports before/after stats and runs a deformation test (rotate one
      thigh, measure hem follow + grounding).

Bone mapping is POSITION-based (works on the UniRig 30-bone rig AND the
Mixamo 21-bone rig): head = bone with max head-z; walk parents to the
root to get the spine chain; legs = non-spine children of the hips;
arms = non-spine children of the chest.

Usage (Blender 4.2 headless):
    blender -b --python fix_robe_skin.py -- <input.glb> <output_fixed.glb> <output_summary.json>
"""
import bpy, math, sys, os, json
from mathutils import Vector

EPS = 0.01          # distance epsilon for inverse-distance weights
SPLIT_THRESH = 0.10 # a vert is "split" if it has > this weight on both legs
HIPS_FACTOR = 0.5   # hips get a reduced factor so they stabilise, not dominate

def log(msg):
    print("[ROBE] " + str(msg))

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

def set_vert_world_z(mesh, v, z):
    """Move a vertex so its WORLD z becomes z (keeps world x/y)."""
    w = vert_world(mesh, v)
    new_w = Vector((w.x, w.y, z))
    v.co = mesh.matrix_world.inverted() @ new_w

def point_segment_dist(p, a, b):
    """Distance from point p to segment a-b (all Vector)."""
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-12:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return (p - (a + t * ab)).length

# ---------- import ----------
def import_glb(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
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

# ---------- bone mapping (position-based, robust for UniRig 30-bone AND Mixamo 21-bone) ----------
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
    """Follow the longest descendant chain from start; return its lowest tail z.
    A leg chain reaches near the ground; an arm chain stays in the upper half."""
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
    chain.reverse()  # root ... head
    if len(chain) < 2:
        raise RuntimeError("Spine chain too short (%d bones)" % len(chain))
    chain_set = set(b.name for b in chain)
    ground_thresh = zmin + 0.15 * height
    # hips = first chain bone (from the root) with a leg-root child
    #   (a leg root's longest chain reaches near the ground).
    # chest = last chain bone (from the head) with an arm-root child
    #   (an arm root's longest chain stays in the upper half).
    hips = None
    chest = None
    leg_roots = []   # (bone, side-later)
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
        # fallback: the second bone in the chain (or the root)
        hips = chain[1] if len(chain) > 2 else chain[0]
    if chest is None:
        chest = chain[-2] if len(chain) > 2 else chain[-1]
    # spine = chain from hips to chest inclusive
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
    mapping = {
        'root': chain[0].name,
        'hips': hips.name,
        'spine': [b.name for b in spine],
        'chest': chest.name,
        'head': head_bone.name,
        'legs': legs,
        'arms': arms,
    }
    log("mapping: " + json.dumps(mapping))
    if 'R' not in legs or 'L' not in legs:
        log("WARNING: leg mapping incomplete: %s" % json.dumps(legs))
    if 'R' not in arms or 'L' not in arms:
        log("WARNING: arm mapping incomplete: %s" % json.dumps(arms))
    return mapping

def leg_bone_sets(mapping):
    """Return (thigh, shin, foot, toe) bone names per side, and the full
    foot/toe set and leg set (both sides). Chain order is root->tip."""
    out = {}
    for side, chain in mapping['legs'].items():
        out[side] = {
            'thigh': chain[0] if len(chain) > 0 else None,
            'shin': chain[1] if len(chain) > 1 else None,
            'foot': chain[2] if len(chain) > 2 else None,
            'toe': chain[3] if len(chain) > 3 else None,
        }
    foot_toe = set()
    leg_all = set()
    for side, d in out.items():
        if d['foot']:
            foot_toe.add(d['foot'])
        if d['toe']:
            foot_toe.add(d['toe'])
        for k in ('thigh', 'shin', 'foot', 'toe'):
            if d[k]:
                leg_all.add(d[k])
    return out, foot_toe, leg_all

# ---------- weight analysis ----------
def vert_weights(mesh, v):
    """Return {group_name: weight} for a vertex."""
    w = {}
    for g in v.groups:
        name = mesh.vertex_groups[g.group].name
        w[name] = g.weight
    return w

def dominant_bone(mesh, v):
    w = vert_weights(mesh, v)
    if not w:
        return None, 0.0
    name = max(w, key=lambda k: w[k])
    return name, w[name]

def analyse(mesh, arm, mapping, foot_toe, leg_all, knee_z, zmin):
    """Collect before/after stats. Returns a dict."""
    mw = mesh.matrix_world
    n = len(mesh.data.vertices)
    foot_dom = 0
    split = 0
    below_zero = 0
    min_z = float('inf')
    hem_verts = 0
    hem_foot_dom = 0
    for v in mesh.data.vertices:
        wco = mw @ v.co
        z = wco.z
        if z < min_z:
            min_z = z
        if z < 0.0:
            below_zero += 1
        w = vert_weights(mesh, v)
        dom, dw = dominant_bone(mesh, v)
        if dom in foot_toe:
            foot_dom += 1
        # split: > SPLIT_THRESH on a left leg bone AND on a right leg bone
        lw = max([w.get(b, 0.0) for b in leg_all if _is_left_leg_bone(b, mapping)], default=0.0)
        rw = max([w.get(b, 0.0) for b in leg_all if _is_right_leg_bone(b, mapping)], default=0.0)
        if lw > SPLIT_THRESH and rw > SPLIT_THRESH:
            split += 1
        if z < knee_z:
            hem_verts += 1
            if dom in foot_toe:
                hem_foot_dom += 1
    return {
        'vert_count': n,
        'min_z': round(min_z, 5),
        'verts_below_z0': below_zero,
        'verts_dominated_by_foot_toe': foot_dom,
        'split_verts_both_legs': split,
        'hem_verts_below_knee': hem_verts,
        'hem_verts_dominated_by_foot_toe': hem_foot_dom,
    }

def _is_left_leg_bone(name, mapping):
    return 'L' in mapping['legs'] and name in mapping['legs']['L']

def _is_right_leg_bone(name, mapping):
    return 'R' in mapping['legs'] and name in mapping['legs']['R']

# ---------- robe fix ----------
def fix_robe(mesh, arm, mapping, leg_info, foot_toe, knee_z, front, right):
    """Re-weight hem verts dominated by foot/toe; re-assign split verts to
    one side; clamp verts below z=0. Returns (changed, clamped, split_fixed)."""
    mw = mesh.matrix_world
    leg_info_map = leg_info  # dict: side -> {'thigh','shin','foot','toe'} bone names
    hips_bone = arm.data.bones[mapping['hips']]
    hips_a = bone_head_world(arm, hips_bone)
    hips_b = bone_tail_world(arm, hips_bone)
    # bone segments (world) per side: thigh, shin
    segs = {}
    for side, d in leg_info_map.items():
        segs[side] = {}
        for key in ('thigh', 'shin'):
            bn = d.get(key)
            if bn:
                b = arm.data.bones[bn]
                segs[side][key] = (bone_head_world(arm, b), bone_tail_world(arm, b))
    hips_pos = bone_head_world(arm, hips_bone)
    changed = 0
    clamped = 0
    split_fixed = 0
    # vertex groups we will write to
    vg_cache = {}
    def vg(name):
        if name not in vg_cache:
            vg_cache[name] = mesh.vertex_groups.get(name)
            if vg_cache[name] is None:
                vg_cache[name] = mesh.vertex_groups.new(name=name)
        return vg_cache[name]
    for v in mesh.data.vertices:
        wco = mw @ v.co
        z = wco.z
        # (c) clamp below-ground verts
        if z < 0.0:
            set_vert_world_z(mesh, v, 0.0)
            clamped += 1
            wco = mw @ v.co
            z = wco.z
        if z >= knee_z:
            continue
        # hem vert: decide side by x relative to hips
        side = 'R' if (wco - hips_pos).dot(right) >= 0 else 'L'
        if side not in segs:
            side = 'R' if 'R' in segs else 'L'
        w = vert_weights(mesh, v)
        dom, dw = dominant_bone(mesh, v)
        # split test (before we touch it)
        lw = max([w.get(b, 0.0) for b in leg_info_map.get('L', {}).values() if b], default=0.0)
        rw = max([w.get(b, 0.0) for b in leg_info_map.get('R', {}).values() if b], default=0.0)
        is_split = lw > SPLIT_THRESH and rw > SPLIT_THRESH
        if dom not in foot_toe and not is_split:
            continue
        if is_split:
            split_fixed += 1
        # inverse-distance weights to thigh / shin / hips (same side only)
        p = wco
        d_thigh = point_segment_dist(p, *segs[side]['thigh']) if 'thigh' in segs[side] else 1e6
        d_shin = point_segment_dist(p, *segs[side]['shin']) if 'shin' in segs[side] else 1e6
        d_hips = point_segment_dist(p, hips_a, hips_b)
        w_thigh = 1.0 / (d_thigh + EPS)
        w_shin = 1.0 / (d_shin + EPS)
        w_hips = HIPS_FACTOR / (d_hips + EPS)
        total = w_thigh + w_shin + w_hips
        if total <= 0:
            continue
        new_w = {}
        thigh_bn = leg_info_map[side].get('thigh')
        shin_bn = leg_info_map[side].get('shin')
        if thigh_bn:
            new_w[thigh_bn] = w_thigh / total
        if shin_bn:
            new_w[shin_bn] = w_shin / total
        new_w[mapping['hips']] = w_hips / total
        # clear old weights on this vert, then set the new ones
        for gname in list(w.keys()):
            g = mesh.vertex_groups.get(gname)
            if g is not None:
                try:
                    g.remove([v.index])
                except RuntimeError:
                    pass
        for gname, wt in new_w.items():
            if wt > 0.001:
                vg(gname).add([v.index], wt, 'REPLACE')
        changed += 1
    # renormalise every touched vert is already normalised by construction
    bpy.context.view_layer.update()
    return changed, clamped, split_fixed

# ---------- deformation test ----------
def probe_forward_axis(arm, pb_name, ref_name, front, angle=0.3):
    """Find (axis, sign) whose rotation moves ref toward front. Returns (axis, sign)."""
    pb = arm.pose.bones[pb_name]
    ref = arm.pose.bones[ref_name]
    desired = front.normalized()
    base = pb.rotation_euler.copy()
    pb.rotation_mode = 'XYZ'
    p0 = arm.matrix_world @ ref.matrix.translation
    best = None
    for axis, idx in (('X', 0), ('Y', 1), ('Z', 2)):
        rot = base.copy()
        rot[idx] = base[idx] + angle
        pb.rotation_euler = rot
        bpy.context.view_layer.update()
        d = ((arm.matrix_world @ ref.matrix.translation) - p0).dot(desired)
        pb.rotation_euler = base
        bpy.context.view_layer.update()
        if best is None or abs(d) > best[0]:
            best = (abs(d), axis, 1 if d >= 0 else -1)
    return best[1], best[2]

def deformation_test(mesh, arm, mapping, front, right, knee_z):
    """Rotate one thigh forward; measure hem verts follow + grounding.
    Returns a dict. Restores the pose afterwards."""
    legs = mapping['legs']
    if 'R' not in legs:
        return {'ok': False, 'detail': 'no right leg mapped'}
    thigh = legs['R'][0]
    toe = legs['R'][-1]
    axis, sign = probe_forward_axis(arm, thigh, toe, front)
    AXIS_IDX = {'X': 0, 'Y': 1, 'Z': 2}
    mw = mesh.matrix_world
    # hem verts on the right side (world z < knee_z, x on right of hips)
    hips_pos = bone_head_world(arm, arm.data.bones[mapping['hips']])
    hem_idx = []
    base_pos = {}
    for v in mesh.data.vertices:
        wco = mw @ v.co
        if wco.z < knee_z and (wco - hips_pos).dot(right) >= 0:
            hem_idx.append(v.index)
            base_pos[v.index] = Vector(wco)
    if not hem_idx:
        return {'ok': False, 'detail': 'no right hem verts found'}
    # rotate thigh forward by 0.4 rad around probed axis
    pb = arm.pose.bones[thigh]
    pb.rotation_mode = 'XYZ'
    r = list(pb.rotation_euler)
    r[AXIS_IDX[axis]] = sign * 0.4
    pb.rotation_euler = r
    bpy.context.view_layer.update()
    # measure displaced hem verts (evaluate the deformed mesh via depsgraph)
    deps = bpy.context.evaluated_depsgraph_get()
    eval_mesh_obj = mesh.evaluated_get(deps)
    eval_data = eval_mesh_obj.data
    # evaluated mesh verts are in object space; convert to world
    disps = []
    min_z_after = float('inf')
    for i in hem_idx:
        ev = eval_data.vertices[i]
        wco = mw @ ev.co
        d = (wco - base_pos[i])
        disps.append(d)
        if wco.z < min_z_after:
            min_z_after = wco.z
    # restore pose
    pb.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    if not disps:
        return {'ok': False, 'detail': 'no displacement measured'}
    # follow = fraction of hem verts that moved in the FRONT direction
    fwd = sum(1 for d in disps if d.dot(front) > 0.001)
    mean_fwd = sum(d.dot(front) for d in disps) / len(disps)
    mean_mag = sum(d.length for d in disps) / len(disps)
    # split check: fraction moving BACKWARD (opposite to the leg) = bad
    back = sum(1 for d in disps if d.dot(front) < -0.001)
    return {
        'ok': True,
        'thigh': thigh,
        'probe_axis': axis,
        'probe_sign': sign,
        'hem_verts_tested': len(hem_idx),
        'verts_moved_forward': fwd,
        'verts_moved_backward': back,
        'mean_forward_displacement_m': round(mean_fwd, 4),
        'mean_displacement_magnitude_m': round(mean_mag, 4),
        'min_z_after_rotation_m': round(min_z_after, 5),
    }

# ---------- export ----------
def export_glb(mesh, arm, out_path):
    # select only the armature + main mesh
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
        print("Usage: blender -b --python fix_robe_skin.py -- <in.glb> <out_fixed.glb> [summary.json]")
        return 1
    arm, mesh = import_glb(inp)
    log("armature=%s mesh=%s verts=%d bones=%d" % (arm.name, mesh.name, len(mesh.data.vertices), len(arm.data.bones)))
    front, right, up, height, zmin = determine_orientation(arm, mesh)
    mapping = map_bones(arm, front, right, height, zmin)
    leg_info, foot_toe, leg_all = leg_bone_sets(mapping)
    # knee = shin bone head z (world); ankle = foot bone head z (world)
    knee_z = None
    ankle_z = None
    for side, d in leg_info.items():
        if d.get('shin'):
            z = bone_head_world(arm, arm.data.bones[d['shin']]).z
            knee_z = z if knee_z is None else min(knee_z, z)
        if d.get('foot'):
            z = bone_head_world(arm, arm.data.bones[d['foot']]).z
            ankle_z = z if ankle_z is None else min(ankle_z, z)
    if knee_z is None:
        knee_z = zmin + 0.28 * height
    if ankle_z is None:
        ankle_z = zmin + 0.06 * height
    log("knee_z=%.4f ankle_z=%.4f height=%.3f" % (knee_z, ankle_z, height))
    before = analyse(mesh, arm, mapping, foot_toe, leg_all, knee_z, zmin)
    log("BEFORE: " + json.dumps(before))
    changed, clamped, split_fixed = fix_robe(mesh, arm, mapping, leg_info, foot_toe, knee_z, front, right)
    after = analyse(mesh, arm, mapping, foot_toe, leg_all, knee_z, zmin)
    log("AFTER: " + json.dumps(after))
    log("changed=%d clamped_below_z0=%d split_fixed=%d" % (changed, clamped, split_fixed))
    deform = deformation_test(mesh, arm, mapping, front, right, knee_z)
    log("DEFORM: " + json.dumps(deform))
    export_glb(mesh, arm, out)
    summary = {
        'input': inp,
        'output': out,
        'bone_count': len(arm.data.bones),
        'mapping': mapping,
        'height_m': round(height, 4),
        'knee_z_m': round(knee_z, 4),
        'ankle_z_m': round(ankle_z, 4),
        'before': before,
        'after': after,
        'verts_reweighted': changed,
        'verts_clamped_to_z0': clamped,
        'split_verts_fixed': split_fixed,
        'deformation_test': deform,
    }
    if jout:
        with open(jout, 'w') as f:
            json.dump(summary, f, indent=2)
        log("wrote " + jout)
    print("[ROBE_SUMMARY] " + json.dumps(summary))
    return 0

if __name__ == '__main__' or True:
    try:
        rc = main()
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[ROBE] FAILED: %s" % e)
        raise SystemExit(2)
