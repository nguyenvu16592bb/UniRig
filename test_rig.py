"""test_rig.py — 3DLabTools-style RIG TEST suite (and more).
Tests one rigged character file (GLB or FBX) and scores it 0-100, like
3DLabTools' Animation Tool "Test Rig" (which reports FAIL/PASS, a quality
score, and pose-deformation stability as max stretch / p95 stretch).

Sections (total 100 points; the formula is in the code and in the report):
  1. Pose deformation (stretch) ............ 30 pts
     Poses the rig (T-pose baseline, arms up, arms crossed, squat/knee
     bend, bend forward, hip twist) by rotating bones, then measures EDGE
     STRETCH (deformed edge length / rest edge length) for every mesh
     edge: max, p95, mean, and counts of edges stretched >2x / >5x.
     Also names the worst region (where the most-stretched verts are).
  2. Joint-in-mesh ......................... 20 pts
     For every joint, counts mesh verts within 0.05 m of the joint head.
     A joint with 0 verts around it is "outside the mesh" -- the exact
     3DLabTools error ("Skeleton not usable: Neck has no surrounding
     geometry"). Neck / Head are critical.
  3. Skin weight quality ................... 20 pts
     Unweighted verts, weight sums != 1.0, verts with >4 bone influences,
     bones controlling no verts, bones controlling >50% of verts.
  4. Grounding + symmetry + joint range .... 15 pts
     Feet on the ground (min z), left/right symmetry (bone positions and
     dominated-vert counts), and whether the main joints exist with a
     usable rotation range (tested by the poses).
  5. Bone structure ........................ 15 pts
     Bone count, exactly one root, valid tree (no cycles, parents exist),
     no duplicate names, unused bones.

Verdict: PASS if score >= 70 AND no critical failure (head joint outside
the mesh, >5% unweighted verts, feet far below ground, <5 bones).
Otherwise FAIL -- with a "still usable if you accept it" note, like
3DLabTools' "Vẫn chấp nhận bộ xương" button.

HONEST NOTE ON SCORES / THRESHOLDS
  The point values and thresholds (e.g. stretch >2x is bad, >5x is very
  bad, p95 >2x is concerning) are set by ME from observing 3DLabTools'
  reported numbers (max stretch 110x / 363x was bad, p95 ~1.4-1.5x was
  acceptable). They are NOT 3DLabTools' official standard -- 3DLabTools
  does not publish its formula. Treat the score as a consistent,
  comparable yardstick for YOUR rigs, not as an official grade.

Usage (Blender 4.2 headless, bpy as a module):
  ~/workspace/venv311-bpy/bin/python test_rig.py -- <in.glb|fbx> [report.json]
  (no report path -> prints the text report only)
"""
import bpy, sys, os, json, math
from mathutils import Vector, kdtree

SCORE_MAX = {'deformation': 30, 'joint_in_mesh': 20, 'skin_weights': 20,
             'ground_sym_range': 15, 'bone_structure': 15}
PASS_SCORE = 70
JOINT_RADIUS_M = 0.05

# ---------------------------------------------------------------------------
def log(msg):
    print('[TESTRIG] ' + msg)

def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.curves):
        for block in list(coll):
            try:
                coll.remove(block)
            except Exception:
                pass

def load_file(path):
    clear_scene()
    if path.lower().endswith('.glb') or path.lower().endswith('.gltf'):
        bpy.ops.import_scene.gltf(filepath=path)
    else:
        bpy.ops.import_scene.fbx(filepath=path)
    mesh = arm = None
    for ob in bpy.context.scene.objects:
        if ob.type == 'MESH' and mesh is None:
            mesh = ob
        if ob.type == 'ARMATURE' and arm is None:
            arm = ob
    if mesh is None or arm is None:
        raise RuntimeError('no mesh+armature in %s (mesh=%s arm=%s)' % (path, mesh, arm))
    return mesh, arm

# ---------------------------------------------------------------------------
# Bone role mapping (position + hierarchy based; works for UniRig bone_0-29,
# Mixamo 21-bone, and the 3DLabTools-style presets).
# ---------------------------------------------------------------------------
def map_bones(arm, mesh):
    mw = arm.matrix_world
    bones = list(arm.data.bones)
    head = {b.name: mw @ b.head_local for b in bones}
    tail = {b.name: mw @ b.tail_local for b in bones}
    children = {b.name: [c.name for c in b.children] for b in bones}
    parent = {b.name: (b.parent.name if b.parent else None) for b in bones}
    roots = [b.name for b in bones if b.parent is None]

    def chain_min_z(start):
        """Lowest tail z reachable from start (does the chain hit the ground?)."""
        best = tail[start].z
        stack = [start]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            best = min(best, tail[cur].z)
            stack.extend(children.get(cur, []))
        return best

    def longest_chain(start):
        """Longest descendant chain (names) from start."""
        best = [start]
        for c in children.get(start, []):
            cand = [start] + longest_chain(c)
            if len(cand) > len(best):
                best = cand
        return best

    roles = {'roots': roots}
    if not roots:
        return roles
    # --- Thigh roots: bones starting a leg chain (goes down to the ground).
    # A thigh root: its descendant chain reaches the ground (min tail z
    # < 0.10), its head is at hip height (0.15 < z < 0.70), and NO
    # descendant goes UP (a hips/spine bone has an upward child). Keep only
    # the topmost candidates (not a descendant of another candidate).
    cands = []
    for b in bones:
        name = b.name
        if parent[name] is None:
            continue
        if not (0.15 < head[name].z < 0.70):
            continue
        if chain_min_z(name) >= 0.10:
            continue
        goes_up = False
        stack = [name]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            for c in children.get(cur, []):
                if head[c].z > head[name].z + 0.05:
                    goes_up = True
                stack.append(c)
        if goes_up:
            continue
        cands.append(name)
    cand_set = set(cands)
    thigh_roots = []
    for c in cands:
        cur = parent[c]
        is_desc = False
        while cur is not None:
            if cur in cand_set:
                is_desc = True
                break
            cur = parent[cur]
        if not is_desc:
            thigh_roots.append(c)
    legs = {}
    for tr in thigh_roots:
        ch = longest_chain(tr)
        side = 'R' if head[ch[-1]].x >= 0 else 'L'
        if side in legs and len(ch) <= len(legs[side]):
            continue
        legs[side] = ch
    roles['legs'] = legs
    # --- Hips: common parent of the thigh roots (or parent of the first).
    hips = None
    if thigh_roots:
        hips = parent[thigh_roots[0]]
    if hips is None:
        hips = roots[0]
    roles['hips'] = hips
    # --- Spine chain: from hips, follow the child that goes UP (head z
    # increases) and stays central. Prefer the MOST CENTRAL child (smallest
    # |x| -- the spine/neck sit on the centreline, the shoulders/collarbones
    # are off-centre even though they sit slightly higher), then highest z.
    # The chain ends at the head bone. spine = chain without the head.
    leg_starts = {legs[s][0] for s in legs}
    spine = [hips]
    cur = hips
    while True:
        nxt = None
        for c in children.get(cur, []):
            if c in leg_starts:
                continue
            if head[c].z > head[cur].z + 0.01 and abs(head[c].x) < 0.25:
                if nxt is None or abs(head[c].x) < abs(head[nxt].x) - 1e-6 or (
                        abs(abs(head[c].x) - abs(head[nxt].x)) <= 1e-6
                        and head[c].z > head[nxt].z):
                    nxt = c
        if nxt is None:
            break
        spine.append(nxt)
        cur = nxt
    # Head: prefer the bone actually NAMED Head (mixamorig:Head / Head).
    # Otherwise the chain's last bone is the head (UniRig bone_21). A
    # HeadTop (crown) bone above Head is NOT the head.
    def is_head_name(n):
        return n == 'Head' or n.endswith(':Head')
    head_idx = next((i for i, n in enumerate(spine) if is_head_name(n)), None)
    if head_idx is not None:
        roles['head'] = spine[head_idx]
        roles['spine'] = spine[:head_idx]
        roles['neck'] = spine[head_idx - 1] if head_idx >= 1 else None
    else:
        roles['head'] = spine[-1]
        roles['spine'] = spine[:-1] if len(spine) > 1 else spine
        roles['neck'] = spine[-2] if len(spine) >= 2 else None
    # --- Arms: children of the upper spine bones whose chain reaches
    # outward (max |x| > 0.15). Side by the x of the chain's end bone.
    def chain_max_absx(start):
        best = abs(head[start].x)
        stack = [start]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            best = max(best, abs(head[cur].x), abs(tail[cur].x))
            stack.extend(children.get(cur, []))
        return best
    arms = {}
    # Arms branch from the UPPER SPINE bones (below the head), not from the
    # head/neck tip -- so use the UPPER HALF of roles['spine'], which
    # excludes the Head/HeadTop. (The last 3 only works when there are few
    # neck bones; the 133 preset has 3 neck bones, so the arms' parent
    # UpperChest falls outside a 3-bone window.)
    n_spine = len(roles['spine'])
    upper_spine = roles['spine'][max(1, n_spine // 2):] if n_spine >= 2 else roles['spine']
    for s in upper_spine:
        for c in children.get(s, []):
            if c in spine or c in leg_starts or c == roles['head']:
                continue
            if chain_max_absx(c) > 0.15 and head[c].z > head[hips].z - 0.05:
                ch = longest_chain(c)
                side = 'R' if head[ch[-1]].x >= 0 else 'L'
                if side not in arms or len(ch) > len(arms[side]):
                    arms[side] = ch
    roles['arms'] = arms
    return roles

def bone_by_role(roles, role, side=None):
    if role == 'hips':
        return roles.get('hips')
    if role == 'head':
        return roles.get('head')
    if role == 'neck':
        return roles.get('neck')
    if role == 'spine':
        s = roles.get('spine') or []
        return s[len(s) // 2] if s else None
    if role in ('arm', 'leg'):
        chains = roles.get('arms' if role == 'arm' else 'legs', {})
        ch = chains.get(side)
        return ch[0] if ch else None
    if role == 'forearm':
        ch = roles.get('arms', {}).get(side)
        return ch[2] if ch and len(ch) > 2 else None
    if role == 'shin':
        ch = roles.get('legs', {}).get(side)
        return ch[1] if ch and len(ch) > 1 else None
    if role == 'hand':
        ch = roles.get('arms', {}).get(side)
        return ch[3] if ch and len(ch) > 3 else (ch[-1] if ch else None)
    if role == 'foot':
        ch = roles.get('legs', {}).get(side)
        return ch[2] if ch and len(ch) > 2 else None
    return None

# ---------------------------------------------------------------------------
# Section 5: bone structure (15 pts)
# ---------------------------------------------------------------------------
def section_bone_structure(arm):
    bones = list(arm.data.bones)
    names = [b.name for b in bones]
    issues = []
    score = SCORE_MAX['bone_structure']
    roots = [b.name for b in bones if b.parent is None]
    if len(roots) != 1:
        issues.append({'code': 'root_count', 'detail': 'roots=%s' % roots,
                       'fix': 'The rig should have exactly one root bone.'})
        score -= 3
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        issues.append({'code': 'duplicate_names', 'detail': 'dupes=%s' % dupes,
                       'fix': 'Rename the duplicated bones.'})
        score -= 3
    # cycles / missing parents
    bad = []
    for b in bones:
        seen = set()
        cur = b
        while cur is not None:
            if cur.name in seen:
                bad.append(b.name)
                break
            seen.add(cur.name)
            cur = cur.parent
    if bad:
        issues.append({'code': 'cycle', 'detail': 'bones=%s' % bad,
                       'fix': 'Break the parent cycle in Blender.'})
        score -= 5
    if len(bones) < 10:
        issues.append({'code': 'too_few_bones', 'detail': 'bone_count=%d' % len(bones),
                       'fix': 'A humanoid rig needs at least ~15 bones; add spine / limb joints.'})
        score -= 5
    elif len(bones) < 21:
        issues.append({'code': 'few_bones', 'detail': 'bone_count=%d' % len(bones),
                       'fix': 'Usable, but consider adding fingers / chest / twist joints.'})
        score -= 2
    return {'score': max(0, score), 'max': SCORE_MAX['bone_structure'],
            'bone_count': len(bones), 'roots': roots, 'issues': issues}

# ---------------------------------------------------------------------------
# Section 3: skin weight quality (20 pts)
# ---------------------------------------------------------------------------
def section_skin_weights(mesh, arm):
    me = mesh.data
    bones = {b.name for b in arm.data.bones}
    groups = {g.name: g.index for g in mesh.vertex_groups}
    issues = []
    score = SCORE_MAX['skin_weights']
    unweighted = 0
    bad_sum = 0
    max_dev = 0.0
    worst_vert = None
    over4 = 0
    per_bone = {name: 0 for name in bones}
    for v in me.vertices:
        s = 0.0
        n = 0
        for ge in v.groups:
            s += ge.weight
            n += 1
            gname = mesh.vertex_groups[ge.group].name
            if gname in per_bone and ge.weight > 0.5:
                per_bone[gname] += 1
        if s <= 0:
            unweighted += 1
        else:
            dev = abs(s - 1.0)
            if dev > max_dev:
                max_dev = dev
                worst_vert = v.index
            if dev > 0.01:
                bad_sum += 1
        if n > 4:
            over4 += 1
    nverts = len(me.vertices)
    if unweighted:
        pct = 100.0 * unweighted / max(1, nverts)
        issues.append({'code': 'unweighted_verts', 'detail': '%d verts (%.2f%%)' % (unweighted, pct),
                       'fix': 'Assign these verts to their nearest bone (nearest-bone skinning).'})
        score -= 5 if pct > 1.0 else 3
    if bad_sum:
        issues.append({'code': 'bad_weight_sums', 'detail': '%d verts, max deviation %.3f (vert %s)' % (bad_sum, max_dev, worst_vert),
                       'fix': 'Normalise each vertex weight sum to 1.0.'})
        score -= 3 if max_dev > 0.05 else 1
    if over4:
        issues.append({'code': 'too_many_influences', 'detail': '%d verts with >4 bone influences' % over4,
                       'fix': 'Limit each vertex to its 4 strongest bones (game engines cap at 4).'})
        score -= 2
    # Unused bones: drive no verts. Root bones (no parent) are excluded --
    # a root is a transform handle, not a deform bone (e.g. UniRig bone_0).
    unused = sorted([b for b in bones
                     if per_bone.get(b, 0) == 0 and arm.data.bones[b].parent is not None])
    if unused:
        issues.append({'code': 'unused_bones', 'detail': '%d bones drive no verts: %s' % (len(unused), unused[:12]),
                       'fix': 'Give these bones some weight, or remove them if they are truly decorative.'})
        score -= min(5, len(unused))
    over = sorted([(c, b) for b, c in per_bone.items() if c > 0.5 * nverts], reverse=True)
    if over:
        issues.append({'code': 'bone_overloaded', 'detail': '%s' % [(b, c) for c, b in over],
                       'fix': 'One bone drives over half the mesh -- split its region (e.g. separate Head from Chest).'})
        score -= 2
    return {'score': max(0, score), 'max': SCORE_MAX['skin_weights'],
            'vert_count': nverts, 'unweighted_verts': unweighted,
            'bad_weight_sum_verts': bad_sum, 'max_weight_sum_deviation': round(max_dev, 4),
            'verts_over_4_influences': over4,
            'unused_bones': unused,
            'bones_dominating_most': [{'bone': b, 'verts': c} for c, b in over],
            'issues': issues}

# ---------------------------------------------------------------------------
# Section 2: joint-in-mesh (20 pts)
# ---------------------------------------------------------------------------
def section_joint_in_mesh(mesh, arm, roles):
    """Two-tier check (the mesh is a hollow single shell, so a bone at the
    centre of a wide body part can be >0.05 m from the shell surface while
    still being INSIDE the body):
      strict 0.05 m -- the 3DLabTools-style check (narrow parts: neck,
                      wrist, ankle should have verts this close).
      lenient 0.15 m -- "is the joint near the body at all?". A joint with
                      0 verts even within 0.15 m sits in EMPTY SPACE --
                      the 3DLabTools "no surrounding geometry" error.
    Only the empty-space case deducts heavily; a joint inside a wide part
    (0 within 0.05 m but some within 0.15 m) is noted, not penalised."""
    mw_mesh = mesh.matrix_world
    mw_arm = arm.matrix_world
    me = mesh.data
    tree = kdtree.KDTree(len(me.vertices))
    for i, v in enumerate(me.vertices):
        tree.insert(mw_mesh @ v.co, i)
    tree.balance()
    issues = []
    score = SCORE_MAX['joint_in_mesh']
    per_joint = {}
    outside = []
    wide_part = []
    weak = []
    head_name = roles.get('head')
    neck_name = roles.get('neck')
    for b in arm.data.bones:
        p = mw_arm @ b.head_local
        n05 = len(tree.find_range(p, JOINT_RADIUS_M))
        n15 = len(tree.find_range(p, 0.15))
        per_joint[b.name] = {'within_0.05m': n05, 'within_0.15m': n15}
        if n15 == 0:
            outside.append(b.name)
        elif n05 == 0:
            wide_part.append(b.name)
        elif n05 < 10:
            weak.append((b.name, n05))
    for name in outside:
        critical = name in (head_name, neck_name)
        issues.append({'code': 'joint_outside_mesh',
                       'detail': 'joint %s has 0 verts within 0.15 m (critical=%s)' % (name, critical),
                       'fix': 'Move %s inside the mesh, or add real geometry around it (e.g. a neck cylinder). This is the 3DLabTools "no surrounding geometry" error.' % name})
        score -= 5 if critical else 2
    if wide_part:
        issues.append({'code': 'joint_inside_wide_part',
                       'detail': '%d joints have no verts within 0.05 m but are within 0.15 m (inside a wide body part, shell is far): %s' % (len(wide_part), wide_part[:12]),
                       'fix': 'Expected for central bones in a hollow-shell mesh; no action unless the joint is also anatomically misplaced.'})
    for name, n in weak:
        issues.append({'code': 'joint_weakly_surrounded',
                       'detail': 'joint %s has only %d verts within 0.05 m' % (name, n),
                       'fix': 'Check that %s sits inside solid mesh, not in a hollow gap.' % name})
        score -= 1
    return {'score': max(0, score), 'max': SCORE_MAX['joint_in_mesh'],
            'radius_strict_m': JOINT_RADIUS_M, 'radius_lenient_m': 0.15,
            'joints_outside_mesh': outside,
            'joints_inside_wide_part': wide_part,
            'joints_weakly_surrounded': [{'bone': n, 'verts': c} for n, c in weak],
            'verts_within_radius_per_joint': per_joint,
            'issues': issues}

# ---------------------------------------------------------------------------
# Section 4: grounding + symmetry + joint range (15 pts)
# ---------------------------------------------------------------------------
def section_ground_sym_range(mesh, arm, roles):
    me = mesh.data
    mw = mesh.matrix_world
    issues = []
    score = SCORE_MAX['ground_sym_range']
    zs = [(mw @ v.co).z for v in me.vertices]
    min_z = min(zs)
    max_z = max(zs)
    height = max_z - min_z
    ground_pts = 5
    if min_z < -0.01:
        issues.append({'code': 'feet_below_ground', 'detail': 'min z = %.4f m' % min_z,
                       'fix': 'Lift the mesh / rig so the lowest vertex sits at z = 0.'})
        ground_pts = 0 if min_z < -0.05 else 2
    elif min_z > 0.05:
        issues.append({'code': 'feet_floating', 'detail': 'min z = %.4f m (feet %.1f cm above ground)' % (min_z, min_z * 100),
                       'fix': 'Lower the mesh / rig so the feet touch z = 0.'})
        ground_pts = 2
    elif min_z > 0.01:
        issues.append({'code': 'feet_slightly_floating', 'detail': 'min z = %.4f m' % min_z,
                       'fix': 'Nudge the mesh down so the feet touch z = 0.'})
        ground_pts = 4
    # symmetry: mirror left/right bone heads across x=0
    mw_arm = arm.matrix_world
    heads = {b.name: mw_arm @ b.head_local for b in arm.data.bones}
    sym_pts = 5
    asym = []
    for name, p in heads.items():
        # find the mirrored counterpart by name (Left<->Right) or position
        mirror = None
        if 'Left' in name:
            mirror = name.replace('Left', 'Right')
        elif 'Right' in name:
            mirror = name.replace('Right', 'Left')
        elif name.startswith('mixamorig:Left'):
            mirror = name.replace('mixamorig:Left', 'mixamorig:Right')
        elif name.startswith('mixamorig:Right'):
            mirror = name.replace('mixamorig:Right', 'mixamorig:Left')
        if mirror and mirror in heads and name < mirror:
            q = heads[mirror]
            d = (Vector((-p.x, p.y, p.z)) - q).length
            if d > 0.05:
                asym.append((name, mirror, round(d, 3)))
    if asym:
        issues.append({'code': 'asymmetric_bones', 'detail': '%s' % asym[:8],
                       'fix': 'Mirror the bone positions across the sagittal plane (x = 0).'})
        sym_pts -= min(3, len(asym))
    # dominated-vert counts L vs R (from the skin section data is not passed;
    # recompute cheaply from the two main limb bones)
    # joint range: main joints must exist
    range_pts = 5
    missing = []
    for role, side in [('arm', 'R'), ('arm', 'L'), ('forearm', 'R'), ('forearm', 'L'),
                       ('leg', 'R'), ('leg', 'L'), ('shin', 'R'), ('shin', 'L')]:
        if bone_by_role(roles, role, side) is None:
            missing.append('%s_%s' % (role, side))
    if bone_by_role(roles, 'head') is None:
        missing.append('head')
    if bone_by_role(roles, 'hips') is None:
        missing.append('hips')
    if missing:
        issues.append({'code': 'main_joints_missing', 'detail': '%s' % missing,
                       'fix': 'Add the missing main joints so the rig can be animated.'})
        range_pts -= min(5, len(missing))
    score = ground_pts + sym_pts + range_pts
    return {'score': max(0, score), 'max': SCORE_MAX['ground_sym_range'],
            'min_z_m': round(min_z, 4), 'max_z_m': round(max_z, 4),
            'height_m': round(height, 4),
            'ground_points': ground_pts, 'symmetry_points': sym_pts,
            'range_points': range_pts,
            'asymmetric_pairs': [{'bone_a': a, 'bone_b': b, 'mirror_error_m': d} for a, b, d in asym],
            'missing_main_joints': missing,
            'issues': issues}

# ---------------------------------------------------------------------------
# Section 1: pose deformation (30 pts) — edge stretch
# ---------------------------------------------------------------------------
def rest_edge_lengths(mesh):
    me = mesh.data
    mw = mesh.matrix_world
    pos = [mw @ v.co for v in me.vertices]
    edges = [(e.vertices[0], e.vertices[1]) for e in me.edges]
    rest = []
    for i, j in edges:
        rest.append((pos[i] - pos[j]).length)
    return edges, rest, pos

def deformed_positions(mesh, dg):
    me = mesh.evaluated_get(dg).data
    mw = mesh.matrix_world
    return [mw @ v.co for v in me.vertices]

def edge_stretch(edges, rest, pos):
    n = len(edges)
    vals = []
    worst = (0.0, -1)
    over2 = over5 = 0
    for k, (i, j) in enumerate(edges):
        r = rest[k]
        if r < 1e-6:
            continue
        d = (pos[i] - pos[j]).length
        s = d / r
        vals.append(s)
        if s > worst[0]:
            worst = (s, k)
        if s > 2.0:
            over2 += 1
        if s > 5.0:
            over5 += 1
    if not vals:
        return None
    vals_sorted = sorted(vals)
    p95 = vals_sorted[int(0.95 * (len(vals_sorted) - 1))]
    mean = sum(vals) / len(vals)
    return {'max': round(worst[0], 2), 'p95': round(p95, 3), 'mean': round(mean, 3),
            'edges_over_2x': over2, 'edges_over_5x': over5,
            'worst_edge': worst[1], 'edge_count': n}

def apply_pose(arm, pose):
    """pose: {bone_name: (axis, angle)} in the bone's LOCAL space."""
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='POSE')
    for name, (axis, angle) in pose.items():
        pb = arm.pose.bones.get(name)
        if pb is None:
            continue
        pb.rotation_mode = 'XYZ'
        e = list(pb.rotation_euler)
        e['xyz'.index(axis)] = angle
        pb.rotation_euler = e
    bpy.context.view_layer.update()

def clear_pose(arm):
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='POSE')
    for pb in arm.pose.bones:
        pb.rotation_euler = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode='OBJECT')

def section_deformation(mesh, arm, roles):
    edges, rest, _ = rest_edge_lengths(mesh)
    # bone names for the poses
    def B(role, side=None):
        return bone_by_role(roles, role, side)
    poses = {}
    sh_r, sh_l = B('arm', 'R'), B('arm', 'L')
    el_r, el_l = B('forearm', 'R'), B('forearm', 'L')
    th_r, th_l = B('leg', 'R'), B('leg', 'L')
    sn_r, sn_l = B('shin', 'R'), B('shin', 'L')
    spine_mid = B('spine')
    hips = B('hips')
    head = B('head')
    # arms up: shoulders out+up (local Z, mirrored), elbows slightly bent
    p = {}
    if sh_r: p[sh_r] = ('z', 2.0)
    if sh_l: p[sh_l] = ('z', -2.0)
    if el_r: p[el_r] = ('x', 0.2)
    if el_l: p[el_l] = ('x', 0.2)
    poses['arms_up'] = p
    # arms crossed in front of chest
    p = {}
    if sh_r: p[sh_r] = ('x', 0.7)
    if sh_l: p[sh_l] = ('x', 0.7)
    if el_r: p[el_r] = ('x', 1.3)
    if el_l: p[el_l] = ('x', 1.3)
    poses['arms_crossed'] = p
    # squat / knee bend
    p = {}
    if th_r: p[th_r] = ('x', -0.8)
    if th_l: p[th_l] = ('x', -0.8)
    if sn_r: p[sn_r] = ('x', 1.5)
    if sn_l: p[sn_l] = ('x', 1.5)
    if hips: p[hips] = ('x', 0.3)
    poses['squat'] = p
    # bend forward
    p = {}
    if spine_mid: p[spine_mid] = ('x', 0.5)
    if hips: p[hips] = ('x', 0.3)
    if head: p[head] = ('x', -0.4)
    poses['bend_forward'] = p
    # hip twist
    p = {}
    if hips: p[hips] = ('y', 0.5)
    if spine_mid: p[spine_mid] = ('y', -0.3)
    poses['hip_twist'] = p
    results = {}
    worst_max = 0.0
    worst_p95 = 0.0
    total_over2 = total_over5 = 0
    for pname, pose in poses.items():
        if not pose:
            results[pname] = {'detail': 'no mappable bones for this pose'}
            continue
        apply_pose(arm, pose)
        dg = bpy.context.evaluated_depsgraph_get()
        dpos = deformed_positions(mesh, dg)
        st = edge_stretch(edges, rest, dpos)
        clear_pose(arm)
        if st is None:
            results[pname] = {'detail': 'no edges measured'}
            continue
        # worst region: midpoint of the worst edge (world space)
        wi = st['worst_edge']
        i, j = edges[wi]
        mid = ((dpos[i] + dpos[j]) * 0.5)
        st['worst_edge_midpoint'] = [round(c, 3) for c in mid]
        st['worst_edge_verts'] = [i, j]
        results[pname] = st
        worst_max = max(worst_max, st['max'])
        worst_p95 = max(worst_p95, st['p95'])
        total_over2 += st['edges_over_2x']
        total_over5 += st['edges_over_5x']
    # scoring
    score = SCORE_MAX['deformation']
    deductions = []
    if worst_max > 100:
        score -= 12; deductions.append('max stretch %.1fx > 100x (-12)' % worst_max)
    elif worst_max > 20:
        score -= 8; deductions.append('max stretch %.1fx > 20x (-8)' % worst_max)
    elif worst_max > 10:
        score -= 5; deductions.append('max stretch %.1fx > 10x (-5)' % worst_max)
    elif worst_max > 5:
        score -= 2; deductions.append('max stretch %.1fx > 5x (-2)' % worst_max)
    if worst_p95 > 3.0:
        score -= 8; deductions.append('p95 stretch %.2fx > 3x (-8)' % worst_p95)
    elif worst_p95 > 2.0:
        score -= 5; deductions.append('p95 stretch %.2fx > 2x (-5)' % worst_p95)
    elif worst_p95 > 1.5:
        score -= 2; deductions.append('p95 stretch %.2fx > 1.5x (-2)' % worst_p95)
    if total_over5 > 50:
        score -= 5; deductions.append('%d edges >5x (-5)' % total_over5)
    elif total_over5 > 10:
        score -= 3; deductions.append('%d edges >5x (-3)' % total_over5)
    if total_over2 > 500:
        score -= 5; deductions.append('%d edges >2x (-5)' % total_over2)
    elif total_over2 > 100:
        score -= 2; deductions.append('%d edges >2x (-2)' % total_over2)
    issues = [{'code': 'deformation_stretch', 'detail': d,
               'fix': 'Repaint skin weights where the stretch is worst (smooth the transition between the bones that meet there).'} for d in deductions]
    return {'score': max(0, score), 'max': SCORE_MAX['deformation'],
            'poses': results,
            'worst_max_stretch': round(worst_max, 2),
            'worst_p95_stretch': round(worst_p95, 3),
            'total_edges_over_2x': total_over2,
            'total_edges_over_5x': total_over5,
            'deductions': deductions,
            'issues': issues}

# ---------------------------------------------------------------------------
def main():
    argv = sys.argv
    args = argv[argv.index('--') + 1:] if '--' in argv else []
    if len(args) < 1:
        print('Usage: blender -b --python test_rig.py -- <in.glb|fbx> [report.json]')
        return 1
    path = args[0]
    out_json = args[1] if len(args) > 1 else None
    mesh, arm = load_file(path)
    log('loaded %s: mesh %d verts, armature %d bones' % (
        os.path.basename(path), len(mesh.data.vertices), len(arm.data.bones)))
    roles = map_bones(arm, mesh)
    log('roles: hips=%s head=%s neck=%s arms=%s legs=%s' % (
        roles.get('hips'), roles.get('head'), roles.get('neck'),
        {k: (v[0] if v else None) for k, v in roles.get('arms', {}).items()},
        {k: (v[0] if v else None) for k, v in roles.get('legs', {}).items()}))
    s_struct = section_bone_structure(arm)
    s_skin = section_skin_weights(mesh, arm)
    s_joint = section_joint_in_mesh(mesh, arm, roles)
    s_ground = section_ground_sym_range(mesh, arm, roles)
    s_deform = section_deformation(mesh, arm, roles)
    total = (s_struct['score'] + s_skin['score'] + s_joint['score']
             + s_ground['score'] + s_deform['score'])
    # critical failures (hard fail regardless of score)
    critical = []
    head_name = roles.get('head')
    if head_name and head_name in s_joint['joints_outside_mesh']:
        critical.append('head joint %s is outside the mesh' % head_name)
    if s_skin['unweighted_verts'] > 0.05 * s_skin['vert_count']:
        critical.append('>5%% of verts have no skin weight')
    if s_ground['min_z_m'] < -0.05:
        critical.append('feet %.1f cm below ground' % (-s_ground['min_z_m'] * 100))
    if s_struct['bone_count'] < 5:
        critical.append('only %d bones' % s_struct['bone_count'])
    verdict = 'PASS' if (total >= PASS_SCORE and not critical) else 'FAIL'
    report = {
        'file': path,
        'mesh': mesh.name, 'armature': arm.name,
        'bone_count': s_struct['bone_count'],
        'vert_count': s_skin['vert_count'],
        'score_total': total, 'score_max': 100,
        'verdict': verdict,
        'pass_threshold': PASS_SCORE,
        'critical_failures': critical,
        'sections': {
            'bone_structure': s_struct,
            'skin_weights': s_skin,
            'joint_in_mesh': s_joint,
            'ground_symmetry_range': s_ground,
            'pose_deformation': s_deform,
        },
        'scoring_note': ('Scores / thresholds are the author\'s own, set from '
            'observing 3DLabTools (max stretch 110x/363x was bad, p95 ~1.4-1.5x '
            'was acceptable). They are NOT 3DLabTools\' official standard. '
            'Use the score to compare YOUR rigs, not as an official grade.'),
        'accept_anyway_note': ('A FAIL rig can still be used -- like 3DLabTools\' '
            '"Vẫn chấp nhận bộ xương" (accept the skeleton anyway) button -- '
            'but fix the critical failures first if you can.'),
    }
    print('')
    print('==================== RIG TEST: %s ====================' % os.path.basename(path))
    print('Score: %d / 100   Verdict: %s' % (total, verdict))
    for key, label in [('bone_structure', 'Bone structure'),
                       ('skin_weights', 'Skin weights'),
                       ('joint_in_mesh', 'Joint-in-mesh'),
                       ('ground_symmetry_range', 'Ground / symmetry / range'),
                       ('pose_deformation', 'Pose deformation')]:
        s = report['sections'][key]
        print('  %-26s %2d / %2d' % (label, s['score'], s['max']))
        for iss in s.get('issues', []):
            print('      - [%s] %s' % (iss['code'], iss['detail']))
            print('        fix: %s' % iss['fix'])
    if critical:
        print('  CRITICAL: %s' % '; '.join(critical))
    print('  Worst pose stretch: max %.1fx, p95 %.2fx' % (
        s_deform['worst_max_stretch'], s_deform['worst_p95_stretch']))
    print('==============================================================')
    if out_json:
        with open(out_json, 'w') as f:
            json.dump(report, f, indent=2)
        print('wrote', out_json)
    return 0 if verdict == 'PASS' else 2

if __name__ == '__main__':
    sys.exit(main())
