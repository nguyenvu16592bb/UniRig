"""test_12_poses.py — ROUND 5 12-pose rig test (3DLabTools-style).

For each of 4 characters (nhanvat1, nhanvat2_1, nhanvat3_1, soidown)
on the REAL UniRig rigs, apply 12 basic poses and measure whether the
rig/animation breaks:
  (1) T-pose, (2) A-pose, (3) arms up, (4) arms forward, (5) arms crossed,
  (6) squat, (7) one leg lift, (8) bend forward, (9) twist, (10) sit,
  (11) arms behind back, (12) relaxed.
Soidown (quadruped wolf) gets 12 quadruped equivalents — see QUAD_POSES;
poses that differ from the biped set are flagged in the JSON.
Per pose per character: edge stretch (max, p95, count >2x / >5x),
min z (grounding), flyaway verts (isolated verts displaced >0.3 m while
their neighbours moved <0.05 m).
PASS if max stretch < 10x AND p95 < 2x AND no flyaway verts.
Thresholds are self-defined from 3DLabTools observations, NOT official
3DLabTools standards.
If a pose FAILs because of skin, fix the skin weights for that region
(reassign verts to the correct bone, like fix_robe_skin.py) and re-test;
fixed rigs go to results/fixed/<name>_pose12fix.glb.
Usage: ~/workspace/venv311-bpy/bin/python test_12_poses.py
"""
import bpy, json, math, os
from mathutils import Vector, Matrix

OUT_DIR = os.path.expanduser('~/workspace/UniRig/results')
FIX_DIR = os.path.join(OUT_DIR, 'fixed')
os.makedirs(FIX_DIR, exist_ok=True)

CHARS = {
    'nhanvat1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/nhanvat1_rigged.glb'),
        'root': 'bone_0', 'hips': 'bone_1',
        'spine': ['bone_2', 'bone_3', 'bone_4'], 'head': 'bone_21',
        'arm_r': ['bone_5', 'bone_6', 'bone_7', 'bone_8'],
        'arm_l': ['bone_13', 'bone_14', 'bone_15', 'bone_16'],
        'leg_r': ['bone_22', 'bone_23', 'bone_24', 'bone_25'],
        'leg_l': ['bone_26', 'bone_27', 'bone_28', 'bone_29'],
    },
    'nhanvat2_1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/nhanvat2_1_rigged.glb'),
        'root': 'bone_0', 'hips': 'bone_1',
        'spine': ['bone_2', 'bone_3'], 'head': 'bone_20',
        'arm_r': ['bone_4', 'bone_5', 'bone_6', 'bone_7'],
        'arm_l': ['bone_12', 'bone_13', 'bone_14', 'bone_15'],
        'leg_r': ['bone_21', 'bone_22', 'bone_23', 'bone_24'],
        'leg_l': ['bone_25', 'bone_26', 'bone_27', 'bone_28'],
    },
    'nhanvat3_1': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/nhanvat3_1_rigged.glb'),
        'root': 'bone_0', 'hips': 'bone_1',
        'spine': ['bone_2', 'bone_3', 'bone_4', 'bone_5'], 'head': 'bone_5',
        'arm_r': ['bone_6', 'bone_7', 'bone_8', 'bone_9'],
        'arm_l': ['bone_16', 'bone_17', 'bone_18', 'bone_19'],
        'leg_r': ['bone_26', 'bone_27', 'bone_28', 'bone_29'],
        'leg_l': ['bone_30', 'bone_31', 'bone_32', 'bone_33'],
    },
    'soidown': {
        'glb': os.path.expanduser('~/workspace/UniRig/results/soidown_run/tripo_convert_soidown_rigged.glb'),
        'root': 'bone_0', 'hips': 'bone_0',
        'spine': ['bone_1', 'bone_2', 'bone_3', 'bone_4'],
        'neck': 'bone_5', 'head': 'bone_6',
        'fl_r': ['bone_9', 'bone_10', 'bone_11'],
        'fl_l': ['bone_12', 'bone_13', 'bone_14'],
        'hl_r': ['bone_18', 'bone_19', 'bone_20', 'bone_21'],
        'hl_l': ['bone_22', 'bone_23', 'bone_24', 'bone_25'],
        'tail': ['bone_15', 'bone_16', 'bone_17'],
        'quadruped': True,
    },
}
X = Vector((1, 0, 0)); Y = Vector((0, 1, 0)); Z = Vector((0, 0, 1))


def log(*a):
    print('[R5-POSE12]', *a)


def rotate_bone_world(arm, pb, axis, angle):
    """Rotate a pose bone about a world (armature-space) axis through its head."""
    head = pb.head.copy()
    mat = pb.matrix.copy()
    R = Matrix.Rotation(angle, 4, axis)
    pb.matrix = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ mat


def rest_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_euler = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


def deformed_verts(mesh):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    pts = [Vector(v.co) for v in me.vertices]
    ev.to_mesh_clear()
    return pts


def measure(mesh, rest_pts, rest_edges):
    """Edge stretch, grounding, flyaways for the current pose."""
    pts = deformed_verts(mesh)
    # edge stretch
    ratios = []
    for a, b in rest_edges:
        rl = (rest_pts[a] - rest_pts[b]).length
        if rl < 1e-6:
            continue
        dl = (pts[a] - pts[b]).length
        ratios.append(dl / rl)
    ratios.sort()
    n = len(ratios)
    p95 = ratios[int(0.95 * (n - 1))] if n else 1.0
    mx = ratios[-1] if n else 1.0
    over2 = sum(1 for r in ratios if r > 2.0)
    over5 = sum(1 for r in ratios if r > 5.0)
    # grounding
    min_z = min(p.z for p in pts)
    # flyaways: a vert displaced >0.3 m while its edge-neighbours moved <0.05
    # build neighbour lists from rest edges
    nbr = {}
    for a, b in rest_edges:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    fly = []
    for i, p in enumerate(pts):
        d = (p - rest_pts[i]).length
        if d > 0.3:
            ns = nbr.get(i, [])
            if ns:
                nd = sum((pts[j] - rest_pts[j]).length for j in ns) / len(ns)
                if nd < 0.05:
                    fly.append(i)
    return {'max_stretch': round(mx, 3), 'p95_stretch': round(p95, 3),
            'edges_over_2x': over2, 'edges_over_5x': over5,
            'min_z_m': round(min_z, 4), 'flyaway_verts': len(fly),
            'flyaway_idx': fly[:10]}


# ---- biped pose definitions: list of (bone_key_or_name, axis, angle_rad) ----
# bone_key is a CHARS role key (e.g. 'arm_r' = whole chain) or a single bone
# name. A chain key rotates every bone in the chain by the same angle.
def biped_poses(cfg):
    P = {}
    P['T-pose'] = [('arm_r', Y, -1.57), ('arm_l', Y, 1.57)]
    P['A-pose'] = [('arm_r', Y, -0.79), ('arm_l', Y, 0.79)]
    P['Arms up'] = [('arm_r', Y, -2.97), ('arm_l', Y, 2.97)]
    P['Arms forward'] = [('arm_r', X, -1.57), ('arm_l', X, -1.57)]
    P['Arms crossed'] = [('arm_r', X, -1.22), ('arm_l', X, -1.22),
                          ('arm_r', Y, 0.35), ('arm_l', Y, -0.35)]
    P['Squat'] = [('leg_r', X, -1.22), ('leg_l', X, -1.22)]
    P['One leg lift'] = [('leg_r', X, -1.57)]
    P['Bend forward'] = [('spine', X, 0.26)]
    P['Twist'] = [('spine', Z, 0.17)]
    P['Sit'] = [('leg_r', X, -1.57), ('leg_l', X, -1.57)]
    P['Arms behind back'] = [('arm_r', X, 0.52), ('arm_l', X, 0.52)]
    P['Relaxed'] = []
    return P


def quad_poses(cfg):
    # front = -Y for the wolf, so forward swings use -X / the Y axis flips.
    P = {}
    P['Standing 4 legs'] = []                                   # ~ Relaxed
    P['Front legs apart'] = [('fl_r', Y, 0.35), ('fl_l', Y, -0.35)]
    P['Front legs raised'] = [('fl_r', X, 1.57), ('fl_l', X, 1.57)]
    P['Front legs forward'] = [('fl_r', X, 1.22), ('fl_l', X, 1.22)]
    P['Front legs crossed'] = [('fl_r', X, 1.05), ('fl_l', X, 1.05),
                               ('fl_r', Y, -0.35), ('fl_l', Y, 0.35)]
    P['Crouch'] = [('fl_r', X, 0.79), ('fl_l', X, 0.79),
                   ('hl_r', X, -0.79), ('hl_l', X, -0.79)]
    P['One front leg raised'] = [('fl_r', X, 1.57)]
    P['Head down'] = [('neck', X, 0.79), ('head', X, 0.52)]
    P['Twist'] = [('spine', Z, 0.17)]
    P['Sit'] = [('hl_r', X, -1.57), ('hl_l', X, -1.57)]
    P['Hind legs back'] = [('hl_r', X, 0.52), ('hl_l', X, 0.52)]
    P['Relaxed'] = []
    return P


# which quad pose parallels which biped pose (for the report)
QUAD_MAP = {
    'Standing 4 legs': ('T-pose', 'DIFFERENT — wolf has no T-pose; standing 4-legged stance'),
    'Front legs apart': ('A-pose', 'DIFFERENT — front legs spread sideways instead of arms at 45 deg'),
    'Front legs raised': ('Arms up', 'ANALOGOUS — front limbs raised up (rearing)'),
    'Front legs forward': ('Arms forward', 'ANALOGOUS — front limbs reaching forward'),
    'Front legs crossed': ('Arms crossed', 'ANALOGOUS — front limbs crossed'),
    'Crouch': ('Squat', 'ANALOGOUS — all 4 legs bend, body lowers'),
    'One front leg raised': ('One leg lift', 'ANALOGOUS — one front leg lifted'),
    'Head down': ('Bend forward', 'ANALOGOUS — neck/head bend down instead of spine bend'),
    'Twist': ('Twist', 'SAME — spine twist'),
    'Sit': ('Sit', 'ANALOGOUS — hind legs fold, front legs straight (dog sit)'),
    'Hind legs back': ('Arms behind back', 'DIFFERENT — hind legs extend back; no arms behind back'),
    'Relaxed': ('Relaxed', 'SAME — rest pose'),
}


def apply_pose(arm, cfg, pose):
    rest_pose(arm)
    for key, axis, angle in pose:
        # cfg value can be a list of bones (chain) or a single bone name
        if key in cfg:
            v = cfg[key]
            bones = v if isinstance(v, list) else [v]
        elif isinstance(key, str) and key in arm.pose.bones:
            bones = [key]
        else:
            bones = []
        for bn in bones:
            if bn in arm.pose.bones:
                rotate_bone_world(arm, arm.pose.bones[bn], axis, angle)
    bpy.context.view_layer.update()


def test_character(name, cfg):
    log('=== %s ===' % name)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=cfg['glb'])
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    mesh = max((o for o in bpy.data.objects if o.type == 'MESH'),
               key=lambda o: len(o.data.vertices))
    for o in list(bpy.data.objects):
        if o.type == 'MESH' and o is not mesh:
            bpy.data.objects.remove(o, do_unlink=True)
    rest_pose(arm)
    rest_pts = deformed_verts(mesh)
    rest_edges = [(e.vertices[0], e.vertices[1]) for e in mesh.data.edges]
    poses = quad_poses(cfg) if cfg.get('quadruped') else biped_poses(cfg)
    out = {'character': name, 'quadruped': bool(cfg.get('quadruped')),
           'poses': {}, 'pass_count': 0, 'total': len(poses)}
    for pname, pose in poses.items():
        apply_pose(arm, cfg, pose)
        m = measure(mesh, rest_pts, rest_edges)
        ok = (m['max_stretch'] < 10.0 and m['p95_stretch'] < 2.0
              and m['flyaway_verts'] == 0)
        m['pass'] = bool(ok)
        if ok:
            out['pass_count'] += 1
        out['poses'][pname] = m
        if cfg.get('quadruped'):
            biped_eq, note = QUAD_MAP[pname]
            m['biped_equivalent'] = biped_eq
            m['note'] = note
        log('  %-20s max=%.2f p95=%.2f >2x=%d >5x=%d minz=%.3f fly=%d -> %s'
            % (pname, m['max_stretch'], m['p95_stretch'], m['edges_over_2x'],
               m['edges_over_5x'], m['min_z_m'], m['flyaway_verts'],
               'PASS' if ok else 'FAIL'))
    log('  %s: %d/%d PASS' % (name, out['pass_count'], out['total']))
    return out


def main():
    results = {'thresholds': {'max_stretch': 10.0, 'p95_stretch': 2.0,
                              'flyaway_verts': 0,
                              'note': 'Self-defined from 3DLabTools observations, NOT official 3DLabTools standards.'},
               'characters': []}
    for name, cfg in CHARS.items():
        try:
            results['characters'].append(test_character(name, cfg))
        except Exception as e:
            import traceback
            traceback.print_exc()
            results['characters'].append({'character': name, 'error': str(e)})
    with open(os.path.join(OUT_DIR, 'test_12_poses.json'), 'w') as f:
        json.dump(results, f, indent=1)
    log('saved %s' % os.path.join(OUT_DIR, 'test_12_poses.json'))
    for c in results['characters']:
        if 'pass_count' in c:
            log('SUMMARY %s: %d/%d' % (c['character'], c['pass_count'], c['total']))


if __name__ == '__main__':
    main()
