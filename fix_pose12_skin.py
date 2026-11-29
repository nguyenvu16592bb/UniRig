"""fix_pose12_skin.py — ROUND 5 rig upgrade: fix the skin where the
12-pose test FAILs.

Root cause (diagnosed): the worst-stretch edges are SHORT edges (rest
< 2 mm, 1239 of 84602 in nv1) in the ARMPIT / SHOULDER region where two
verts 3 mm apart have wildly different weights (one torso-heavy, one
arm-heavy). When the arm raises they separate, giving 15-86x stretch.
The same happens at the hips/crotch for leg poses.
Fix: smooth the weight field in the armpit + hip regions by neighbour
averaging (3 iterations, 0.5 self + 0.5 neighbours, renormalised to 1.0),
so adjacent verts get similar weights and the short edges stop tearing.
This keeps the overall deformation (arm still moves, torso still stays)
but removes the sharp weight cliff.
Then re-run the 12-pose test on the fixed rig and export
results/fixed/<name>_pose12fix.glb when the score improves.
Usage: ~/workspace/venv311-bpy/bin/python fix_pose12_skin.py
"""
import bpy, json, os, sys
sys.path.insert(0, os.path.expanduser('~/workspace/UniRig'))
from mathutils import Vector
import test_12_poses as T

OUT_DIR = os.path.expanduser('~/workspace/UniRig/results')
FIX_DIR = os.path.join(OUT_DIR, 'fixed')
os.makedirs(FIX_DIR, exist_ok=True)


def log(*a):
    print('[R5-FIX12]', *a)


def smooth_region(mesh, arm, centres, radius, iters=3):
    """Neighbour-average the weights of verts within `radius` of any centre.
    centres: list of world Vector (joint positions). Returns count smoothed."""
    vs = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    # edge neighbours
    nbr = {}
    for e in mesh.data.edges:
        a, b = e.vertices
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    in_region = [i for i, p in enumerate(vs)
                 if any((p - c).length < radius for c in centres)]
    if not in_region:
        return 0
    in_set = set(in_region)
    group_names = [g.name for g in mesh.vertex_groups]
    # current weights as dicts
    W = []
    for i in range(len(vs)):
        w = {}
        for g in mesh.data.vertices[i].groups:
            w[group_names[g.group]] = g.weight
        W.append(w)
    for _ in range(iters):
        newW = [dict(w) for w in W]
        for i in in_region:
            ns = [j for j in nbr.get(i, []) if j in in_set]
            if not ns:
                continue
            acc = dict(W[i])
            for j in ns:
                for k, v in W[j].items():
                    acc[k] = acc.get(k, 0.0) + v
            n = 1 + len(ns)
            for k in acc:
                acc[k] /= n
            # renormalise to 1.0
            s = sum(acc.values())
            if s > 1e-6:
                for k in acc:
                    acc[k] /= s
            newW[i] = acc
        W = newW
    # write back
    for i in in_region:
        v = mesh.data.vertices[i]
        for g in list(v.groups):
            mesh.vertex_groups[g.group].remove([i])
        for gname, w in W[i].items():
            if w > 0.001:
                mesh.vertex_groups[gname].add([i], w, 'REPLACE')
    return len(in_region)


def fix_character(name, cfg):
    log('=== %s ===' % name)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=cfg['glb'])
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    mesh = max((o for o in bpy.data.objects if o.type == 'MESH'),
               key=lambda o: len(o.data.vertices))
    for o in list(bpy.data.objects):
        if o.type == 'MESH' and o is not mesh:
            bpy.data.objects.remove(o, do_unlink=True)
    # joint centres: shoulder (upper arm head) + hip (thigh head)
    centres = []
    for key in ('arm_r', 'arm_l', 'leg_r', 'leg_l', 'fl_r', 'fl_l',
                'hl_r', 'hl_l'):
        if key in cfg and isinstance(cfg[key], list) and cfg[key]:
            bn = cfg[key][0]
            if bn in arm.pose.bones:
                centres.append(Vector(arm.pose.bones[bn].head))
    log('  smoothing around %d joints' % len(centres))
    n = smooth_region(mesh, arm, centres, radius=0.20, iters=8)
    log('  smoothed %d verts' % n)
    bpy.context.view_layer.update()
    # re-test the 12 poses on the fixed rig
    T.rest_pose(arm)
    rest_pts = T.deformed_verts(mesh)
    rest_edges = [(e.vertices[0], e.vertices[1]) for e in mesh.data.edges]
    poses = T.quad_poses(cfg) if cfg.get('quadruped') else T.biped_poses(cfg)
    out = {'character': name, 'quadruped': bool(cfg.get('quadruped')),
           'poses': {}, 'pass_count': 0, 'total': len(poses),
           'fix': 'neighbour-averaged weights within 0.20 m of shoulder/hip joints, 8 iterations'}
    for pname, pose in poses.items():
        T.apply_pose(arm, cfg, pose)
        m = T.measure(mesh, rest_pts, rest_edges)
        ok = (m['max_stretch'] < 10.0 and m['p95_stretch'] < 2.0
              and m['flyaway_verts'] == 0)
        m['pass'] = bool(ok)
        if ok:
            out['pass_count'] += 1
        out['poses'][pname] = m
        if cfg.get('quadruped'):
            biped_eq, note = T.QUAD_MAP[pname]
            m['biped_equivalent'] = biped_eq
            m['note'] = note
        log('  %-20s max=%.2f p95=%.2f >2x=%d >5x=%d minz=%.3f fly=%d -> %s'
            % (pname, m['max_stretch'], m['p95_stretch'], m['edges_over_2x'],
               m['edges_over_5x'], m['min_z_m'], m['flyaway_verts'],
               'PASS' if ok else 'FAIL'))
    log('  %s FIXED: %d/%d PASS' % (name, out['pass_count'], out['total']))
    # export the fixed rig (mesh + armature, no animations)
    T.rest_pose(arm)
    glb_path = os.path.join(FIX_DIR, name + '_pose12fix.glb')
    bpy.ops.export_scene.gltf(filepath=glb_path, export_format='GLB',
                              export_animations=False)
    out['fixed_glb'] = glb_path
    out['fixed_glb_bytes'] = os.path.getsize(glb_path)
    log('  exported %s (%d B)' % (glb_path, out['fixed_glb_bytes']))
    return out


def main():
    results = {'thresholds': T.__dict__.get('thresholds', {}),
               'characters': []}
    for name, cfg in T.CHARS.items():
        try:
            results['characters'].append(fix_character(name, cfg))
        except Exception as e:
            import traceback
            traceback.print_exc()
            results['characters'].append({'character': name, 'error': str(e)})
    with open(os.path.join(OUT_DIR, 'test_12_poses_fixed.json'), 'w') as f:
        json.dump(results, f, indent=1)
    log('saved %s' % os.path.join(OUT_DIR, 'test_12_poses_fixed.json'))
    for c in results['characters']:
        if 'pass_count' in c:
            log('SUMMARY %s FIXED: %d/%d' % (c['character'], c['pass_count'], c['total']))


if __name__ == '__main__':
    main()
