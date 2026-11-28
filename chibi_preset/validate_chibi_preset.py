"""validate_chibi_preset.py
Validate the whole chibi preset family (chibi, chibi_robe, chibi_helmet,
chibi_tail, chibi_full) against the Mixamo preset.
Checks per preset (no GPU / no UniRig run needed — structural only):
  - YAML parses, parts_order + parts present.
  - Joint order is a valid topological order: every joint's parent appears
    BEFORE the joint (UniRig Order.arrange_names requires this).
  - Exactly one root, all parents exist, no cycles.
  - Diff vs Mixamo and vs the base chibi preset.
Usage: python3 validate_chibi_preset.py [--dir PATH] [--mixamo PATH] [--out PATH]
"""
import sys, os, json, argparse

try:
    import yaml
except ImportError:
    yaml = None

def _base_parent():
    """Parent map for the joints shared by all chibi presets."""
    return {
        'mixamorig:Hips': None,
        'mixamorig:Spine': 'mixamorig:Hips',
        'mixamorig:Spine1': 'mixamorig:Spine',
        'mixamorig:Spine2': 'mixamorig:Spine1',
        'mixamorig:LeftShoulder': 'mixamorig:Spine2',
        'mixamorig:LeftArm': 'mixamorig:LeftShoulder',
        'mixamorig:LeftForeArm': 'mixamorig:LeftArm',
        'mixamorig:LeftHand': 'mixamorig:LeftForeArm',
        'mixamorig:RightShoulder': 'mixamorig:Spine2',
        'mixamorig:RightArm': 'mixamorig:RightShoulder',
        'mixamorig:RightForeArm': 'mixamorig:RightArm',
        'mixamorig:RightHand': 'mixamorig:RightForeArm',
        'mixamorig:LeftUpLeg': 'mixamorig:Hips',
        'mixamorig:LeftLeg': 'mixamorig:LeftUpLeg',
        'mixamorig:LeftFoot': 'mixamorig:LeftLeg',
        'mixamorig:LeftToeBase': 'mixamorig:LeftFoot',
        'mixamorig:RightUpLeg': 'mixamorig:Hips',
        'mixamorig:RightLeg': 'mixamorig:RightUpLeg',
        'mixamorig:RightFoot': 'mixamorig:RightLeg',
        'mixamorig:RightToeBase': 'mixamorig:RightFoot',
        'mixamorig:LeftHandThumb1': 'mixamorig:LeftHand',
        'mixamorig:LeftHandThumb2': 'mixamorig:LeftHandThumb1',
        'mixamorig:LeftHandThumb3': 'mixamorig:LeftHandThumb2',
        'mixamorig:LeftHandIndex1': 'mixamorig:LeftHand',
        'mixamorig:LeftHandIndex2': 'mixamorig:LeftHandIndex1',
        'mixamorig:LeftHandIndex3': 'mixamorig:LeftHandIndex2',
        'mixamorig:LeftHandMiddle1': 'mixamorig:LeftHand',
        'mixamorig:LeftHandMiddle2': 'mixamorig:LeftHandMiddle1',
        'mixamorig:LeftHandMiddle3': 'mixamorig:LeftHandMiddle2',
        'mixamorig:LeftHandRing1': 'mixamorig:LeftHand',
        'mixamorig:LeftHandRing2': 'mixamorig:LeftHandRing1',
        'mixamorig:LeftHandRing3': 'mixamorig:LeftHandRing2',
        'mixamorig:LeftHandPinky1': 'mixamorig:LeftHand',
        'mixamorig:LeftHandPinky2': 'mixamorig:LeftHandPinky1',
        'mixamorig:LeftHandPinky3': 'mixamorig:LeftHandPinky2',
        'mixamorig:RightHandThumb1': 'mixamorig:RightHand',
        'mixamorig:RightHandThumb2': 'mixamorig:RightHandThumb1',
        'mixamorig:RightHandThumb3': 'mixamorig:RightHandThumb2',
        'mixamorig:RightHandIndex1': 'mixamorig:RightHand',
        'mixamorig:RightHandIndex2': 'mixamorig:RightHandIndex1',
        'mixamorig:RightHandIndex3': 'mixamorig:RightHandIndex2',
        'mixamorig:RightHandMiddle1': 'mixamorig:RightHand',
        'mixamorig:RightHandMiddle2': 'mixamorig:RightHandMiddle1',
        'mixamorig:RightHandMiddle3': 'mixamorig:RightHandMiddle2',
        'mixamorig:RightHandRing1': 'mixamorig:RightHand',
        'mixamorig:RightHandRing2': 'mixamorig:RightHandRing1',
        'mixamorig:RightHandRing3': 'mixamorig:RightHandRing2',
        'mixamorig:RightHandPinky1': 'mixamorig:RightHand',
        'mixamorig:RightHandPinky2': 'mixamorig:RightHandPinky1',
        'mixamorig:RightHandPinky3': 'mixamorig:RightHandPinky2',
    }

def _chibi_parent(extra=None):
    """Chibi parent map: Head sits on Spine2 (no Neck), HeadTop on Head."""
    p = _base_parent()
    p['mixamorig:Head'] = 'mixamorig:Spine2'
    p['mixamorig:HeadTop'] = 'mixamorig:Head'
    if extra:
        p.update(extra)
    return p

def _3dlab64_parent():
    """Parent map for chibi_3dlab64 (3DLabTools Standard 64 structure)."""
    p = {
        'Root': None,
        'Pelvis': 'Root',
        'Spine01': 'Pelvis', 'Spine02': 'Spine01',
        'Chest': 'Spine02', 'UpperChest': 'Chest',
        'Neck01': 'UpperChest', 'Neck02': 'Neck01',
        'Head': 'Neck02', 'HeadTop': 'Head',
    }
    for side in ('L', 'R'):
        a = 'Left' if side == 'L' else 'Right'
        p[a + 'Shoulder'] = 'UpperChest'
        p[a + 'UpperArm'] = a + 'Shoulder'
        p[a + 'UpperArmTwist'] = a + 'UpperArm'
        p[a + 'Forearm'] = a + 'UpperArmTwist'
        p[a + 'ForearmTwist'] = a + 'Forearm'
        p[a + 'Hand'] = a + 'ForearmTwist'
        for f in ('Thumb', 'Index', 'Middle', 'Ring'):
            prev = a + 'Hand'
            for i in (1, 2, 3):
                p[a + f + str(i)] = prev
                prev = a + f + str(i)
        p[a + 'Pinky1'] = a + 'Hand'
        p[a + 'Pinky2'] = a + 'Pinky1'
        p[a + 'Thigh'] = 'Pelvis'
        p[a + 'Shin'] = a + 'Thigh'
        p[a + 'Foot'] = a + 'Shin'
        p[a + 'Talus'] = a + 'Foot'
        p[a + 'Calcaneus'] = a + 'Foot'
        p[a + 'MidFoot'] = a + 'Talus'
        p[a + 'Ball'] = a + 'MidFoot'
    return p

def _3dlab133_parent():
    """Parent map for chibi_3dlab133 (3DLabTools Advanced 133 structure)."""
    p = {
        'Root': None,
        'Pelvis': 'Root',
        'Spine01': 'Pelvis', 'Spine02': 'Spine01', 'Spine03': 'Spine02',
        'Chest': 'Spine03', 'UpperChest': 'Chest',
        'Neck01': 'UpperChest', 'Neck02': 'Neck01', 'Neck03': 'Neck02',
        'Head': 'Neck03', 'HeadTop': 'Head',
        'Tail1': 'Pelvis', 'Tail2': 'Tail1', 'Tail3': 'Tail2',
        'Jaw': 'Head', 'LeftEye': 'Head', 'RightEye': 'Head',
        'LeftEyebrow': 'Head', 'RightEyebrow': 'Head',
        'LeftEar': 'Head', 'RightEar': 'Head', 'Nose': 'Head',
    }
    for side in ('L', 'R'):
        a = 'Left' if side == 'L' else 'Right'
        p[a + 'Collarbone'] = 'UpperChest'
        p[a + 'Shoulder'] = a + 'Collarbone'
        p[a + 'UpperArm'] = a + 'Shoulder'
        p[a + 'UpperArmTwist01'] = a + 'UpperArm'
        p[a + 'UpperArmTwist02'] = a + 'UpperArmTwist01'
        p[a + 'Forearm'] = a + 'UpperArmTwist02'
        p[a + 'ForearmTwist01'] = a + 'Forearm'
        p[a + 'ForearmTwist02'] = a + 'ForearmTwist01'
        p[a + 'Wrist'] = a + 'ForearmTwist02'
        p[a + 'Hand'] = a + 'Wrist'
        for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
            prev = a + 'Hand'
            for i in (1, 2, 3):
                p[a + f + str(i)] = prev
                prev = a + f + str(i)
            p[a + f + 'Tip'] = prev
        p[a + 'Thigh'] = 'Pelvis'
        p[a + 'ThighTwist'] = a + 'Thigh'
        p[a + 'Shin'] = a + 'ThighTwist'
        p[a + 'ShinTwist'] = a + 'Shin'
        p[a + 'Ankle'] = a + 'ShinTwist'
        p[a + 'Foot'] = a + 'Ankle'
        p[a + 'Talus'] = a + 'Foot'
        p[a + 'Calcaneus'] = a + 'Foot'
        p[a + 'MidFoot'] = a + 'Talus'
        p[a + 'Ball'] = a + 'MidFoot'
        for t in ('BigToe', 'IndexToe', 'MiddleToe', 'RingToe', 'PinkyToe'):
            prev = a + 'Ball'
            for i in (1, 2):
                p[a + t + str(i)] = prev
                prev = a + t + str(i)
            p[a + t + 'Tip'] = prev
    return p

PARENT = {
    # Mixamo: Head sits on Neck, Neck on Spine2. No HeadTop / Tail / Face.
    'mixamo': (lambda: {**_base_parent(),
                        'mixamorig:Neck': 'mixamorig:Spine2',
                        'mixamorig:Head': 'mixamorig:Neck'})(),
    # Base chibi (+ robe + helmet share this parent map; they differ only
    # in ORDER / part grouping, not in joints).
    'chibi': _chibi_parent(),
    'chibi_robe': _chibi_parent(),
    'chibi_helmet': _chibi_parent(),
    # Tail preset: chibi + tail chain from Hips.
    'chibi_tail': _chibi_parent({
        'mixamorig:Tail1': 'mixamorig:Hips',
        'mixamorig:Tail2': 'mixamorig:Tail1',
        'mixamorig:Tail3': 'mixamorig:Tail2',
    }),
    # Full preset: chibi + tail + face (Jaw / eyes on Head).
    'chibi_full': _chibi_parent({
        'mixamorig:Tail1': 'mixamorig:Hips',
        'mixamorig:Tail2': 'mixamorig:Tail1',
        'mixamorig:Tail3': 'mixamorig:Tail2',
        'mixamorig:Jaw': 'mixamorig:Head',
        'mixamorig:LeftEye': 'mixamorig:Head',
        'mixamorig:RightEye': 'mixamorig:Head',
    }),
    # 3DLabTools-style presets (different naming: no mixamorig: prefix).
    'chibi_3dlab64': _3dlab64_parent(),
    'chibi_3dlab133': _3dlab133_parent(),
}

PRESETS = ['chibi', 'chibi_robe', 'chibi_helmet', 'chibi_tail', 'chibi_full',
           'chibi_3dlab64', 'chibi_3dlab133']

def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def flat_order(doc):
    out = []
    for part in doc['parts_order']:
        out.extend(doc['parts'][part])
    return out

def validate(doc, parent_map):
    checks = []
    joints = flat_order(doc)
    pos = {name: i for i, name in enumerate(joints)}
    dupes = [n for n in set(joints) if joints.count(n) > 1]
    checks.append({'name': 'no duplicate joints', 'ok': not dupes, 'detail': 'dupes=%s' % (dupes or [])})
    unknown = [n for n in joints if n not in parent_map]
    checks.append({'name': 'all joints have a parent entry', 'ok': not unknown, 'detail': 'unknown=%s' % (unknown or [])})
    roots = [n for n in joints if parent_map.get(n) is None]
    checks.append({'name': 'exactly one root', 'ok': len(roots) == 1, 'detail': 'roots=%s' % roots})
    missing = [(n, parent_map.get(n)) for n in joints
               if parent_map.get(n) is not None and parent_map.get(n) not in pos]
    checks.append({'name': 'all parents exist in the list', 'ok': not missing, 'detail': 'missing=%s' % (missing or [])})
    bad_order = [(n, parent_map.get(n)) for n in joints
                 if parent_map.get(n) is not None and parent_map.get(n) in pos
                 and pos[parent_map.get(n)] >= pos[n]]
    checks.append({'name': 'parent before child (topological order)', 'ok': not bad_order, 'detail': 'violations=%s' % (bad_order or [])})
    cyclic = []
    for n in joints:
        seen = set()
        cur = n
        while cur is not None:
            if cur in seen:
                cyclic.append(n)
                break
            seen.add(cur)
            cur = parent_map.get(cur)
            if len(seen) > len(joints) + 2:
                cyclic.append(n)
                break
    checks.append({'name': 'no cycles (all chains reach the root)', 'ok': not cyclic, 'detail': 'cyclic=%s' % (cyclic or [])})
    return checks, joints

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.expanduser('~/workspace/UniRig/chibi_preset'))
    ap.add_argument('--mixamo', default=os.path.expanduser('~/workspace/UniRig/configs/skeleton/mixamo.yaml'))
    ap.add_argument('--out', default=os.path.expanduser('~/workspace/UniRig/chibi_preset/validate_chibi.json'))
    args = ap.parse_args()
    if yaml is None:
        print("PyYAML not available")
        return 1
    mixamo_doc = load_yaml(args.mixamo)
    _, mixamo_joints = validate(mixamo_doc, PARENT['mixamo'])
    mixamo_set = set(mixamo_joints)
    base_doc = load_yaml(os.path.join(args.dir, 'chibi.yaml'))
    _, base_joints = validate(base_doc, PARENT['chibi'])
    base_set = set(base_joints)
    report = {'mixamo_total_joints': len(mixamo_joints), 'presets': {}, 'all_pass': True,
              'tested_on_unirig_run': False,
              'note': 'Structural validation only. Needs a Colab T4 UniRig run to confirm the model accepts each preset.'}
    for name in PRESETS:
        path = os.path.join(args.dir, name + '.yaml')
        doc = load_yaml(path)
        checks, joints = validate(doc, PARENT[name])
        jset = set(joints)
        entry = {
            'file': path,
            'parts_order': doc['parts_order'],
            'parts': {k: len(v) for k, v in doc['parts'].items()},
            'total_joints': len(joints),
            'added_vs_mixamo': sorted(jset - mixamo_set),
            'removed_vs_mixamo': sorted(mixamo_set - jset),
            'added_vs_chibi_base': sorted(jset - base_set),
            'removed_vs_chibi_base': sorted(base_set - jset),
            'checks': checks,
            'pass': all(c['ok'] for c in checks),
        }
        report['presets'][name] = entry
        if not entry['pass']:
            report['all_pass'] = False
        print('[%s] total=%d parts=%s pass=%s' % (name, len(joints), entry['parts'], entry['pass']))
        for c in checks:
            if not c['ok']:
                print('   FAIL: %s  %s' % (c['name'], c['detail']))
        print('   +vs mixamo: %s  -vs mixamo: %s' % (entry['added_vs_mixamo'], entry['removed_vs_mixamo']))
        if name != 'chibi':
            print('   +vs chibi: %s  -vs chibi: %s' % (entry['added_vs_chibi_base'], entry['removed_vs_chibi_base']))
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print('all presets pass:', report['all_pass'])
    print('wrote', args.out)
    return 0 if report['all_pass'] else 1

if __name__ == '__main__':
    sys.exit(main())
