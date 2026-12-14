"""Export completed annotations with original image names, excluding service credentials."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_digest(x, target, valid):
    h = hashlib.sha256(np.asarray(x, dtype='<f4').tobytes())
    for a in (target, valid): h.update(np.packbits(a, axis=-1).tobytes())
    return h.hexdigest()


def cohort_digest(entries):
    return hashlib.sha256(json.dumps(sorted(entries), separators=(',', ':')).encode()).hexdigest()


def export(store, output, frozen=None, cache=None):
    if output.exists(): raise FileExistsError('Use a new export folder.')
    files = sorted((store/'annotations').glob('*.json'))
    if not files: raise ValueError('No completed annotation exports found.')
    rows = []; boxes = {}; source_hashes = {}
    output.mkdir(parents=True); (output/'annotations').mkdir()
    for path in files:
        j = json.loads(path.read_text()); name = Path(j['source']).name
        if name in boxes: raise ValueError('Original image names are not unique.')
        if j['decision'] not in ('rfi', 'clean', 'uncertain'): raise ValueError('Unknown decision.')
        if j['width'] != 4096 or j['height'] != 384: raise ValueError('Unexpected native dimensions.')
        for x0, y0, x1, y1 in j['boxes']:
            if not 0 <= x0 < x1 <= 4096 or not 0 <= y0 < y1 <= 384:
                raise ValueError('Invalid human box.')
        provenance = j['provenance']
        item = dict(filename=name, frame_id=j['frame_id'], annotator=j['username'],
            decision=j['decision'], width=j['width'], height=j['height'], boxes=j['boxes'],
            coordinate_system='xyxy; top-left origin; pixel centres inside; upper bounds exclusive',
            block_id=provenance['block_id'], antenna=provenance['antenna'], pol=provenance['pol'],
            utc=provenance['utc'], image_sha256=j['source_sha256'])
        rows.append(item); boxes[name] = j['boxes']; source_hashes[str(j['frame_id'])] = digest(path)
        (output/'annotations'/Path(name).with_suffix('.json')).write_text(json.dumps(item, indent=2)+'\n')
    (output/'boxes.json').write_text(json.dumps(boxes, indent=2)+'\n')
    manifest = dict(frames=rows, count=len(rows),
        note='All completed labels; uncertain frames are retained but excluded from the benchmark.')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if frozen:
        f = json.loads(frozen.read_text()); byid = {r['frame_id']: r for r in rows}
        records = []; fingerprints = []
        c = json.loads((cache/'protocol.json').read_text()) if cache else None
        cr = {r['key']: r for r in c['records'] if r['split']=='human_test'} if c else {}
        for r in f['human']:
            if len(r['labels']) != 1: raise ValueError('Require one annotated feed per frozen frame.')
            label = r['labels'][0]; item = dict(byid[label['id']]); key = 'human_'+r['key']
            if source_hashes[str(label['id'])] != f['annotation_sha256'][str(label['id'])]:
                raise ValueError('A frozen annotation changed.')
            if item['boxes'] != label['boxes'] or item['decision'] == 'uncertain':
                raise ValueError('Frozen benchmark annotation differs.')
            item.update(key=key, split='human_test')
            if cache:
                rr = cr[key]; x = np.load(cache/rr['input'], allow_pickle=False)
                with np.load(cache/rr['mask']) as z:
                    y, v = [np.unpackbits(z[k], axis=-1, count=384).astype(bool) for k in ('target','valid')]
                item['array_sha256'] = frame_digest(x, y, v); fingerprints.append((key,item['array_sha256']))
            records.append(item)
        if len(records) != 132: raise ValueError('Frozen benchmark must contain 132 frames.')
        b = dict(frames=records, count=132, cohort_sha256=cohort_digest(fingerprints) if cache else None,
                 original_protocol_sha256=digest(cache/'protocol.json') if cache else None)
        (output/'benchmark.json').write_text(json.dumps(b, indent=2)+'\n')
    print(json.dumps(dict(completed=len(rows), benchmark=len(records) if frozen else None)))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('store','output'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--frozen',type=Path); p.add_argument('--cache',type=Path)
    a=p.parse_args(); export(a.store,a.output,a.frozen,a.cache)
