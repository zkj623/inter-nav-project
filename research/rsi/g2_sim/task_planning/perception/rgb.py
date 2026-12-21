"""Offline RGB evidence adapters for depth-derived candidate clusters.
Load detectors from local model caches only. No task labels are consumed.
"""
import gc
import hashlib
import json
import os
import math
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .storage import read, sha


def detect(args):
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    import inspect
    torch.set_num_threads(3)
    device = 'cuda:' + str(args.gpu)
    torch.cuda.set_device(args.gpu)
    weights = next((Path(os.environ['HF_HOME']) /
                    'hub/models--IDEA-Research--grounding-dino-base/snapshots').glob('*'))
    processor = AutoProcessor.from_pretrained(str(weights), local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(weights), local_files_only=True).to(device).eval()
    pp = processor.post_process_grounded_object_detection
    criterion = 'box_threshold' if 'box_threshold' in inspect.signature(pp).parameters else 'threshold'
    prompt = 'trash can. trash bin. stool. small table. cardboard box. storage box. suitcase. basket. chair.'
    print('GroundingDINO', weights.name, device, criterion, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'protocol.json').write_text(
        json.dumps(
            {
                'model': weights.name,
                'prompt': prompt,
                'threshold': .22,
                'text_threshold': .2,
                'torch': torch.__version__
            },
            indent=2))
    for s in args.scenes:
        folder = args.dataset / s
        dest = args.out / (s + '.json')
        if dest.exists(): continue
        if not (folder / 'complete.json').exists(): raise RuntimeError('Not ready ' + s)
        rows = {}
        for p in sorted(folder.glob('v*.jpg')):
            im = Image.open(p).convert('RGB')
            x = processor(images=im, text=prompt, return_tensors='pt').to(device)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            with torch.inference_mode():
                y = model(**x)
            torch.cuda.synchronize()
            ms = (time.monotonic() - t0) * 1e3
            rec = pp(y,
                     x.input_ids,
                     text_threshold=.2,
                     target_sizes=[im.size[::-1]],
                     **{criterion: .22})[0]
            rows[p.stem] = dict(
                image_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                inference_ms=ms,
                predictions=[
                    dict(label=str(l), score=float(w), box=v.tolist())
                    for l, w, v in zip(rec['text_labels'] if 'text_labels' in rec else rec['labels'],
                                       rec['scores'], rec['boxes'])
                ])
            print(s,
                  p.stem,
                  round(ms),
                  [(d['label'], round(d['score'], 2)) for d in rows[p.stem]['predictions'][:6]],
                  flush=True)
        dest.with_suffix('.tmp').write_text(json.dumps(rows, indent=2))
        dest.with_suffix('.tmp').replace(dest)


VOCAB = {
    'bin': ['trash can', 'dustbin with a lid', 'small trash bin'],
    'chair': ['chair with a backrest', 'dining chair', 'office chair with wheels'],
    'stool': ['small stool', 'four-legged stool without a backrest', 'footstool'],
    'table': ['small side table', 'short end table', 'round coffee table'],
    'case': ['hard suitcase', 'briefcase with a handle', 'small hard shell luggage'],
    'basket': ['basket', 'open laundry basket', 'woven basket'],
    'box': ['storage box', 'closed carton', 'cardboard box']
}


def classify(dataset, geodir, out, gpu, scenes, grid):
    import torch
    from transformers import CLIPProcessor, CLIPModel
    device = 'cuda:' + str(gpu)
    torch.set_num_threads(2)
    torch.cuda.set_device(int(gpu))
    weights = next(
        (Path(os.environ['HF_HOME']) / 'hub/models--openai--clip-vit-base-patch32/snapshots').glob('*'))
    print('CLIP weights', weights.name, device, flush=True)
    pp = CLIPProcessor.from_pretrained(str(weights), local_files_only=True)
    net = CLIPModel.from_pretrained(str(weights), local_files_only=True).eval().to(device)
    out.mkdir(exist_ok=True, parents=True)
    prompt = ['a photo of a ' + text + ' on the floor.' for nouns in VOCAB.values() for text in nouns]
    (out / 'protocol.json').write_text(
        json.dumps(dict(
            snapshot=weights.name,
            vocabulary=VOCAB,
            prompts=prompt,
            padding='square, 10% margin, RGB only',
            fusion='cosine logits averaged over 3 prompts and weighted by sqrt foreground area per crop'
        ),
                   indent=2))
    for sid in scenes:
        if (out / (sid + '.json')).exists(): continue
        obs = json.loads((geodir / (sid + '.json')).read_text())
        stream = []
        images = []
        for i, q in enumerate(obs):
            for key, v in q['views'].items():
                a, b, c, d = v['box']
                cx, cy = (a + c) * .5, (b + d) * .5
                radius = .60 * max(c - a, d - b)
                if radius < 6: continue
                img = Image.open(dataset / sid / (key + '.jpg')).convert('RGB')
                box = (round(cx - radius), round(cy - radius), round(cx + radius), round(cy + radius))
                cropped = img.crop(box)
                images.append(cropped)
                stream.append(dict(cluster=i, view=key, box=box, pixels=v['pixels']))
        for start in range(0, len(stream), 12):
            packet = pp(text=prompt, images=images[start:start + 12], padding=True,
                        return_tensors='pt').to(device)
            with torch.inference_mode():
                logits = net(**packet).logits_per_image.reshape(-1, len(VOCAB), 3).mean(-1)
                result = logits.cpu().numpy()
            for record, scores in zip(stream[start:start + 12], result):
                record.update(logits=dict(zip(VOCAB, map(float, scores))),
                              label=list(VOCAB)[int(np.argmax(scores))])
        fused = []
        for i, q in enumerate(obs):
            rows = [r for r in stream if r['cluster'] == i]
            if not rows:
                fused.append(dict(cluster=i, label='unknown'))
                continue
            avg = np.average([list(row['logits'].values()) for row in rows],
                             axis=0,
                             weights=[math.sqrt(row['pixels']) for row in rows])
            order = np.argsort(avg)[::-1]
            fused.append(
                dict(cluster=i,
                     label=list(VOCAB)[order[0]],
                     second=list(VOCAB)[order[1]],
                     margin=float(avg[order[0]] - avg[order[1]]),
                     scores=dict(zip(VOCAB, map(float, avg)))))
        (out / (sid + '.json')).write_text(json.dumps(dict(crops=stream, fused=fused), indent=2))
        masked_rows = masked(sid, dataset, geodir, grid, pp, net, prompt, device)
        (out / (sid + '.masked.json')).write_text(json.dumps(masked_rows, indent=2))
        print('CLIP', sid, [f['label'] for f in fused], flush=True)


def iou(a, b):

    def area(v):
        return float(max(v[2] - v[0], 0) * max(v[3] - v[1], 0))

    i = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return i / max(1, area(a) + area(b) - i)


def group_for_token(label):
    label = label.lower()
    for k, v in [('chair', 'chair'), ('stool', 'stool'), ('bin', 'bin'), ('trash', 'bin'),
                 ('table', 'table'), ('box', 'box'), ('suitcase', 'case'), ('basket', 'basket')]:
        if k in label: return v
    return 'unknown'


def vote(obj, predictions):
    votes = {}
    for key, obs in obj['views'].items():
        best = {}
        for d in predictions.get(key, {}).get('predictions', []):
            ov = iou(obs['box'], d['box'])
            if ov < .35: continue
            group = group_for_token(d['label'])
            best[group] = max(best.get(group, 0), d['score'] * ov)
        for g, w in best.items():
            votes[g] = votes.get(g, 0) + w
    return (max(votes, key=votes.get), votes) if votes else ('unknown', {})


def periodic(a, b, mod):
    return abs((a - b + mod / 2) % mod - mod / 2)


def compose(geo, rgb, clip, refined, dest, scenes):
    dest.mkdir(parents=True, exist_ok=True)
    for sid in scenes:
        name = sid + '.json'
        if (dest / name).exists(): continue
        obs = read(geo / name)
        dets = read(rgb / name)
        crops = read(clip / name)['fused']
        sixd = read(refined / name)
        result = []
        for i, (q, c, h) in enumerate(zip(obs, crops, sixd, strict=True)):
            m = q['multi']
            s = h['primary']
            assert h['asset'] == m['asset'] and c['cluster'] == h['cluster'] == i
            label, votes = vote(q, dets)
            support = [
                model for model, out in [('dino', label), ('clip', c['label'])] if out == m['group']
            ]
            strong = bool(q['accepted'] and m['fit_m'] < .006)
            consistent = math.dist(s['xyz_m'][:2], m['xy']) <= .025 and s['normal_world'][2] > math.cos(
                math.radians(10)) and s['support'] >= .85
            notes = []
            if not strong: notes.append('unknown_geometry_or_low_coverage')
            if not support: notes.append('no_rgb_corroboration')
            if not consistent: notes.append('unstable_pose')
            # Union of possible yaw hypotheses with duplicates within 5 degrees suppressed.
            yaw = s['rpy_deg'][2] % 360.
            others = []
            for z in [v['rpy_deg'][2] for v in h['alternatives']] + [m['yaw']] + m['other_yaws_deg']:
                if all(periodic(y, z, 360.) >= 5. for y in [yaw] + others): others.append(z % 360.)
            r = dict(**q)
            r['accepted'] = not notes
            r['original_accepted'] = q['accepted']
            r['multi'] = dict(**m)
            if consistent:
                r['multi'].update(xyz=s['xyz_m'], xy=s['xyz_m'][:2], yaw=yaw, other_yaws_deg=others)
            r['geometry_original'] = m
            r['rgb'] = dict(dino=label,
                            dino_votes=votes,
                            clip=c['label'],
                            clip_margin=c.get('margin'),
                            corroboration=support)
            r['pose6d'] = h
            r['rescan_reasons'] = notes
            r['auto_grasp_allowed'] = False
            result.append(r)
        (dest / name).write_text(json.dumps(result, indent=2, allow_nan=False))
        print(sid,
              [(q['multi']['asset'], q['rgb']['corroboration'], q['rescan_reasons']) for q in result],
              flush=True)


def review(observations, stream, gpu, dest, color=None):
    """Refresh DINO and CLIP votes over a single frozen measurement prefix."""
    from .storage import check, output_path, save
    import torch
    check(re.fullmatch(r'S(0[1-9]|10)_(06|12|24|36)', stream), 'Invalid observation stream')
    check(gpu >= 0 and torch.cuda.is_available(), 'CUDA inference requires an available GPU')
    check('HF_HOME' in os.environ, 'Set HF_HOME to the shared offline weights')
    frames = observations / 'frames'
    geo = observations / 'geo'
    six = observations / 'sixd'
    meta = read(frames / stream / 'complete.json')
    check(meta['n'] == int(stream[-2:]) and meta['scene'] == stream[:3], 'Mismatched capture')
    check(meta['selected'] == [f'v{i:02d}' for i in range(meta['n'])], 'Unexpected view prefix')
    for name in meta['selected']:
        f = frames / stream / (name + '.jpg')
        check(sha(f) == meta['inputs'][f.name], 'Mismatched color frame')
        z = f.with_suffix('.npz')
        check(sha(z) == meta['inputs'][z.name], 'Mismatched depth frame')
    check(len(list((frames / stream).glob('v*.jpg'))) == meta['n'], 'Unexpected extra frames')
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    targets = read(geo / (stream + '.json'))
    check(len(targets) == len(read(six / (stream + '.json'))), 'Mismatched geometry')
    check(all(set(x['views']) <= set(meta['selected']) for x in targets), 'Unknown track view')
    output_path(dest).mkdir()
    if not targets:
        save(dest / 'review.json', dict(measurements=[], physical_execution_authorized=False))
        return
    detect(SimpleNamespace(dataset=frames, out=dest / 'dino', gpu=gpu, scenes=[stream]))
    gc.collect()
    torch.cuda.empty_cache()
    grid = observations / 'geometry' / (stream[:3] + '.npz')
    check(sha(grid) == read(observations / 'complete.json')['background'], 'Changed background')
    classify(frames, geo, dest / 'clip', gpu, [stream], grid)
    gc.collect()
    torch.cuda.empty_cache()
    compose(geo, dest / 'dino', dest / 'clip', six, dest / 'fusion', [stream])
    rows = read(dest / 'fusion' / (stream + '.json'))
    predictions = read(dest / 'clip' / (stream + '.masked.json'))
    for row, verdict in zip(rows, predictions, strict=True):
        if (row['rescan_reasons'] == ['no_rgb_corroboration'] and verdict['eligible']
                and row['multi']['group'] == verdict.get('label')):
            row['accepted'] = True
            row['rescan_reasons'] = []
            row['rgb']['corroboration'] = ['masked_clip']
    # Optional color-only votes are recorded separately. Unknown geometry
    # and unstable poses cannot be promoted by the visual model.
    if color is not None:
        from .color import network_bank, infer
        nets, names = network_bank(color)
        predictions = infer(frames / stream, rows, nets, names)
        save(dest / 'color.json', predictions)
        for row, verdict in zip(rows, predictions, strict=True):
            if (row['rescan_reasons'] == ['no_rgb_corroboration'] and verdict['eligible']
                    and row['multi']['asset'] == verdict['asset']):
                row['accepted'] = True
                row['rescan_reasons'] = []
                row['rgb']['corroboration'] = ['color_context_' + verdict['via']]
    save(
        dest / 'review.json',
        dict(measurements=rows,
             inputs=sha(frames / stream / 'complete.json'),
             physical_execution_authorized=False))


def packets(sid, dataset, geo, grid):
    import cv2
    from .geometry import foreground
    items = read(geo / (sid + '.json'))
    frames = {}
    mats = {}
    groups = foreground(dataset / sid, grid)
    out = []
    records = []
    clutter = []
    for idx, (q, c) in enumerate(zip(items, groups, strict=True)):
        assert q['multi']['point_count'] == len(c['points'])
        hull = cv2.convexHull(c['points'][:, :2].astype('f4')).reshape(-1, 2).round(5)
        clutter.append(dict(cluster=idx, boundary_xy=hull.tolist(), size=len(c['points'])))
        for i, entry in c['frames'].items():
            key = 'v%02d' % i
            src = dataset / sid
            if i not in frames:
                frames[i] = np.asarray(Image.open(src / (key + '.jpg')).convert('RGB'))
                with np.load(src / (key + '.npz')) as pack:
                    mats[i] = tuple(pack[k] for k in ['K', 'camera_to_world', 'eye'])
            K, R, p = mats[i]
            xyz = (entry['points'] - p) @ R @ K.T
            uv = np.rint(xyz[:, :2] / xyz[:, 2:] - .5).astype(int)
            mask = np.zeros(frames[i].shape[:2], np.uint8)
            mask[uv[:, 1], uv[:, 0]] = 1
            assert mask.sum() == len(uv)
            x, y, b, d = entry['box']
            a = (x + b) / 2
            z = (y + d) / 2
            size = 1.20 * max(b - x, d - y)
            if size < 12: continue
            border = min(x, y, 640 - b, 400 - d) < 4
            box = (round(a - .5 * size), round(z - .5 * size), round(a + .5 * size),
                   round(z + .5 * size))
            canvas = np.full_like(frames[i], 128)
            keep = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            canvas[keep > 0] = frames[i][keep > 0]
            pic = Image.fromarray(canvas).crop(box)
            crop = Image.fromarray(frames[i]).crop(box)
            out.extend([crop, pic])
            records.append(dict(cluster=idx, view=key, box=box, n=int(entry['n']), edge=bool(border)))
    return out, records, clutter


def masked(stream, dataset, geo, grid, pp, model, prompt, device):
    """Reproject the filtered points and score paired raw and masked CLIP crops."""
    import torch
    images, records, bounds = packets(stream, dataset, geo, grid)
    values = []
    for start in range(0, len(images), 20):
        batch = pp(images=images[start:start + 20], text=prompt, return_tensors="pt",
                   padding=True).to(device)
        with torch.inference_mode():
            rows = model(**batch).logits_per_image.reshape(-1, len(VOCAB), 3).mean(-1)
            values.extend(rows.cpu().numpy())
    scores = np.asarray(values, dtype=float).reshape(len(records), 2, len(VOCAB))
    result = []
    for info in bounds:
        idx = info["cluster"]
        ids = [j for j, c in enumerate(records) if c["cluster"] == idx]
        answer = dict(cluster=idx, eligible=False)
        if ids:
            w = np.array(
                [math.sqrt(records[j]["n"]) * (.20 if records[j]["edge"] else 1.) for j in ids])
            w /= w.sum()
            averages = np.average(scores[ids, 1], axis=0, weights=w)
            i, j = np.argsort(averages)[::-1][:2]
            gap = float(averages[i] - averages[j])
            agree = float(w[scores[ids, 1].argmax(axis=1) == i].sum())
            answer.update(label=list(VOCAB)[i],
                          logit_gap=gap,
                          view_support=agree,
                          eligible=len(w) >= 2 and gap >= .30 and agree >= .45)
        result.append(answer)
    return result
