"""Frozen CNN inference on pairs of RGB crops and optional third-view confirmation."""
import hashlib
import math
import numpy as np
import torch
from torch import nn
from .storage import read, sha

side = 80


def network(mode, n):
    blocks = []
    channels = 1 if mode == 'outline' else 4
    for i, c in enumerate((32, 48, 80, 112)):
        blocks += [
            nn.Conv2d(channels, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU()
        ]
        channels = c
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Dropout(.25),
                         nn.Linear(4 * channels, n))


def model(n):
    net = network('image', n)
    net[0] = nn.Conv2d(3, 32, 3, padding=1, bias=False)
    return net


def normalize(x):
    return ((x - x.mean((2, 3), keepdim=True)) / (x.var(
        (2, 3), keepdim=True, unbiased=False) + .00016).sqrt()).clamp(-3.5, 3.5) * .5


def predict_one(networks, x, names):
    hidden = x.clone()
    m = side // 8
    stripe = torch.cat((x[:, :, :m, :], x[:, :, -m:, :]), 2)
    hidden[:, :, m:-m, m:-m] = stripe.mean((2, 3), keepdim=True)
    samples = normalize(torch.cat([x, hidden], 0))
    logits = torch.stack([net(samples) for net in networks]).mean(0)
    out = {}
    for label, q in zip(('image', 'hidden'), logits.chunk(2), strict=True):
        probs = q.softmax(1).cpu().numpy().astype(float)
        score = probs.mean(axis=0)
        order = np.argsort(-score)
        k, l = order[:2]
        out[label] = dict(top1=names[k],
                          top2=names[l],
                          confidence=score[k],
                          margin=score[k] - score[l],
                          unanimous=bool(np.all(probs.argmax(1) == k)),
                          view_top1=[names[i] for i in probs.argmax(1)],
                          scores=dict(zip(names, score.tolist())))
    img = out['image']
    asset = img['top1']
    gain = img['confidence'] - out['hidden']['scores'][asset]
    active = bool(
        len(x) == 2 and img['unanimous'] and img['confidence'] >= .70 and img['margin'] >= .35
        and gain >= .10)
    return dict(views=len(x), ranking=out, asset=asset, image_contribution=float(gain), eligible=active)


def crops(root, entry):
    from PIL import Image
    import cv2

    def key(item):
        k, v = item
        u, w, b, h = v['box']
        return (min(u, w, 640 - b, 400 - h) < 5, -v['pixels'], int(k[1:]))

    photos = []
    log = []
    for k, v in sorted(entry['views'].items(), key=key):
        x, y, b, r = v['box']
        a = .5 * (x + b)
        z = .5 * (y + r)
        side = max(b - x, r - y)
        if side < 12: continue
        f = root / (k + '.jpg')
        rad = .69 * side
        area = tuple(map(round, [a - rad, z - rad, a + rad, z + rad]))
        with Image.open(f) as im:
            assert im.size == (640, 400)
            pixels = np.asarray(im.convert('RGB').crop(area))
        rgb = cv2.resize(pixels, (80, 80), interpolation=cv2.INTER_AREA)
        photos.append(rgb.astype('f4').transpose(2, 0, 1) / 255.)
        log.append(
            dict(frame=k, source=sha(f), pixels=hashlib.sha256(pixels.tobytes()).hexdigest(), box=area))
        if len(photos) == 3: break
    return photos, log


def network_bank(folder):
    from safetensors.torch import load_file
    info = read(folder / 'protocol.json')
    torch.set_num_threads(2)
    nets = []
    for it in info['models']:
        f = folder / it['file']
        assert sha(f) == it['sha256']
        net = model(len(info['names']))
        net.load_state_dict(load_file(str(f)))
        nets.append(net.eval())
    assert len(nets) == 2 and len(info['names']) == 15
    return nets, info['names']


def decision(rows):
    assert len(rows) <= 3
    if not rows:
        return dict(asset=None, used=0, eligible=False, via='no_reading', first_pair=None, review=None)

    def rate(sub):
        names = sorted(sub[0]['raw'])
        assert len(names) == 15
        scores = {name: sum(s['raw'][name] for s in sub) / len(sub) for name in names}
        assert all(math.isfinite(v) and v >= 0
                   for v in scores.values()) and abs(sum(scores.values()) - 1.) < 1.e-5
        a, b = sorted(scores, key=scores.get, reverse=True)[:2]
        gain = scores[a] - sum(s['blind'][a] for s in sub) / len(sub)
        return dict(top=a, confidence=scores[a], gap=scores[a] - scores[b], gain=gain)

    def passes(x):
        return bool(x['confidence'] >= .70 and x['gap'] >= .35 and x['gain'] >= .10)

    each = [rate([v]) for v in rows]
    f = rate(rows[:2])
    passed = len(rows) >= 2 and passes(f) and all(q['top'] == f['top'] for q in each[:2])
    if passed or len(rows) < 3:
        return dict(asset=f['top'],
                    used=min(2, len(rows)),
                    eligible=passed,
                    via='pair' if passed else 'insufficient',
                    first_pair=f,
                    review=None)
    # Third view only when the first pair did not pass. The decision uses the
    # aggregate including the weak view; it cannot discard contradicting votes.
    e = rate(rows)
    support = [i for i, v in enumerate(each) if passes(v) and v['top'] == e['top']]
    conflict = [i for i, v in enumerate(each) if v['top'] != e['top'] and v['confidence'] >= .70]
    baseline = max([math.dist(rows[i]['eye'], rows[j]['eye']) for i in support for j in support]
                   or [0.])
    passed = bool(passes(e) and len(support) >= 2 and not conflict and baseline >= .30)
    return dict(asset=e['top'],
                used=3,
                eligible=passed,
                via='three' if passed else 'uncertain',
                first_pair=f,
                review=dict(**e, support=support, conflict=conflict, baseline_m=baseline))


def one(root, box, nets, names):
    rgb, log = crops(root, box)
    for x, rec in zip(rgb, log, strict=True):
        with np.load(root / (rec['frame'] + '.npz'), allow_pickle=False) as z:
            rec['eye'] = z['eye'].tolist()
        with torch.inference_mode():
            p = predict_one(nets, torch.from_numpy(x[None, :, :, :]), names)
        rec.update(raw=p['ranking']['image']['scores'], blind=p['ranking']['hidden']['scores'])
    return dict(observations=log, **decision(log))


def infer(root, rows, nets, names):
    # Strip all object annotations before pixel selection.
    layout = [{'views': v['views']} for v in rows]
    return [one(root, x, nets, names) for x in layout]
