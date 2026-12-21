"""Standalone Pi0.5 LoRA training script in personal workspace."""
from pathlib import Path
import argparse, sys, json, time
from collections import OrderedDict
import h5py, numpy as np

SRC_DIR = Path('/data20t/embodied/zkj/inter-nav-results/g2-policy-overnight-20261124')
OPENPI_DIR = SRC_DIR / 'vendor/openpi'
sys.path[:0] = [str(OPENPI_DIR), str(OPENPI_DIR / 'src')]

import jax
import flax.nnx as nnx
from openpi.models import pi0_config, model, tokenizer
from openpi.training import config, optimizer, weight_loaders
from openpi.shared import nnx_utils, normalize
from scripts import train

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
p.add_argument('--single-asset', default='')
p.add_argument('--steps', type=int, default=2000)
p.add_argument('--save-interval', type=int, default=1000)
p.add_argument('--batch', type=int, default=8)
p.add_argument('--chunk', type=int, default=20)
p.add_argument('--lr', type=float, default=5e-5)
p.add_argument('--balanced-phase', action='store_true')
p.add_argument('--work-dir', default='/data20t/embodied/zkj/x_pi05')
a = p.parse_args()

WORK_DIR = Path(a.work_dir)
EXP_DIR = WORK_DIR / 'runs' / a.run
EXP_DIR.mkdir(parents=True, exist_ok=True)
CKPT_ROOT = WORK_DIR / 'checkpoints'

D = SRC_DIR / 'datasets/regular240_v1'
rows = [r for r in json.loads((D / 'manifest.json').read_text()) if r['split'] == 'train']
if a.single_asset:
    rows = [r for r in rows if r['asset'] == a.single_asset]
    assert len(rows) > 0, f'Asset not found: {a.single_asset}'

stats = json.loads((D / 'stats.json').read_text())
tok = tokenizer.PaligemmaTokenizer(200)

residual_parts = []
for row in rows:
    with h5py.File(row['cache'], 'r') as f:
        q = f['qpos'][:]
        act = f['action'][:]
        starts = np.arange(0, len(act), 5)
        indices = np.minimum(starts[:, None] + np.arange(a.chunk), len(act) - 1)
        values = act[indices].copy()
        values[:, :, :14] -= q[starts, None, :14]
        residual_parts.append(values.reshape(-1, 16))
values = np.concatenate(residual_parts).astype(np.float64)
for key, val in [
    ('mean', values.mean(0)),
    ('std', np.maximum(values.std(0), 0.01)),
    ('q01', np.quantile(values, 0.01, axis=0)),
    ('q99', np.quantile(values, 0.99, axis=0)),
]:
    stats['action_' + key] = val.tolist()
del values, residual_parts

def bounds(key):
    low = np.array(stats[key + '_q01'], np.float32)
    high = np.maximum(np.array(stats[key + '_q99'], np.float32), low + 0.02)
    return low, high

ql, qh = bounds('qpos')
al, ah = bounds('action')
norm_stats = {
    key: normalize.NormStats(
        mean=np.pad(np.array(stats[src + '_mean']), (0, 16)),
        std=np.pad(np.array(stats[src + '_std']), (0, 16), constant_values=1),
        q01=np.pad(lo, (0, 16), constant_values=-1),
        q99=np.pad(hi, (0, 16), constant_values=1),
    )
    for key, src, lo, hi in [('state', 'qpos', ql, qh), ('actions', 'action', al, ah)]
}

CRITICAL_PHASES = {
    'pregrasp_hold', 'close', 'contact_refine', 'contact_settle',
    'test_lift', 'pilot_support', 'support_preload', 'support_settle'
}

class Loader:
    def __init__(self, sharding):
        self.sharding = sharding
        self.rng = np.random.default_rng(42)
        self.handles = OrderedDict()
        self.critical_idx = {}
        self.groups = [
            [r for r in rows if r['asset'] == asset]
            for asset in dict.fromkeys(r['asset'] for r in rows)
        ]

    def data_config(self):
        return config.DataConfig(asset_id='g2', norm_stats=norm_stats, use_quantile_norm=True)

    def __iter__(self):
        while True:
            images = {k: [] for k in model.IMAGE_KEYS}
            states, tokens, masks, actions = [], [], [], []
            for _ in range(a.batch):
                group = self.groups[int(self.rng.integers(len(self.groups)))]
                row = group[int(self.rng.integers(len(group)))]
                path = row['cache']
                if path not in self.handles:
                    if len(self.handles) >= 32:
                        self.handles.popitem(last=False)[1].close()
                    f_h5 = h5py.File(path, 'r')
                    self.handles[path] = f_h5
                    phases = [
                        v.decode('utf-8') if isinstance(v, bytes) else str(v)
                        for v in f_h5['phase'][:]
                    ]
                    self.critical_idx[path] = np.where(
                        [ph in CRITICAL_PHASES for ph in phases]
                    )[0]
                self.handles.move_to_end(path)
                f = self.handles[path]
                n = len(f['action'])

                if a.balanced_phase:
                    u = self.rng.random()
                    crit = self.critical_idx[path]
                    if u < 0.15:
                        t = int(self.rng.integers(min(n, 25)))
                    elif u < 0.65 and len(crit) > 0:
                        t = int(self.rng.choice(crit))
                    else:
                        t = int(self.rng.integers(n))
                else:
                    t = int(self.rng.integers(n))

                q = np.pad((f['qpos'][t] - ql) / (qh - ql) * 2 - 1, (0, 16)).astype(np.float32)
                text = 'Lift the ' + row['asset'].replace('_', ' ') + ' with both arms and hold it above the floor.'
                token, mask = tok.tokenize(text, np.clip(q, -1, 1))
                tokens.append(token.astype(np.int32))
                masks.append(mask)
                states.append(q)

                action = f['action'][t : min(n, t + a.chunk)].copy()
                action[:, :14] -= f['qpos'][t, :14]
                action = np.pad(action, ((0, a.chunk - len(action)), (0, 0)), mode='edge')
                action = (action - al) / (ah - al) * 2 - 1
                actions.append(np.pad(action, ((0, 0), (0, 16))).astype(np.float32))

                for key, name in zip(model.IMAGE_KEYS, stats['camera_names']):
                    images[key].append(f[name][t].astype(np.float32) / 127.5 - 1.0)

            obs = model.Observation(
                images={k: np.stack(v) for k, v in images.items()},
                image_masks={k: np.ones(a.batch, bool) for k in images},
                state=np.stack(states),
                tokenized_prompt=np.stack(tokens),
                tokenized_prompt_mask=np.stack(masks),
            )
            yield jax.tree.map(lambda x: jax.device_put(x, self.sharding), (obs, np.stack(actions)))

mc = pi0_config.Pi0Config(
    pi05=True,
    action_horizon=a.chunk,
    paligemma_variant='gemma_2b_lora',
    action_expert_variant='gemma_300m_lora',
)
cfg = config.TrainConfig(
    name='g2_pi05_lora',
    exp_name=a.run,
    model=mc,
    weight_loader=weight_loaders.CheckpointWeightLoader(str(SRC_DIR / 'weights/pi05_base/params')),
    freeze_filter=nnx.Any(mc.get_freeze_filter(), nnx_utils.PathRegex('.*img.*')),
    batch_size=a.batch,
    num_train_steps=a.steps,
    ema_decay=None,
    lr_schedule=optimizer.CosineDecaySchedule(
        warmup_steps=100, peak_lr=a.lr, decay_steps=a.steps, decay_lr=a.lr * 0.1
    ),
    optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
    checkpoint_base_dir=str(CKPT_ROOT),
    assets_base_dir=str(WORK_DIR / 'pi05_assets'),
    save_interval=a.save_interval,
    keep_period=a.save_interval,
    log_interval=10,
    wandb_enabled=False,
    resume=True,
)
train._data_loader.create_data_loader = lambda configuration, sharding, shuffle: Loader(sharding)

scope = dict(
    model='pi05_base + LoRA (gemma_2b & action_expert_300m), frozen vision',
    assets=sorted(set(r['asset'] for r in rows)),
    episodes=len(rows),
    action_representation='arm_delta_from_current_qpos_gripper_absolute',
    action_horizon=a.chunk,
    quantile_low_state=ql.tolist(),
    quantile_high_state=qh.tolist(),
    quantile_low_action=al.tolist(),
    quantile_high_action=ah.tolist(),
    training=dict(steps=a.steps, batch=a.batch, lr=a.lr, balanced_phase=a.balanced_phase),
)
(EXP_DIR / 'scope.json').write_text(json.dumps(scope, indent=2))

original_save = train._checkpoints.save_state
def synchronous_save(manager, *args, **kwargs):
    original_save(manager, *args, **kwargs)
    manager.wait_until_finished()
train._checkpoints.save_state = synchronous_save

original_init_wandb = train.init_wandb
def init_with_local_metrics(*args, **kwargs):
    result = original_init_wandb(*args, **kwargs)
    original_log = train.wandb.log
    def log_local(metrics, *args, **kwargs):
        numeric = {
            k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float, np.number)) or (isinstance(v, np.ndarray) and v.ndim == 0)
        }
        if numeric:
            record = dict(step=kwargs.get('step'), time=time.strftime('%FT%T'), **numeric)
            with (EXP_DIR / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
            if kwargs.get('step', 0) % 50 == 0:
                print('TRAIN_METRIC', json.dumps(record), flush=True)
        return original_log(metrics, *args, **kwargs)
    train.wandb.log = log_local
    return result
train.init_wandb = init_with_local_metrics

print('AVAILABLE_DEVICES:', jax.devices(), flush=True)
train.main(cfg)
print('TRAINING_DONE!', flush=True)
