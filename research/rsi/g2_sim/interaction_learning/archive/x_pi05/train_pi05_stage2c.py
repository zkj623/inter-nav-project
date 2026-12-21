"""Stage 2C Pi0.5 LoRA training with Per-Asset Action & State Normalization."""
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

DEFAULT_4OBJ = ['basket_rectangular', 'box_white', 'bin_lidded', 'stool_rectangular']

def build_prompt(asset: str, mode_prompts: bool) -> str:
    name = asset.replace('_', ' ')
    if not mode_prompts:
        return f'Lift the {name} with both arms and hold it above the floor.'
    if asset == 'stool_rectangular':
        return (
            f'Slide both hands underneath the {name} without closing the grippers, '
            'support it from below, lift it smoothly, and hold it steady above the floor.'
        )
    if asset == 'case_handheld':
        return (
            f'Grasp both sides of the {name} with both grippers, test lift to secure grip, '
            'lift it smoothly, and hold it steady above the floor.'
        )
    return (
        f'Grasp both sides of the {name} with both grippers, '
        'lift it smoothly, and hold it steady above the floor.'
    )

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
p.add_argument('--assets', nargs='+', default=DEFAULT_4OBJ)
p.add_argument('--steps', type=int, default=38000)
p.add_argument('--decay-steps', type=int, default=0)
p.add_argument('--save-interval', type=int, default=19000)
p.add_argument('--batch', type=int, default=4)
p.add_argument('--chunk', type=int, default=20)
p.add_argument('--lr', type=float, default=5e-5)
p.add_argument('--balanced-phase', action='store_true')
p.add_argument('--critical-prob', type=float, default=0.20)
p.add_argument('--start-prob', type=float, default=0.05)
p.add_argument('--qpos-noise', type=float, default=0.002)
p.add_argument('--img-aug', action='store_true')
p.add_argument('--mode-prompts', action='store_true')
p.add_argument('--per-asset-norm', action='store_true')
p.add_argument('--work-dir', default='/data20t/embodied/zkj/x_pi05')
a = p.parse_args()

WORK_DIR = Path(a.work_dir).resolve()
assert WORK_DIR == Path('/data20t/embodied/zkj/x_pi05'), f'Unexpected work-dir: {WORK_DIR}'
EXP_DIR = WORK_DIR / 'runs' / a.run
EXP_DIR.mkdir(parents=True, exist_ok=True)
CKPT_ROOT = WORK_DIR / 'checkpoints'

D = SRC_DIR / 'datasets/regular240_v1'
all_train = [r for r in json.loads((D / 'manifest.json').read_text()) if r['split'] == 'train']
asset_set = set(a.assets)
rows = [r for r in all_train if r['asset'] in asset_set]
assert len(rows) > 0, 'No training rows selected'

stats = json.loads((D / 'stats.json').read_text())
tok = tokenizer.PaligemmaTokenizer(200)

def compute_bounds_for_rows(sub_rows):
    q_parts, a_parts = [], []
    for row in sub_rows:
        with h5py.File(row['cache'], 'r') as f:
            q = f['qpos'][:]
            act = f['action'][:]
            q_parts.append(q)
            starts = np.arange(0, len(act), 5)
            indices = np.minimum(starts[:, None] + np.arange(a.chunk), len(act) - 1)
            values = act[indices].copy()
            values[:, :, :14] -= q[starts, None, :14]
            a_parts.append(values.reshape(-1, 16))
    qv = np.concatenate(q_parts).astype(np.float64)
    av = np.concatenate(a_parts).astype(np.float64)
    ql = np.quantile(qv, 0.01, axis=0).astype(np.float32)
    qh = np.maximum(np.quantile(qv, 0.99, axis=0).astype(np.float32), ql + 0.02)
    al = np.quantile(av, 0.01, axis=0).astype(np.float32)
    ah = np.maximum(np.quantile(av, 0.99, axis=0).astype(np.float32), al + 0.02)
    return dict(
        quantile_low_state=ql.tolist(),
        quantile_high_state=qh.tolist(),
        quantile_low_action=al.tolist(),
        quantile_high_action=ah.tolist(),
        q_mean=qv.mean(0).tolist(),
        q_std=np.maximum(qv.std(0), 0.01).tolist(),
        a_mean=av.mean(0).tolist(),
        a_std=np.maximum(av.std(0), 0.01).tolist(),
    )

global_b = compute_bounds_for_rows(rows)
ql_g = np.array(global_b['quantile_low_state'], np.float32)
qh_g = np.array(global_b['quantile_high_state'], np.float32)
al_g = np.array(global_b['quantile_low_action'], np.float32)
ah_g = np.array(global_b['quantile_high_action'], np.float32)

per_asset_stats = {}
per_asset_np = {}
for asset in sorted(asset_set):
    arows = [r for r in rows if r['asset'] == asset]
    if a.per_asset_norm:
        b = compute_bounds_for_rows(arows)
    else:
        b = global_b
    per_asset_stats[asset] = {
        k: b[k] for k in ('quantile_low_state', 'quantile_high_state', 'quantile_low_action', 'quantile_high_action')
    }
    per_asset_np[asset] = (
        np.array(b['quantile_low_state'], np.float32),
        np.array(b['quantile_high_state'], np.float32),
        np.array(b['quantile_low_action'], np.float32),
        np.array(b['quantile_high_action'], np.float32),
    )

norm_stats = {
    'state': normalize.NormStats(
        mean=np.pad(np.array(global_b['q_mean']), (0, 16)),
        std=np.pad(np.array(global_b['q_std']), (0, 16), constant_values=1),
        q01=np.pad(ql_g, (0, 16), constant_values=-1),
        q99=np.pad(qh_g, (0, 16), constant_values=1),
    ),
    'actions': normalize.NormStats(
        mean=np.pad(np.array(global_b['a_mean']), (0, 16)),
        std=np.pad(np.array(global_b['a_std']), (0, 16), constant_values=1),
        q01=np.pad(al_g, (0, 16), constant_values=-1),
        q99=np.pad(ah_g, (0, 16), constant_values=1),
    ),
}

DYNAMIC_PHASES = {'close', 'test_lift', 'pilot_support', 'support_preload'}
prompt_map = {asset: build_prompt(asset, a.mode_prompts) for asset in sorted(asset_set)}

ckpt_dir = CKPT_ROOT / 'g2_pi05_lora' / a.run
completed_steps = [
    int(cp.name) + 1
    for cp in ckpt_dir.glob('*')
    if cp.name.isdigit() and (cp / '_CHECKPOINT_METADATA').exists() and (cp / 'params').exists()
] if ckpt_dir.exists() else []
data_seed = 42 + max(completed_steps, default=0)

class Loader:
    def __init__(self, sharding):
        self.sharding = sharding
        self.rng = np.random.default_rng(data_seed)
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
                asset = row['asset']
                ql, qh, al, ah = per_asset_np[asset]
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
                    dyn = [i for i, ph in enumerate(phases) if ph in DYNAMIC_PHASES]
                    lift_idx = [i for i, ph in enumerate(phases) if ph == 'lift'][:60]
                    self.critical_idx[path] = np.array(sorted(set(dyn + lift_idx)), dtype=np.int64)
                self.handles.move_to_end(path)
                f = self.handles[path]
                n = len(f['action'])

                if a.balanced_phase:
                    u = self.rng.random()
                    crit = self.critical_idx[path]
                    if u < a.start_prob:
                        t = int(self.rng.integers(min(n, 25)))
                    elif u < (a.start_prob + a.critical_prob) and len(crit) > 0:
                        t = int(self.rng.choice(crit))
                    else:
                        t = int(self.rng.integers(n))
                else:
                    t = int(self.rng.integers(n))

                q_raw = f['qpos'][t].astype(np.float32).copy()
                if a.qpos_noise > 0:
                    q_raw[:14] += self.rng.normal(0.0, a.qpos_noise, size=14).astype(np.float32)
                q = np.pad((q_raw - ql) / (qh - ql) * 2 - 1, (0, 16)).astype(np.float32)

                text = prompt_map[asset]
                token, mask = tok.tokenize(text, np.clip(q, -1, 1))
                tokens.append(token.astype(np.int32))
                masks.append(mask)
                states.append(q)

                action = f['action'][t : min(n, t + a.chunk)].copy()
                action[:, :14] -= q_raw[:14]
                action = np.pad(action, ((0, a.chunk - len(action)), (0, 0)), mode='edge')
                action = (action - al) / (ah - al) * 2 - 1
                actions.append(np.pad(action, ((0, 0), (0, 16))).astype(np.float32))

                for key, name in zip(model.IMAGE_KEYS, stats['camera_names']):
                    img = f[name][t].astype(np.float32) / 127.5 - 1.0
                    if a.img_aug:
                        alpha = float(self.rng.uniform(0.90, 1.10))
                        beta = float(self.rng.uniform(-0.08, 0.08))
                        img = np.clip(img * alpha + beta, -1.0, 1.0)
                    images[key].append(img)

            obs = model.Observation(
                images={k: np.stack(v) for k, v in images.items()},
                image_masks={k: np.ones(a.batch, bool) for k in images},
                state=np.stack(states),
                tokenized_prompt=np.stack(tokens),
                tokenized_prompt_mask=np.stack(masks),
            )
            yield jax.tree.map(lambda x: jax.device_put(x, self.sharding), (obs, np.stack(actions)))

decay_steps = a.decay_steps if a.decay_steps > 0 else a.steps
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
        warmup_steps=100, peak_lr=a.lr, decay_steps=decay_steps, decay_lr=a.lr * 0.1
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

total_frames = sum(r['frames'] for r in rows)
scope = dict(
    model='pi05_base + LoRA (gemma_2b & action_expert_300m), frozen vision',
    assets=sorted(asset_set),
    episodes=len(rows),
    train_frames=total_frames,
    action_representation='arm_delta_from_current_qpos_gripper_absolute',
    action_horizon=a.chunk,
    per_asset_norm=a.per_asset_norm,
    prompt_map=prompt_map,
    per_asset_stats=per_asset_stats if a.per_asset_norm else None,
    quantile_low_state=ql_g.tolist(),
    quantile_high_state=qh_g.tolist(),
    quantile_low_action=al_g.tolist(),
    quantile_high_action=ah_g.tolist(),
    training=dict(
        steps=a.steps,
        decay_steps=decay_steps,
        equivalent_epochs=round(a.steps * a.batch / total_frames, 3),
        batch=a.batch,
        lr=a.lr,
        balanced_phase=a.balanced_phase,
        critical_prob=a.critical_prob,
        start_prob=a.start_prob,
        qpos_noise=a.qpos_noise,
        img_aug=a.img_aug,
        mode_prompts=a.mode_prompts,
        per_asset_norm=a.per_asset_norm,
        data_seed=data_seed,
    ),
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
            if kwargs.get('step', 0) % 200 == 0:
                print('TRAIN_METRIC', json.dumps(record), flush=True)
        return original_log(metrics, *args, **kwargs)
    train.wandb.log = log_local
    return result
train.init_wandb = init_with_local_metrics

print('AVAILABLE_DEVICES:', jax.devices(), flush=True)
print('TRAINING_SCOPE:', json.dumps(scope['training']), flush=True)
train.main(cfg)
print('TRAINING_DONE!', flush=True)
