"""Policy inference HTTP server supporting optional per-asset prompt_map and per_asset_stats in scope.json."""
from pathlib import Path
import sys, argparse, json, base64, hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np

SRC_DIR = Path('/data20t/embodied/zkj/inter-nav-results/g2-policy-overnight-20261124')
OPENPI_DIR = SRC_DIR / 'vendor/openpi'
sys.path[:0] = [str(OPENPI_DIR), str(OPENPI_DIR / 'src')]

import jax, jax.numpy as jnp
from openpi.models import pi0_config, model as model_api, tokenizer
from openpi.shared import nnx_utils

p = argparse.ArgumentParser()
p.add_argument('--port', type=int, default=19061)
p.add_argument('--scope', required=True)
a = p.parse_args()

scope = json.loads(Path(a.scope).read_text())
prompt_map = scope.get('prompt_map') or {}
per_asset_raw = scope.get('per_asset_stats') or {}
tok = tokenizer.PaligemmaTokenizer(200)
ql_def = np.array(scope['quantile_low_state'], np.float32)
qh_def = np.array(scope['quantile_high_state'], np.float32)
al_def = np.array(scope['quantile_low_action'], np.float32)
ah_def = np.array(scope['quantile_high_action'], np.float32)
per_asset_np = {
    asset: (
        np.array(d['quantile_low_state'], np.float32),
        np.array(d['quantile_high_state'], np.float32),
        np.array(d['quantile_low_action'], np.float32),
        np.array(d['quantile_high_action'], np.float32),
    )
    for asset, d in per_asset_raw.items()
}
info = {}
sample = None
sampling_seed = 42
rng = jax.random.key(sampling_seed)

def load(path):
    global sample, info
    path = Path(path).resolve()
    assert path.is_relative_to(Path('/data20t/embodied/zkj/x_pi05/checkpoints'))
    if info.get('checkpoint') == str(path):
        return info
    cfg = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=scope['action_horizon'],
        paligemma_variant='gemma_2b_lora',
        action_expert_variant='gemma_300m_lora',
    )
    policy = cfg.load(model_api.restore_params(path / 'params', dtype=jnp.bfloat16))
    sample = nnx_utils.module_jit(policy.sample_actions)
    h = hashlib.sha256()
    for f in sorted((path / 'params').rglob('*')):
        if f.is_file():
            h.update(str(f.relative_to(path)).encode())
            with f.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(chunk)
    info = dict(
        checkpoint=str(path), sha256=h.hexdigest(), step=int(path.name),
        model='pi05_LoRA', sampling_seed=sampling_seed, chunk=scope['action_horizon'],
        mode_prompts=bool(prompt_map), per_asset_norm=bool(per_asset_np),
    )
    print('MODEL_LOADED', json.dumps(info), flush=True)
    return info

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        global rng, sampling_seed
        try:
            req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/set_seed':
                sampling_seed = int(req['seed'])
                rng = jax.random.key(sampling_seed)
                info['sampling_seed'] = sampling_seed
                resp = dict(sampling_seed=sampling_seed)
            elif self.path == '/load':
                resp = load(req['checkpoint'])
            elif self.path == '/predict':
                assert sample is not None and req['checkpoint_sha256'] == info['sha256']
                asset = req['asset']
                ql, qh, al, ah = per_asset_np.get(asset, (ql_def, qh_def, al_def, ah_def))
                images = np.frombuffer(base64.b64decode(req['images']), np.uint8).reshape(3, 224, 224, 3)
                q = np.pad((np.array(req['qpos'], np.float32) - ql) / (qh - ql) * 2 - 1, (0, 16)).astype(np.float32)
                text = prompt_map.get(asset, 'Lift the ' + asset.replace('_', ' ') + ' with both arms and hold it above the floor.')
                token, mask = tok.tokenize(text, np.clip(q, -1, 1))
                obs = model_api.Observation(
                    images={name: jnp.asarray(images[i][None].astype(np.float32) / 127.5 - 1) for i, name in enumerate(model_api.IMAGE_KEYS)},
                    image_masks={name: jnp.ones((1,), bool) for name in model_api.IMAGE_KEYS},
                    state=jnp.asarray(q[None]),
                    tokenized_prompt=jnp.asarray(token[None], dtype=jnp.int32),
                    tokenized_prompt_mask=jnp.asarray(mask[None]),
                )
                rng, key = jax.random.split(rng)
                pred = np.asarray(sample(key, obs, num_steps=10))[0, :, :16]
                actions = (pred + 1) / 2 * (ah - al) + al
                if scope.get('action_representation') == 'arm_delta_from_current_qpos_gripper_absolute':
                    actions[:, :14] += np.array(req['qpos'], np.float32)[:14]
                resp = dict(actions=actions.tolist(), checkpoint_sha256=info['sha256'])
            else:
                raise ValueError('Unknown endpoint')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())
        except Exception as ex:
            import traceback; traceback.print_exc()
            self.send_response(500)
            self.end_headers()
            self.wfile.write(json.dumps(dict(error=repr(ex))).encode())
    def log_message(self, *args):
        pass

print('PI05_POLICY_SERVER_V2_READY', a.port, flush=True)
HTTPServer(('127.0.0.1', a.port), Handler).serve_forever()
