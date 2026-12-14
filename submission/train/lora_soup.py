"""같은 LoRA 초기값(train_agent.py --seed 같음, --data_seed 만 다름)으로 학습한 어댑터 여러 개의 가중치를 평균 (LoRA soup).
python lora_soup.py OUT_DIR ADAPTER_DIR1 ADAPTER_DIR2 [...]
초기값이 다르면 A·B 행렬의 기준이 달라 평균이 의미 없으므로, adapter_config 가 같고 첫 어댑터와 같은 seed 로 학습했는지는 사용자가 확인."""
import json, os, shutil, sys
from safetensors.torch import load_file, save_file
out, srcs = sys.argv[1], sys.argv[2:]
assert len(srcs) >= 2
def _cfg(d):
    c = json.load(open(f'{d}/adapter_config.json'))
    if isinstance(c.get('target_modules'), list):
        c['target_modules'] = sorted(c['target_modules'])   # 저장 순서는 실행마다 다를 수 있음
    return c
cfgs = [_cfg(s) for s in srcs]
assert all(c == cfgs[0] for c in cfgs), 'adapter_config 가 다름'
ws = [load_file(f'{s}/adapter_model.safetensors') for s in srcs]
assert all(w.keys() == ws[0].keys() for w in ws)
avg = {k: (sum(w[k].float() for w in ws) / len(ws)).to(ws[0][k].dtype).contiguous() for k in ws[0]}
os.makedirs(out, exist_ok=True)
for f in os.listdir(srcs[0]):
    if f != 'adapter_model.safetensors' and os.path.isfile(f'{srcs[0]}/{f}'):
        shutil.copy(f'{srcs[0]}/{f}', f'{out}/{f}')
save_file(avg, f'{out}/adapter_model.safetensors', metadata={'format': 'pt'})
print('soup', len(srcs), 'adapters,', len(avg), 'tensors →', out)
