"""Agent 학습: Qwen3-0.6B + LoRA. 도구를 부르고(detect_layout → run_ocr), 도구 반환값을 보고 최종 v1.0 쪽 JSON 을 쓰는 법을 배운다.

1) 대화 만들기 (실행기와 같은 형식, 자기 도구 함수 반환값 사용):
   python submission/train/train_agent.py prep [--splits train,val] [--cv CV폴더] [--gt_layout]
   - 쪽마다 engines/tools.py 의 detect_layout → run_ocr(글이 있는 모든 블록) 을 실제로 돌려 도구 반환값을 얻는다.
   - --cv: train 쪽은 그 문서를 빼고 학습한 DLA(CV/w{0,1}/best.pt, CV/fold{0,1}.txt)로 검출한다.
     제출 DLA 는 train 을 외워서 train 쪽 도구 출력이 거의 정답과 같다 → 그대로 학습하면 Qwen 이 '옮겨 쓰기'만 배운다.
     처음 보는 문서의 검출 오류(list↔text, heading 등)가 든 도구 출력으로 학습해야 Qwen 이 라벨·순서를 바로잡는 법을 배운다.
   - harness/protocol.py 의 SYSTEM · user_msg · call_msg, harness/tools.py 의 TOOLS 와 반환 직렬화(J)를 그대로 써서 대화를 만든다.
   - 쪽마다 학습 예 3개: ① detect_layout 호출 ② run_ocr 호출(글이 있는 블록 전부) ③ 최종 JSON. 응답 전체를 Qwen 이 쓰도록 배운다
     (실행 때 코드가 응답 앞부분을 채워 주지 않는다).
   - 정답(최종 JSON): 도구 블록을 사람 검수 DLA 와 맞춰(IoU ≥ 0.5), 라벨·읽기 순서는 정답을, bbox·text 는 도구 반환값 그대로 쓴다.
     · 정답과 1:1 로 맞은 블록 → 정답 라벨, 정답 순서
     · 1:1 은 아니지만 정답 블록 안에 절반 이상 들어가는 블록(쪼개진 블록 등) → 그 정답 블록의 라벨·순서 자리에 남김
     · 정답과 겹치지 않는 블록(머리말·쪽 번호·로고) 과 이미 남긴 블록에 대부분 겹치는 블록(중복) → 뺌
   → work/agent/<split>.jsonl  {"key", "prompt", "completion"}  (prompt 는 실행 때 harness/agent.py 가 만드는 것과 같은 문자열)
2) 학습:
   python submission/train/train_agent.py train [--epochs 2] [--lr 2e-4] [--r 16] [--out 폴더]
   - 손실은 completion 토큰에만. LoRA(q,k,v,o,gate,up,down), gradient checkpointing.
   → submission/weights/agent/ (adapter_config.json, adapter_model.safetensors)
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 키트 폴더
SUB = os.path.join(ROOT, 'submission')
sys.path.insert(0, SUB)                                                               # harness/ 는 submission/ 안에 있음



def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def inside(a, b):
    """a 넓이 중 b 와 겹치는 비율."""
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def target_blocks(layout, gt):
    """도구 블록(layout) + 정답(gt) → 최종 JSON 의 blocks (정답 라벨·순서, 도구 bbox·id)."""
    pairs = sorted(((iou(p['bbox'], g['bbox']), i, j) for i, p in enumerate(layout) for j, g in enumerate(gt)), reverse=True)
    pm, gm = {}, set()
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i in pm or j in gm:
            continue
        pm[i] = j; gm.add(j)
    keep = {i: (j, 0) for i, j in pm.items()}
    for i, p in enumerate(layout):
        if i in keep:
            continue
        cov = [(inside(p['bbox'], g['bbox']), j) for j, g in enumerate(gt)]
        c, j = max(cov) if cov else (0, -1)
        if c < 0.5:
            continue
        if any(inside(p['bbox'], layout[k]['bbox']) >= 0.7 for k in keep):
            continue
        keep[i] = (j, 1)
    order = sorted(keep, key=lambda i: (keep[i][0], layout[i]['bbox'][1], layout[i]['bbox'][0]))
    return [(i, gt[keep[i][0]]['label']) for i in order]


def _turn(tok, msgs, reply, tools_schema):
    """대화(msgs) 다음 assistant 응답(reply 메시지)을 학습 예(prompt, completion)로. prompt 는 실행 때와 같은 문자열."""
    prompt = tok.apply_chat_template(msgs, tools=tools_schema, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    full = tok.apply_chat_template(msgs + [reply], tools=tools_schema, tokenize=False, enable_thinking=False)
    assert full.startswith(prompt), '대화 틀이 생성 프롬프트와 어긋남'
    comp = full[len(prompt):].rstrip('\n')
    assert comp.endswith('<|im_end|>')
    return prompt, comp


def build_examples(key, layout_r, ocr_r, gt_blocks, tok, tools_schema):
    from harness.protocol import SYSTEM, call_msg, user_msg
    from harness.tools import J
    L = layout_r['blocks']
    ids = [b['id'] for b in L if b['label'] != 'image']
    c1 = call_msg('detect_layout', {'image_id': key}); c2 = call_msg('run_ocr', {'image_id': key, 'ids': ids})
    m0 = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_msg(key)}]
    m1 = m0 + [c1, {'role': 'tool', 'content': J(layout_r)}]
    m2 = m1 + [c2, {'role': 'tool', 'content': J(ocr_r)}]
    blocks = []
    for i, lab in target_blocks(L, gt_blocks):
        b = L[i]
        nb = {'id': b['id'], 'label': lab, 'bbox': b['bbox']}
        if lab != 'image':
            nb['text'] = ocr_r.get(b['id'], '')
        blocks.append(nb)
    page = {'schema_version': '1.0', 'page_index': layout_r['page_index'], 'width': layout_r['width'], 'height': layout_r['height'], 'blocks': blocks}
    out = []
    for kind, msgs, reply in (('layout', m0, c1), ('ocr', m1, c2), ('final', m2, {'role': 'assistant', 'content': json.dumps(page, ensure_ascii=False)})):
        p, c = _turn(tok, msgs, reply, tools_schema)
        out.append(dict(key=key, turn=kind, prompt=p, completion=c, n_blocks=len(blocks)))
    return out


def page_keys(split):
    return sorted(f[:-5] for f in os.listdir(os.path.join(ROOT, 'data', split, 'dla')) if f.endswith('.json'))


def prep(a):
    from transformers import AutoTokenizer
    from harness.run import load_module, page_index
    from harness.tools import TOOLS, Ctx, check_layout, check_ocr

    cfg = json.load(open(os.path.join(SUB, 'submission.json'), encoding='utf-8'))
    w = lambda k: os.path.join(SUB, 'weights', k)
    D = load_module(os.path.join(SUB, 'engines', 'dla.py'), 'sub_dla')
    dla = D.DLA(w('dla'), cfg)
    ocr = load_module(os.path.join(SUB, 'engines', 'ocr.py'), 'sub_ocr').OCR(w('ocr'), cfg)
    tools = load_module(os.path.join(SUB, 'engines', 'tools.py'), 'sub_tools')
    cv = {}
    if a.cv:      # 교차 학습 DLA: 문서 id → 그 문서를 빼고 학습한 모델
        M = {i: D.DLA(os.path.join(a.cv, f'w{i}'), cfg) for i in (0, 1)}
        cv = {d: M[i] for i in (0, 1) for d in open(os.path.join(a.cv, f'fold{i}.txt')).read().split()}
    print(f'[agent prep] dla={os.path.basename(dla.path)} cv={bool(cv)} ocr={ocr.recog}', flush=True)
    tok = AutoTokenizer.from_pretrained(os.environ.get('AISW_QWEN') or 'Qwen/Qwen3-0.6B')
    os.makedirs(a.work, exist_ok=True)
    for split in a.splits.split(','):
        keys = page_keys(split)
        if a.limit:
            keys = keys[:a.limit]
        out_p = os.path.join(a.work, f'{split}.jsonl')
        done = set()
        if os.path.exists(out_p) and not a.fresh:
            done = {json.loads(l)['key'] for l in open(out_p, encoding='utf-8')}
        f = open(out_p, 'a' if done else 'w', encoding='utf-8'); t0 = time.time()
        sdir = os.path.join(ROOT, 'data', split)
        for n, k in enumerate(keys):
            gt = json.load(open(os.path.join(sdir, 'dla', k + '.json'), encoding='utf-8'))['blocks']
            variants = [('tool', k)] + ([('gt', k + '#gt')] if a.gt_layout and split == 'train' else [])
            for kind, tag in variants:
                if tag in done:
                    continue
                if split == 'train' and a.cv and k.split('_')[0] not in cv:
                    raise SystemExit(f'--cv 의 fold 파일에 문서 {k.split("_")[0]} 가 없음 (train 을 본 DLA 로 대신 만들지 않음)')
                d = cv.get(k.split('_')[0], dla) if split == 'train' else dla
                c = Ctx(k, os.path.join(sdir, 'images', k + '.jpg'), page_index(k), d, ocr)
                if kind == 'gt':
                    c.store['layout'] = [dict(id=f'b{i + 1}', label=b['label'], bbox=b['bbox']) for i, b in enumerate(gt)]
                lay = check_layout(tools.detect_layout(c, k), c)
                ids = [b['id'] for b in lay['blocks'] if b['label'] != 'image']
                o = check_ocr(tools.run_ocr(c, k, ids), {b['id'] for b in lay['blocks']})
                for ex in build_examples(k, lay, o, gt, tok, TOOLS):
                    ex['key'] = tag
                    f.write(json.dumps(ex, ensure_ascii=False) + '\n')
                f.flush()
            if (n + 1) % 10 == 0:
                print(f'[agent prep] {split} {n + 1}/{len(keys)} {time.time() - t0:.0f}s', flush=True)
        f.close()
        print(f'[agent prep] {split} → {out_p}', flush=True)


# 교차 학습 DLA 로 만든 train 대화에서 DLA 라벨 → 정답 라벨로 바뀐 횟수(E31). 라벨 흔들기는 이 분포대로 바꾼다.
CONFUSE = {'text': {'list': 99, 'heading': 49, 'title': 4}, 'list': {'text': 36, 'heading': 9},
           'heading': {'text': 27, 'list': 19, 'title': 5}, 'title': {'heading': 22}}
_LAB_RE = re.compile(r'("id":\s*"b\d+",\s*"label":\s*")(title|heading|text|list)(")')


def flip_labels(prompt, prob, rng):
    """첫 도구 응답(detect_layout)의 글 블록 라벨을 블록마다 prob 확률로 CONFUSE 분포에 따라 바꾼다. image·table 은 건드리지 않는다
    (run_ocr 호출 대상이 바뀌지 않게)."""
    i = prompt.find('<tool_response>'); j = prompt.find('</tool_response>', i)
    if i < 0 or j < 0:
        return prompt
    def sub(m):
        if rng.random() >= prob:
            return m.group(0)
        opts = CONFUSE[m.group(2)]
        return m.group(1) + rng.choices(list(opts), weights=list(opts.values()))[0] + m.group(3)
    return prompt[:i] + _LAB_RE.sub(sub, prompt[i:j]) + prompt[j:]


def label_weights(tok, completion, wt):
    """completion 토큰마다 손실 가중치: "label": "…" 의 값 글자와 겹치는 토큰은 wt, 나머지 1."""
    enc = tok(completion, add_special_tokens=False, return_offsets_mapping=True)
    spans = [m.span(1) for m in re.finditer(r'"label":\s*"([a-z]+)"', completion)]
    w = []
    for s, e in enc['offset_mapping']:
        w.append(wt if any(s < b and e > a0 for a0, b in spans) else 1.0)
    return w


def train(a):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = os.environ.get('AISW_QWEN') or 'Qwen/Qwen3-0.6B'
    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    dtype = torch.bfloat16 if (dev == 'cuda' and torch.cuda.get_device_capability()[0] >= 8) or dev == 'mps' else torch.float32   # P100 등 bf16 하드웨어가 없으면 fp32
    if dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8:
        # bf16·flash 가 없는 GPU(P100 등): Qwen3 는 키·값 헤드(8)가 질의 헤드(16)보다 적어 메모리 절약 어텐션 커널을 못 쓰고
        # 길이² 행렬을 그대로 만드는 계산으로 넘어가 긴 대화에서 메모리가 넘친다 → 키·값을 펼쳐 넘겨 메모리 절약 커널을 쓰게 한다.
        import transformers.integrations.sdpa_attention as SA
        SA.use_gqa_in_sdpa = lambda *args, **kw: False
        torch.backends.cuda.enable_math_sdp(False)
    tok = AutoTokenizer.from_pretrained(base)
    rows = [json.loads(l) for l in open(os.path.join(a.work, 'train.jsonl'), encoding='utf-8')]
    data = []
    for r in rows:
        p = tok(r['prompt'], add_special_tokens=False)['input_ids']; c = tok(r['completion'], add_special_tokens=False)['input_ids']
        if len(p) + len(c) > a.max_len:
            continue
        data.append((p, c, r))
    if a.upsample:   # QA: 근거 블록이 표인 예제를 여러 번 (prep 때 적어 둔 ev_label 기준)
        lab, k = a.upsample.split('='); data += [d for d in data if d[2].get('ev_label') == lab] * (int(k) - 1)
    print(f'[agent] {len(data)}/{len(rows)} examples (≤ {a.max_len} tokens), device {dev} {dtype}', flush=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, attn_implementation='sdpa').to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    if a.init:   # 이전에 학습한 어댑터에서 이어서 학습
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init, is_trainable=True)
    else:
        if a.seed is not None:   # LoRA 처음 값 고정 (없으면 실행마다 무작위 — E38 전까지의 학습)
            torch.manual_seed(a.seed)
        model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type='CAUSAL_LM',
                                                 target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(data) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * steps))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    model.train(); step = 0; t0 = time.time()
    for ep in range(a.epochs):
        random.seed(ep + 1000 * a.data_seed); random.shuffle(data); run = 0.0
        if a.seed is not None: torch.manual_seed(a.seed * 7919 + a.data_seed * 31 + ep)   # dropout
        rng = random.Random(1000 + ep)
        for i, (p, c, r) in enumerate(data):
            w = None
            if r.get('turn') == 'final' and (a.flip > 0 or a.label_w != 1):
                if a.flip > 0:   # B: 도구 출력의 DLA 라벨 일부를 헷갈리는 라벨로 바꾼다(정답 JSON 은 그대로) → 베끼기만으론 틀리게
                    pr = flip_labels(r['prompt'], a.flip, rng)
                    if pr != r['prompt']:
                        p = tok(pr, add_special_tokens=False)['input_ids']
                if a.label_w != 1:   # A: 최종 JSON 의 라벨 값 토큰에 손실 가중치
                    w = label_weights(tok, r['completion'], a.label_w)
                    if len(w) != len(c):
                        w = None
            ids = torch.tensor([p + c], device=dev)
            # 출력층(어휘 15만)은 정답(completion) 자리만 계산: 전체 길이 logits 는 12k 토큰에서 수 GB 라 메모리가 넘친다.
            logits = model(input_ids=ids, logits_to_keep=len(c) + 1).logits[0, :-1]
            if w is None:
                loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(c, device=dev)) / a.accum
            else:
                tl = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(c, device=dev), reduction='none')
                loss = (tl * torch.tensor(w, device=dev)).sum() / len(c) / a.accum
            loss.backward(); run += loss.item() * a.accum
            del ids, logits, loss
            if dev == 'mps':
                torch.mps.empty_cache()   # 길이가 매번 달라 MPS 캐시가 쌓이는 것 방지
            if (i + 1) % a.accum == 0 or i + 1 == len(data):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    print(f'[agent] ep {ep + 1} step {step}/{steps} loss {run / (i + 1):.4f} {time.time() - t0:.0f}s', flush=True)
        out = os.path.join(a.out, f'ep{ep + 1}') if a.out else os.path.join(SUB, 'weights', 'agent')
        model.save_pretrained(out)
        for f in ('adapter_config.json', 'README.md'):   # 기반 모델 로컬 경로 대신 공개 이름을 남긴다(제출물에 개인 경로가 남지 않게)
            fp = os.path.join(out, f)
            if os.path.exists(fp):
                t = open(fp, encoding='utf-8').read()
                open(fp, 'w', encoding='utf-8').write(t.replace(base.rstrip('/'), 'Qwen/Qwen3-0.6B'))
        print(f'[agent] epoch {ep + 1} done, mean loss {run / len(data):.4f}, saved adapter', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'train'])
    ap.add_argument('--work', default=os.path.join(ROOT, 'work', 'agent'))
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--gt_layout', action='store_true')
    ap.add_argument('--cv', default=None, help='교차 학습 DLA 폴더 (fold0.txt, fold1.txt, w0/best.pt, w1/best.pt): train 쪽은 그 문서를 안 본 DLA 로 검출')
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--r', type=int, default=16)
    ap.add_argument('--seed', type=int, default=None, help='LoRA 처음 값·dropout 고정 (E38)')
    ap.add_argument('--data_seed', type=int, default=0, help='학습 순서 섞기 (0 = 기존과 같음)')
    ap.add_argument('--upsample', default=None, help='예: table=2 → 근거가 표 블록인 QA 예제를 2번씩 (E38)')
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--max_len', type=int, default=12000)
    ap.add_argument('--init', default=None, help='이어서 학습할 어댑터 폴더')
    ap.add_argument('--label_w', type=float, default=1.0, help='최종 JSON 라벨 값 토큰의 손실 가중치 (1=그대로)')
    ap.add_argument('--flip', type=float, default=0.0, help='학습 때 도구 출력의 글 블록 라벨을 이 확률로 헷갈리는 라벨로 바꿈 (정답은 그대로)')
    ap.add_argument('--out', default=None, help='epoch 마다 <out>/epN 에 저장 (없으면 weights/agent 에 덮어씀)')
    a = ap.parse_args()
    a.work = os.path.abspath(a.work)
    prep(a) if a.cmd == 'prep' else train(a)


if __name__ == '__main__':
    sys.exit(main())
