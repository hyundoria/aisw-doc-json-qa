"""OCR 학습: EasyOCR korean_g2 (CRNN: VGG + BiLSTM + CTC) 인식 모델 미세조정 + 문자 목록 확장.

1) 데이터 만들기 (실행 때와 같은 글줄 조각):
   python submission/train/train_ocr.py prep [--splits train,val]
   - 사람 검수 DLA 블록(image 제외)을 실행 때처럼 잘라 CRAFT(reader.detect)로 글줄 박스를 찾는다.
   - 박스 안에 중심이 들어오는 PDF 글자 레이어의 글자들(pymupdf rawdict)을 모아 정답 글자로 쓴다.
   - 실행 때와 같은 방식(회색조, 높이 64로 비율 유지 리사이즈)으로 잘라 PNG 로 저장 → work/ocr/<split>/labels.tsv
2) 학습:
   python submission/train/train_ocr.py train [--epochs 12] [--bs 64]
   - korean_g2 가중치에서 시작. 문자 목록 = korean_g2 문자 ∪ 학습 정답에 나온 문자(□ ○ ◦ ∙ · ‘ ’ 한자 등).
     기존 문자의 출력층 가중치는 그대로 옮기고, 새 문자만 새로 초기화한다.
   - CTC 손실, AdamW + cosine. val 글줄 CER 을 시작 모델과 비교해 좋아진 경우의 최고 모델을 저장.
   → submission/weights/ocr/aisw_ko.{pth,yaml,py} (EasyOCR 사용자 모델 형식, engines/ocr.py 가 자동으로 사용)
"""
import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WOCR = os.path.join(ROOT, 'submission', 'weights', 'ocr')
NAME = 'aisw_ko'
IMG_H = 64


def _reader(gpu=False):
    import easyocr
    return easyocr.Reader(['ko', 'en'], gpu=gpu, model_storage_directory=WOCR, user_network_directory=WOCR,
                          recog_network='standard', download_enabled=False, verbose=False)


# ---------------------------------------------------------------------------------------------- prep
def pdf_chars(pdf_path, W, H):
    """PDF 한 쪽의 글자 목록 [(cx, cy, x0, y0, x1, y1, c, line_id)] (이미지 픽셀 좌표)."""
    import pymupdf
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    sx, sy = W / pg.rect.width, H / pg.rect.height
    if abs(sx - sy) / sx > 0.03:      # 쪽 비율이 안 맞으면(회전 등) 건너뜀
        return []
    out, lid, seen = [], 0, []
    for b in pg.get_text('rawdict')['blocks']:
        for l in b.get('lines', []):
            lid += 1
            for s in l['spans']:
                for ch in s['chars']:
                    x0, y0, x1, y1 = ch['bbox']
                    cx, cy = (x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy
                    if not ch['c'].isspace() and any(c == ch['c'] and abs(cx - px) < 3 and abs(cy - py) < 3 for c, px, py in seen[-200:]):
                        continue      # 굵게 보이려고 같은 글자를 겹쳐 찍은 PDF('붙붙임임') → 하나만
                    seen.append((ch['c'], cx, cy))
                    out.append((cx, cy, x0 * sx, y0 * sy, x1 * sx, y1 * sy, ch['c'], lid))
    return out


def box_text(chars, x0, x1, y0, y1, m=2):
    sel = [c for c in chars if x0 - m <= c[0] <= x1 + m and y0 - m <= c[1] <= y1 + m]
    if not sel:
        return None
    lines = {}
    for c in sel:
        lines.setdefault(c[7], []).append(c)
    if len(lines) > 1:     # 서로 다른 PDF 줄이 섞이면, 세로 중심이 다른 줄이 있는지 확인
        cys = sorted(sum(c[1] for c in L) / len(L) for L in lines.values())
        hs = [c[5] - c[3] for c in sel]
        if cys[-1] - cys[0] > 0.6 * (sum(hs) / len(hs)):
            return None
    sel.sort(key=lambda c: c[0])
    t = re.sub(r'\s+', ' ', ''.join(c[6] for c in sel)).strip()
    return t or None


def prep(a):
    import cv2
    from PIL import Image
    from easyocr.utils import get_image_list
    sys.path.insert(0, os.path.join(ROOT, 'submission'))
    from engines.ocr import extend_boxes      # 실행 때(LEAD_EXT)와 같은 상자 넓히기
    reader = _reader(gpu=a.gpu)
    for split in a.splits.split(','):
        src = os.path.join(ROOT, 'data', split)
        out = os.path.join(a.work, split); os.makedirs(os.path.join(out, 'img'), exist_ok=True)
        rows, n_pages, t0 = [], 0, time.time()
        keys = sorted(f[:-5] for f in os.listdir(os.path.join(src, 'dla')))
        if a.limit:
            keys = keys[:a.limit]
        for k in keys:
            img_p, pdf_p = os.path.join(src, 'images', k + '.jpg'), os.path.join(src, 'pdf', k + '.pdf')
            if not (os.path.exists(img_p) and os.path.exists(pdf_p)):
                continue
            im = Image.open(img_p).convert('RGB'); W, H = im.size
            chars = pdf_chars(pdf_p, W, H)
            if not chars:
                continue
            n_pages += 1
            blocks = json.load(open(os.path.join(src, 'dla', k + '.json'), encoding='utf-8'))['blocks']
            for bi, b in enumerate(blocks):
                if b['label'] == 'image':
                    continue
                bx0, by0, bx1, by1 = b['bbox']; pad = 4
                cx0, cy0 = max(0, int(bx0 * W / 1000) - pad), max(0, int(by0 * H / 1000) - pad)
                cx1, cy1 = min(W, int(bx1 * W / 1000 + .999) + pad), min(H, int(by1 * H / 1000 + .999) + pad)
                if cx1 - cx0 < 8 or cy1 - cy0 < 8:
                    continue
                crop = np.array(im.crop((cx0, cy0, cx1, cy1)))
                grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                hl, fl = reader.detect(crop)
                hl = hl[0] if hl else []
                if a.lead_ext and b['label'] != 'table' and hl:
                    hl = extend_boxes(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), hl)
                for j, box in enumerate(hl):
                    x0, x1, y0, y1 = box
                    t = box_text(chars, cx0 + max(0, x0), cx0 + x1, cy0 + max(0, y0), cy0 + y1)
                    if not t:
                        continue
                    w, h = x1 - x0, y1 - y0
                    if h <= 4 or not (w / (3.0 * h) - 1 <= len(t) <= w / (0.2 * h) + 2):
                        continue
                    lst, _ = get_image_list([box], [], grey, model_height=IMG_H)
                    if not lst:
                        continue
                    fn = f'{k}_{bi}_{j}.png'
                    Image.fromarray(lst[0][1]).save(os.path.join(out, 'img', fn))
                    rows.append((fn, t))
            if n_pages % 20 == 0:
                print(f'[ocr prep] {split} {n_pages} pages, {len(rows)} lines, {time.time() - t0:.0f}s', flush=True)
        with open(os.path.join(out, 'labels.tsv'), 'w', encoding='utf-8', newline='') as f:
            wr = csv.writer(f, delimiter='\t', quoting=csv.QUOTE_MINIMAL)
            for r in rows:
                wr.writerow(r)
        print(f'[ocr prep] {split}: {n_pages} pages → {len(rows)} lines → {out}/labels.tsv', flush=True)


# ---------------------------------------------------------------------------------------------- train
def load_rows(d):
    p = os.path.join(d, 'labels.tsv')
    with open(p, encoding='utf-8', newline='') as f:
        rows = [(os.path.join(d, 'img', r[0]), _clean(r[1])) for r in csv.reader(f, delimiter='\t') if len(r) == 2]
    return [r for r in rows if r[1]]


def _clean(t):
    """보이지 않는 문자(폭 0 공백 U+200B 등 제어·서식 문자)는 정답에서 뺀다."""
    return re.sub(r'\s+', ' ', ''.join(c for c in t if c.isprintable() or c == ' ')).strip()


BUCKET = 128   # 폭을 이 단위로 올려 맞춰 입력 크기 종류를 줄임 (MPS 가 크기마다 그래프를 캐시해 메모리가 쌓이는 것 방지)


def to_tensor_batch(imgs, max_w=None, bucket=None):
    """EasyOCR AlignCollate(keep_ratio_with_pad) 와 같은 전처리: 높이 64, [-1,1] 정규화, 오른쪽을 마지막 열로 채움."""
    import torch
    from PIL import Image
    ws = [min(max_w or 10 ** 9, math.ceil(IMG_H * im.size[0] / im.size[1])) for im in imgs]
    W = max(ws)
    if bucket:
        W = math.ceil(W / bucket) * bucket
    out = torch.zeros(len(imgs), 1, IMG_H, W)
    for i, (im, w) in enumerate(zip(imgs, ws)):
        a = np.asarray(im.resize((w, IMG_H), Image.BICUBIC), dtype=np.float32) / 255.0
        t = torch.from_numpy(a).sub_(0.5).div_(0.5)
        out[i, 0, :, :w] = t
        if w < W:
            out[i, 0, :, w:] = t[:, w - 1:w].expand(IMG_H, W - w)
    return out


def augment(im):
    from PIL import Image, ImageFilter, ImageEnhance
    if random.random() < 0.5:
        f = random.uniform(0.85, 1.15)
        im = im.resize((max(8, int(im.size[0] * f)), im.size[1]), Image.BICUBIC)
    if random.random() < 0.2:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
    if random.random() < 0.3:
        im = ImageEnhance.Contrast(im).enhance(random.uniform(0.6, 1.4))
    if random.random() < 0.2:
        s = random.uniform(0.5, 0.9)
        small = im.resize((max(8, int(im.size[0] * s)), max(8, int(im.size[1] * s))), Image.BILINEAR)
        im = small.resize(im.size, Image.BILINEAR)
    return im


def greedy_decode(preds, chars):
    idx = preds.argmax(2).cpu().numpy()
    out = []
    for row in idx:
        s, prev = [], 0
        for v in row:
            if v != 0 and v != prev:
                s.append(chars[v - 1])
            prev = v
        out.append(''.join(s))
    return out


def cer(pred, gt):
    import rapidfuzz.distance.Levenshtein as L
    return sum(L.distance(p, g) for p, g in zip(pred, gt)), sum(len(g) for g in gt)


def _width(p):
    from PIL import Image
    w, h = Image.open(p).size
    return math.ceil(IMG_H * w / h)


def make_batches(rows, bs, px, max_w=None):
    """폭 순으로 정렬해 묶되, 배치 하나의 (장수 × 최대 폭)이 px 를 넘지 않게 한다 (넓은 글줄에서 메모리 폭주 방지)."""
    groups = {}
    for r in rows:
        w = min(max_w or 10 ** 9, _width(r[0]))
        groups.setdefault(math.ceil(w / BUCKET), []).append(r)
    out = []
    for g, rs in sorted(groups.items()):
        n = max(1, min(bs, px // (g * BUCKET)))
        out.extend(rs[i:i + n] for i in range(0, len(rs), n))
    return out


def evaluate(model, rows, chars, device, bs=64, px=48000):
    import torch
    from PIL import Image
    model.eval(); e = n = 0
    with torch.no_grad():
        for ch in make_batches(rows, bs, px):
            x = to_tensor_batch([Image.open(p).convert('L') for p, _ in ch], bucket=BUCKET).to(device)
            p = model(x, None)
            d, m = cer(greedy_decode(p, chars), [t for _, t in ch]); e += d; n += m
            del p, x
            if device == 'mps':
                torch.mps.empty_cache()
    return e / max(1, n)


def train(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from easyocr.config import recognition_models
    from easyocr.model.vgg_model import Model

    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    tr, va = load_rows(os.path.join(a.work, 'train')), load_rows(os.path.join(a.work, 'val'))
    random.seed(0); random.shuffle(va); va = va[:a.val_n]
    base_chars = recognition_models['gen2']['korean_g2']['characters']
    seen = set(''.join(t for _, t in tr))
    new = sorted(c for c in seen if c not in base_chars and c.isprintable())
    chars = base_chars + ''.join(new)
    print(f'[ocr] train {len(tr)} / val {len(va)} lines, chars {len(base_chars)} + {len(new)} new: {"".join(new)[:200]}', flush=True)

    sd = torch.load(os.path.join(WOCR, 'korean_g2.pth'), map_location='cpu', weights_only=False)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    base = Model(1, 256, 256, len(base_chars) + 1); base.load_state_dict(sd)
    model = Model(1, 256, 256, len(chars) + 1)
    msd = model.state_dict()
    for k, v in sd.items():
        if not k.startswith('Prediction.'):
            msd[k] = v
    W0, b0 = sd['Prediction.weight'], sd['Prediction.bias']
    msd['Prediction.weight'][:W0.shape[0]] = W0; msd['Prediction.bias'][:b0.shape[0]] = b0
    msd['Prediction.weight'][W0.shape[0]:] = W0[1:].mean(0, keepdim=True) + 0.01 * torch.randn(len(new), W0.shape[1])
    msd['Prediction.bias'][b0.shape[0]:] = b0[1:].mean() - 2.0
    model.load_state_dict(msd)
    base = base.to(dev); model = model.to(dev)
    base_cer = evaluate(base, [r for r in va if all(c in base_chars for c in r[1])], base_chars, dev)
    cer0 = evaluate(model, va, chars, dev)
    print(f'[ocr] start: korean_g2 CER {base_cer:.4f} (기존 문자만 있는 줄), 확장 모델 CER {cer0:.4f} (전체 val)', flush=True)
    del base

    cidx = {c: i + 1 for i, c in enumerate(chars)}
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    batches = make_batches(tr, a.bs, a.px, a.max_w)                       # 폭이 비슷한 것끼리 묶어 패딩을 줄임
    steps = a.epochs * len(batches)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05, anneal_strategy='cos')
    best, step = cer0, 0
    for ep in range(a.epochs):
        model.train(); random.shuffle(batches); t0 = time.time(); tot = 0
        for ch in batches:
            imgs = [augment(Image.open(p).convert('L')) for p, _ in ch]
            x = to_tensor_batch(imgs, max_w=a.max_w, bucket=BUCKET).to(dev)
            pred = model(x, None)                                           # [B, T, C]
            lp = F.log_softmax(pred.float(), 2).permute(1, 0, 2).cpu()      # CTC 는 CPU 에서 (MPS 미지원 대비)
            T = lp.shape[0]
            tg = [[cidx[c] for c in t] for _, t in ch]
            tl = torch.tensor([min(len(t), T) for t in tg])
            tgt = torch.tensor([v for t in tg for v in t[:T]])
            loss = F.ctc_loss(lp, tgt, torch.full((len(ch),), T, dtype=torch.long), tl, blank=0, zero_infinity=True)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); step += 1; tot += loss.item()
            del pred, lp, loss, x
            if dev == 'mps':
                torch.mps.empty_cache()   # 입력 폭이 바뀔 때마다 MPS 캐시가 쌓여 16GB 에서 강제 종료되던 문제 방지
            if step % 200 == 0:
                mem = torch.mps.driver_allocated_memory() / 2 ** 30 if dev == 'mps' else 0
                print(f'[ocr]   step {step}/{steps} loss {tot / max(1, step - ep * len(batches)):.4f} mem {mem:.1f}GB', flush=True)
        c = evaluate(model, va, chars, dev)
        print(f'[ocr] epoch {ep + 1}/{a.epochs} loss {tot / len(batches):.4f} val CER {c:.4f} ({time.time() - t0:.0f}s)', flush=True)
        if c < best:
            best = c
            save(model, chars, a.out)
            print(f'[ocr]   saved (best CER {best:.4f})', flush=True)
    print(f'[ocr] done. start CER {cer0:.4f} → best {best:.4f}')


def save(model, chars, out=None):
    import torch
    sd = {'module.' + k: v.detach().cpu() for k, v in model.state_dict().items()}   # EasyOCR GPU 경로는 DataParallel 키를 기대
    out = out or WOCR; os.makedirs(out, exist_ok=True)
    torch.save(sd, os.path.join(out, NAME + '.pth'))
    with open(os.path.join(out, NAME + '.yaml'), 'w', encoding='utf-8') as f:
        f.write('network_params:\n  input_channel: 1\n  output_channel: 256\n  hidden_size: 256\n')
        f.write(f'imgH: {IMG_H}\nlang_list:\n  - ko\n  - en\n')
        f.write('character_list: ' + json.dumps(chars, ensure_ascii=False) + '\n')
    with open(os.path.join(out, NAME + '.py'), 'w', encoding='utf-8') as f:
        f.write('"""EasyOCR 사용자 인식 모델 정의: korean_g2 와 같은 구조(VGG + BiLSTM + CTC)."""\n'
                'from easyocr.model.vgg_model import Model  # noqa: F401\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'train'])
    ap.add_argument('--work', default=os.path.join(ROOT, 'work', 'ocr'))
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--max_w', type=int, default=1600)
    ap.add_argument('--px', type=int, default=24000, help='배치 하나의 장수×폭 상한 (메모리)')
    ap.add_argument('--val_n', type=int, default=3000)
    ap.add_argument('--gpu', action='store_true', help='prep: CRAFT 검출을 GPU 로')
    ap.add_argument('--lead_ext', action='store_true', help='prep: 글줄 상자를 줄 앞 기호까지 넓힘 (engines/ocr.py LEAD_EXT 와 짝)')
    ap.add_argument('--out', default=None, help='train: 저장 폴더 (기본 submission/weights/ocr)')
    a = ap.parse_args()
    a.work = os.path.abspath(a.work)
    prep(a) if a.cmd == 'prep' else train(a)


if __name__ == '__main__':
    sys.exit(main())
