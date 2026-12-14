"""DLA 학습: YOLO11n (COCO 사전학습) → 공문서 레이아웃 7종 미세조정.

python submission/train/train_dla.py [--epochs 80] [--imgsz 1280] [--batch 6] [--work work/dla]   (기본값 = 제출 가중치를 만든 설정)
→ submission/weights/dla/best.pt (클래스 이름 = 라벨 7종, engines/dla.py 가 자동으로 이 파일을 씀)

데이터: data/{train,val}/images/*.jpg + data/{train,val}/dla/*.json (사람 검수 v1.0, bbox 0–1000)
  → YOLO 형식(work/dla/{images,labels}/{train,val}, 'class cx cy w h' 0–1 정규화)으로 변환.
증강: 문서라 좌우 뒤집기·모자이크는 끄고, 크기·이동·밝기 변화만 약하게 쓴다.
"""
import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 키트 폴더
LABELS = ('title', 'heading', 'text', 'list', 'table', 'image', 'formula')


def build_dataset(work, oversample=None, exclude=()):
    for split in ('train', 'val'):
        idir, ldir = os.path.join(work, 'images', split), os.path.join(work, 'labels', split)
        # 같은 --work 를 다시 쓰면 지난번 쪽(제외해야 할 문서 포함)이 남으므로 매번 비우고 새로 만든다
        for d in (idir, ldir):
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        cache = os.path.join(work, 'labels', split + '.cache')
        if os.path.exists(cache):
            os.remove(cache)
        src = os.path.join(ROOT, 'data', split)
        n = 0
        for f in sorted(os.listdir(os.path.join(src, 'dla'))):
            k = f[:-5]
            img = os.path.join(src, 'images', k + '.jpg')
            if not os.path.exists(img) or (split == 'train' and k.split('_')[0] in exclude):
                continue
            dst = os.path.join(idir, k + '.jpg')
            if not os.path.exists(dst):
                try:
                    os.symlink(img, dst)
                except OSError:
                    shutil.copy(img, dst)
            o = json.load(open(os.path.join(src, 'dla', f), encoding='utf-8'))
            rows = []
            for b in o['blocks']:
                if b['label'] not in LABELS:
                    continue
                x0, y0, x1, y1 = [v / 1000 for v in b['bbox']]
                rows.append(f'{LABELS.index(b["label"])} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}')
            open(os.path.join(ldir, k + '.txt'), 'w').write('\n'.join(rows) + ('\n' if rows else ''))
            n += 1
            # 드문 라벨(list 등)이 있는 train 쪽은 사본을 더 넣어 라벨 불균형을 줄인다 (같은 이미지, 다른 이름)
            if split == 'train' and oversample and any(b['label'] in oversample[0] for b in o['blocks']):
                for r in range(1, oversample[1]):
                    d2 = os.path.join(idir, f'{k}_dup{r}.jpg')
                    if not os.path.exists(d2):
                        try:
                            os.symlink(img, d2)
                        except OSError:
                            shutil.copy(img, d2)
                    shutil.copy(os.path.join(ldir, k + '.txt'), os.path.join(ldir, f'{k}_dup{r}.txt'))
                    n += 1
        print(f'[dla] {split}: {n} pages')
        if split == 'train' and exclude:
            leak = {f.split('_')[0] for f in os.listdir(idir)} & set(exclude)
            assert not leak, f'제외 문서가 학습 폴더에 있음: {sorted(leak)[:5]}'
    yml = os.path.join(work, 'data.yaml')
    with open(yml, 'w') as f:
        f.write(f'path: {work}\ntrain: images/train\nval: images/val\nnames:\n')
        for i, l in enumerate(LABELS):
            f.write(f'  {i}: {l}\n')
    return yml


def strip_paths(pt):
    """가중치 파일에 Ultralytics 가 함께 저장한 학습 설정의 로컬 경로(train_args 의 model·data·project, git 정보)를 지운다(제출물에 개인 경로가 남지 않게)."""
    import torch
    ck = torch.load(pt, map_location='cpu', weights_only=False)
    def clean(d):
        if isinstance(d, dict):
            for k, v in list(d.items()):
                if isinstance(v, str) and os.path.isabs(v):
                    d[k] = os.path.basename(v)
    clean(ck.get('train_args'))
    for k in ('model', 'ema'):      # 모델 객체의 .args 에도 같은 설정(save_dir 포함)이 들어 있음
        if ck.get(k) is not None:
            clean(getattr(ck[k], 'args', None))
            clean(vars(ck[k]))      # pt_path (시작 가중치 경로)
    ck.pop('git', None)
    torch.save(ck, pt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default=os.path.join(ROOT, 'work', 'dla'))
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--imgsz', type=int, default=1280)   # 제출 가중치·engines/dla.py 추론 기본값과 같게 (1024 학습본은 val 라벨 F1 0.892)
    ap.add_argument('--batch', type=int, default=6)
    ap.add_argument('--device', default=None)
    ap.add_argument('--oversample', default=None, help="예: list:2 → list 가 있는 train 쪽을 2배로")
    ap.add_argument('--exclude', default=None, help='교차 학습: 이 파일에 적힌 문서 id(쪽 key 의 _ 앞)는 train 에서 뺀다')
    ap.add_argument('--aug', default='', help='증강 설정 덮어쓰기, 예: scale=0.5,translate=0.1,mosaic=0.5')
    ap.add_argument('--out', default=os.path.join(ROOT, 'submission', 'weights', 'dla', 'best.pt'))
    ap.add_argument('--start', default=os.path.join(ROOT, 'submission', 'weights', 'dla', 'yolo11n.pt'))
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO

    work = os.path.abspath(a.work)
    ov = None
    if a.oversample:
        labs, times = a.oversample.split(':')
        ov = (tuple(labs.split(',')), int(times))
    ex = set(open(a.exclude).read().split()) if a.exclude else set()
    yml = build_dataset(work, ov, ex)
    dev = a.device or ('0' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    model = YOLO(a.start)
    aug = dict(fliplr=0.0, mosaic=0.0, degrees=0.0, translate=0.05, scale=0.25, hsv_h=0.0, hsv_s=0.2, hsv_v=0.3)
    aug.update({k: float(v) for k, v in (x.split('=') for x in a.aug.split(',') if x)})
    if 'close_mosaic' in aug: aug['close_mosaic'] = int(aug['close_mosaic'])
    print('[dla] aug', aug)
    model.train(data=yml, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=dev, project=work, name='run', exist_ok=True,
                rect=False, cos_lr=True, patience=30, workers=2, plots=False, verbose=False, **aug)
    best = os.path.join(work, 'run', 'weights', 'best.pt')
    out = a.out
    shutil.copy(best, out)
    strip_paths(out)
    print('[dla] saved', out)
    m = YOLO(out).val(data=yml, imgsz=a.imgsz, device=dev, plots=False, verbose=False)
    print('[dla] val mAP50', round(float(m.box.map50), 4), 'mAP50-95', round(float(m.box.map), 4))


if __name__ == '__main__':
    sys.exit(main())
