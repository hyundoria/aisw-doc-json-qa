"""train 쪽 정답 블록(bbox·라벨)에 PDF 글자 레이어의 원문 글자를 넣은 쪽 JSON 만들기 — QA 질문 출제(①)용 (학습 때만).
OCR 글자로 질문을 만들면 질문에 OCR 오타가 섞이므로, 질문은 원문 글자로 만든다. 표는 PyMuPDF 표 찾기로 GFM 표를 만들고, 안 되면 줄 단위 글자.
python pdf_pages.py DATA_SPLIT_DIR OUT_DIR      (DATA_SPLIT_DIR = data/train: dla/<key>.json, pdf/<key>.pdf)"""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
import fitz

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def gfm(rows):
    rows = [[(c or '').replace('\n', ' ').strip() for c in r] for r in rows if r and any(c for c in r)]
    if len(rows) < 2:
        return None
    n = max(len(r) for r in rows)
    rows = [r + [''] * (n - len(r)) for r in rows]
    return '\n'.join(['| ' + ' | '.join(rows[0]) + ' |', '| ' + ' | '.join(['---'] * n) + ' |'] + ['| ' + ' | '.join(r) + ' |' for r in rows[1:]])


n_tab = n_tab_ok = 0
keys = sorted(f[:-5] for f in os.listdir(f'{src}/dla') if f.endswith('.json'))
for k in keys:
    g = json.load(open(f'{src}/dla/{k}.json'))
    pg = fitz.open(f'{src}/pdf/{k}.pdf')[0]; W, H = pg.rect.width, pg.rect.height
    blocks = []
    for b in g['blocks']:
        x0, y0, x1, y1 = b['bbox']
        r = fitz.Rect(x0 / 1000 * W - 1, y0 / 1000 * H - 1, x1 / 1000 * W + 1, y1 / 1000 * H + 1)
        nb = dict(id=b['id'], label=b['label'], bbox=b['bbox'])
        if b['label'] != 'image':
            t = None
            if b['label'] == 'table':
                n_tab += 1
                try:
                    tabs = pg.find_tables(clip=r).tables
                    if tabs:
                        t = '\n\n'.join(x for x in (gfm(tb.extract()) for tb in tabs) if x) or None
                except Exception:
                    t = None
                n_tab_ok += t is not None
            if t is None:
                t = '\n'.join(l.strip() for l in pg.get_textbox(r).split('\n') if l.strip())
            nb['text'] = t
        blocks.append(nb)
    json.dump(dict(schema_version='1.0', page_index=g.get('page_index', 0), width=g['width'], height=g['height'], blocks=blocks),
              open(f'{out}/{k}.json', 'w'), ensure_ascii=False)
print('pages', len(keys), 'tables', n_tab, 'gfm', n_tab_ok)
