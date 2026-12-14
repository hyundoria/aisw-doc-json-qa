"""엔진 2: OCR (학생 구현). 클래스 이름·메서드 이름·인자·반환 형식은 바꾸지 마세요.

시작 모델은 EasyOCR 한국어(CRAFT 글줄 검출 + korean_g2 CRNN 인식)로 고정입니다.
실행기가 run_ocr(image_id, ids) 도구를 부르면, 아직 읽지 않은 블록만 모아 OCR.read(image, blocks) 를 한 번 호출합니다.

구현
- weights_dir 에 미세조정 인식 모델(<이름>.pth + <이름>.yaml + <이름>.py, EasyOCR 사용자 모델 형식)이 있으면 그것을,
  없으면 시작 모델 korean_g2 를 쓴다. 검출기는 craft_mlt_25k.pth. 다운로드는 끈다(채점 때 인터넷 없음).
- 블록을 잘라 readtext → 글 조각을 세로 위치로 줄 단위로 묶고, 줄 안은 왼쪽→오른쪽으로 잇는다. 줄은 \n 으로 잇는다.
- table 블록: 괘선(OpenCV)으로 셀 격자를 찾아 칸마다 글을 넣은 GFM 표(병합 셀은 왼쪽 위 칸, 셀 안 항목 줄바꿈은 <br>).
  괘선이 없거나 격자가 표를 덮지 못하면 글 조각의 x 범위로 열을 추정한다.
- image 블록은 "".
"""
import glob
import os

import numpy as np
from PIL import Image


def extend_boxes(grey, boxes, gap_h=2.5, thr=128):
    """CRAFT 가로 상자 [x0, x1, y0, y1] 목록 → 각 상자 바로 왼쪽 빈틈(같은 줄 앞 상자의 끝, 없으면 글자 높이 2.5배까지)에
    잉크가 있으면 상자 왼쪽 끝을 그 잉크까지 넓힌다. CRAFT 가 작은 기호(□ ▲ * ➊ “ 등)에 상자를 못 만들어
    인식기에 아예 들어가지 않던 것을 같은 상자 안에서 함께 읽게 한다. 학습 글줄(train/train_ocr.py prep)도 같은 함수로 만든다."""
    out = [[int(v) for v in b] for b in boxes]
    Hh, Ww = grey.shape[:2]
    for i in sorted(range(len(out)), key=lambda i: out[i][0]):
        x0, x1, y0, y1 = out[i]; h = y1 - y0
        if h <= 4:
            continue
        cy = (y0 + y1) / 2
        prev = [b[1] for j, b in enumerate(out) if j != i and b[1] <= x0 + 2 and abs((b[2] + b[3]) / 2 - cy) <= 0.5 * h]
        lim = max(0, int(x0 - gap_h * h))
        if prev:
            lim = max(lim, int(max(prev)) + 1)
        ya, yb = max(0, y0), min(Hh, y1)
        if x0 - lim < 2 or yb - ya < 4:
            continue
        ink = grey[ya:yb, lim:min(Ww, x0)] < thr
        if ink.size == 0 or ink.mean() > 0.5:          # 어두운 바탕(흰 글씨 띠 등)은 잉크로 보지 않음
            continue
        cols = np.where(ink.sum(0) >= max(2, int(0.1 * h)))[0]
        if len(cols):
            out[i][0] = max(0, lim + int(cols[0]) - 2)
    return out


class OCR:
    def __init__(self, weights_dir: str, cfg: dict):
        """weights_dir = submission/weights/ocr."""
        import easyocr
        import torch

        recog = 'standard'
        for y in sorted(glob.glob(os.path.join(weights_dir, '*.yaml'))):
            name = os.path.splitext(os.path.basename(y))[0]
            if os.path.exists(os.path.join(weights_dir, name + '.pth')) and os.path.exists(os.path.join(weights_dir, name + '.py')):
                recog = name
                break
        self.recog = recog
        self.gpu = torch.cuda.is_available()
        self.reader = easyocr.Reader(['ko', 'en'], gpu=self.gpu, model_storage_directory=weights_dir,
                                     user_network_directory=weights_dir, recog_network=recog,
                                     download_enabled=False, quantize=False, verbose=False)   # CPU 에서도 학습한 가중치 그대로 (동적 양자화 끔)
        ocfg = cfg.get('ocr', {}) if isinstance(cfg, dict) and isinstance(cfg.get('ocr'), dict) else {}
        self.grid = bool(ocfg.get('table_grid', True))   # 괘선 표: 셀 격자로 GFM 표 (안 되면 x 범위 방식)
        if ocfg.get('det_th') is not None:                # 예: [0.4, 0.25]  (DET_TH 참고)
            self.DET_TH = tuple(float(v) for v in ocfg['det_th'])
        if ocfg.get('lead_ext') is not None:              # 줄 앞 기호까지 상자 넓히기 (LEAD_EXT 참고)
            self.LEAD_EXT = bool(ocfg['lead_ext'])
        if ocfg.get('mark_conf') is not None:             # 예: 0.0  (MARK_CONF 참고)
            self.MARK_CONF = float(ocfg['mark_conf'])
        if ocfg.get('table_dotted') is not None:          # 점선 괘선 (DOTTED 참고)
            OCR.DOTTED = bool(ocfg['table_dotted'])
        if ocfg.get('table_frame') is not None:           # 괘선 범위 틀 (LINE_FRAME 참고)
            OCR.LINE_FRAME = bool(ocfg['table_frame'])
        if ocfg.get('table_mark') is not None:            # 표 셀 기호 읽기 (TABLE_MARK 참고)
            self.TABLE_MARK = bool(ocfg['table_mark'])

    # ------------------------------------------------------------------ helpers
    # 글 블록(text·list·heading·title)의 CRAFT 검출 문턱. None 이면 EasyOCR 기본(text_threshold 0.7, low_text 0.4).
    # CRAFT 는 글자 사이 작은 항목 기호(➊ ▪ □)에 상자를 잘 못 만든다 → 문턱을 낮추면 일부 살아난다.
    DET_TH = None          # 예: (0.4, 0.25)
    # 줄 맨 앞 기호 따로 읽기: 각 줄 첫 조각 왼쪽의 빈칸(글자 높이 2.5배 폭)에 잉크가 있으면 인식기로 읽어,
    # 항목 기호 한 글자로 읽히고 확신도가 MARK_CONF 이상이면 줄 앞에 붙인다. None 이면 끔.
    MARK_CONF = None
    # 글 블록: CRAFT 상자 왼쪽 빈틈의 잉크(놓친 기호)까지 상자를 넓혀 읽는다 (extend_boxes). 인식기도 같은 방식으로 만든 글줄로 학습해야 함.
    LEAD_EXT = True        # E33: val 블록 문자 0.9064→0.9101, train(정답 박스) 0.9544→0.9593 (인식기 aisw_ko 도 같은 방식 글줄로 다시 학습)
    MARK_TAG = False       # 실험용: 붙인 기호 앞에 \x01확신도\x02 표시 (평가 스크립트가 문턱별로 다시 계산)
    MARKS = (set('ㅇ□○◦❍•∙·▪■◈◆◇▶►➢-–※')
             | {chr(c) for c in range(0x2776, 0x2794)}     # ❶–❿ ➀–➓
             | {chr(c) for c in range(0x2460, 0x2474)})    # ①–⑳

    def _segments(self, crop, ext=False, **kw):
        if ext:   # readtext 와 같은 순서(검출 → 인식)이되, 인식 전에 상자를 넓힌다
            from easyocr.utils import reformat_input
            img, grey = reformat_input(np.array(crop))
            hl, fl = self.reader.detect(img, **kw)
            hl, fl = hl[0], fl[0]
            if hl:
                hl = extend_boxes(np.array(crop.convert('L')), hl)
            res = self.reader.recognize(grey, horizontal_list=hl, free_list=fl, detail=1, paragraph=False) if (hl or fl) else []
        else:
            res = self.reader.readtext(np.array(crop), detail=1, paragraph=False, **kw)
        segs = []
        for box, text, conf in res:
            text = (text or '').strip()
            if not text:
                continue
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            segs.append(dict(x0=min(xs), x1=max(xs), y0=min(ys), y1=max(ys), text=text))
        return segs

    @staticmethod
    def _lines(segs):
        """글 조각 → 줄 목록(각 줄 = x 순 조각 목록). 세로 중심 차이가 글자 높이의 절반 이내면 같은 줄."""
        if not segs:
            return []
        segs = sorted(segs, key=lambda s: ((s['y0'] + s['y1']) / 2, s['x0']))
        hs = sorted(s['y1'] - s['y0'] for s in segs)
        med = max(1.0, hs[len(hs) // 2])
        lines = []
        for s in segs:
            cy = (s['y0'] + s['y1']) / 2
            if lines and abs(cy - lines[-1]['cy']) <= 0.5 * med:
                L = lines[-1]; L['segs'].append(s)
                L['cy'] = sum((t['y0'] + t['y1']) / 2 for t in L['segs']) / len(L['segs'])
            else:
                lines.append(dict(cy=cy, segs=[s]))
        return [sorted(L['segs'], key=lambda s: s['x0']) for L in lines]

    def _add_marks(self, crop, lines):
        """줄 맨 앞에서 검출기가 놓친 항목 기호를 인식기로 따로 읽어 붙인다 (MARK_CONF 참고)."""
        g = np.array(crop.convert('L'))
        for L in lines:
            f = L[0]
            if f['text'][:1] in self.MARKS:
                continue
            h = f['y1'] - f['y0']
            x0, x1 = max(0, int(f['x0'] - 2.5 * h)), int(f['x0']) - 1
            y0, y1 = max(0, int(f['y0'])), min(g.shape[0], int(f['y1']) + 1)
            if x1 - x0 < 0.4 * h or y1 - y0 < 4:
                continue
            s = g[y0:y1, x0:x1]
            ink = s < 128
            if ink.mean() < 0.02:          # 빈칸(들여쓴 둘째 줄 등)
                continue
            cols = np.where(ink.any(0))[0]
            s = s[:, max(0, cols[0] - 3):cols[-1] + 4]
            try:
                r = self.reader.recognize(s, detail=1)
            except Exception:
                continue
            if not r:
                continue
            t, c = (r[0][1] or '').strip(), float(r[0][2])
            if t and len(t) <= 2 and t[0] in self.MARKS and c >= self.MARK_CONF:
                f['text'] = (f'\x01{c:.3f}\x02' if self.MARK_TAG else '') + t[0] + ' ' + f['text']

    TABLE_MARK = False     # 표 셀 안 줄 맨 앞 기호(• ∙ - …)도 따로 읽어 붙인다 (표엔 list 라벨 규칙이 없어 부작용이 적음)

    def _table_marks(self, crop, segs):
        """표: 괘선을 지운 회색조에서, 각 글 조각 바로 왼쪽(같은 줄 앞 조각 또는 글자 높이 2.5배까지)의 잉크를 인식기로 읽어
        항목 기호 한 글자면 조각 앞에 붙인다."""
        import cv2
        g = np.array(crop.convert('L'))
        h, w = g.shape
        bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
        hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 20), 1)))
        vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 30))))
        g = g.copy()
        g[cv2.dilate(hl | vl, np.ones((5, 5), np.uint8)) > 0] = 255     # 괘선 지우기 (세로선을 기호로 읽지 않게)
        for s in segs:
            if s['text'][:1] in self.MARKS:
                continue
            sh = s['y1'] - s['y0']; cy = (s['y0'] + s['y1']) / 2
            lb = s['x0'] - 2.5 * sh
            for t in segs:
                if t is not s and abs((t['y0'] + t['y1']) / 2 - cy) < 0.5 * sh and t['x1'] <= s['x0'] + 2:
                    lb = max(lb, t['x1'] + 1)
            x0, x1 = max(0, int(lb)), int(s['x0']) - 1
            y0, y1 = max(0, int(s['y0'])), min(h, int(s['y1']) + 1)
            if x1 - x0 < 0.4 * sh or y1 - y0 < 4:
                continue
            st = g[y0:y1, x0:x1]
            ink = st < 128
            if ink.mean() < 0.02:
                continue
            cols = np.where(ink.any(0))[0]
            st = st[:, max(0, cols[0] - 3):cols[-1] + 4]
            try:
                r = self.reader.recognize(st, detail=1)
            except Exception:
                continue
            if r:
                t, c = (r[0][1] or '').strip(), float(r[0][2])
                if t and len(t) <= 2 and t[0] in self.MARKS:
                    s['text'] = t[0] + ' ' + s['text']

    @staticmethod
    def _join(line):
        return ' '.join(s['text'] for s in line)

    def _table(self, segs):
        """간단한 GFM 표: 글 조각의 x 범위가 겹치는 것끼리 열로 묶고, 줄마다 칸을 채운다."""
        lines = self._lines(segs)
        if not lines:
            return ''
        cols = []
        for a, b in sorted([s['x0'], s['x1']] for L in lines for s in L):
            if cols and a <= cols[-1][1]:
                cols[-1][1] = max(cols[-1][1], b)
            else:
                cols.append([a, b])
        if len(cols) < 2:
            return '\n'.join(self._join(L) for L in lines)

        def col_of(cx):
            return min(range(len(cols)), key=lambda k: 0 if cols[k][0] <= cx <= cols[k][1] else min(abs(cx - cols[k][0]), abs(cx - cols[k][1])))

        rows = []
        for L in lines:
            cells = [''] * len(cols)
            for s in L:
                j = col_of((s['x0'] + s['x1']) / 2)
                cells[j] = (cells[j] + ' ' + s['text']).strip()
            rows.append(cells)
        esc = lambda t: t.replace('|', '\\|')
        out = ['| ' + ' | '.join(esc(c) for c in rows[0]) + ' |', '| ' + ' | '.join('---' for _ in cols) + ' |']
        out += ['| ' + ' | '.join(esc(c) for c in r) + ' |' for r in rows[1:]]
        return '\n'.join(out)

    # ------------------------------------------------------------------ 괘선 표
    DOT_GAP = 0   # 점선 괘선 틈 메우기(픽셀). 0 이면 끔 (train 표에서 이득 불분명)
    NEAREST = False
    DOT_C = 0        # 점선 찾기용 이진화 대비 문턱(0 이면 표 전체와 같은 15). train 표에서 10·7·5·3 모두 나빠짐(0.926→0.912~0.926) → 끔
    DOTTED = True    # 점선 괘선 찾기 (작은 점들만 이어 선으로). train 표 셀순서 0.841→0.871
    LINE_FRAME = True    # 괘선 범위에 바깥 틀 그리기 (좌우 테두리 없는 표). 점선과 함께 train 0.841→0.923, val 0.848→0.925

    @staticmethod
    def _cells(gray):
        """표 크롭(회색조 numpy) → 괘선으로 닫힌 셀 박스 목록 [(x0, y0, x1, y1)].
        가로·세로 괘선을 형태학 열림으로 뽑고, 크롭 테두리에 틀을 그려 바깥 테두리가 잘린 표도 칸이 닫히게 한다."""
        import cv2
        h, w = gray.shape
        if h < 20 or w < 40:
            return []
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
        bh, bv = bw, bw
        if OCR.DOT_GAP:   # 점선 괘선: 짧은 틈을 같은 방향으로만 메운 뒤 긴 선을 찾는다
            bh = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (OCR.DOT_GAP, 1)))
            bv = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, OCR.DOT_GAP)))
        hl = cv2.morphologyEx(bh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 20), 1)))
        vl = cv2.morphologyEx(bv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 30))))
        if OCR.DOTTED:   # 점선 괘선: 아주 작은 연결요소(점)만 골라 그 점들끼리만 이어 본다 (글자 획은 이어 붙이지 않음)
            bd = bw if not OCR.DOT_C else cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, OCR.DOT_C)
            n, lab, st, _ = cv2.connectedComponentsWithStats(bd, connectivity=8)
            small = np.zeros(n, bool)
            cw_, ch_ = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]
            small[1:] = (np.minimum(cw_, ch_) <= 3) & (np.maximum(cw_, ch_) <= 8)     # 점·짧은 대시
            dots = np.where(small[lab], 255, 0).astype(np.uint8)
            dh = cv2.morphologyEx(dots, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
            dv = cv2.morphologyEx(dots, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
            dh = cv2.morphologyEx(dh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 20), 1)))
            dv = cv2.morphologyEx(dv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 30))))
            # 교차점에선 점이 뭉쳐 '점'이 아니게 되므로, 찾은 선 조각 사이의 짧은 끊김을 같은 방향으로만 잇는다
            hl = hl | cv2.morphologyEx(dh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
            vl = vl | cv2.morphologyEx(dv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
        grid = cv2.dilate(hl | vl, np.ones((3, 3), np.uint8))
        grid[:2, :] = 255; grid[-2:, :] = 255; grid[:, :2] = 255; grid[:, -2:] = 255
        if OCR.LINE_FRAME:   # 좌우(또는 위아래) 바깥 테두리가 없는 표: 괘선이 닿는 범위에 틀을 그려 가장자리 열·행도 칸이 되게
            ys, xs = np.nonzero(hl)
            if len(xs):
                fx0, fx1 = int(xs.min()), int(xs.max())
                grid[:, max(0, fx0 - 1):fx0 + 2] = 255; grid[:, max(0, fx1 - 1):fx1 + 2] = 255
            ys, xs = np.nonzero(vl)
            if len(ys):
                fy0, fy1 = int(ys.min()), int(ys.max())
                grid[max(0, fy0 - 1):fy0 + 2, :] = 255; grid[max(0, fy1 - 1):fy1 + 2, :] = 255
        n, _, st, _ = cv2.connectedComponentsWithStats(255 - grid, connectivity=4)
        cells = []
        for i in range(1, n):
            x, y, cw, ch, a = st[i]
            if cw >= 8 and ch >= 8 and a >= 0.5 * cw * ch:
                cells.append((int(x), int(y), int(x + cw), int(y + ch)))
        return cells

    @staticmethod
    def _cluster(vals, tol):
        out = []
        for v in sorted(vals):
            if out and v - out[-1][-1] <= tol:
                out[-1].append(v)
            else:
                out.append([v])
        return [sum(c) / len(c) for c in out]

    ITEM = ('∙', '·', '•', '-', 'ㅇ', '○', '◦', '□', '■', '▪', '※', '*')

    def _cell_text(self, segs):
        """셀 안 글 조각 → 글자. 줄은 공백으로 잇되, 다음 줄이 항목 기호로 시작하면 <br> (안내 예시: '∙ 개회사<br>∙ 환영사')."""
        out = ''
        for L in self._lines(segs):
            t = self._join(L)
            out = t if not out else out + ('<br>' if t.startswith(self.ITEM) else ' ') + t
        return out

    # 괘선 없는 행 나누기: 한 격자 행 안에서 여러 칸이 같은 높이들에 줄을 하나씩 가지면(예: 한 칸에 '<전기비>' / '<전년동기비>' 두 행)
    # 그 높이마다 행을 나눈다. 줄이 그 높이들과 하나씩 맞는 칸만 나눠 넣고, 나머지(병합 셀·세로 글씨 등)는 맨 위 행에 둔다.
    ROW_SPLIT = False      # train 표 233개에서 어떤 조건이든 기준선보다 나빠짐(셀순서 0.926→0.907~0.925) → 끔. val 156787199 문서 두 표만 이득
    ROW_SPLIT_MIN = 0.5    # 글 있는 단일행 칸 중 여러 줄 칸의 최소 비율
    ROW_SPLIT_ALIGN = 0.7  # 여러 줄 칸 중 줄이 높이들과 하나씩 맞는 칸의 최소 비율
    ROW_SPLIT_CELLS = 3    # 여러 줄 칸 최소 개수
    ROW_SPLIT_FILL = 0.8   # 이 행의 어떤 칸이든 마지막 아닌 줄이 칸 너비의 이 비율 이상이면 줄바꿈된 글로 보고 나누지 않음 (0 이면 끔)

    def _line_cys(self, segs):
        return [sum((s['y0'] + s['y1']) / 2 for s in L) / len(L) for L in self._lines(segs)]

    def _row_splits(self, spans, rspan, bucket, nrow):
        hs = sorted(s['y1'] - s['y0'] for b in bucket.values() for s in b)
        if not hs:
            return {}
        tol = 0.6 * hs[len(hs) // 2]
        self._split_tol = tol
        out = {}
        def wrapped(i):   # 마지막 줄 말고 칸 너비를 거의 채운 줄이 있으면 긴 글이 줄바꿈된 칸
            c = spans[i][0]; Ls = self._lines(bucket[i])
            return any((max(s['x1'] for s in L) - min(s['x0'] for s in L)) >= OCR.ROW_SPLIT_FILL * (c[2] - c[0]) for L in Ls[:-1])
        for r in range(nrow):
            idx = [i for i, (c, r0, c0) in enumerate(spans) if r0 == r and rspan[i] == 1 and bucket[i]]
            if OCR.ROW_SPLIT_FILL and any(wrapped(i) for i in idx if len(self._lines(bucket[i])) >= 2):
                continue
            cys = [self._line_cys(bucket[i]) for i in idx]
            multi = [ly for ly in cys if len(ly) >= 2]
            if len(multi) < max(OCR.ROW_SPLIT_CELLS, OCR.ROW_SPLIT_MIN * len(cys)):
                continue
            centers = self._cluster([y for ly in multi for y in ly], tol)
            k = len(centers)
            if k < 2:
                continue
            ok = [ly for ly in multi if len(ly) == k and all(abs(y - centers[j]) <= tol for j, y in enumerate(sorted(ly)))]
            if len(ok) >= max(2, OCR.ROW_SPLIT_ALIGN * len(multi)):
                out[r] = centers
        return out

    def _assign_lines(self, segs, centers):
        """칸의 줄들을 나눈 행 높이에 하나씩 배정. 한 줄이라도 맞지 않거나 두 줄이 같은 행이면 None(맨 위 행에 통째로)."""
        tol = self._split_tol
        put = {}
        for L in self._lines(segs):
            cy = sum((s['y0'] + s['y1']) / 2 for s in L) / len(L)
            j = min(range(len(centers)), key=lambda j: abs(centers[j] - cy))
            if abs(centers[j] - cy) > tol or j in put:
                return None
            put[j] = L
        return put

    def _grid_table(self, segs, cells, area):
        """셀 격자에 글 조각을 넣어 GFM 표를 만든다. 격자가 표답지 않으면 None (→ 기존 방식)."""
        if len(cells) < 2 or sum((c[2] - c[0]) * (c[3] - c[1]) for c in cells) < 0.5 * area:
            return None
        tol = 12
        xs = self._cluster([c[0] for c in cells] + [c[2] for c in cells], tol)
        ys = self._cluster([c[1] for c in cells] + [c[3] for c in cells], tol)
        near = lambda v, arr: min(range(len(arr)), key=lambda i: abs(arr[i] - v))
        spans, rspan = [], []
        for c in cells:
            c0, c1, r0, r1 = near(c[0], xs), near(c[2], xs), near(c[1], ys), near(c[3], ys)
            if c1 > c0 and r1 > r0:
                spans.append((c, r0, c0)); rspan.append(r1 - r0)
        ncol, nrow = len(xs) - 1, len(ys) - 1
        if ncol < 2 or nrow < 1 or not spans:
            return None
        bucket = {i: [] for i in range(len(spans))}
        lost = 0
        for s in segs:
            cx, cy = (s['x0'] + s['x1']) / 2, (s['y0'] + s['y1']) / 2
            hit = [i for i, (c, _, _) in enumerate(spans) if c[0] - 3 <= cx <= c[2] + 3 and c[1] - 3 <= cy <= c[3] + 3]
            if hit:
                bucket[min(hit, key=lambda i: (spans[i][0][2] - spans[i][0][0]) * (spans[i][0][3] - spans[i][0][1]))].append(s)
            else:
                lost += len(s['text'])
                if OCR.NEAREST:   # 칸 밖 조각은 가장 가까운 칸에 넣는다 (괘선에 걸친 글자 등)
                    d = lambda c: max(0, c[0] - cx, cx - c[2]) + max(0, c[1] - cy, cy - c[3])
                    bucket[min(range(len(spans)), key=lambda i: d(spans[i][0]))].append(s)
        if lost > 0.2 * max(1, sum(len(s['text']) for s in segs)):     # 글자 상당수가 칸 밖 → 격자가 표를 덮지 못함
            return None
        split = self._row_splits(spans, rspan, bucket, nrow) if OCR.ROW_SPLIT else {}
        base, acc = [], 0
        for r in range(nrow):
            base.append(acc); acc += len(split.get(r, [0]))
        M = [[''] * ncol for _ in range(acc)]
        for i, (c, r0, c0) in enumerate(spans):
            if not bucket[i]:
                continue
            put = None
            if r0 in split and rspan[i] == 1:
                put = self._assign_lines(bucket[i], split[r0])
            if put is None:
                M[base[r0]][c0] = (M[base[r0]][c0] + ' ' + self._cell_text(bucket[i])).strip()
            else:
                for j, segs_j in put.items():
                    M[base[r0] + j][c0] = (M[base[r0] + j][c0] + ' ' + self._cell_text(segs_j)).strip()
        keep_c = [j for j in range(ncol) if any(r[j] for r in M)]
        M = [[r[j] for j in keep_c] for r in M if any(r)]
        if not M or len(keep_c) < 2:
            return None
        esc = lambda t: t.replace('|', '\\|')
        out = ['| ' + ' | '.join(esc(c) for c in M[0]) + ' |', '| ' + ' | '.join('---' for _ in keep_c) + ' |']
        out += ['| ' + ' | '.join(esc(c) for c in r) + ' |' for r in M[1:]]
        return '\n'.join(out)

    # ------------------------------------------------------------------ API
    def read(self, image: Image.Image, blocks: list) -> dict:
        """쪽 이미지와 읽을 블록 목록 → {블록 id: 글자}. 여러 줄은 \\n, table 은 GFM 표, image 는 ""."""
        W, H = image.size
        out = {}
        for b in blocks:
            if b.get('label') == 'image':
                out[b['id']] = ''
                continue
            x0, y0, x1, y1 = b['bbox']
            pad = 4
            box = (max(0, int(x0 * W / 1000) - pad), max(0, int(y0 * H / 1000) - pad),
                   min(W, int(x1 * W / 1000 + 0.999) + pad), min(H, int(y1 * H / 1000 + 0.999) + pad))
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                out[b['id']] = ''
                continue
            crop = image.crop(box)
            tbl = b.get('label') == 'table'
            kw = dict(text_threshold=self.DET_TH[0], low_text=self.DET_TH[1]) if self.DET_TH and not tbl else {}
            try:
                segs = self._segments(crop, ext=self.LEAD_EXT and not tbl, **kw)
            except Exception:
                segs = []
            if b.get('label') == 'table':
                if self.TABLE_MARK:
                    try:
                        self._table_marks(crop, segs)
                    except Exception:
                        pass
                t = None
                if self.grid:
                    try:
                        t = self._grid_table(segs, self._cells(np.array(crop.convert('L'))), crop.size[0] * crop.size[1])
                    except Exception:
                        t = None
                out[b['id']] = t if t is not None else self._table(segs)
            else:
                lines = self._lines(segs)
                if self.MARK_CONF is not None:
                    try:
                        self._add_marks(crop, lines)
                    except Exception:
                        pass
                out[b['id']] = '\n'.join(self._join(L) for L in lines)
        return out
