"""엔진 1: DLA (학생 구현, 파일 이름 고정). harness/tools.py 가 DLA.detect(image) 로 부른다.

실행기가 detect_layout(image_id) 도구를 부르면 DLA.detect(image) 가 호출되고,
반환한 블록 순서대로 실행기가 id(b1, b2 …)를 붙여 Qwen에게 돌려줍니다.

구현
- weights_dir 에서 YOLO 가중치를 고른다: 미세조정본(best.pt / dla.pt)이 있으면 그것, 없으면 시작 모델 yolo11n.pt.
- 미세조정본은 클래스 이름이 문서 라벨 7종이므로 그대로 쓴다.
  시작 모델(COCO)은 문서 라벨이 없으므로 모든 검출을 'text' 로 바꾼다. 검출이 없으면 빈 목록을 돌려준다(대신 채우는 규칙 없음).
- bbox 는 가이드라인대로 floor(x_min), ceil(x_max) 로 0–1000 정수화한다.
- 정렬: 위→아래(나란히 놓인 블록은 왼쪽 먼저) 읽기 순서.
- YOLO 한 번 추론(1280) 결과만 쓴다. 검출 뒤 박스·라벨을 고치는 규칙은 두지 않는다(라벨·순서 보정은 Qwen 이 한다).
"""
import glob
import math
import os

from PIL import Image

LABELS = ('title', 'heading', 'text', 'list', 'table', 'image', 'formula')
PREFERRED = ('best.pt', 'dla.pt', 'yolo11n.pt')


def _to_1000(box, w, h):
    x0, y0, x1, y1 = box
    b = [math.floor(1000 * x0 / w), math.floor(1000 * y0 / h), math.ceil(1000 * x1 / w), math.ceil(1000 * y1 / h)]
    b = [min(1000, max(0, int(v))) for v in b]
    if b[2] <= b[0]:
        b[2] = min(1000, b[0] + 1); b[0] = b[2] - 1
    if b[3] <= b[1]:
        b[3] = min(1000, b[1] + 1); b[1] = b[3] - 1
    return b


def _v_overlap(a, b):
    inter = min(a[3], b[3]) - max(a[1], b[1])
    if inter <= 0:
        return 0.0
    return inter / max(1, min(a[3] - a[1], b[3] - b[1]))


def reading_order(blocks):
    """위→아래 정렬. 세로로 많이 겹쳐 나란히 놓인 블록들은 한 '행'으로 보고 왼쪽부터 읽는다."""
    if not blocks:
        return blocks
    rows, cur = [], []
    for b in sorted(blocks, key=lambda b: (b['bbox'][1], b['bbox'][0])):
        if cur and any(_v_overlap(b['bbox'], c['bbox']) > 0.5 for c in cur):
            cur.append(b)
        else:
            if cur:
                rows.append(cur)
            cur = [b]
    rows.append(cur)
    out = []
    for r in rows:
        out.extend(sorted(r, key=lambda b: (b['bbox'][0], b['bbox'][1])))
    return out


class DLA:
    def __init__(self, weights_dir: str, cfg: dict):
        """weights_dir = submission/weights/dla. 모델을 한 번만 불러 둡니다. cfg = submission.json 내용."""
        import torch
        from ultralytics import YOLO

        path = next((os.path.join(weights_dir, f) for f in PREFERRED if os.path.exists(os.path.join(weights_dir, f))), None)
        if path is None:
            cands = sorted(glob.glob(os.path.join(weights_dir, '*.pt')))
            if not cands:
                raise FileNotFoundError(f'{weights_dir} 에 YOLO 가중치(.pt)가 없습니다')
            path = cands[0]
        self.path = path
        self.model = YOLO(path)
        self.names = {int(k): v for k, v in dict(self.model.names).items()}
        self.doc_model = all(v in LABELS for v in self.names.values())
        dcfg = cfg.get('dla', {}) if isinstance(cfg, dict) and isinstance(cfg.get('dla'), dict) else {}
        self.conf = float(dcfg.get('conf', 0.30 if self.doc_model else 0.10))
        self.iou = float(dcfg.get('iou', 0.5))
        self.imgsz = int(dcfg.get('imgsz', 1280 if self.doc_model else 640))   # 1280 으로 학습한 가중치 (1024 학습본 대비 val 라벨 F1 0.892→0.920, train 0.952→0.988)
        self.agnostic = bool(dcfg.get('agnostic_nms', True))   # 라벨이 달라도 같은 자리의 겹친 블록은 하나만 (val F1 0.929→0.945)
        self.device = 0 if torch.cuda.is_available() else 'cpu'

    def _predict(self, image, imgsz):
        w, h = image.size
        r = self.model.predict(image, conf=self.conf, iou=self.iou, imgsz=imgsz, device=self.device,
                               agnostic_nms=self.agnostic, verbose=False)[0]
        out = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().tolist(); cls = r.boxes.cls.cpu().tolist(); conf = r.boxes.conf.cpu().tolist()
            for box, c, s in zip(xyxy, cls, conf):
                name = self.names.get(int(c), 'text')
                out.append(dict(label=name if self.doc_model else 'text', bbox=_to_1000(box, w, h), score=round(float(s), 4)))
        return out

    def detect(self, image: Image.Image) -> list:
        """쪽 이미지 하나 → 블록 목록 [{"label", "bbox"(0–1000 정수)}] (읽기 순서)."""
        return reading_order(self._predict(image, self.imgsz))
