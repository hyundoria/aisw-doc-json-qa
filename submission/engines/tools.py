"""도구 함수 (파일 이름 고정, 학생 구현). harness/tools.py 가 이 이름·인자·반환 형식으로 부르고 반환값을 검사한다.

detect_layout: DLA 검출 결과(engines/dla.py, 읽기 순서로 정렬됨)에 b1, b2 … id 를 붙여 그대로 돌려준다.
run_ocr:       요청한 블록을 OCR(engines/ocr.py)로 읽어 돌려준다. 한 번 읽은 블록은 다시 읽지 않는다.
검출 결과의 라벨·박스를 코드로 고치거나 블록을 지우고 합치는 처리는 하지 않는다. 라벨·순서·중복 판단은 Qwen 이 최종 JSON 을 쓰며 한다.
학습 대화(train/train_agent.py)도 이 함수의 반환값으로 만들어, 실행 때와 학습 때의 도구 출력이 같게 한다.
"""


def _layout(ctx):
    if 'layout' not in ctx.store:
        dets = ctx.dla.detect(ctx.image)
        ctx.store['layout'] = [dict(id=f'b{i + 1}', label=d['label'], bbox=[int(v) for v in d['bbox']]) for i, d in enumerate(dets)]
    return ctx.store['layout']


def detect_layout(ctx, image_id):
    """쪽 정보와 블록 목록."""
    return dict(page_index=int(ctx.page_index), width=int(ctx.width), height=int(ctx.height), blocks=_layout(ctx))


def run_ocr(ctx, image_id, ids):
    """요청한 블록들의 글자 {id: 글자}. ids 가 비었거나 모두 모르는 id 면 image 가 아닌 모든 블록을 읽는다."""
    lay = {b['id']: b for b in _layout(ctx)}
    ids = [i for i in dict.fromkeys(ids or []) if i in lay] or [b['id'] for b in lay.values() if b['label'] != 'image']
    cache = ctx.store.setdefault('ocr', {})
    todo = [lay[i] for i in ids if i not in cache]
    if todo:
        got = ctx.ocr.read(ctx.image, todo)
        for b in todo:
            v = got.get(b['id'])
            cache[b['id']] = '' if v is None else str(v)
    return {i: cache.get(i, '') for i in ids}
