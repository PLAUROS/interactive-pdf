# Learned page-layout detectors for figure regions (2026-11-29, 설계/통합설계/research_notes/그림 검출 모델 검토). Three
# Apache-2.0 models, weights in safetensors only (no remote code), downloaded once into the Hugging Face cache at fixed revisions:
#   v3     PaddlePaddle/PP-DocLayoutV3_safetensors        trained with slides, textbooks and CAD drawings among its data
#   heron  docling-project/docling-layout-heron           DocLayNet family (no slides), the comparison baseline
#   plusl  PaddlePaddle/PP-DocLayout_plus-L_safetensors   the older Paddle model, a reserve
# detect(page, name) renders a PDF page, runs the model on CPU and returns every region with its label, score and rectangle in the
# page's own (shown) coordinates; FIGURE_LABELS says which labels are pictures for this project.
import time
import numpy as np
import pymupdf

MODELS = {
    'v3': ('PaddlePaddle/PP-DocLayoutV3_safetensors', 'e4f489dc536556fc1be02b973ba06756e0d4a2ac'),
    'heron': ('docling-project/docling-layout-heron', '8f39ad3c0b4c58e9c2d2c84a38465abf757272d8'),
    'plusl': ('PaddlePaddle/PP-DocLayout_plus-L_safetensors', '325ea4e609e2db73665d41eb633413791be7d965'),
}
FIGURE_LABELS = {'v3': {'image', 'chart'}, 'heron': {'picture'}, 'plusl': {'image', 'chart'}}
_cache = {}
import threading
_lock = threading.Lock()                                                         # one inference at a time (the service serves pages in threads)


def load(name):
    with _lock:
        return _load(name)


def _load(name):
    if name not in _cache:
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        repo, rev = MODELS[name]
        proc = AutoImageProcessor.from_pretrained(repo, revision=rev, local_files_only=True)
        model = AutoModelForObjectDetection.from_pretrained(repo, revision=rev, local_files_only=True, use_safetensors=True).eval()
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
        _cache[name] = (proc, model)
    return _cache[name]


def render(page, long_side=1280):
    z = long_side / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False)
    from PIL import Image
    return Image.frombytes('RGB', (pix.width, pix.height), pix.samples), z


def detect(page, name='v3', threshold=0.3, image=None):
    """[{'label', 'score', 'rect': [x0, y0, x1, y1] in page points, 'figure': bool}], seconds"""
    import torch
    proc, model = load(name)
    im, z = image if image is not None else render(page)
    t = time.time()
    with _lock, torch.no_grad():
        inp = proc(images=im, return_tensors='pt'); out = model(**inp)
    res = proc.post_process_object_detection(out, threshold=threshold, target_sizes=[(im.height, im.width)])[0]
    sec = time.time() - t
    lab = model.config.id2label; figs = FIGURE_LABELS[name]; got = []
    for s, l, b in zip(res['scores'].tolist(), res['labels'].tolist(), res['boxes'].tolist()):
        L = lab.get(l, lab.get(str(l), str(l)))
        got.append({'label': L, 'score': round(s, 3), 'rect': [round(v / z, 1) for v in b], 'figure': L in figs})
    return got, sec


# ---------------------------------------------------------------- the service's figure boxes (2026-11-29)
# Chosen on the dev documents of 분야확장시험/검출비교 before the locked test documents were scored: PP-DocLayoutV3, figure labels at
# score >= 0.6, each box fitted to the PDF's own objects. Test documents: usable-box F1 0.849 against 0.650 for the rules it replaces.
SERVICE_MODEL, SERVICE_THRESHOLD = 'v3', 0.6


def _area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _iou(a, b):
    i = _inter(a, b); u = _area(a) + _area(b) - i
    return i / u if u > 0 else 0.0


def page_objects(page):
    """the PDF's drawings, images and short text pieces, in the page's shown coordinates"""
    rm = page.rotation_matrix; R = lambda r: pymupdf.Rect(r) * rm; objs = []
    for d in page.get_drawings():
        r = R(d['rect']); objs.append([r.x0, r.y0, r.x1, r.y1])
    for im in page.get_images():
        for r in page.get_image_rects(im[0]):
            r = R(r); objs.append([r.x0, r.y0, r.x1, r.y1])
    for bl in page.get_text('dict')['blocks']:
        for l in bl.get('lines', []):
            for s in l['spans']:
                if s['text'].strip() and len(s['text'].strip()) <= 24:
                    r = R(s['bbox']); objs.append([r.x0, r.y0, r.x1, r.y1])
    return objs


def snap(b, objs, page_area):
    """the detector's box fitted to what the PDF holds: objects that lie mostly within it (6 points of slack) define the box; a fit
    that would change the box a lot is not trusted and the detector's box is kept"""
    g = [b[0] - 6, b[1] - 6, b[2] + 6, b[3] + 6]
    held = [o for o in objs if (_area(o) == 0 and o[0] >= g[0] and o[2] <= g[2] and o[1] >= g[1] and o[3] <= g[3]) or (_area(o) > 0 and _inter(o, g) >= 0.6 * _area(o))]
    held = [o for o in held if _area(o) < 0.9 * page_area]
    if not held:
        return b
    u = [min(o[0] for o in held), min(o[1] for o in held), max(o[2] for o in held), max(o[3] for o in held)]
    return u if _iou(u, b) >= 0.6 else b


def figure_boxes(page, name=SERVICE_MODEL, threshold=SERVICE_THRESHOLD):
    """[{'rect', 'kind': 'detected', 'label', 'score'}] for the service; raises if the model cannot be loaded"""
    got, _ = detect(page, name, threshold=threshold)
    bs = sorted([g for g in got if g['figure']], key=lambda g: -_area(g['rect'])); keep = []
    for g in bs:
        if not any(_iou(g['rect'], k['rect']) > 0.7 for k in keep):            # the same region given as "image" and as "chart"
            keep.append(g)
    objs = page_objects(page); pa = page.rect.width * page.rect.height
    return [{'rect': [round(v, 1) for v in snap(g['rect'], objs, pa)], 'kind': 'detected', 'label': g['label'], 'score': g['score']} for g in keep]
