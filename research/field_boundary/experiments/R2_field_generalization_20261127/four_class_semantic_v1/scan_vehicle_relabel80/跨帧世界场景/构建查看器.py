"""从核验通过的四个世界场景生成可以直接离线打开的跨帧点云查看器。"""
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile


def build(root):
    proof=json.loads((root/"跨帧场景核验.json").read_bytes())
    frame_bytes=(root/"逐帧索引.json").read_bytes()
    assert hashlib.sha256(frame_bytes).hexdigest()==proof["frame_index_sha256"]
    rows=json.loads(frame_bytes)["frames"]
    blob=(root/"预览采样.bin").read_bytes()
    assert len(blob)==6*proof["preview_points"] and hashlib.sha256(blob).hexdigest()==proof["preview_sha256"]
    keys=("frame_id","sample_id","stamp_ns","site","area","session","counts","lo","hi","scale","preview_start","preview_counts")
    frames=[{k:r[k] for k in keys} for r in rows if r["world"]]
    assert len(frames)==proof["total"]["world_frames"]
    data=dict(frames=frames,sites=proof["sites"],siteLabels=proof["site_labels"],areaLabels=proof["area_labels"],
              sourceLabels=proof["sources"],total=proof["total"],files=proof["files"],stride=proof["preview_stride"])
    html=(Path(__file__).resolve().parent/"场景查看器.html.in").read_text()
    for tag in ("__SCENE_METADATA__","__SCENE_BINARY__"):
        assert html.count(tag)==1
    embedded=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    html=html.replace("__SCENE_METADATA__",embedded).replace("__SCENE_BINARY__",base64.b64encode(blob).decode("ascii"))
    target=root/"跨帧世界点云.html"
    with tempfile.NamedTemporaryFile(dir=root,mode="w",encoding="utf8",delete=False) as out:
        staged=Path(out.name)
        out.write(html)
    try:
        staged.chmod(0o644)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


if __name__=="__main__":
    build(Path(sys.argv[1]))

