"""Publish a portable LabelMe job on the Jetson desktop and verify the delivery."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent / "训练标注人工复核" / "复核包"
PILOT = HERE.parent / "vehicle_surface_probe" / "area_subtypes80"
NAME = "AutoHar_训练集重标_1335-1361"
def read(path):
    return json.loads(path.read_bytes())

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    desktop = Path(subprocess.check_output(["xdg-user-dir","DESKTOP"], text=True).strip())
    assert desktop.is_dir() and desktop.is_absolute()
    delivered, archive = desktop / NAME, desktop / (NAME + ".zip")
    rows = [r for r in read(REVIEW / "标注清单.json")["frames"] if r["number"] >= 1335]
    assert [r["number"] for r in rows] == list(range(1335,1362))
    if delivered.exists() or archive.exists():
        known = read(HERE / "重标包签收.json")
        assert delivered.is_dir() and sha(archive) == known["zip_sha256"]
        print("已交付，保留桌面上已有的标注工作", flush=True)
        return
    with tempfile.TemporaryDirectory(dir=desktop, prefix=".autohar-relabel-") as tmp:
        root = Path(tmp) / NAME
        work = root / "01_待重新标注"
        refs = root / "02_旧标注参考"
        work.mkdir(parents=True)
        for sub in ["历史多边形","四类掩膜","标注叠图","子类掩膜","子类叠图"]:
            (refs/sub).mkdir(parents=True)
        info = []
        for r in rows:
            stem, group, sid = r["stem"], r["group"], r["id"]
            png = work/(stem+".png")
            shutil.copyfile(REVIEW/"原图"/group/png.name, png)
            assert sha(png) == r["originalSha"]
            with Image.open(png) as im:
                im.verify()
            with Image.open(png) as im:
                assert im.size == (1624,1240)
            old = read(PILOT/"labelme"/"new"/(sid+".json"))
            assert (old["imageWidth"],old["imageHeight"]) == (1624,1240)
            old.update(imageData=None,imagePath=os.path.relpath(png,refs/"历史多边形"))
            write(refs/"历史多边形"/(stem+".json"),old)
            blank = dict(version=old["version"],flags={},shapes=[],imagePath=png.name,
                         imageData=None,imageHeight=1240,imageWidth=1624)
            write(work/(stem+".json"),blank)
            for folder, ext in [("四类掩膜",".png"),("标注叠图",".jpg")]+(
                    [("子类掩膜",".png"),("子类叠图",".jpg")] if r["fine"] else []):
                shutil.copyfile(REVIEW/folder/group/(stem+ext), refs/folder/(stem+ext))
            info.append(dict(number=r["number"],id=sid,session=r["session"],camera_stamp_ns=r["stamp"],
                             image="01_待重新标注/"+png.name,sha256=r["originalSha"],old_shapes=len(old["shapes"])))
        (root/"类别.txt").write_text("weishouge\ndaolu\nyishouge\nwufatongguoquyu\n",encoding="utf-8")
        (root/"开始重标.txt").write_text(
            "AutoHar 田间语义分割 | 第 1335 至 1361 张，共 27 张\n\n"
            "在 LabelMe 中打开 01_待重新标注 文件夹，从相机原图开始画多边形。每张 PNG 旁的同名 JSON 已建好，保存覆盖这份空标注即可。\n"
            "四个父类依次为 weishouge（未收割作物）、daolu（道路）、yishouge（已收区）、wufatongguoquyu（不可通行区）。\n"
            "能确定的区域尽量标全。看不清、被遮挡或存在争议的位置留空，训练时作为 255 忽略。相邻图按同一物理区域核对，处理好道路与割茬的交界。\n"
            "已有子类工程名为 blocked_person（人员）、blocked_external_vehicle（外部车辆或农机）、blocked_ditch_bank（沟渠或陡坎），均归入不可通行区。明确要标子类时直接使用子类名，同一位置只画一次。\n"
            "02_旧标注参考 保留旧轮廓供查错。完成后提交 01_待重新标注 中的 27 个 JSON；原图编号及尺寸保持一致。\n",encoding="utf-8")
        write(root/"交接清单.json",info)
        zpath=Path(tmp)/(NAME+".zip")
        with zipfile.ZipFile(zpath,"w",compression=zipfile.ZIP_STORED) as z:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    z.write(p,p.relative_to(root.parent))
        with zipfile.ZipFile(zpath) as z:
            assert z.testzip() is None
            for r in info:
                p=Path(r["image"])
                assert hashlib.sha256(z.read(NAME+"/"+p.as_posix())).hexdigest()==r["sha256"]
                assert json.loads(z.read(NAME+"/"+p.with_suffix(".json").as_posix()))["shapes"]==[]
        mirror=HERE/(NAME+".zip")
        shutil.copyfile(zpath,mirror.with_suffix(".zip.part"))
        mirror.with_suffix(".zip.part").replace(mirror)
        assert sha(mirror)==sha(zpath)
        root.rename(delivered)
        zpath.rename(archive)
    for r in info:
        png=delivered/r["image"]
        assert sha(png)==r["sha256"]
        for ref in [png.with_suffix(".json"),delivered/"02_旧标注参考"/"历史多边形"/png.with_suffix(".json").name]:
            assert (ref.parent/read(ref)["imagePath"]).resolve()==png.resolve()
    write(HERE/"重标包签收.json",dict(desktop=str(delivered),desktop_zip=str(archive),
          zip_sha256=sha(archive),bytes=archive.stat().st_size,origin_verified=len(info),old_and_blank_paths_verified=len(info),
          crc_verified=True,first=info[0]["id"],last=info[-1]["id"]))
    print(delivered, archive.stat().st_size, flush=True)

if __name__=="__main__":
    main()
