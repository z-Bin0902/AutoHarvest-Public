"""Check both original best.pt files and archive source hashes before scoring."""
from legacy_paths import HERE, FUSION, EXTRA, PAPER, sha, read, rows, save, checkpoint


def make_seal():
    result = {"retraining": False, "weights_selected_on": "October validation common points",
              "new_split_used_for_selection": False, "models": {}, "manifests": {}, "code": {}}
    for role in ("validation", "test"):
        records = rows(role)
        result["manifests"][role] = {"count": len(records), "sha256": sha(PAPER / (role + ".jsonl"))}
    for variant in ("single", "temporal"):
        path = checkpoint(variant)
        report = read(path.parent / "report.json")
        digest = sha(path)
        assert report["status"] == "COMPLETE" and digest == report["best_checkpoint_sha256"]
        result["models"][variant] = {"path_from_archive": str(path.relative_to(FUSION)),
                                      "bytes": path.stat().st_size, "sha256": digest,
                                      "epoch": report["best_epoch"]}
    for directory, sources in [(FUSION, ["fusion_models.py"]), (EXTRA, ["point_models.py", "image_models.py"])]:
        manifest = read(directory / "code_manifest.json")
        for name in sources:
            value = sha(directory / name)
            assert value == manifest[name]
            result["code"][name] = value
    return result


if __name__ == "__main__":
    save(HERE / "权重锁定.json", make_seal())
