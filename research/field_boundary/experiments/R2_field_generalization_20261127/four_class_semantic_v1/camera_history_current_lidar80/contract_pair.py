"""Bind each optimizer run to the verified inputs, protocol and executable code."""
from study import BASE, CAMERA, HERE, P, ROOT, digest, logits_file, read


def signature(arm, seed):
    proof = read(HERE / "输入核验.json")
    for name, expected in proof["code"].items():
        assert digest(HERE / name) == expected, name
    camera = read(HERE / "camera_audit.json")["splits"]
    inputs = {}
    for role in ("train", "validation"):
        files = {}
        for field in ("rgb", "available"):
            path = CAMERA / f"{role}_{field}.npy"
            files[field] = digest(path)
            assert files[field] == camera[role]["files"][path.name]
        posterior = logits_file(seed, role)
        files["history_logits"] = digest(posterior)
        assert files["history_logits"] == read(posterior.with_suffix(".json"))["sha256"]
        files["rows"] = digest(CAMERA / f"{role}_frames.json")
        files["sem"] = digest(HERE / "targets" / f"{role}.npy")
        assert files["sem"] == read(HERE / "targets" / f"{role}.json")["sha256"]
        if arm == "B":
            for field, expected in read(HERE / "points" / f"{role}.json")["files"].items():
                files[field] = digest(HERE / "points" / f"{role}_{field}.npy")
                assert files[field] == expected
        inputs[role] = files
    base = [BASE / n for n in ("semantic_model.py","train_semantic.py","files.py")]
    base += [ROOT.parent / "code" / n for n in ("paper_model.py","prepare_cache.py")]
    return dict(arm=arm, seed=seed, inputs=inputs, protocol=digest(HERE / "protocol.json"),
                split=digest(ROOT / "split_lock.json"), base_training=digest(ROOT / "training_protocol.json"),
                preflight=digest(HERE / "输入核验.json"), base_code={p.name:digest(p) for p in base},
                code={n:digest(HERE / n) for n in ("study.py","contract_pair.py","fit.py","paired_model.py")})
