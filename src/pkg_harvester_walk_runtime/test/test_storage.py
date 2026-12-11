"""Output admission must never create a directory on a missing/wrong disk."""
from pathlib import Path
import os
import pytest
from pkg_harvester_walk_runtime import storage


def test_internal_output_is_refused_before_mkdir():
    destination=Path('/home/router/Data')/('autohar_forbidden_output_'+str(os.getpid()))
    with pytest.raises(RuntimeError,match='recording2'):
        storage.output_path(destination)
    assert not destination.exists()


def test_wrong_or_unmounted_disk_is_refused_before_mkdir(tmp_path,monkeypatch):
    monkeypatch.setattr(storage.subprocess,'check_output',lambda *a,**k:'wrong-uuid')
    destination=tmp_path/'must_not_exist'
    with pytest.raises(RuntimeError,match='recording2'):
        storage.output_path(destination)
    assert not destination.exists()


def test_symlink_to_internal_disk_is_refused(tmp_path):
    destination=tmp_path/'escape'
    destination.symlink_to('/home/router/Data',target_is_directory=True)
    with pytest.raises(RuntimeError,match='recording2'):
        storage.output_path(destination/'must_not_exist')


def test_no_free_space_is_refused_before_mkdir(tmp_path,monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(storage.shutil,'disk_usage',lambda p:SimpleNamespace(free=0))
    with pytest.raises(RuntimeError,match='GiB free'):
        storage.output_path(tmp_path/'full')


def test_runtime_paths_and_environment_stay_on_same_external_disk(tmp_path,monkeypatch):
    monkeypatch.setenv('AUTOHAR_DATA_ROOT',str(tmp_path))
    for key in ('ROS_LOG_DIR','AUTOHAR_NATIVE_CACHE','CUDA_CACHE_PATH','XDG_CACHE_HOME','TMPDIR'):
        monkeypatch.delenv(key,raising=False)
    env=storage.configure_environment()
    assert Path(env['ROS_LOG_DIR'])==tmp_path/'ros_logs'
    for key,value in env.items():
        if key!='PYTHONDONTWRITEBYTECODE':
            assert Path(value).stat().st_dev==tmp_path.stat().st_dev
    assert storage.output_path(kind='field_jobs')==tmp_path/'field_jobs'
