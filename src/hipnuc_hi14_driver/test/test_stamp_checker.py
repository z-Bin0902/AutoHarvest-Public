from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from hipnuc_hi14_driver.check_imu_stamp import (  # noqa: E402
    checker_contract_ok,
    classify_stamp_delta,
    is_future_stamp_violation,
)


def test_checker_cannot_claim_lidar_imu_sync():
    source = (
        PACKAGE_ROOT / 'hipnuc_hi14_driver' /
        'check_imu_stamp.py').read_text(encoding='utf-8')
    assert '同步结论: NOT_EVALUATED' in source
    assert '不能证明' in source
    assert '正向到达延迟/抖动: OBSERVATION_ONLY' in source
    assert '未来时戳硬门' in source
    assert '源时戳/可见交付时间轴' in source


def test_checker_classifies_source_timeline_without_arrival_thresholds():
    assert classify_stamp_delta(2_000_000, 2000.0, 500.0) == (
        'nominal', 2000.0, 0)
    assert classify_stamp_delta(1_000_000, 2000.0, 500.0) == (
        'short', 1000.0, 0)
    assert classify_stamp_delta(4_000_000, 2000.0, 500.0) == (
        'gap', 4000.0, 1)
    assert classify_stamp_delta(0, 2000.0, 500.0)[0] == 'nonmonotonic'


def test_checker_rejects_observed_future_stamp_false_positive():
    assert not is_future_stamp_violation(-49.999, 50.0)
    assert is_future_stamp_violation(-2581.449, 50.0)
    assert checker_contract_ok(0, 0, 0, 0)
    assert not checker_contract_ok(0, 0, 0, 1)
