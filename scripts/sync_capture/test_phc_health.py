from io import StringIO
from types import SimpleNamespace

import phc_health


def _args(window_seconds=None, now_monotonic_ns=None):
    return SimpleNamespace(
        window_seconds=window_seconds,
        now_monotonic_ns=now_monotonic_ns,
        min_samples=20,
        warn_p95_ns=500_000,
        warn_max_ns=1_000_000,
        fail_p95_ns=1_000_000,
        fail_max_ns=5_000_000,
        consecutive_limit_ns=2_000_000,
        fail_consecutive_count=3,
    )


def _lines(offsets, state='2'):
    return [
        f'phc2sys[{index}.0]: eth0 phc offset {value} '
        f's{state} freq 0 delay 1\n'
        for index, value in enumerate(offsets, start=1)
    ]


def _duplicated_journal_lines(offsets, state='2', start=1):
    lines = []
    for index, value in enumerate(offsets, start=start):
        payload = (
            f'eth0 phc offset {value} s{state} freq 0 delay 1\n')
        lines.append(f'phc2sys[{index}.0]: {payload}')
        lines.append(f'[{index}.0] {payload}')
    return lines


def test_green_window():
    report = phc_health.classify(_lines([100_000] * 40), _args())
    assert report['status'] == 'GREEN'
    assert report['samples'] == 40
    assert report['p95_abs_ns'] == 100_000
    assert report['servo_states'] == 's2:40'


def test_measured_shape_is_degraded_but_accepted():
    offsets = [100_000] * 94 + [600_000] * 5 + [1_100_000]
    report = phc_health.classify(_lines(offsets), _args())
    assert report['status'] == 'DEGRADED'
    assert report['p95_abs_ns'] == 600_000
    assert report['max_abs_ns'] == 1_100_000
    assert report['reasons'] == []


def test_p95_over_hard_limit_fails():
    offsets = [100_000] * 90 + [1_100_000] * 10
    report = phc_health.classify(_lines(offsets), _args())
    assert report['status'] == 'FAIL'
    assert any('p95' in reason for reason in report['reasons'])


def test_single_sample_over_absolute_hard_limit_fails():
    offsets = [100_000] * 39 + [5_100_000]
    report = phc_health.classify(_lines(offsets), _args())
    assert report['status'] == 'FAIL'
    assert any('maximum' in reason for reason in report['reasons'])


def test_three_consecutive_large_samples_fail():
    offsets = [100_000] * 37 + [2_500_000] * 3 + [100_000] * 60
    report = phc_health.classify(_lines(offsets), _args())
    assert report['status'] == 'FAIL'
    assert report['p95_abs_ns'] == 100_000
    assert report['max_consecutive_over_limit'] == 3


def test_isolated_large_samples_do_not_trip_consecutive_rule():
    offsets = ([100_000] * 20 + [2_500_000]) * 4
    report = phc_health.classify(_lines(offsets), _args())
    assert report['status'] == 'DEGRADED'
    assert report['max_consecutive_over_limit'] == 1


def test_duplicate_journal_representations_count_once():
    report = phc_health.classify(
        _duplicated_journal_lines([100_000] * 40), _args())
    assert report['status'] == 'GREEN'
    assert report['samples'] == 40
    assert report['duplicate_samples'] == 40
    assert report['servo_states'] == 's2:40'


def test_duplicate_records_do_not_inflate_consecutive_run():
    offsets = [100_000] * 37 + [2_500_000] * 2 + [100_000] * 61
    report = phc_health.classify(
        _duplicated_journal_lines(offsets), _args())
    assert report['status'] == 'DEGRADED'
    assert report['samples'] == 100
    assert report['duplicate_samples'] == 100
    assert report['p95_abs_ns'] == 100_000
    assert report['max_consecutive_over_limit'] == 2


def test_monotonic_window_removes_stale_boot_samples():
    lines = _duplicated_journal_lines(
        [53_993_968_908_068], state='0', start=1)
    lines += _duplicated_journal_lines(
        [53_993_968_908_068], state='1', start=2)
    lines += _duplicated_journal_lines([100_000] * 60, start=100)
    report = phc_health.classify(
        lines, _args(window_seconds=60, now_monotonic_ns=160_000_000_000))
    assert report['status'] == 'GREEN'
    assert report['samples'] == 60
    assert report['duplicate_samples'] == 62
    assert report['stale_samples'] == 2
    assert report['servo_states'] == 's2:60'
    assert report['max_abs_ns'] == 100_000


def test_monotonic_window_keeps_recent_non_s2_sample():
    lines = _duplicated_journal_lines([100_000] * 60, start=100)
    lines[-2] = lines[-2].replace(' s2 ', ' s1 ')
    lines[-1] = lines[-1].replace(' s2 ', ' s1 ')
    report = phc_health.classify(
        lines, _args(window_seconds=60, now_monotonic_ns=160_000_000_000))
    assert report['status'] == 'FAIL'
    assert report['stale_samples'] == 0
    assert report['servo_states'] == 's1:1,s2:59'


def test_monotonic_window_rejects_stopped_stream_as_stale():
    lines = _duplicated_journal_lines([100_000] * 60, start=100)
    report = phc_health.classify(
        lines, _args(window_seconds=60, now_monotonic_ns=300_000_000_000))
    assert report['status'] == 'FAIL'
    assert report['samples'] == 0
    assert report['stale_samples'] == 60
    assert any('below minimum' in reason for reason in report['reasons'])


def test_monotonic_window_rejects_future_sample():
    lines = _duplicated_journal_lines([100_000] * 20, start=100)
    lines += _duplicated_journal_lines([100_000], start=163)
    report = phc_health.classify(
        lines, _args(window_seconds=60, now_monotonic_ns=160_000_000_000))
    assert report['status'] == 'FAIL'
    assert report['samples'] == 20
    assert report['future_samples'] == 1
    assert any('future timestamp' in reason for reason in report['reasons'])


def test_monotonic_window_rejects_untimed_offset_sample():
    lines = _duplicated_journal_lines([100_000] * 20, start=100)
    lines.append('eth0 phc offset 100000 s2 freq 0 delay 1\n')
    report = phc_health.classify(
        lines, _args(window_seconds=60, now_monotonic_ns=120_000_000_000))
    assert report['status'] == 'FAIL'
    assert report['samples'] == 20
    assert report['untimed_samples'] == 1
    assert any('lack monotonic timestamp' in reason
               for reason in report['reasons'])


def test_stale_fatal_event_is_excluded_but_recent_event_fails():
    lines = _duplicated_journal_lines([100_000] * 20, start=100)
    stale_lines = lines + [
        'phc2sys[1.5]: clockcheck: clock jumped forward\n']
    report = phc_health.classify(
        stale_lines,
        _args(window_seconds=60, now_monotonic_ns=120_000_000_000))
    assert report['status'] == 'GREEN'
    assert report['fatal_events'] == 0
    assert report['stale_fatal_events'] == 1

    recent_lines = lines + [
        'phc2sys[119.5]: clockcheck: clock jumped forward\n']
    report = phc_health.classify(
        recent_lines,
        _args(window_seconds=60, now_monotonic_ns=120_000_000_000))
    assert report['status'] == 'FAIL'
    assert report['fatal_events'] == 1


def test_exact_hard_boundaries_remain_degraded_not_failed():
    offsets = [100_000] * 94 + [1_000_000] * 4 + [2_000_000, 5_000_000]
    report = phc_health.classify(_lines(offsets), _args())
    assert report['status'] == 'DEGRADED'
    assert report['p95_abs_ns'] == 1_000_000
    assert report['max_abs_ns'] == 5_000_000
    assert report['max_consecutive_over_limit'] == 1


def test_non_locked_servo_sample_fails():
    lines = _lines([100_000] * 20)
    lines[-1] = lines[-1].replace(' s2 ', ' s1 ')
    report = phc_health.classify(lines, _args())
    assert report['status'] == 'FAIL'
    assert report['servo_states'] == 's1:1,s2:19'


def test_reset_event_fails_even_when_offsets_are_small():
    lines = _lines([100_000] * 20)
    lines.append('phc2sys[2.0]: clockcheck: clock jumped forward\n')
    report = phc_health.classify(lines, _args())
    assert report['status'] == 'FAIL'
    assert report['fatal_events'] == 1


def test_missing_samples_and_servo_state_fail_closed():
    lines = ['phc2sys[1.0]: eth0 phc offset 20 freq 0 delay 1\n']
    report = phc_health.classify(lines, _args())
    assert report['status'] == 'FAIL'
    assert any('below minimum' in reason for reason in report['reasons'])
    assert any('lack servo state' in reason for reason in report['reasons'])


def test_cli_return_codes(monkeypatch, capsys):
    monkeypatch.setattr(
        phc_health.time, 'monotonic_ns', lambda: 20_000_000_000)
    argv = [
        '--window-seconds', '60',
        '--min-samples', '20',
        '--warn-p95-ns', '500000',
        '--warn-max-ns', '1000000',
        '--fail-p95-ns', '1000000',
        '--fail-max-ns', '5000000',
        '--consecutive-limit-ns', '2000000',
        '--fail-consecutive-count', '3',
    ]
    monkeypatch.setattr('sys.stdin', StringIO(''.join(
        _lines([600_000] * 20))))
    assert phc_health.main(argv) == 0
    assert 'status=DEGRADED' in capsys.readouterr().out

    monkeypatch.setattr('sys.stdin', StringIO(''))
    assert phc_health.main(argv) == 2
    assert 'status=FAIL' in capsys.readouterr().out
