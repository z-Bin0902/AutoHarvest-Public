"""configure_board_can0: leaves a ready CAN0 untouched, otherwise sets classic CAN at 250000 bit/s (fake ip/sudo)."""
import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/configure_board_can0.sh'


def link(up=True, bitrate=250000, state='ERROR-ACTIVE', modes=(), restart_ms=0):
    return [{'ifname': 'can0', 'flags': ['NOARP', 'ECHO'] + (['UP', 'LOWER_UP'] if up else []), 'mtu': 16,
             'linkinfo': {'info_kind': 'can', 'info_data': {'state': state, 'ctrlmode': list(modes),
                                                            'restart_ms': restart_ms, 'bittiming': {'bitrate': bitrate}}}}]


def run(tmp_path, before, after=None, *args):
    """Fake sysfs, `ip` (JSON before any `set`, `after` once set) and `sudo`; returns (code, calls)."""
    sysfs = tmp_path / 'can0'
    (tmp_path / 'platform/c310000.mttcan').mkdir(parents=True)
    (tmp_path / 'drivers/mttcan').mkdir(parents=True)
    sysfs.mkdir()
    (sysfs / 'device').symlink_to(tmp_path / 'platform/c310000.mttcan')
    (tmp_path / 'platform/c310000.mttcan/driver').symlink_to(tmp_path / 'drivers/mttcan')
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    (tmp_path / 'before.json').write_text(json.dumps(before))
    (tmp_path / 'after.json').write_text(json.dumps(after if after is not None else before))
    calls = tmp_path / 'calls'
    (bin_ / 'ip').write_text(
        '#!/usr/bin/env bash\necho "ip $*" >> %s\n'
        'if [[ "$*" == *" set "* || "$*" == "link set"* ]]; then touch %s/configured; exit 0; fi\n'
        'if [[ -e %s/configured ]]; then cat %s/after.json; else cat %s/before.json; fi\n'
        % (calls, tmp_path, tmp_path, tmp_path, tmp_path))
    (bin_ / 'sudo').write_text('#!/usr/bin/env bash\n[[ "$1" == -n ]] && shift\necho "sudo $*" >> %s\nexec "$@"\n' % calls)
    for f in ('ip', 'sudo'):
        (bin_ / f).chmod(0o755)
    env = dict(os.environ, PATH='%s:%s' % (bin_, os.environ['PATH']), AUTOHAR_CAN0_SYSFS=str(sysfs),
               AUTOHAR_CAN0_PROC=str(tmp_path / 'proc_can'))
    code = subprocess.run(['bash', str(SCRIPT), *args], env=env, capture_output=True, text=True).returncode
    return code, (calls.read_text().splitlines() if calls.exists() else [])


def test_ready_interface_is_left_unchanged(tmp_path):
    code, calls = run(tmp_path, link())
    assert code == 0 and not any('set' in c for c in calls)


def test_down_interface_is_configured_at_250k_classic(tmp_path):
    code, calls = run(tmp_path, link(up=False, bitrate=0, state='STOPPED'), link())
    sets = [c for c in calls if c.startswith('sudo')]
    assert code == 0 and len(sets) == 3
    assert 'bitrate 250000 fd off loopback off listen-only off' in sets[1]


def test_check_only_reports_a_wrong_bitrate_without_configuring(tmp_path):
    code, calls = run(tmp_path, link(bitrate=500000), None, '--check')
    assert code == 1 and not any('set' in c for c in calls)


def test_diagnostics_enable_detailed_errors_without_auto_restarting_controls(tmp_path):
    code, calls = run(tmp_path, link(), link(modes=['berr-reporting']), '--diagnostics')
    sets = [c for c in calls if c.startswith('sudo')]
    assert code == 0
    assert 'berr-reporting on restart-ms 0' in sets[1]


def test_diagnostics_does_not_interrupt_existing_receiver(tmp_path):
    proc = tmp_path / 'proc_can'
    proc.mkdir()
    (proc / 'rcvlist_all').write_text('can0 000 000 0 0 0 raw\n')
    code, calls = run(tmp_path, link(), link(modes=['berr-reporting']), '--diagnostics')
    assert code != 0 and not any('link set' in c for c in calls)


def test_diagnostics_check_only_does_not_reconfigure(tmp_path):
    code, calls = run(tmp_path, link(), None, '--diagnostics', '--check')
    assert code == 1 and not any('link set' in c for c in calls)


def test_normal_reconfiguration_does_not_reset_an_active_controller(tmp_path):
    proc = tmp_path / 'proc_can'
    proc.mkdir()
    (proc / 'rcvlist_err').write_text('can0 1fffffff 1fffffff 0 0 0 raw\n')
    code, calls = run(tmp_path, link(state='BUS-OFF'), link())
    assert code != 0 and not any('link set' in c for c in calls)


def test_any_interface_receiver_also_prevents_reset(tmp_path):
    proc = tmp_path / 'proc_can'
    proc.mkdir()
    (proc / 'rcvlist_all').write_text('any 000 000 0 0 0 raw\n')
    code, calls = run(tmp_path, link(bitrate=500000), link())
    assert code != 0 and not any('link set' in c for c in calls)


def test_automatic_restart_is_not_accepted(tmp_path):
    code, calls = run(tmp_path, link(restart_ms=100), None, '--check')
    assert code == 1 and not any('link set' in c for c in calls)


def test_unexpected_modes_are_rejected(tmp_path):
    for mode in ('loopback', 'listen-only', 'fd', 'one-shot', 'presume-ack'):
        case = tmp_path / mode
        case.mkdir()
        code, calls = run(case, link(modes=[mode]), None, '--check')
        assert code == 1 and not any('link set' in c for c in calls)


def test_unknown_state_is_not_ready(tmp_path):
    code, calls = run(tmp_path, link(state='UNKNOWN'), None, '--check')
    assert code == 1 and not any('link set' in c for c in calls)
