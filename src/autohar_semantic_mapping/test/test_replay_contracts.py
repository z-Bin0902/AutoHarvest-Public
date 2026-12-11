"""Source-clock admission and independent motion/stop assertions."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
from replay_acceptance import check_commands, classify
from replay_readiness import evaluate, REQUIRED


def test_source_requires_each_named_reader_matched_and_a_clean_receipt():
    readers = {k: sorted(set(names) | {'rosbag2_recorder'}) for k,names in REQUIRED.items()}
    matched = {k: len(names) for k,names in readers.items()}
    def reasons():
        return evaluate(readers, matched, ['semantic_navigation'], (0,0), True)
    assert not reasons()
    readers['imu'].remove('semantic_navigation')
    assert reasons()
    readers['imu'].append('semantic_navigation')
    matched['imu'] -= 1
    assert reasons()
    matched['imu'] += 1
    assert evaluate(readers, matched, [], (0,0), True)
    assert evaluate(readers, matched, ['semantic_navigation'], None, True)
    assert evaluate(readers, matched, ['semantic_navigation'], (1,0), True)
    readers['image'].remove('rosbag2_recorder')
    assert reasons()


def test_equal_frame_counts_do_not_make_observations_comparable(tmp_path):
    from collections import Counter
    from compare_replay_evidence import overlap
    a = Counter([(11, 20, 'fast'), (12,21,'fast')])
    b = Counter([(11, 20, 'fast'), (12,22,'fast')])
    assert overlap(a,b)==dict(left=2,right=2,matched=1,left_only=1,right_only=1)


def test_zero_motion_or_no_observations_cannot_certify_full_workflow():
    good = dict(mono_ns=1,gate='RUNNING',command=[.2,.2],input_ready=True,c8_ready=True,
                executable_plan=True, recording_ready=True)
    assert check_commands([good])['verified']
    for key in ['input_ready','c8_ready','executable_plan','recording_ready']:
        assert not check_commands([dict(good, **{key:False})])['verified']
    assert not check_commands([dict(good,gate='HOLD')])['verified']
    assert not check_commands([])['verified']
    assert not check_commands([dict(good,command=[float('nan'),0])])['verified']
    checks=dict(executable_paths_generated=False,nonzero_tracking_exercised=False,
                all_original_messages_sent=True,all_navigation_callbacks_completed=True)
    quiet=check_commands([dict(good,gate='HOLD',command=[0.,0.])])
    held=[dict(gate='HOLD')]
    assert classify('stationary',checks,quiet,[{}],held,0,True)['accepted']
    assert not classify('stationary',checks,quiet,[{}],[dict(gate='IDLE')],0,True)['accepted']
    assert not classify('stationary',checks,quiet,[{}],held,0,False)['accepted']
    assert not classify('motion',checks,quiet,[{}],held,0,True)['accepted']
    assert not classify('full',checks,quiet,[{}],held,0,True)['accepted']
