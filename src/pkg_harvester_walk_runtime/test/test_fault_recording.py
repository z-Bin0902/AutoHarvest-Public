"""Fault evidence must survive failures without delaying command/plan producers."""
from collections import deque
import json
import multiprocessing as mp
import os
import signal
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS
import numpy as np
import pytest
from pkg_harvester_walk_runtime import fault_recording as fr
from pkg_harvester_walk_runtime.contracts import DELTA


def wait_for(predicate, timeout=8.):
    until = time.monotonic()+timeout
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(.02)
    assert predicate(), 'timed out waiting for fault evidence'


def rows(keys):
    data = np.zeros(len(keys), dtype=DELTA)
    data['kx'] = keys
    data['active'] = 1
    data['layer'] = 1
    data['semantic'] = 2
    return data


def events(rec):
    return sorted(rec.directory.glob('event_*/event.json'))


def test_fault_is_durable_before_close_with_map_path_and_following_state(tmp_path):
    rec = fr.FaultRecorder(tmp_path)
    try:
        data = rows([1, 2])
        rec.observation(data, 123, 'map')
        data['semantic'] = 3  # producer retains ownership of input
        removed = rows([1]); removed['active'] = 0
        rec.observation(removed, 124, 'map')
        rec.plan(dict(id=7, plan=dict(path=np.array([[0., 0.], [1., 0.]]))))
        rec.state(dict(gate='RUNNING', reason='', error=''), dict(pose=[0., 0., 0.]))
        rec.state(dict(gate='FAULT', reason='planner_timeout', error='', plan_age_s=2.1), {})
        wait_for(lambda: bool(list(rec.directory.glob('event_*/observed_map.npz'))))
        event = json.loads(events(rec)[0].read_text())
        out = events(rec)[0].parent
        assert event['event']['status']['reason'] == 'planner_timeout'
        assert event['event']['status']['error'] == ''  # a safety stop need not throw
        assert len(event['before_states']) == 2
        assert json.loads((out/'last_plan.json').read_text())['result']['id'] == 7
        with np.load(out/'observed_map.npz', allow_pickle=False) as saved:
            assert saved['rows']['kx'].tolist() == [2]
            assert saved['rows']['semantic'].tolist() == [2]
            assert saved['source_stamp_ns'] == 124
        rec.state(dict(gate='FAULT', reason='planner_timeout', error='', command=[0.,0.]), {})
        wait_for(lambda: (out/'after_states.jsonl').exists())
        assert json.loads((out/'after_states.jsonl').read_text())['status']['command'] == [0.,0.]
        wait_for(lambda: len((rec.directory/'states.jsonl').read_text().splitlines()) == 3)
        assert not (rec.directory/'closed.json').exists()
    finally:
        rec.close()
    assert not rec.error


def test_fault_transition_dedup_recovery_and_bounded_observation_cache(tmp_path):
    rec = fr.FaultRecorder(tmp_path, map_limit=2)
    try:
        rec.observation(rows([1,2,3]), 1, 'map')
        for gate, reason in [('HOLD','waiting_for_localization_or_map')]*3 + [
                ('RUNNING',''), ('HOLD','waiting_for_localization_or_map'),
                ('FAULT','operator_stop'), ('FAULT','shutdown')]:
            rec.state(dict(gate=gate,reason=reason,error=''), {})
        wait_for(lambda: rec.health()['queued'] == 0)
        assert len(events(rec)) == 2
        assert all(json.loads(p.read_text())['observation_map']['incomplete'] for p in events(rec))
        wait_for(lambda: rec.health()['observation_map_incomplete'])
    finally:
        rec.close()


def test_full_exception_is_persisted_and_duplicates_are_bounded(tmp_path):
    rec = fr.FaultRecorder(tmp_path)
    detail = 'Traceback (most recent call last):\n  planner.py:123 in evaluate\nValueError: bad map'
    try:
        rec.exception('planner_worker', detail, dict(frame='map'))
        rec.exception('planner_worker', detail, dict(frame='map'))
        wait_for(lambda: rec.health()['queued'] == 0)
        assert len(events(rec)) == 1
        assert json.loads(events(rec)[0].read_text())['event']['traceback'] == detail
    finally:
        rec.close()


def _disk_full_writer(*args):
    def disk_full(*_args, **_kwargs):
        raise OSError(28, 'No space left on device')
    fr.atomic_npz = disk_full
    fr._writer_main(*args)


def test_disk_failure_leaves_header_and_visible_incomplete_health(tmp_path, monkeypatch):
    monkeypatch.setattr(fr, '_writer_main', _disk_full_writer)
    rec = fr.FaultRecorder(tmp_path)
    try:
        rec.observation(rows([1]), 1, 'map')
        rec.state(dict(gate='FAULT',reason='planner_timeout'), {})
        wait_for(lambda: bool(rec.health()['error']))
        assert json.loads(events(rec)[0].read_text())['event']['status']['reason'] == 'planner_timeout'
        assert 'No space left' in rec.health()['error']
        assert rec.health()['observation_map_incomplete']
    finally:
        rec.close()


def test_stalled_writer_is_bounded_and_reserved_fault_queue_survives(tmp_path):
    rec = fr.FaultRecorder(tmp_path, queue_limit=1)
    try:
        wait_for(lambda: (rec.directory/'run.json').exists())
        os.kill(rec.process.pid, signal.SIGSTOP)
        started = time.monotonic()
        for _ in range(20):
            rec.observation(rows([1]), 1, 'map')
        rec.state(dict(gate='FAULT',reason='planner_timeout'), {})
        assert time.monotonic()-started < .5, 'producer waited for writer'
        assert rec.health()['dropped_records'] > 0
        assert rec.health()['queued'] <= 2  # one ordinary + reserved fault
        assert 'queue_full' in rec.health()['error']
        os.kill(rec.process.pid, signal.SIGCONT)
        wait_for(lambda: bool(events(rec)))
        assert json.loads(events(rec)[0].read_text())['observation_map']['incomplete']
    finally:
        os.kill(rec.process.pid, signal.SIGCONT)
        rec.close()


def test_writer_death_and_packet_budget_are_visible(tmp_path):
    rec = fr.FaultRecorder(tmp_path, packet_limit=8192)
    try:
        rec.observation(rows(range(10000)), 1, 'map')
        assert rec.health()['dropped_records'] == 1
        assert rec.health()['queued_bytes'] == 0
        rec.process.kill(); rec.process.join(3)
        assert 'writer_exited' in rec.health()['error']
    finally:
        rec.close()


def test_producers_do_not_expand_numpy_arrays(tmp_path, monkeypatch):
    rec = fr.FaultRecorder(tmp_path)
    def forbidden(_):
        raise AssertionError('JSON/array expansion in control process')
    monkeypatch.setattr(fr, 'plain', forbidden)
    try:
        rec.plan(dict(id=5,plan=dict(path=np.zeros((50000,2)))))
        rec.observation(rows(range(50000)), 1, 'map')
        rec.state(dict(gate='RUNNING',reason=''),{})
        rec.close()
        assert not rec.error
    finally:
        rec.close()


def _record_until_killed(root, connection):
    rec = fr.FaultRecorder(root)
    rec.state(dict(gate='RUNNING',reason=''), {})
    rec.state(dict(gate='FAULT',reason='planner_timeout'), {})
    wait_for(lambda: bool(events(rec)))
    connection.send(str(rec.directory))
    connection.recv()  # parent kills us without close()


def test_abrupt_process_exit_retains_written_fault_and_timeline(tmp_path):
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_record_until_killed, args=(str(tmp_path),child))
    process.start()
    try:
        assert parent.poll(10.)
        directory = Path(parent.recv())
        process.kill()
        process.join(5.)
        assert not process.is_alive()
        event = json.loads(next(directory.glob('event_*/event.json')).read_text())
        assert event['event']['status']['reason'] == 'planner_timeout'
        lines = (directory/'states.jsonl').read_text().splitlines()
        assert [json.loads(line)['status']['gate'] for line in lines] == ['RUNNING','FAULT']
        if (directory/'closed.json').exists():
            assert 'parent_exited' in json.loads((directory/'closed.json').read_text())['error']
    finally:
        if process.is_alive():
            process.terminate(); process.join(5.)
        parent.close(); child.close()


def test_planner_snapshot_copies_before_background_write_and_queue_is_bounded(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = fr.atomic_npz
    def slow_disk(*args, **kwargs):
        entered.set()
        assert release.wait(8.)
        original(*args, **kwargs)
    monkeypatch.setattr(fr, 'atomic_npz', slow_disk)
    errors = []
    writer = fr.PlannerSnapshots(lambda *error: errors.append(error))
    classes = np.array([[2]], np.uint8)
    grid = NS(snapshot=lambda frame: dict(classes=classes,frame=frame),path_diagnostics=deque())
    plan = dict(path=np.array([[1.,2.]]))
    try:
        destinations = [tmp_path/str(i) for i in range(4)]
        for out in destinations: out.mkdir()
        writer.submit(destinations[0], grid, (3,plan), {}, 'map')
        assert entered.wait(5.)
        classes[:] = 3; plan['path'][:] = 9
        writer.submit(destinations[1], grid, None, {}, 'map')
        writer.submit(destinations[2], grid, None, {}, 'map')
        with pytest.raises(RuntimeError, match='queue_full'):
            writer.submit(destinations[3], grid, None, {}, 'map')
    finally:
        release.set(); writer.close()
    assert not errors
    with np.load(destinations[0]/'planner_map.npz',allow_pickle=False) as saved:
        assert saved['classes'].tolist() == [[2]]
    metadata = json.loads((destinations[0]/'planner_snapshot.json').read_text())
    assert metadata['plan']['path'] == [[1.,2.]]
    assert 'not an exact fault-time' in metadata['timing']


def test_spawned_planner_returns_full_failure_stack_and_actual_snapshot(tmp_path):
    from pkg_harvester_walk_runtime.core import assets
    from pkg_harvester_walk_runtime.planning_process import PlanningProcess
    config, vehicle = assets()
    planner = PlanningProcess(config, vehicle, 'first_corner')
    try:
        planner.send('reference', [0.])
        reply = planner.receive(8.)
        assert reply[0] == 'error'
        assert 'Traceback (most recent call last)' in reply[1]
        assert 'field_maps.py' in reply[1] and 'ValueError' in reply[1]
        planner.send('diagnostic', str(tmp_path), 'map')
        wait_for(lambda: (tmp_path/'planner_snapshot.json').exists())
        with np.load(tmp_path/'planner_map.npz',allow_pickle=False) as saved:
            assert str(saved['frame']) == 'map'
            assert saved['harvested'].ndim == 2
    finally:
        planner.close()


def test_planner_start_failure_preserves_child_stack():
    from pkg_harvester_walk_runtime.core import assets
    from pkg_harvester_walk_runtime.planning_process import PlanningProcess
    _, vehicle = assets()
    with pytest.raises(RuntimeError, match='Traceback'):
        PlanningProcess({}, vehicle, 'first_corner')


def test_rejection_diagnostics_preserve_path_decision_and_collision_location():
    from autohar_planning_core import planning_core as pc
    from pkg_harvester_walk_runtime.core import assets
    config, vehicle = assets()
    grid = pc.PlanningGrid((-20.,-20.,30.,20.))
    grid.cls[:] = pc.HARVESTED
    x = (np.arange(grid.shape[1])+grid.k0[0]+.5)*grid.cell
    grid.cls[:, (x>=12.) & (x<12.3)] = pc.BLOCKED
    grid.refresh()
    xy = np.column_stack((np.arange(0.,20.,.1),np.zeros(200)))
    segments = [pc.segment(xy, np.zeros(200), 1, False, .9, 'test')]
    geom = pc.Geometry(vehicle)
    before = pc.evaluate_path(grid,geom,segments,config)
    grid.path_diagnostics = deque(maxlen=64)
    after = pc.evaluate_path(grid,geom,segments,config)
    assert before == after
    assert not after['feasible'] and after['boundary_hit_s'] is not None
    evidence = grid.path_diagnostics[0]
    assert evidence['evaluation'] == after
    assert np.isfinite(evidence['boundary_pose']).all()


def test_actual_runtime_timeout_and_bad_map_write_evidence_without_vehicle(tmp_path, monkeypatch):
    import rclpy
    from sensor_msgs.msg import PointCloud2
    from pkg_harvester_walk_runtime.contracts import delta_message
    from pkg_harvester_walk_runtime.ros_runtime import WalkingRuntime
    # No executor or vehicle bridge is launched; reject every request to enable motion.
    calls = []
    def enable(_node, enabled):
        assert not enabled
        calls.append(enabled)
    monkeypatch.setattr(WalkingRuntime, 'call_enable', enable)
    rclpy.init(args=['--ros-args','-p','simulated_inputs:=true',
                    '-p','diagnostics_root:='+str(tmp_path)])
    node = None
    try:
        node = WalkingRuntime()
        node.done.set(); node.worker.join(3.)
        assert not node.worker.is_alive()
        node.receive_map(delta_message(rows([1,2]),node.get_clock().now().to_msg(),'map'))
        assert not node.error
        node.result = dict(id=42,plan=dict(stop=True,path=[]),ready=False,
            state='WAIT_INPUTS',local_stamp=0,corridor_stamp=0,started=time.monotonic()-11.)  # > plan_fault_s
        node.diagnostics.plan(node.result)
        node.gate.state = 'RUNNING'
        node.execute()  # real timeout branch, not a preassigned FAULT state
        assert node.gate.reason == 'planner_timeout' and node.output == (0.,0.)
        node.publish_status()
        wait_for(lambda: bool(list(node.diagnostics.directory.glob('event_*/planner_snapshot.json'))))
        first = json.loads(events(node.diagnostics)[0].read_text())
        assert first['event']['status']['reason'] == 'planner_timeout'
        assert first['event']['status']['plan_age_s'] > node.plan_timeout
        assert first['event']['status']['plan_id'] == 42
        assert first['event']['status']['command'] == [0.,0.]
        bad_map = PointCloud2()  # fresh timestamp reaches the malformed-layout check
        bad_map.header.stamp = node.get_clock().now().to_msg()
        bad_map.header.frame_id = 'map'
        node.receive_map(bad_map)
        node.publish_status()
        wait_for(lambda: node.diagnostics.health()['queued'] == 0)
        failures = [json.loads(p.read_text()) for p in events(node.diagnostics)]
        detail = next(e for e in failures if e['kind'] == 'exception')['event']['traceback']
        assert 'Traceback' in detail and 'contracts.py' in detail and 'semantic delta layout mismatch' in detail
        assert calls and not any(calls)
    finally:
        if node is not None:
            node.close(); node.destroy_node()
        rclpy.try_shutdown()


def test_invalid_log_payload_never_throws_into_control(tmp_path):
    rec = fr.FaultRecorder(tmp_path)
    try:
        rec.plan(dict(unpicklable=lambda:None))
        assert 'serialization_failed' in rec.health()['error']
        assert rec.health()['dropped_records']==1
    finally:
        rec.close()
    closed=json.loads((rec.directory/'closed.json').read_text())
    assert closed['dropped_records']==1 and closed['observation_map_incomplete']
