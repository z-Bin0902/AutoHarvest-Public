"""Bounded asynchronous flight recorder. No ROS, planner or actuator decisions."""
from collections import deque
from datetime import datetime, timezone
import json
import math
import multiprocessing as mp
import pickle
import signal
import os
from pathlib import Path
import queue
import threading
import time
from uuid import uuid4
import numpy as np


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.writing')
    with temporary.open('w') as stream:
        json.dump(plain(data), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix('.writing.npz')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


class PlannerSnapshots:
    """Copy in the planner, write on a bounded background queue, never wait for disk."""
    def __init__(self, report_error):
        self.report_error = report_error
        self.queue = queue.Queue(maxsize=2)
        self.closed = False
        self.thread = threading.Thread(target=self._run, name='planner-snapshots', daemon=True)
        self.thread.start()

    def submit(self, directory, grid, last, context, frame):
        if self.queue.full():
            raise RuntimeError('planner_snapshot_queue_full; snapshot unavailable')
        state = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in grid.snapshot(frame or '').items()}
        metadata = plain(dict(captured_unix_ns=time.time_ns(), captured_mono_ns=time.monotonic_ns(),
            timing='after current planner request; not an exact fault-time snapshot',
            plan_id=last[0] if last else None, plan=last[1] if last else None,
            request=context, rejected_candidates=list(getattr(grid, 'path_diagnostics', ())),
            rejection_scope='last 64 evaluate_path rejections in latest tick; search pruning is not enumerated',
            map_file='planner_map.npz'))
        self.queue.put_nowait((Path(directory), state, metadata))

    def _run(self):
        while not self.closed or not self.queue.empty():
            try:
                out, state, metadata = self.queue.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                atomic_npz(out/'planner_map.npz', **state)
                atomic_json(out/'planner_snapshot.json', metadata)
            except Exception:
                import traceback
                detail = traceback.format_exc()
                self.report_error(str(out), detail)
                try:
                    atomic_json(out/'planner_snapshot_unavailable.json', dict(traceback=detail))
                except Exception:
                    print(detail, flush=True)
            finally:
                self.queue.task_done()

    def close(self, timeout=5.):
        self.closed = True
        self.thread.join(timeout)


class FaultRecorder:
    """Bounded binary handoff to a spawned writer; no map cache/JSON in control.

    Ordinary states are batched (fsync at most one second apart); fault headers are
    durable before snapshots. Arrays stay binary until the writer needs a snapshot.
    Overload/death/disk failures are visible; neither disk nor queue space is waited
    for by a producer. A reserved queue retains fault transitions during overflow.
    """
    def __init__(self, root, configuration=None, queue_limit=64, map_limit=100000,
                 byte_limit=32*2**20, packet_limit=8*2**20):
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
        self.directory = Path(root)/tag
        self.directory.mkdir(parents=True, exist_ok=False)
        self.ctx = mp.get_context('spawn')
        self.queue = self.ctx.Queue(maxsize=queue_limit)
        self.urgent = self.ctx.Queue(maxsize=16)
        self.replies = self.ctx.Queue(maxsize=32)
        self.pending = self.ctx.Value('i', 0)
        self.losses = self.ctx.Value('i', 0)
        self.used = self.ctx.RawValue('q', 0)  # guarded by pending's lock
        self.stop = self.ctx.Event()
        self.byte_limit, self.packet_limit = byte_limit, packet_limit
        self.error = ''
        self.dropped = 0
        self.map_incomplete = False
        self.last_event = ''
        self.writer_health = {}
        self.request_planner = None
        self.closed = False
        self.previous_fault = None
        self.bridge_stop = threading.Event()
        self.process = self.ctx.Process(target=_writer_main, name='walking-diagnostics',
            args=(str(self.directory), configuration, self.queue, self.urgent, self.replies,
                  self.stop, self.pending, self.used, self.losses, map_limit,
                  dict(queue_limit=queue_limit, byte_limit=byte_limit, packet_limit=packet_limit)), daemon=True)
        self.process.start()
        # Only small health messages and snapshot requests cross this thread.
        self.thread = threading.Thread(target=self._bridge, name='diagnostic-health', daemon=True)
        self.thread.start()

    def health(self):
        if not self.closed and self.process.exitcode is not None:
            if 'diagnostic_writer_exited' not in self.error:
                self.error = (self.error+'; ' if self.error else '')+'diagnostic_writer_exited: '+str(self.process.exitcode)
            self.map_incomplete = True
        return dict(directory=str(self.directory), error=self.error or self.writer_health.get('error',''),
            dropped_records=self.dropped, observation_map_incomplete=self.map_incomplete or
            self.writer_health.get('observation_map_incomplete',False), last_event=self.last_event,
            queued=self.pending.value, queued_bytes=self.used.value, writer_pid=self.process.pid,
            writer_alive=self.process.is_alive())

    def _drop(self, reason):
        self.dropped += 1
        with self.losses.get_lock():
            self.losses.value += 1
        self.map_incomplete = True
        self.error = reason+'; evidence incomplete'

    def _put(self, kind, value, critical=False):
        if self.closed:
            return
        # Protocol 5 snapshots arrays in binary before the controller can mutate
        # maneuver.seg. This replaces recursive ndarray.tolist()/plain() calls.
        try:
            payload = pickle.dumps((kind, value, time.time_ns(), time.monotonic_ns()), protocol=5)
        except Exception as exc:
            self._drop('diagnostic_serialization_failed: '+type(exc).__name__)
            return
        size = len(payload)
        if size > self.packet_limit:
            self._drop('diagnostic_packet_too_large')
            return
        with self.pending.get_lock():
            budget_full = self.used.value+size > self.byte_limit
            if not budget_full:
                self.pending.value += 1
                self.used.value += size
        accepted = False
        if not budget_full:
            try:
                self.queue.put_nowait((payload, size))
                accepted = True
            except queue.Full:
                with self.pending.get_lock():
                    self.pending.value -= 1
                    self.used.value -= size
        if accepted:
            return
        self._drop('diagnostic_queue_full')
        if critical and size <= 64*1024:
            # Reserved, bounded fault-only channel; cache may lag and is marked
            # incomplete. It must never claim an exact fault-time map.
            with self.pending.get_lock():
                self.pending.value += 1
            try:
                self.urgent.put_nowait((payload, 0))
            except queue.Full:
                with self.pending.get_lock():
                    self.pending.value -= 1
                self.error = 'diagnostic_fault_queue_full; evidence incomplete'

    def state(self, status, context):
        key = (status.get('gate'),status.get('reason'),status.get('error'))
        fault = key[0] in ('FAULT','HOLD') and key[1] not in ('shutdown','operator_stop','manual_override')
        critical = fault and key != self.previous_fault
        self.previous_fault = key if fault else None
        self._put('state', dict(status=status, context=context), critical)

    def plan(self, result):
        self._put('plan', result)

    def observation(self, rows, stamp_ns, frame):
        if rows.nbytes > self.packet_limit-4096:
            self._drop('diagnostic_packet_too_large')
            return
        self._put('map', (rows, int(stamp_ns), frame))

    def exception(self, source, traceback_text, context=None):
        self._put('exception', dict(source=source, traceback=traceback_text, context=context), True)

    def planner_unavailable(self, directory, detail):
        self._put('planner_unavailable', (str(directory), detail), True)

    def _bridge(self):
        while not self.bridge_stop.is_set():
            try:
                kind, data = self.replies.get(timeout=.05)
            except queue.Empty:
                continue
            if kind == 'health':
                self.writer_health = data
                if data.get('error'):
                    self.error = data['error']
                self.last_event = data.get('last_event','')
            elif kind == 'snapshot' and self.request_planner is not None:
                try:
                    self.request_planner(Path(data))
                except Exception:
                    import traceback
                    self.planner_unavailable(data, traceback.format_exc())

    def close(self, timeout=5.):
        if self.closed:
            return
        self.closed = True
        self.stop.set()
        self.process.join(timeout)
        if self.process.is_alive():
            self.error = 'diagnostic_writer_close_timeout; pending records may be incomplete'
            self.map_incomplete = True
            self.process.terminate()
            self.process.join(1.)
        self.bridge_stop.set()
        self.thread.join(.5)
        # Never hang interpreter shutdown on an IPC feeder whose consumer died.
        for channel in (self.queue,self.urgent,self.replies):
            channel.cancel_join_thread()
            channel.close()


def _writer_main(directory, configuration, channel, urgent, replies, stop, pending, used, losses, map_limit, limits):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.nice(5)
    writer = _RecorderWriter()
    writer.directory = Path(directory)
    writer.queue, writer.urgent, writer.replies = channel, urgent, replies
    writer.stop, writer.pending, writer.used = stop, pending, used
    writer.map_limit = map_limit
    writer.losses = losses
    writer.error, writer.last_event = '', ''
    writer.dropped, writer.map_incomplete = 0, False
    writer.last_report = 0.
    try:
        atomic_json(writer.directory/'run.json', dict(schema='autohar.fault_record.v2',
            start_unix_ns=time.time_ns(), writer_pid=os.getpid(), configuration=configuration,
            history_states=150, map_cell_limit=map_limit, **limits,
            note='Separate process; bounded observation cache, not regularized planner map.'))
        writer._run()
    except Exception:
        import traceback
        writer.error = traceback.format_exc()
        writer.report(force=True)


class _RecorderWriter:
    def health(self):
        return dict(error=self.error or ('diagnostic_records_dropped; evidence incomplete' if self.losses.value else ''),
                    dropped_records=self.losses.value,
                    observation_map_incomplete=self.map_incomplete or bool(self.losses.value),
                    last_event=self.last_event, queued=self.pending.value, queued_bytes=self.used.value)

    def report(self, force=False):
        if force or time.monotonic()-self.last_report >= .1:
            try:
                self.replies.put_nowait(('health',self.health()))
            except queue.Full:
                pass
            self.last_report = time.monotonic()

    def _run(self):
        self.history = deque(maxlen=150)
        self.cells = None
        self.map_dtype = None
        self.map_stamp = 0
        self.map_frame = ''
        self.latest_plan = None
        self.previous_fault = None
        self.exception_keys = deque(maxlen=64)
        self.followups = []
        last_sync = time.monotonic()
        try:
            with (self.directory/'states.jsonl').open('a') as timeline:
                while not self.stop.is_set() or self.pending.value:
                    try:
                        try:
                            packet = self.urgent.get_nowait()
                        except queue.Empty:
                            packet = self.queue.get(timeout=.1)
                        payload, reserved = packet
                        kind, value, unix_ns, mono_ns = pickle.loads(payload)
                        if reserved == 0:
                            self.map_incomplete = True
                    except queue.Empty:
                        self.report()
                        parent = mp.parent_process()
                        if parent is not None and not parent.is_alive():
                            self.error = 'diagnostic_parent_exited; timeline ended unexpectedly'
                            self.map_incomplete = True
                            break
                        if time.monotonic()-last_sync >= 1.:
                            timeline.flush(); os.fsync(timeline.fileno()); last_sync=time.monotonic()
                        continue
                    try:
                        envelope = plain(dict(unix_ns=unix_ns, mono_ns=mono_ns, **value)) if kind in ('state','exception') else None
                        if kind == 'map':
                            data, self.map_stamp, self.map_frame = value
                            self.map_dtype = data.dtype
                            data = data[data['layer'] == 1]
                            if self.cells is not None:
                                data = np.concatenate((self.cells, data))
                            # Last update wins (including deletions). NumPy sorts the packed
                            # keys in native code; no per-cell Python objects or control GIL.
                            keys = np.empty(len(data), dtype=[('x','<i4'),('y','<i4'),('z','<i4')])
                            for dst, src in [('x','kx'),('y','ky'),('z','kz')]:
                                keys[dst] = data[src]
                            _, reverse = np.unique(keys[::-1], return_index=True)
                            keep = np.sort(len(data)-1-reverse)
                            self.cells = data[keep]
                            self.cells = self.cells[self.cells['active'] != 0]
                            if len(self.cells) > self.map_limit:
                                self.cells = self.cells[-self.map_limit:]
                                self.map_incomplete = True
                        elif kind == 'planner_unavailable':
                            directory, detail = value
                            self.error = 'planner_snapshot_unavailable: '+detail
                            atomic_json(Path(directory)/'planner_snapshot_unavailable.json', dict(traceback=detail))
                        elif kind == 'plan':
                            self.latest_plan = dict(unix_ns=unix_ns, mono_ns=mono_ns, result=value)
                        elif kind == 'state':
                            timeline.write(json.dumps(envelope, ensure_ascii=False, allow_nan=False)+'\n')
                            self.history.append(envelope)
                            for out, until in list(self.followups):
                                if mono_ns <= until:
                                    with (out/'after_states.jsonl').open('a') as stream:
                                        stream.write(json.dumps(envelope, ensure_ascii=False)+'\n')
                                        stream.flush()
                                else:
                                    self.followups.remove((out,until))
                            state = value['status']
                            key = (state.get('gate'),state.get('reason'),state.get('error'))
                            fault = key[0] in ('FAULT','HOLD') and key[1] not in ('shutdown','operator_stop','manual_override')
                            if fault and key != self.previous_fault:
                                timeline.flush(); os.fsync(timeline.fileno())
                                self._event('state_transition', envelope)
                            self.previous_fault = key if fault else None
                        elif kind == 'exception':
                            key = (value['source'],value['traceback'])
                            if key not in self.exception_keys:
                                self.exception_keys.append(key)
                                self._event('exception', envelope)
                        if time.monotonic()-last_sync >= 1.:
                            timeline.flush(); os.fsync(timeline.fileno()); last_sync=time.monotonic()
                    except Exception:
                        import traceback
                        self.error = traceback.format_exc()
                        self.map_incomplete = True
                    finally:
                        with self.pending.get_lock():
                            self.pending.value -= 1
                            self.used.value -= reserved
                        self.report()
                timeline.flush(); os.fsync(timeline.fileno())
            self.report(force=True)
            atomic_json(self.directory/'closed.json', dict(unix_ns=time.time_ns(), **self.health()))
        except Exception:
            import traceback
            self.error = traceback.format_exc()
        finally:
            self.report(force=True)

    def _event(self, kind, event):
        out = self.directory/('event_'+str(event['unix_ns'])+'_'+uuid4().hex[:6])
        out.mkdir()
        self.last_event = str(out)
        header = dict(schema='autohar.fault_record.v1', kind=kind, event=event,
            persisted_unix_ns=time.time_ns(), before_states=list(self.history),
            following_states='after_states.jsonl (up to 5 seconds; may end earlier on shutdown)',
            timeline='../states.jsonl', observation_map=dict(stamp_ns=self.map_stamp,frame=self.map_frame,
                cells=0 if self.cells is None else len(self.cells),incomplete=self.map_incomplete or bool(self.losses.value),
                source='accepted input deltas, ground layer only; bounded cache, not planner regularization'),
            writer=self.health(), planner_snapshot='pending or unavailable; see planner_snapshot.json')
        atomic_json(out/'event.json', header)  # durable evidence before potentially large files
        atomic_json(out/'last_plan.json', self.latest_plan)
        if self.map_dtype is not None:
            atomic_npz(out/'observed_map.npz', rows=self.cells,
                       source_stamp_ns=np.array(self.map_stamp), frame=np.array(self.map_frame))
        self.followups.append((out,event['mono_ns']+5_000_000_000))
        try:
            self.replies.put_nowait(('snapshot', str(out)))
        except queue.Full:
            atomic_json(out/'planner_snapshot_unavailable.json',
                        dict(error='diagnostic_reply_queue_full; snapshot unavailable'))
