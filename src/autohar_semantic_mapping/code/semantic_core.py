"""Persistent four-class semantics; pure CPU core shared by replay/live adapters.

The per-frame voxel/pixel aggregation follows the original fusion.py algorithm.
Geometry, projection, motion compensation and network preprocessing are upstream.
Only valid observations mutate semantic state. Query time never erases semantics.
"""
from collections import OrderedDict
import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

UNKNOWN = 65535
UNKNOWN_FLAG, UNCERTAIN, CONFLICT, PENDING = 1, 2, 4, 8
AGED, RECENT_EMPTY = 16, 32
SCHEMA = "autohar.persistent_semantics.v2"
CHECKPOINT_REVISION = 3


@dataclass(frozen=True)
class FusionConfig:
    voxel_m: float = 0.25
    confidence_min: float = 0.5
    margin_min: float = 0.10
    window_s: float = 15.0
    half_life_s: float = 5.0
    max_frames_per_voxel: int = 8
    switch_frames: int = 3
    conflict_minority_weight: float = 0.25
    age_notice_s: float = 30.0
    max_pair_delta_s: float = 0.06
    packet_dedup_capacity: int = 256

    def __post_init__(self):
        if not (self.voxel_m > 0 and self.window_s > 0 and self.half_life_s > 0):
            raise ValueError("Non-positive metric/time configuration")
        if not (0 < self.confidence_min <= 1 and 0 <= self.margin_min <= 1):
            raise ValueError("Invalid probability thresholds")
        if not (1 <= self.switch_frames <= self.max_frames_per_voxel):
            raise ValueError("Switch evidence must fit the bounded window")
        if self.packet_dedup_capacity < 1:
            raise ValueError("Empty packet deduplication buffer")


@dataclass
class Observation:
    packet_id: str
    timestamp_ns: int
    session: str
    model_id: str
    frame_id: str
    origin: tuple
    pose_chain: int
    xyz: np.ndarray
    probability: np.ndarray
    pixels: np.ndarray
    valid: np.ndarray
    point_index: np.ndarray
    point_time_ns: np.ndarray
    source: dict
    coordinate_space: str = "world_enu"
    compensation: str = "already_world_no_further_deskew"
    pose_valid: bool = True
    rejection_reason: str = "missing_pose_support"


def aggregate_frame(xyz, probability, pixels, voxel_m):
    """One probability vector per voxel per image, not one vote per return.

    Same voxel+pixel duplicates are removed, as in the original implementation.
    representative contains indices into the input points for source tracing.
    """
    keys = np.floor(np.asarray(xyz) / voxel_m).astype(np.int64)
    _, unique = np.unique(np.column_stack([keys, pixels]), axis=0, return_index=True)
    k, first, inverse = np.unique(keys[unique], axis=0, return_index=True, return_inverse=True)
    count = np.bincount(inverse)
    mean = np.column_stack([np.bincount(inverse, weights=probability[unique, c]) / count
                            for c in range(4)])
    return k, mean, count, unique[first]


class PersistentSemanticMap:
    def __init__(self, config, *, model_id, frame_id, origin, session):
        self.config = config
        self.binding = dict(model_id=model_id, frame_id=frame_id,
                            origin=list(origin), session=session)
        if not model_id or not frame_id or len(origin) != 3 or not np.isfinite(origin).all():
            raise ValueError("A model hash binding, metric frame and geographic origin are required")
        self.records = {}
        self.last_timestamp_ns = -1
        self.support_epoch = 0
        self.packet_ids = OrderedDict()
        self.stats = dict(input_packets=0, accepted_packets=0, duplicate_packets=0,
                          duplicate_image_voxels=0, rejected_packets=0,
                          accepted_voxel_observations=0, class_switches=0,
                          window_resets=0, geometry_clear_notifications=0)
        self.reasons = {}

    def _reject(self, reason):
        self.stats['rejected_packets'] += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        return dict(accepted=False, reason=reason, updates=[], changes=[])

    def _validate(self, obs):
        if dict(model_id=obs.model_id, frame_id=obs.frame_id,
                origin=list(obs.origin), session=obs.session) != self.binding:
            raise ValueError("Model/session/world-frame binding mismatch")
        if obs.coordinate_space != 'world_enu' or obs.compensation != 'already_world_no_further_deskew':
            raise ValueError("Only explicitly world-transformed points are accepted; no second compensation")
        if not isinstance(obs.timestamp_ns, (int, np.integer)) or obs.timestamp_ns < 0:
            raise ValueError("Timestamp must be integer nanoseconds")
        if int(obs.source['camera_stamp_ns']) != obs.timestamp_ns:
            raise ValueError("Semantic evidence time must be its source camera time")
        n = len(obs.xyz)
        for value, shape in [(obs.xyz, (n, 3)), (obs.probability, (n, 4)),
                             (obs.pixels, (n, 2)), (obs.valid, (n,)),
                             (obs.point_index, (n,)), (obs.point_time_ns, (n,))]:
            if np.asarray(value).shape != shape:
                raise ValueError("Observation array shape mismatch")
        if np.asarray(obs.valid).dtype != np.bool_:
            raise ValueError("Explicit boolean visibility/ROI mask required")
        for value in [obs.pixels, obs.point_index, obs.point_time_ns]:
            if not np.issubdtype(np.asarray(value).dtype, np.integer):
                raise ValueError("Source indices/timestamps must be integers")
        ids = np.flatnonzero(obs.valid)
        p = np.asarray(obs.probability)[ids]
        if (not np.isfinite(obs.xyz[ids]).all() or not np.isfinite(p).all()
                or np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=2e-6)):
            raise ValueError("Valid points require finite XYZ and normalized four-class probabilities")
        if np.any(obs.pixels[ids] < 0):
            raise ValueError("Negative visible pixel")
        return ids

    def _strong(self, p):
        # Four classes: avoid allocating a NumPy temporary inside every voxel loop.
        q = sorted(p)
        return bool(q[-1] >= self.config.confidence_min and q[-1] - q[-2] >= self.config.margin_min)

    def _fuse(self, observations, timestamp_ns):
        weights = [2 ** (-(timestamp_ns-o['timestamp_ns']) / 1e9 / self.config.half_life_s)
                   for o in observations]
        total = sum(weights)
        return np.asarray([sum(o['probability'][c]*w for o,w in zip(observations,weights))/total
                           for c in range(4)])

    def _commit(self, r, probability, observations, timestamp_ns):
        r['semantic'] = int(np.argmax(probability))
        r['probability'] = probability.tolist()
        r['confidence'] = float(max(probability))
        r['last_valid_ns'] = int(timestamp_ns)
        r['stable_source'] = dict(observations[-1]['source'])
        r['stable_evidence'] = [o['source']['observation_id'] for o in observations]

    def observe(self, obs):
        # Contract errors are exceptions; expected missing support is an audited skip.
        ids = self._validate(obs)
        self.stats['input_packets'] += 1
        if obs.packet_id in self.packet_ids:
            self.stats['duplicate_packets'] += 1
            return dict(accepted=False, reason='duplicate_packet', updates=[], changes=[])
        if obs.timestamp_ns < self.last_timestamp_ns:
            return self._reject('out_of_order')
        # Missing observations still advance stream time. Do not accept late packets
        # behind a previously audited support gap or occlusion event.
        self.last_timestamp_ns = int(obs.timestamp_ns)
        if not obs.pose_valid:
            self.support_epoch += 1
            return self._reject(obs.rejection_reason)
        if abs(obs.timestamp_ns-int(obs.source['lidar_stamp_ns'])) / 1e9 > self.config.max_pair_delta_s:
            self.support_epoch += 1
            return self._reject('camera_pair_exceeds_limit')
        if not len(ids):
            return self._reject('no_valid_visible_points')
        keys, probabilities, counts, representative = aggregate_frame(
            obs.xyz[ids], obs.probability[ids], obs.pixels[ids], self.config.voxel_m)
        self.last_timestamp_ns = int(obs.timestamp_ns)
        self.packet_ids[obs.packet_id] = None
        while len(self.packet_ids) > self.config.packet_dedup_capacity:
            self.packet_ids.popitem(last=False)
        self.stats['accepted_packets'] += 1
        updates, changes = [], []
        for key, prob, count, rep in zip(map(tuple, keys), probabilities, counts, representative):
            point = int(ids[rep])
            source = dict(obs.source, packet_id=obs.packet_id,
                          observation_id=f"{obs.session}/{obs.timestamp_ns}",
                          point_index=int(obs.point_index[point]), point_time_ns=int(obs.point_time_ns[point]),
                          u=int(obs.pixels[point, 0]), v=int(obs.pixels[point, 1]),
                          pose_chain=int(obs.pose_chain), unique_pixels=int(count))
            r = self.records.get(key)
            if r is not None and r['last_ns'] == obs.timestamp_ns:
                self.stats['duplicate_image_voxels'] += 1
                continue
            if r is None:
                r = dict(semantic=UNKNOWN, probability=[0.]*4, confidence=0.,
                         first_ns=int(obs.timestamp_ns), last_ns=-1, last_valid_ns=-1,
                         total=0, recent=[], pending=[], pending_class=UNKNOWN,
                         pose_chain=int(obs.pose_chain), flags=UNKNOWN_FLAG,
                         support_epoch=self.support_epoch,
                         stable_source={}, stable_evidence=[], first_source=source,
                         switches=0, resets=0)
                self.records[key] = r
            if r['last_ns'] >= 0 and ((obs.timestamp_ns-r['last_ns']) / 1e9 > self.config.window_s
                                     or r['pose_chain'] != obs.pose_chain
                                     or r['support_epoch'] != self.support_epoch):
                r['recent'], r['pending'], r['pending_class'] = [], [], UNKNOWN
                r['resets'] += 1
                self.stats['window_resets'] += 1
            r['pose_chain'] = int(obs.pose_chain)
            r['support_epoch'] = self.support_epoch
            r['last_ns'] = int(obs.timestamp_ns)
            r['total'] += 1
            r['latest_probability'] = prob.tolist()
            r['latest_source'] = source
            r['latest_candidate'] = int(prob.argmax())
            evidence = dict(timestamp_ns=int(obs.timestamp_ns), probability=prob.tolist(), source=source,
                            strong=self._strong(prob), class_id=int(prob.argmax()))
            r['recent'] = [o for o in r['recent'] if (obs.timestamp_ns-o['timestamp_ns']) / 1e9 <= self.config.window_s]
            r['recent'].append(evidence)
            r['recent'] = r['recent'][-self.config.max_frames_per_voxel:]
            fused = self._fuse(r['recent'], obs.timestamp_ns)
            r['fused_probability'] = fused.tolist()
            votes = np.zeros(4)
            for old in r['recent']:
                if old['strong']:
                    votes[old['class_id']] += 2 ** (-(obs.timestamp_ns-old['timestamp_ns']) / 1e9 / self.config.half_life_s)
            r['conflict_score'] = float(1-votes.max()/votes.sum()) if votes.sum() else 0.
            r['flags'] = 0
            if not self._strong(prob):
                r['flags'] = UNCERTAIN
                r['pending'], r['pending_class'] = [], UNKNOWN
            elif r['semantic'] == UNKNOWN:
                if self._strong(fused):
                    self._commit(r, fused, r['recent'], obs.timestamp_ns)
                else:
                    r['flags'] = UNCERTAIN
            elif int(prob.argmax()) != r['semantic']:
                candidate = int(prob.argmax())
                if r['pending_class'] != candidate:
                    r['pending'] = []
                r['pending_class'] = candidate
                r['pending'] = [o for o in r['pending'] if (obs.timestamp_ns-o['timestamp_ns']) / 1e9 <= self.config.window_s]
                r['pending'].append(evidence)
                r['pending'] = r['pending'][-self.config.switch_frames:]
                r['flags'] = CONFLICT | PENDING
                if len(r['pending']) >= self.config.switch_frames:
                    proposal = self._fuse(r['pending'], obs.timestamp_ns)
                    previous = r['semantic']
                    # Consecutive distinct source images have the same candidate.
                    self._commit(r, proposal, r['pending'], obs.timestamp_ns)
                    r['recent'] = list(r['pending'])
                    r['fused_probability'] = proposal.tolist()
                    r['conflict_score'] = 0.
                    r['pending'], r['pending_class'], r['flags'] = [], UNKNOWN, 0
                    r['switches'] += 1
                    self.stats['class_switches'] += 1
                    changes.append(dict(voxel_key=list(map(int, key)), old_class=previous,
                                        new_class=r['semantic'], timestamp_ns=int(obs.timestamp_ns),
                                        evidence=r['stable_evidence'], source=source))
            else:
                r['pending'], r['pending_class'] = [], UNKNOWN
                if self._strong(fused) and int(fused.argmax()) == r['semantic']:
                    self._commit(r, fused, r['recent'], obs.timestamp_ns)
                else:
                    r['flags'] = CONFLICT
                if r['conflict_score'] >= self.config.conflict_minority_weight:
                    r['flags'] |= CONFLICT
            if r['semantic'] == UNKNOWN:
                r['flags'] |= UNKNOWN_FLAG
            self.stats['accepted_voxel_observations'] += 1
            updates.append(dict(voxel_key=list(map(int, key)), probability=prob.tolist(),
                                source=source, semantic=r['semantic'], flags=r['flags']))
        return dict(accepted=True, reason=None, updates=updates, changes=changes)

    def note_geometry_clear(self, keys):
        """Geometry free-space evidence is not a semantic class or harvest event."""
        self.stats['geometry_clear_notifications'] += len(set(map(tuple, keys)))

    def state(self, key, timestamp_ns):
        r = self.records.get(tuple(key))
        if r is None:
            return dict(semantic=UNKNOWN, probability=[0.]*4, confidence=0., flags=UNKNOWN_FLAG,
                        observation_count=0, first_ns=-1, last_ns=-1, last_valid_ns=-1,
                        latest_candidate=UNKNOWN, latest_probability=[0.]*4,
                        fused_probability=[0.]*4, age_s=-1., recent_count=0, pending_count=0,
                        switches=0, resets=0, latest_source={}, stable_source={}, stable_evidence=[],
                        conflict_score=0., harvest_confirmed=False)
        if timestamp_ns < r['last_ns']:
            raise ValueError("Cannot expose future evidence in a past snapshot")
        age = (timestamp_ns-r['last_ns']) / 1e9
        recent_count = sum((timestamp_ns-o['timestamp_ns']) / 1e9 <= self.config.window_s for o in r['recent'])
        flags = r['flags'] | (AGED if age > self.config.age_notice_s else 0) | (RECENT_EMPTY if not recent_count else 0)
        return copy.deepcopy(dict(semantic=r['semantic'], probability=r['probability'], confidence=r['confidence'],
                    flags=flags, observation_count=r['total'], first_ns=r['first_ns'], last_ns=r['last_ns'],
                    last_valid_ns=r['last_valid_ns'], latest_candidate=r['latest_candidate'],
                    latest_probability=r['latest_probability'], fused_probability=r['fused_probability'],
                    age_s=age, recent_count=recent_count, pending_count=len(r['pending']),
                    switches=r['switches'], resets=r['resets'], latest_source=r['latest_source'],
                    stable_source=r['stable_source'], stable_evidence=r['stable_evidence'],
                    conflict_score=r['conflict_score'], harvest_confirmed=False))

    def save(self, path):
        value = dict(schema=SCHEMA, config=asdict(self.config), binding=self.binding,
                     checkpoint_revision=CHECKPOINT_REVISION, support_epoch=self.support_epoch,
                     last_timestamp_ns=self.last_timestamp_ns, packet_ids=list(self.packet_ids),
                     stats=self.stats, reasons=self.reasons,
                     records=[[list(map(int, k)), v] for k, v in sorted(self.records.items())])
        path = Path(path)
        temporary = path.with_suffix('.writing')
        temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
        temporary.replace(path)

    @classmethod
    def load(cls, path, *, config, binding):
        value = json.loads(Path(path).read_text())
        if (value['schema'] != SCHEMA or value['config'] != asdict(config) or value['binding'] != binding
                or value.get('checkpoint_revision') != CHECKPOINT_REVISION):
            raise ValueError("Checkpoint schema/config/model/world binding mismatch")
        result = cls(config, **binding)
        result.records = {tuple(k): v for k, v in value['records']}
        result.last_timestamp_ns = value['last_timestamp_ns']
        result.support_epoch = value['support_epoch']
        result.packet_ids = OrderedDict((k, None) for k in value['packet_ids'])
        result.stats, result.reasons = value['stats'], value['reasons']
        return result
