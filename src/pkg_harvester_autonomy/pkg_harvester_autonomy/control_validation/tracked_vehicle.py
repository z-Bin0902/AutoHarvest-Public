"""Tracked planning model from the single measured vehicle source, separate from the wheeled controller.

All ground footprints come from pkg_harvester_description/config/tracked_measured.json (track gauge
1.68 m, 2026-10-30 measurement sheet). The reference C is the midpoint of the two track contact
rectangles on the ground, x forward, y left. Differential speeds are an ideal geometric approximation;
track/soil slip, actuator dynamics and the effective gauge are not identified. Heights are provisional
(only used for the visual/collision boxes of the URDF).
"""
from dataclasses import dataclass, asdict, field
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def measured_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory('pkg_harvester_description'))/'config/tracked_measured.json'
        if path.is_file():
            return path
    except Exception:
        pass
    return Path(__file__).resolve().parents[3]/'pkg_harvester_description/config/tracked_measured.json'


def _load(path=None):
    return json.loads(Path(path or measured_path()).read_text())


def _rect(bounds):
    return tuple(float(v) for v in bounds)


@dataclass(frozen=True)
class TrackedVehicle:
    body: tuple = None
    header: tuple = None
    left_track: tuple = None
    right_track: tuple = None
    track_gauge: float = None
    track_width: float = None
    contact_length: float = None
    min_turning_radius: float = None
    cutting_width: float = None
    cutting_x: float = None
    cutting_y: float = None
    measurement_sha256: str = ''
    # Provisional heights (visual/collision boxes only).
    track_height: float = .6
    body_bottom: float = .65
    body_height: float = 1.8
    header_bottom: float = .1
    header_height: float = .25
    header_lift: float = .5
    source: dict = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        m = self.source or _load()
        b, pl = m['bounds_C_m'], m['planning']
        defaults = dict(body=_rect(b['body']), header=_rect(b['header']), left_track=_rect(b['left_track']),
                        right_track=_rect(b['right_track']), track_gauge=float(pl['geometric_track_gauge_m']),
                        track_width=float(m['measured_values_m']['left_track_width']),
                        contact_length=float(m['measured_values_m']['left_contact_length']),
                        min_turning_radius=float(min(pl['minimum_left_radius_m'], pl['minimum_right_radius_m'])),
                        cutting_width=float(m['effective_cutting_width_m']),
                        cutting_x=float(m['positions_C_m']['cutter'][0]), cutting_y=float(m['positions_C_m']['cutter'][1]),
                        measurement_sha256=str(m.get('input_sha256', '')))
        for key, value in defaults.items():
            if getattr(self, key) in (None, ''):
                object.__setattr__(self, key, value)
        scalars = [self.track_gauge, self.track_width, self.contact_length, self.min_turning_radius, self.cutting_width,
                   self.track_height, self.body_height, self.header_height, self.header_lift]
        if not all(math.isfinite(v) and v > 0 for v in scalars):
            raise ValueError('Dimensions must be positive and finite')
        for name, (x0, x1, y0, y1) in self.rectangles().items():
            if not (x0 < x1 and y0 < y1):
                raise ValueError(name + ' rectangle must have min < max')
        if self.track_gauge <= self.track_width:
            raise ValueError('Track contact rectangles overlap')
        left_y, right_y = sum(self.left_track[2:])/2, sum(self.right_track[2:])/2
        if abs(left_y-right_y-self.track_gauge) > 1e-6:
            raise ValueError('Track rectangles disagree with the measured gauge')
        if self.header[1] <= self.body[1]:
            raise ValueError('Header must reach in front of the body')

    @classmethod
    def measured(cls, path=None):
        return cls(source=_load(path))

    @property
    def total_length(self):
        return max(r[1] for r in self.rectangles().values())-min(r[0] for r in self.rectangles().values())

    @property
    def front_extent(self):
        return max(r[1] for r in self.rectangles().values())

    @property
    def rear_extent(self):
        return -min(r[0] for r in self.rectangles().values())

    @property
    def body_width(self):
        return self.body[3]-self.body[2]

    @property
    def header_width(self):
        return self.header[3]-self.header[2]

    @property
    def track_outer_width(self):
        return self.left_track[3]-self.right_track[2]

    def rectangles(self):
        """Ground projections (xmin, xmax, ymin, ymax) in C, metres."""
        return {'body': self.body, 'left_track': self.left_track, 'right_track': self.right_track, 'header': self.header}

    def track_speeds(self, linear, angular):
        """Left/right linear belt speed, m/s; reject pivots and R < Rmin."""
        if not math.isfinite(linear) or not math.isfinite(angular):
            raise ValueError('Command must be finite')
        if abs(angular) > abs(linear)/self.min_turning_radius+1e-10:
            raise ValueError('Command violates the minimum turning radius')
        return (linear-angular*self.track_gauge/2, linear+angular*self.track_gauge/2)

    def twist(self, left, right):
        return ((left+right)/2, (right-left)/self.track_gauge)

    def metadata(self):
        parameters = {k: v for k, v in asdict(self).items() if k != 'source'}
        parameters = {k: list(v) if isinstance(v, tuple) else v for k, v in parameters.items()}
        return dict(parameters=parameters, source='pkg_harvester_description/config/tracked_measured.json',
            reference='track_contact_center', axes='x forward, y left, z up',
            total_length_m=self.total_length, body_width_m=self.body_width, header_width_m=self.header_width,
            track_outer_width_m=self.track_outer_width,
            working_width_assumption='Measured effective cutting width %.2f m (cutter C x %.2f, y %+.2f)' % (
                self.cutting_width, self.cutting_x, self.cutting_y),
            provisional_parameters=['track_height', 'body_bottom', 'body_height', 'header_bottom', 'header_height', 'header_lift'],
            lift_model='Vertical translation; constant XY envelope in all lift positions',
            motion_model='ideal differential tracked kinematics with bounded curvature; no pivot turn',
            limitations=['Heights are provisional; ground footprints are the measured sheet values.',
                'Effective gauge, soil slip, inertia and actuator response are not calibrated.',
                'URDF is for geometry/visualisation; ros2_control is overlaid by pkg_harvester_c8_control.'])

    def urdf(self):
        """Primitive URDF: dimensions and collisions share the measured source."""
        root = ET.Element('robot', name='autohar_tracked_measured')
        root.append(ET.Comment('MEASURED GROUND FOOTPRINT (tracked_measured.json); heights provisional; no inertia/drive plugin'))
        for name, color in [('body_blue', '.25 .48 .72 1'), ('track_dark', '.15 .18 .2 1'), ('header_gold', '.95 .7 .18 1')]:
            ET.SubElement(ET.SubElement(root, 'material', name=name), 'color', rgba=color)
        ET.SubElement(root, 'link', name='base_footprint')
        ET.SubElement(root, 'link', name='base_link')
        joint = ET.SubElement(root, 'joint', name='base_joint', type='fixed')
        ET.SubElement(joint, 'parent', link='base_footprint')
        ET.SubElement(joint, 'child', link='base_link')
        for name, (xmin, xmax, ymin, ymax) in self.rectangles().items():
            height = self.header_height if name == 'header' else self.track_height if 'track' in name else self.body_height
            bottom = self.header_bottom if name == 'header' else 0. if 'track' in name else self.body_bottom
            link = ET.SubElement(root, 'link', name=name)
            color = 'header_gold' if name == 'header' else 'track_dark' if 'track' in name else 'body_blue'
            for tag in ['visual', 'collision']:
                item = ET.SubElement(link, tag)
                ET.SubElement(ET.SubElement(item, 'geometry'), 'box', size=f'{xmax-xmin:.12g} {ymax-ymin:.12g} {height:.12g}')
                if tag == 'visual':
                    ET.SubElement(item, 'material', name=color)
            joint = ET.SubElement(root, 'joint', name=name+'_mount' if name != 'header' else 'header_lift_joint',
                                  type='fixed' if name != 'header' else 'prismatic')
            ET.SubElement(joint, 'parent', link='base_link')
            ET.SubElement(joint, 'child', link=name)
            ET.SubElement(joint, 'origin', xyz=f'{(xmin+xmax)/2:.12g} {(ymin+ymax)/2:.12g} {bottom+height/2:.12g}')
            if name == 'header':
                ET.SubElement(joint, 'axis', xyz='0 0 1')
                ET.SubElement(joint, 'limit', lower='0', upper=str(self.header_lift), effort='1', velocity='0.1')
        ET.indent(root)
        return ET.tostring(root, encoding='unicode', xml_declaration=True)


def write_description(description_root):
    """Regenerate harvester_tracked.urdf and tracked_dimensions.json from the measured source."""
    root = Path(description_root)
    vehicle = TrackedVehicle.measured(root/'config/tracked_measured.json')
    (root/'urdf/harvester_tracked.urdf').write_text(vehicle.urdf())
    (root/'config/tracked_dimensions.json').write_text(json.dumps(vehicle.metadata(), indent=2, ensure_ascii=False)+'\n')
    return vehicle


if __name__ == '__main__':
    import sys
    write_description(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]/'pkg_harvester_description')
