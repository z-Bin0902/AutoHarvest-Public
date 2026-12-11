"""Opt-in narrow simulation model; never a calibration of the physical vehicle.

Keep the source CAD/xacro, header, wheel radii and longitudinal geometry intact.
All body visuals, collisions, lateral joint offsets and controller tracks use
one scale. The assumed cutting line is centred on the measured header shell;
neither its centre nor its working width has been independently calibrated.
"""
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

from .vehicle import Vehicle


ORIGINAL_BODY = (-2.43054151535, 2.46134988899,
                 -1.36295866966, 1.55807816982)
ORIGINAL_HEADER_Y = (-1.262249231338501, 1.7270008325576782)
BODY_LINKS = frozenset(('chassis_frame', 'cabin_body', 'tank_body',
                        'drive_wheel_fl', 'drive_wheel_fr',
                        'steer_knuckle_rl', 'steer_knuckle_rr',
                        'steer_wheel_rl', 'steer_wheel_rr'))


@dataclass(frozen=True)
class ScaledVehicle(Vehicle):
    body_y_scale: float = 1.0

    def body_rectangle(self):
        # Round outward to include CAD collision-box rounding. At +/-0.60 rad,
        # the rear wheels/knuckles remain inside this cabin-dominated envelope;
        # the generator's geometry audit checks this for the generated model.
        return (-2.4306, 2.4614,
                -1.3630*self.body_y_scale, 1.5581*self.body_y_scale)

    def mesh_body_rectangle(self):
        a,b,c,d = ORIGINAL_BODY
        return a,b,c*self.body_y_scale,d*self.body_y_scale


def narrow_vehicle(target_width_m=2.40):
    # Deliberately bounded: wider/narrower designs require a new geometry audit.
    if not math.isfinite(target_width_m) or not 2.3 <= target_width_m <= 2.6:
        raise ValueError('SIMULATION_BODY_WIDTH_REQUIRES_2_3_TO_2_6_M')
    scale = target_width_m / (ORIGINAL_BODY[3]-ORIGINAL_BODY[2])
    return ScaledVehicle(body_y_scale=scale,
                         drive_track=2.020*scale,
                         kingpin_track=2*.688252172911279*scale,
                         cutting_y=sum(ORIGINAL_HEADER_Y)/2)


def _vector(element, attribute, default='0 0 0'):
    return [float(v) for v in element.get(attribute, default).split()]


def _set_vector(element, attribute, values):
    element.set(attribute, ' '.join(format(v, '.15g') for v in values))


def _scale_origin(origin, scale):
    if origin is None:
        return
    xyz = _vector(origin, 'xyz')
    xyz[1] *= scale
    _set_vector(origin, 'xyz', xyz)


def resize_urdf(xml, vehicle, controllers_path=None):
    """Return a NEW expanded URDF. Unknown rotated primitives fail closed.

    Mass is retained; inertia is transformed for a constant-mass lateral
    compression. This is a simulation assumption, not physical re-identification.
    Sensor extrinsics and every header element are left byte-for-byte equivalent
    at the XML element level. No original file is opened for writing.
    """
    root = ET.fromstring(xml)
    if root.get('name', '').endswith('_narrow_sim'):
        raise ValueError('MODEL_ALREADY_RESIZED')
    found = {link.get('name') for link in root.findall('link')} & BODY_LINKS
    if found != BODY_LINKS:
        raise ValueError('UNRECOGNISED_BODY_LINK_SET')
    scale = vehicle.body_y_scale
    for link in root.findall('link'):
        if link.get('name') not in BODY_LINKS:
            continue
        for item in list(link.findall('visual'))+list(link.findall('collision')):
            origin = item.find('origin')
            rpy = _vector(origin, 'rpy') if origin is not None else [0,0,0]
            _scale_origin(origin, scale)
            geometry = item.find('geometry')
            shape = list(geometry)[0]
            if shape.tag in ('mesh', 'box'):
                if max(abs(v) for v in rpy) > 1e-8:
                    raise ValueError('ROTATED_BODY_MESH_OR_BOX_NOT_SUPPORTED')
                key = 'scale' if shape.tag == 'mesh' else 'size'
                dims = _vector(shape, key, '1 1 1')
                dims[1] *= scale
                _set_vector(shape, key, dims)
            elif shape.tag == 'cylinder':
                if (abs(abs(rpy[0])-math.pi/2) > 1e-5 or
                        max(abs(v) for v in rpy[1:]) > 1e-8):
                    raise ValueError('ONLY_LATERAL_WHEEL_CYLINDERS_SUPPORTED')
                shape.set('length', format(float(shape.get('length'))*scale, '.15g'))
            else:
                raise ValueError('UNSUPPORTED_BODY_GEOMETRY')
        inertial = link.find('inertial')
        if inertial is not None:
            origin = inertial.find('origin')
            if origin is not None and max(abs(v) for v in _vector(origin, 'rpy')) > 1e-8:
                raise ValueError('ROTATED_INERTIA_NOT_SUPPORTED')
            _scale_origin(origin, scale)
            inertia = inertial.find('inertia')
            xx,yy,zz = (float(inertia.get(k)) for k in ('ixx','iyy','izz'))
            # Ixx = integral(y²+z²)dm, etc. Convert to second moments first.
            mx,my,mz = (yy+zz-xx)/2, (xx+zz-yy)/2, (xx+yy-zz)/2
            for k,v in (('ixx',scale*scale*my+mz), ('iyy',mx+mz),
                        ('izz',mx+scale*scale*my),
                        ('ixy',scale*float(inertia.get('ixy'))),
                        ('iyz',scale*float(inertia.get('iyz')))):
                inertia.set(k, format(v, '.15g'))
    for joint in root.findall('joint'):
        if joint.find('child').get('link') in BODY_LINKS:
            origin = joint.find('origin')
            if origin is not None and max(abs(v) for v in _vector(origin, 'rpy')) > 1e-8:
                raise ValueError('ROTATED_BODY_MOUNT_NOT_SUPPORTED')
            _scale_origin(origin, scale)
    for plugin in root.findall('./gazebo/plugin'):
        if 'IgnitionROS2ControlPlugin' in plugin.get('name', ''):
            if controllers_path is None:
                raise ValueError('SIMULATION_PLUGIN_REQUIRES_MATCHING_CONTROLLER_FILE')
            plugin.find('parameters').text = str(controllers_path)
    root.set('name', root.get('name', 'harvester')+'_narrow_sim')
    ET.indent(root)
    return ET.tostring(root, encoding='unicode', xml_declaration=True)


def resize_controllers(document, vehicle):
    """New dictionary, preserving joint order and all non-geometric options."""
    import copy
    result = copy.deepcopy(document)
    params = result['ackermann_steering_controller']['ros__parameters']
    if params['front_steering'] is not False:
        raise ValueError('EXPECTED_REAR_STEERING')
    params.update(front_wheel_track=vehicle.drive_track,
                  rear_wheel_track=vehicle.kingpin_track)
    return result


def audit_urdf_bounds(xml, description_package):
    """Conservative visual/collision bounds over all wheel spin and steering.

    STL vertex boxes are exact for the fixed, axis-aligned mounts. Wheel spin
    uses its full radial envelope. Rear steering is sampled with a Lipschitz
    padding covering the angular intervals; padding is based on each component's
    distance from its kingpin. No simulation engine or rendering is started.
    """
    import itertools
    from pathlib import Path
    import numpy as np

    root = ET.fromstring(xml)
    joints = {j.find('child').get('link'):j for j in root.findall('joint')}
    def corners(lo,hi):
        return np.array(list(itertools.product(*zip(lo,hi))))
    def rotation(rpy):
        r,p,y = rpy
        cr,sr,cp,sp,cy,sy = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
        return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                         [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],
                         [-sp,cp*sr,cp*cr]])
    def origin_points(points,origin):
        if origin is None:
            return points
        return points @ rotation(_vector(origin,'rpy')).T+np.array(_vector(origin,'xyz'))
    results = {}
    for link in root.findall('link'):
        name = link.get('name')
        if name not in BODY_LINKS and name != 'header_feeder_house':
            continue
        pieces = []
        for item in list(link.findall('visual'))+list(link.findall('collision')):
            shape = list(item.find('geometry'))[0]
            if shape.tag == 'mesh':
                prefix = 'package://pkg_harvester_description/'
                if not shape.get('filename').startswith(prefix):
                    raise ValueError('UNEXPECTED_MESH_SOURCE')
                path = Path(description_package)/shape.get('filename')[len(prefix):]
                raw = path.read_bytes()
                count = int.from_bytes(raw[80:84],'little')
                if len(raw) != 84+50*count:
                    raise ValueError('EXPECTED_BINARY_STL')
                dtype = np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
                points = np.frombuffer(raw,dtype=dtype,count=count,offset=84)['vertices'].reshape(-1,3)
                points = points*np.array(_vector(shape,'scale','1 1 1'))
                lo,hi = points.min(axis=0),points.max(axis=0)
                if 'wheel_' in name:
                    radius = np.hypot(points[:,0],points[:,2]).max()
                    lo[[0,2]],hi[[0,2]] = -radius,radius
                points = corners(lo,hi)
            elif shape.tag == 'box':
                half = np.array(_vector(shape,'size'))/2
                points = corners(-half,half)
            elif shape.tag == 'cylinder':
                half = np.array([float(shape.get('radius'))]*2+[float(shape.get('length'))/2])
                points = corners(-half,half)
            else:
                raise ValueError('UNSUPPORTED_AUDIT_GEOMETRY')
            pieces.append(origin_points(points,item.find('origin')))
        local = np.concatenate(pieces)
        lo = np.full(3,np.inf);hi = -lo
        # Each rear component has exactly one steering ancestor. Independent
        # left/right angles cannot enlarge a union beyond these per-link bounds.
        for angle in np.linspace(-.6,.6,121):
            points = local.copy();child = name;pad = 0.
            while child in joints:
                joint = joints[child]
                if joint.get('name') in ('steer_rl_joint','steer_rr_joint'):
                    radius = np.hypot(points[:,0],points[:,1]).max()
                    pad += radius*.005  # max distance to nearest steering sample
                    points = points @ rotation([0,0,-angle]).T
                points = origin_points(points,joint.find('origin'))
                child = joint.find('parent').get('link')
            lo = np.minimum(lo,points.min(axis=0)-[pad,pad,0])
            hi = np.maximum(hi,points.max(axis=0)+[pad,pad,0])
        results[name] = dict(min=lo.tolist(),max=hi.tolist())
    body_min = [min(results[n]['min'][k] for n in BODY_LINKS) for k in range(3)]
    body_max = [max(results[n]['max'][k] for n in BODY_LINKS) for k in range(3)]
    return dict(body_min=body_min,body_max=body_max,links=results,
                method='mesh/collision boxes; full wheel-spin envelope; interval-bounded steering')
