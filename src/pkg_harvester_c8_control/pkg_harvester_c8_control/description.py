"""Overlay ros2_control on the existing geometry without changing its source URDF."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET


KEYBOARD_PREVIEW_DOMAIN = '193'

STATE_NAMES = (
    'drive_rpm', 'header_percent', 'run_state', 'fault_code', 'heartbeat',
    'feedback_fresh', 'armed', 'requested_linear', 'requested_angular', 'auto_feedback',
)


def build_description(description_share, config, dry_run=True, keyboard_trial=False):
    share = Path(description_share)
    root = ET.parse(share / 'urdf/harvester_tracked.urdf').getroot()
    measured = json.loads((share / 'config/tracked_measured.json').read_text())
    geometry = {'track_gauge': measured['planning']['geometric_track_gauge_m'],
                'min_turning_radius': min(measured['planning']['minimum_left_radius_m'],
                                          measured['planning']['minimum_right_radius_m'])}
    parameters = {key: value for key, value in config.items() if key != "feedback_check_seconds"}
    parameters['keyboard_trial'] = keyboard_trial  # only the dedicated launch mode selects this control path
    parameters.update(track_gauge=geometry['track_gauge'],
                      min_turning_radius=geometry['min_turning_radius'], dry_run=dry_run)
    if root.find('ros2_control') is not None:
        raise ValueError('Tracked source already contains ros2_control; review before overlaying')

    # Abstract linear belt coordinates (m, m/s), not measured rotating drive sprockets.
    # No visual mesh is attached to these joints, and no fabricated encoder state is exported.
    for side, sign in [('left', 1), ('right', -1)]:
        link_name = f'{side}_track_command_link'
        ET.SubElement(root, 'link', name=link_name)
        joint = ET.SubElement(root, 'joint', name=f'{side}_track_joint', type='prismatic')
        ET.SubElement(joint, 'parent', link='base_link')
        ET.SubElement(joint, 'child', link=link_name)
        ET.SubElement(joint, 'origin', xyz=f"0 {sign * geometry['track_gauge'] / 2} 0")
        ET.SubElement(joint, 'axis', xyz='1 0 0')
        ET.SubElement(joint, 'limit', lower='-1000000', upper='1000000', effort='1', velocity='100')

    control = ET.SubElement(root, 'ros2_control', name='C8TrackedSystem', type='system')
    hardware = ET.SubElement(control, 'hardware')
    ET.SubElement(hardware, 'plugin').text = 'pkg_harvester_c8_control/C8System'
    for key, value in parameters.items():
        if isinstance(value, bool):
            value = str(value).lower()
        elif isinstance(value, (list, tuple)):
            value = ','.join(map(str, value))
        ET.SubElement(hardware, 'param', name=key).text = str(value)
    for side in ['left', 'right']:
        joint = ET.SubElement(control, 'joint', name=f'{side}_track_joint')
        ET.SubElement(joint, 'command_interface', name='velocity')
    gpio = ET.SubElement(control, 'gpio', name='c8')
    ET.SubElement(gpio, 'command_interface', name='sequence')
    for name in STATE_NAMES:
        ET.SubElement(gpio, 'state_interface', name=name)
    return ET.tostring(root, encoding='unicode')
