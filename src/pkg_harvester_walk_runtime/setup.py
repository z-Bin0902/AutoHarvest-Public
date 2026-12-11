from glob import glob
from setuptools import find_packages, setup

name = 'pkg_harvester_walk_runtime'
setup(name=name, version='0.1.0', packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages', ['resource/' + name]),
                  ('share/' + name, ['package.xml']),
                  ('share/' + name + '/config', glob('config/*.json')),
                  ('share/' + name + '/launch', glob('launch/*.launch.py')),
                  ('share/' + name + '/rviz', glob('rviz/*.rviz'))],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='zbin', maintainer_email='2332550790@qq.com', license='Apache-2.0',
      description='Measured tracked walking runtime, live adapters and kinematic closed-loop validation.',
      entry_points={'console_scripts': [
          'walk_runtime = pkg_harvester_walk_runtime.ros_runtime:main',
           'walk_import_boundary = pkg_harvester_walk_runtime.surveyed_boundary:main',
          'walk_recording = pkg_harvester_walk_runtime.recording:main',
          'walk_plant = pkg_harvester_walk_runtime.ros_plant:main',
          'walk_simulate = pkg_harvester_walk_runtime.simulation:main',
          'walk_live_inputs = pkg_harvester_walk_runtime.live_inputs:main',
          'walk_teleop = pkg_harvester_walk_runtime.teleop:main',
          'vehicle_teleop = pkg_harvester_walk_runtime.vehicle_teleop:main',
      ]})
