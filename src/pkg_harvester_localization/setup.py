from glob import glob

from setuptools import setup

package_name = 'pkg_harvester_localization'

setup(
    name=package_name,
    version='0.2.0',
    packages=[package_name],
    data_files=[
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='router',
    maintainer_email='router@todo.todo',
    description='Point-LIO integration and raw-topic GNSS/IMU harvest mapping.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'cloud_adapter = pkg_harvester_localization.cloud_adapter:main',
            'harvest_map_offline = pkg_harvester_localization.harvest_offline:main',
            'harvest_map_bag = pkg_harvester_localization.harvest_bag:main',
            'harvest_navigation_node = pkg_harvester_localization.harvest_navigation_node:main',
            'harvest_map_editor = pkg_harvester_localization.harvest_editor:main',
            'harvest_map_live = pkg_harvester_localization.harvest_live:main',
            'harvest_map_viewer = pkg_harvester_localization.harvest_viewer:main',
            'drive_pattern = pkg_harvester_localization.drive_pattern:main',
            'gnss_sim = pkg_harvester_localization.gnss_sim:main',
            'gnss_to_enu = pkg_harvester_localization.gnss_to_enu:main',
            'lio_bridge = pkg_harvester_localization.lio_bridge:main',
            'lio_eval = pkg_harvester_localization.lio_eval:main',
        ],
    },
)
