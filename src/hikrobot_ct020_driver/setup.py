from setuptools import setup

package_name = 'hikrobot_ct020_driver'

setup(
    name=package_name,
    version='0.3.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'LICENSE']),
        ('share/' + package_name + '/launch',
         ['launch/ct020_driver.launch.py',
          'launch/ct020_hardware_trigger.launch.py',
          'launch/ct020_view.launch.py',
          'launch/ct020_lidar_replay.launch.py',
          'launch/ct020_joint_capture.launch.py',
          'launch/ct020_lidar_live_view.launch.py']),
        ('share/' + package_name + '/config',
         ['config/ct020_params.yaml',
          'config/ct020_lidar_replay_qos.yaml']),
        ('share/' + package_name + '/rviz',
         ['rviz/ct020_lidar_replay.rviz',
          'rviz/ct020_lidar_live_view.rviz',
          'rviz/ct020_lidar_only_replay.rviz',
          'rviz/gnss_nav_replay.rviz']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zbin',
    maintainer_email='z-Bin0902@users.noreply.github.com',
    description='Hikrobot MV-CT020G GigE camera driver on open-source libaravis',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ct020_driver_node = hikrobot_ct020_driver.driver_node:main',
        ],
    },
)
