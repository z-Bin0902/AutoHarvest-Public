from setuptools import setup

package_name = 'hipnuc_hi14_driver'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch',
         ['launch/hi14_driver.launch.py', 'launch/hi14_rviz.launch.py']),
        ('share/' + package_name + '/config', ['config/hi14_params.yaml']),
        ('share/' + package_name + '/udev', ['udev/99-hi14-imu.rules']),
        ('share/' + package_name + '/rviz', ['rviz/hi14_imu.rviz']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zbin',
    maintainer_email='z-Bin0902@users.noreply.github.com',
    description='HiPNUC HI14R2-URT-100 USB IMU driver with device-time stamping',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hi14_driver_node = hipnuc_hi14_driver.driver_node:main',
            'hi14_config = hipnuc_hi14_driver.config_tool:main',
            'check_imu_stamp = hipnuc_hi14_driver.check_imu_stamp:main',
            'imu_tf_broadcaster = hipnuc_hi14_driver.imu_tf_broadcaster:main',
        ],
    },
)
