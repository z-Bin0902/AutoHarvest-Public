from setuptools import setup


package_name = 'autohar_qos_probe'


setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zbin',
    maintainer_email='z-Bin0902@users.noreply.github.com',
    description='One-shot ROS 2 endpoint QoS contract probe',
    license='MIT',
    entry_points={
        'console_scripts': [
            'check_topic_qos = autohar_qos_probe.check_topic_qos:main',
            'check_startup_graph = autohar_qos_probe.check_startup_graph:main',
        ],
    },
)
