from setuptools import setup


package_name = 'hikrobot_ct020_trigger'


setup(
    name=package_name,
    version='0.3.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config',
         ['config/ct020_trigger_params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zbin',
    maintainer_email='z-Bin0902@users.noreply.github.com',
    description='Jetson J501 DO3 hardware trigger for the Hikrobot CT020',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ct020_gpio_trigger_node = '
            'hikrobot_ct020_trigger.gpio_trigger_node:main',
        ],
    },
)
