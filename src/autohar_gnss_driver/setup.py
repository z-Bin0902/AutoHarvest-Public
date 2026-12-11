from setuptools import setup


package_name = 'autohar_gnss_driver'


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
    description='Dual-antenna GNSS serial and gpsd receiver for AutoHar',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'decode_gnss_nav = '
            'autohar_gnss_driver.nav_decode_cli:main',
            'gnss_receiver_node = '
            'autohar_gnss_driver.gnss_receiver_node:main',
        ],
    },
)
