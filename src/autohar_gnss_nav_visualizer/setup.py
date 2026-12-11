from setuptools import setup


package_name = 'autohar_gnss_nav_visualizer'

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
    description=(
        'Bounded local-ENU visualization of recorded AutoHar GnssNav data.'),
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'gnss_nav_visualizer = '
            'autohar_gnss_nav_visualizer.gnss_nav_visualizer:main',
        ],
    },
)
