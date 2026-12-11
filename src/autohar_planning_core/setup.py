from glob import glob
from setuptools import find_packages, setup

name = 'autohar_planning_core'
setup(name=name, version='0.1.0', packages=find_packages(exclude=['test']),
      package_data={name: ['planning_native.cpp']},      # compiled on first use by native.py
      data_files=[('share/ament_index/resource_index/packages', ['resource/' + name]),
                  ('share/' + name, ['package.xml']),
                  ('share/' + name + '/config', glob('config/*.json'))],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='zbin', maintainer_email='2332550790@qq.com', license='Apache-2.0',
      description='Shared planning/control core for the AutoHar vehicle runtime and simulations.')
