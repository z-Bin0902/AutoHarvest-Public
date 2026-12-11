from glob import glob
from setuptools import setup
name = "autohar_randla"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", ["resource/"+name]),
                  ("share/"+name, ["package.xml", "requirements_runtime.txt"])] +
                 [("share/"+name+"/"+folder, glob(folder+"/*"))
                  for folder in ["config", "launch", "rviz", "scripts", "licenses"]],
      install_requires=["setuptools"], tests_require=["pytest"], zip_safe=True,
      maintainer="zbin", maintainer_email="z-Bin0902@users.noreply.github.com",
      description="RandLA-Net LiDAR semantic inference", license="MIT",
      entry_points={"console_scripts": ["randla_node=autohar_randla.node:main",
                                        "segment_cloud=autohar_randla.cli:main"]})
