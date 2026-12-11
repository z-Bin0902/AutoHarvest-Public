from glob import glob
from os.path import isfile
from setuptools import setup
name = "autohar_semantic_regions"
setup(name=name, version="0.1.0", packages=[name],
      data_files=[("share/ament_index/resource_index/packages", ["resource/"+name]),
                  ("share/"+name, ["package.xml"])] +
                 [("share/"+name+"/"+folder, [path for path in glob(folder+"/*") if isfile(path)]) for folder in ["config", "launch", "rviz"]],
      install_requires=["setuptools"], tests_require=["pytest"], zip_safe=True,
      maintainer="zbin", maintainer_email="z-Bin0902@users.noreply.github.com",
      description="Geometry neighborhood regions and image semantics", license="MIT",
      entry_points={"console_scripts": ["regions_node=autohar_semantic_regions.node:main",
                                        "segment_cloud=autohar_semantic_regions.cli:main"]})
