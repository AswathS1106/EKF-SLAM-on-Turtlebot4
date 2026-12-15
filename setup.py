import os
from glob import glob
from setuptools import setup

package_name = 'tb4_ekf_slam'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='you',
    maintainer_email='you@example.com',
    description='EKF-SLAM for TurtleBot 4',
    license='MIT',
    entry_points={'console_scripts': ['slam_node = tb4_ekf_slam.slam_node:main',
                                      'track_driver = tb4_ekf_slam.track_driver:main']},
)
