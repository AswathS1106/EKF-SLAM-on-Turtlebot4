"""Original v8 real TurtleBot pipeline. No Gazebo; track driver OFF by default."""
import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    share = get_package_share_directory('tb4_ekf_slam')
    arg = lambda name: LaunchConfiguration(name).perform(context)
    config_path = arg('config')
    with open(config_path, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    if not isinstance(config['ekf_slam_node']['ros__parameters'], dict):
        raise ValueError('ekf_slam_node.ros__parameters must be a mapping')
    if not isinstance(config['track_driver']['ros__parameters'], dict):
        raise ValueError('track_driver.ros__parameters must be a mapping')
    slam_overrides = {'use_sim_time': False}
    driver_overrides = {'use_sim_time': False}
    if arg('speed') != '':
        driver_overrides['v_max'] = float(arg('speed'))
    return [
        Node(package='tb4_ekf_slam', executable='slam_node', name='ekf_slam_node', output='screen',
             parameters=[config_path, slam_overrides]),
        Node(package='tb4_ekf_slam', executable='track_driver', name='track_driver', output='screen',
             condition=IfCondition(LaunchConfiguration('drive')), parameters=[config_path, driver_overrides]),
        Node(package='rviz2', executable='rviz2', output='log', condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', os.path.join(share, 'rviz', 'slam.rviz')], parameters=[{'use_sim_time': False}])]


def generate_launch_description():
    share = get_package_share_directory('tb4_ekf_slam')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=os.path.join(share, 'config', 'real.yaml'),
                              description='Full tuning YAML (SLAM and track driver sections)'),
        DeclareLaunchArgument('drive', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('speed', default_value='', description='Override YAML v_max in m/s'),
        OpaqueFunction(function=_nodes)])
