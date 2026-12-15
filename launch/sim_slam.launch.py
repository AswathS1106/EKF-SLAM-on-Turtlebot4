"""Original v8 Gazebo pipeline with a YAML tuning profile and optional CLI overrides."""
import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue



def _nodes(context):
    my_share = get_package_share_directory('tb4_ekf_slam')
    tb4_share = get_package_share_directory('turtlebot4_ignition_bringup')
    arg = lambda name: LaunchConfiguration(name).perform(context)
    # Capture the outer RViz flag before the included launch can overwrite it.
    rviz_enabled = arg('rviz')
    config_path = arg('config')
    with open(config_path, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    slam_params = dict(config['ekf_slam_node']['ros__parameters'])
    if not isinstance(config['track_driver']['ros__parameters'], dict):
        raise ValueError('track_driver.ros__parameters must be a mapping')
    world = arg('world') or slam_params.get('layout', 'slam_landmarks')
    slam_overrides = {'use_sim_time': True, 'layout': ParameterValue(world, value_type=str)}
    driver_overrides = {'use_sim_time': True}
    for name, cast in [('blind_from_deg', float),
                       ('blind_to_deg', float), ('noise_scale', float)]:
        if arg(name) != '':
            slam_overrides[name] = ParameterValue(arg(name), value_type=str) if cast is str else cast(arg(name))
    if arg('speed') != '':
        driver_overrides['v_max'] = float(arg('speed'))
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb4_share, 'launch', 'turtlebot4_ignition.launch.py')),
        launch_arguments={'world': world, 'rviz': 'false'}.items())
    # SceneBroadcaster provides ground-truth dynamic poses in the selected world.
    actions = [sim]
    truth_topic = slam_params.get('truth_topic', '/truth/poses')
    if truth_topic:
        world_topic = f'/world/{world}/dynamic_pose/info'
        actions.append(Node(package='ros_gz_bridge', executable='parameter_bridge', name='truth_bridge',
                            output='log', arguments=[world_topic + '@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V'],
                            remappings=[(world_topic, truth_topic)], parameters=[{'use_sim_time': True}]))
    actions.extend([
        Node(package='tb4_ekf_slam', executable='slam_node', name='ekf_slam_node', output='screen',
             parameters=[config_path, slam_overrides]),
        Node(package='tb4_ekf_slam', executable='track_driver', name='track_driver', output='screen',
             condition=IfCondition(LaunchConfiguration('drive')), parameters=[config_path, driver_overrides]),
        Node(package='rviz2', executable='rviz2', output='screen',
             condition=IfCondition(rviz_enabled),
             arguments=['-d', os.path.join(my_share, 'rviz', 'slam.rviz')],
             parameters=[{'use_sim_time': True}])])
    return actions

def generate_launch_description():
    share = get_package_share_directory('tb4_ekf_slam')
    return LaunchDescription([

        # Enable NVIDIA GPU rendering
        SetEnvironmentVariable(
            name='__NV_PRIME_RENDER_OFFLOAD',
            value='1'
        ),
        SetEnvironmentVariable(
            name='__GLX_VENDOR_LIBRARY_NAME',
            value='nvidia'
        ),

        DeclareLaunchArgument('config', default_value=os.path.join(share, 'config', 'sim.yaml'),
                              description='Full tuning YAML (SLAM and track driver sections)'),
        DeclareLaunchArgument('world', default_value='', description='Override YAML layout (slam_landmarks or slam_mixed)'),
        DeclareLaunchArgument('drive', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('blind_from_deg', default_value='', description='Override YAML blind sector start'),
        DeclareLaunchArgument('blind_to_deg', default_value='', description='Override YAML blind sector end'),
        DeclareLaunchArgument('noise_scale', default_value='', description='Override YAML injected odometry noise scale'),
        DeclareLaunchArgument('speed', default_value='', description='Override YAML v_max in m/s'),
        OpaqueFunction(function=_nodes)
    ])


