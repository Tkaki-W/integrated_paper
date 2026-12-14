cmake_minimum_required(VERSION 3.8)
project(palpation_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TumorDetection.msg"
  "srv/FindTumor.srv"
  "srv/PreciseMeasure.srv"
  "srv/PlanGrasp.srv"
  "srv/SetStance.srv"
  "srv/LiftFingers.srv"
  "srv/PlayMotion.srv"
  "action/Pinch.action"
  DEPENDENCIES geometry_msgs std_msgs)
ament_package()
