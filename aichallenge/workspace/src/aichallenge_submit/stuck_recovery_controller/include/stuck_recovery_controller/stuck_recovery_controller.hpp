#ifndef STUCK_RECOVERY_CONTROLLER_HPP_
#define STUCK_RECOVERY_CONTROLLER_HPP_

#include <rclcpp/rclcpp.hpp>

#include <autoware_auto_control_msgs/msg/ackermann_control_command.hpp>
#include <autoware_auto_planning_msgs/msg/trajectory.hpp>
#include <autoware_auto_vehicle_msgs/msg/gear_command.hpp>
#include <autoware_auto_vehicle_msgs/msg/velocity_report.hpp>
#include <nav_msgs/msg/odometry.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace stuck_recovery_controller
{

using autoware_auto_control_msgs::msg::AckermannControlCommand;
using autoware_auto_planning_msgs::msg::Trajectory;
using autoware_auto_vehicle_msgs::msg::GearCommand;
using autoware_auto_vehicle_msgs::msg::VelocityReport;
using nav_msgs::msg::Odometry;

class StuckRecoveryController : public rclcpp::Node
{
public:
  StuckRecoveryController();

private:
  enum class State
  {
    NORMAL,
    REVERSE,
    DRIVE_SETTLE,
    REJOIN_PATH
  };

  void onNominalCommand(const AckermannControlCommand::ConstSharedPtr msg);
  void onVelocity(const VelocityReport::ConstSharedPtr msg);
  void onOdometry(const Odometry::ConstSharedPtr msg);
  void onTrajectory(const Trajectory::ConstSharedPtr msg);
  void onTimer();

  void updateStuckDetection(const rclcpp::Time & now);
  void startRecovery(const rclcpp::Time & now);

  void runReverse(const rclcpp::Time & now);
  void runDriveSettle(const rclcpp::Time & now);
  void runPathRejoin(const rclcpp::Time & now);

  bool computeRejoinCommand(
    float & steering_angle,
    double & nearest_distance,
    double & heading_error) const;

  double yawFromOdometry() const;
  static double normalizeAngle(double angle);

  void publishCommand(
    float speed,
    float acceleration,
    float steering_angle);

  void publishGear(std::uint8_t command);

  rclcpp::Publisher<AckermannControlCommand>::SharedPtr control_pub_;
  rclcpp::Publisher<GearCommand>::SharedPtr gear_pub_;

  rclcpp::Subscription<AckermannControlCommand>::SharedPtr nominal_sub_;
  rclcpp::Subscription<VelocityReport>::SharedPtr velocity_sub_;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<Trajectory>::SharedPtr trajectory_sub_;

  rclcpp::TimerBase::SharedPtr timer_;

  State state_{State::NORMAL};

  std::optional<AckermannControlCommand> latest_nominal_command_;
  std::optional<rclcpp::Time> last_nominal_command_time_;

  std::optional<Odometry> latest_odom_;
  std::optional<Trajectory> latest_trajectory_;

  float latest_velocity_{0.0F};
  bool velocity_received_{false};
  bool moving_observed_{false};

  bool fresh_nominal_during_recovery_{false};

  std::optional<rclcpp::Time> stuck_start_time_;
  std::optional<rclcpp::Time> state_start_time_;
  std::optional<rclcpp::Time> last_reverse_tick_time_;
  std::optional<rclcpp::Time> recovery_cooldown_until_;

  double reverse_distance_m_{0.0};
};

}  // namespace stuck_recovery_controller

#endif  // STUCK_RECOVERY_CONTROLLER_HPP_