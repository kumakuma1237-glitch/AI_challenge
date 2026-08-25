#include "stuck_recovery_controller/stuck_recovery_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>

namespace stuck_recovery_controller
{

namespace
{

// ---------------------------
// Stuck detection
// ---------------------------
constexpr float kStuckSpeedThreshold = 0.10F;
constexpr double kStuckDurationSec = 1.0;
constexpr float kCommandSpeedThreshold = 1.0F;
constexpr float kMovingSpeedThreshold = 0.50F;

// ---------------------------
// Reverse escape
// ---------------------------
// Back up only enough to clear the wall. Do NOT reverse across the track.
constexpr double kReverseTargetDistanceM = 1.20;
constexpr double kReverseMaxDurationSec = 2.50;
constexpr float kReverseCommandSpeed = -1.0F;
constexpr float kReverseCommandAcceleration = 1.0F;

// ---------------------------
// Gear settle
// ---------------------------
constexpr double kDriveSettleDurationSec = 0.30;

// ---------------------------
// Path rejoin (simple Pure Pursuit)
// ---------------------------
constexpr double kWheelBaseM = 1.087;
constexpr double kLookaheadDistanceM = 2.0;
constexpr double kRejoinSpeedMps = 1.50;
constexpr double kRejoinAcceleration = 0.80;
constexpr double kMaxSteeringRad = 0.48;

// Consider the kart rejoined when it is near and roughly aligned to trajectory.
constexpr double kRejoinDistanceThresholdM = 0.55;
constexpr double kRejoinHeadingThresholdRad = 0.45;

// Require a small amount of forward rejoin time before handing control back.
constexpr double kMinimumRejoinTimeSec = 0.60;

// Do not allow another reverse immediately after a successful recovery.
constexpr double kRecoveryCooldownSec = 6.0;

// Timer-driven state machine: independent of MPC callback frequency.
constexpr auto kTimerPeriod = std::chrono::milliseconds(50);  // 20 Hz

}  // namespace

StuckRecoveryController::StuckRecoveryController()
: Node("stuck_recovery_controller")
{
  control_pub_ =
    create_publisher<AckermannControlCommand>(
      "/control/command/control_cmd", 1);

  gear_pub_ =
    create_publisher<GearCommand>(
      "/control/command/gear_cmd", 1);

  nominal_sub_ = create_subscription<AckermannControlCommand>(
    "/control/command/nominal_control_cmd",
    1,
    std::bind(
      &StuckRecoveryController::onNominalCommand,
      this,
      std::placeholders::_1));

  velocity_sub_ = create_subscription<VelocityReport>(
    "/vehicle/status/velocity_status",
    1,
    std::bind(
      &StuckRecoveryController::onVelocity,
      this,
      std::placeholders::_1));

  odom_sub_ = create_subscription<Odometry>(
    "/localization/kinematic_state",
    1,
    std::bind(
      &StuckRecoveryController::onOdometry,
      this,
      std::placeholders::_1));

  // IMPORTANT:
  // simple_trajectory_generator publishes this topic with BEST_EFFORT.
  // A default RELIABLE subscription is QoS-incompatible and receives nothing.
  // Match the same QoS used by the existing MPC controller.
  auto trajectory_qos = rclcpp::QoS(rclcpp::KeepLast(1));
  trajectory_qos.best_effort();

  trajectory_sub_ = create_subscription<Trajectory>(
    "/planning/scenario_planning/trajectory",
    trajectory_qos,
    std::bind(
      &StuckRecoveryController::onTrajectory,
      this,
      std::placeholders::_1));

  timer_ = create_wall_timer(
    kTimerPeriod,
    std::bind(&StuckRecoveryController::onTimer, this));

  RCLCPP_INFO(
    get_logger(),
    "stuck recovery ready: "
    "NORMAL -> REVERSE -> DRIVE_SETTLE -> REJOIN_PATH -> NORMAL");

  RCLCPP_INFO(
    get_logger(),
    "rejoin controller: lookahead=%.2f m, speed=%.2f m/s, max_steer=%.2f rad",
    kLookaheadDistanceM,
    kRejoinSpeedMps,
    kMaxSteeringRad);
}

void StuckRecoveryController::onNominalCommand(
  const AckermannControlCommand::ConstSharedPtr msg)
{
  latest_nominal_command_ = *msg;
  last_nominal_command_time_ = this->now();

  if (state_ == State::NORMAL) {
    control_pub_->publish(*msg);
    return;
  }

  // During recovery we cache MPC output but recovery owns final control_cmd.
  fresh_nominal_during_recovery_ = true;
}

void StuckRecoveryController::onVelocity(
  const VelocityReport::ConstSharedPtr msg)
{
  latest_velocity_ = msg->longitudinal_velocity;
  velocity_received_ = true;

  if (std::abs(latest_velocity_) >= kMovingSpeedThreshold) {
    moving_observed_ = true;
  }
}

void StuckRecoveryController::onOdometry(
  const Odometry::ConstSharedPtr msg)
{
  const bool first_message = !latest_odom_.has_value();
  latest_odom_ = *msg;

  if (first_message) {
    RCLCPP_INFO(
      get_logger(),
      "localization received for recovery path rejoin");
  }
}

void StuckRecoveryController::onTrajectory(
  const Trajectory::ConstSharedPtr msg)
{
  const bool first_message = !latest_trajectory_.has_value();
  latest_trajectory_ = *msg;

  if (first_message) {
    RCLCPP_INFO(
      get_logger(),
      "trajectory received for recovery path rejoin: %zu points",
      msg->points.size());
  }
}

void StuckRecoveryController::onTimer()
{
  const auto now = this->now();

  switch (state_) {
    case State::NORMAL:
      updateStuckDetection(now);
      break;

    case State::REVERSE:
      runReverse(now);
      break;

    case State::DRIVE_SETTLE:
      runDriveSettle(now);
      break;

    case State::REJOIN_PATH:
      runPathRejoin(now);
      break;
  }
}

void StuckRecoveryController::updateStuckDetection(
  const rclcpp::Time & now)
{
  if (recovery_cooldown_until_.has_value()) {
    if (now < recovery_cooldown_until_.value()) {
      stuck_start_time_.reset();
      return;
    }

    recovery_cooldown_until_.reset();
    RCLCPP_INFO(
      get_logger(),
      "recovery cooldown finished; stuck detection re-enabled");
  }

  if (
    !velocity_received_ ||
    !moving_observed_ ||
    !latest_nominal_command_.has_value())
  {
    stuck_start_time_.reset();
    return;
  }

  const auto & command = latest_nominal_command_.value();

  // Forward intent is enough. Do not require acceleration >= 0.3 because
  // MPC may stop updating acceleration around a collision.
  if (command.longitudinal.speed < kCommandSpeedThreshold) {
    stuck_start_time_.reset();
    return;
  }

  if (std::abs(latest_velocity_) > kStuckSpeedThreshold) {
    stuck_start_time_.reset();
    return;
  }

  if (!stuck_start_time_.has_value()) {
    stuck_start_time_ = now;

    RCLCPP_INFO(
      get_logger(),
      "stuck candidate: velocity=%.3f m/s, nominal_speed=%.3f m/s",
      latest_velocity_,
      command.longitudinal.speed);
    return;
  }

  const double elapsed =
    (now - stuck_start_time_.value()).seconds();

  if (elapsed < 0.0) {
    stuck_start_time_ = now;
    return;
  }

  if (elapsed >= kStuckDurationSec) {
    startRecovery(now);
  }
}

void StuckRecoveryController::startRecovery(
  const rclcpp::Time & now)
{
  stuck_start_time_.reset();

  state_ = State::REVERSE;
  state_start_time_ = now;
  last_reverse_tick_time_ = now;

  reverse_distance_m_ = 0.0;
  fresh_nominal_during_recovery_ = false;

  RCLCPP_WARN(
    get_logger(),
    "STUCK DETECTED -> REVERSE: short reverse escape started");
}

void StuckRecoveryController::runReverse(
  const rclcpp::Time & now)
{
  if (!state_start_time_.has_value()) {
    state_start_time_ = now;
  }

  if (last_reverse_tick_time_.has_value()) {
    const double dt =
      (now - last_reverse_tick_time_.value()).seconds();

    if (dt > 0.0 && dt < 0.5) {
      reverse_distance_m_ +=
        std::max(
          0.0,
          -static_cast<double>(latest_velocity_)) * dt;
    }
  }

  last_reverse_tick_time_ = now;

  const double elapsed =
    (now - state_start_time_.value()).seconds();

  const bool enough_distance =
    reverse_distance_m_ >= kReverseTargetDistanceM;

  const bool timeout =
    elapsed >= kReverseMaxDurationSec;

  if (!enough_distance && !timeout) {
    publishGear(GearCommand::REVERSE);
    publishCommand(
      kReverseCommandSpeed,
      kReverseCommandAcceleration,
      0.0F);
    return;
  }

  RCLCPP_INFO(
    get_logger(),
    "REVERSE -> DRIVE_SETTLE: reverse_distance=%.2f m, elapsed=%.2f s",
    reverse_distance_m_,
    elapsed);

  state_ = State::DRIVE_SETTLE;
  state_start_time_ = now;

  publishGear(GearCommand::DRIVE);
  publishCommand(0.0F, 0.0F, 0.0F);
}

void StuckRecoveryController::runDriveSettle(
  const rclcpp::Time & now)
{
  if (!state_start_time_.has_value()) {
    state_start_time_ = now;
  }

  const double elapsed =
    (now - state_start_time_.value()).seconds();

  publishGear(GearCommand::DRIVE);
  publishCommand(0.0F, 0.0F, 0.0F);

  if (elapsed < kDriveSettleDurationSec) {
    return;
  }

  state_ = State::REJOIN_PATH;
  state_start_time_ = now;

  RCLCPP_INFO(
    get_logger(),
    "DRIVE_SETTLE -> REJOIN_PATH: "
    "starting forward Pure Pursuit toward original trajectory");
}

void StuckRecoveryController::runPathRejoin(
  const rclcpp::Time & now)
{
  if (!state_start_time_.has_value()) {
    state_start_time_ = now;
  }

  publishGear(GearCommand::DRIVE);

  float steering_angle = 0.0F;
  double nearest_distance = std::numeric_limits<double>::infinity();
  double heading_error = std::numeric_limits<double>::infinity();

  const bool command_available =
    computeRejoinCommand(
      steering_angle,
      nearest_distance,
      heading_error);

  if (!command_available) {
    // Trajectory / localization unavailable: do not reverse again.
    publishCommand(0.0F, 0.0F, 0.0F);

    const bool have_odom = latest_odom_.has_value();
    const bool have_trajectory = latest_trajectory_.has_value();
    const std::size_t trajectory_points =
      have_trajectory ? latest_trajectory_->points.size() : 0U;

    RCLCPP_WARN_THROTTLE(
      get_logger(),
      *get_clock(),
      2000,
      "REJOIN_PATH input unavailable: odom=%s trajectory=%s points=%zu; "
      "vehicle held in DRIVE",
      have_odom ? "OK" : "MISSING",
      have_trajectory ? "OK" : "MISSING",
      trajectory_points);
    return;
  }

  // This is the behavior that was missing before:
  // DRIVE FORWARD with steering calculated from the original trajectory.
  publishCommand(
    static_cast<float>(kRejoinSpeedMps),
    static_cast<float>(kRejoinAcceleration),
    steering_angle);

  const double elapsed =
    (now - state_start_time_.value()).seconds();

  const bool aligned_with_path =
    nearest_distance <= kRejoinDistanceThresholdM &&
    std::abs(heading_error) <= kRejoinHeadingThresholdRad;

  if (
    elapsed >= kMinimumRejoinTimeSec &&
    aligned_with_path &&
    fresh_nominal_during_recovery_)
  {
    RCLCPP_INFO(
      get_logger(),
      "REJOIN_PATH -> NORMAL: path reacquired "
      "(distance=%.2f m, heading_error=%.2f rad). "
      "Handing control back to MPC.",
      nearest_distance,
      heading_error);

    state_ = State::NORMAL;
    state_start_time_.reset();
    last_reverse_tick_time_.reset();
    stuck_start_time_.reset();
    reverse_distance_m_ = 0.0;

    recovery_cooldown_until_ =
      now + rclcpp::Duration::from_seconds(kRecoveryCooldownSec);

    // If MPC produced a command during recovery, hand it over immediately.
    if (latest_nominal_command_.has_value()) {
      control_pub_->publish(latest_nominal_command_.value());
    }

    return;
  }

  if (aligned_with_path && !fresh_nominal_during_recovery_) {
    RCLCPP_WARN_THROTTLE(
      get_logger(),
      *get_clock(),
      2000,
      "trajectory reacquired but MPC has not resumed yet; "
      "continuing low-speed Pure Pursuit fallback");
  }
}

bool StuckRecoveryController::computeRejoinCommand(
  float & steering_angle,
  double & nearest_distance,
  double & heading_error) const
{
  if (
    !latest_odom_.has_value() ||
    !latest_trajectory_.has_value())
  {
    return false;
  }

  const auto & trajectory = latest_trajectory_.value();

  if (trajectory.points.size() < 2) {
    return false;
  }

  const auto & odom = latest_odom_.value();

  const double x = odom.pose.pose.position.x;
  const double y = odom.pose.pose.position.y;
  const double yaw = yawFromOdometry();

  // Find nearest trajectory point.
  std::size_t nearest_index = 0;
  double nearest_sq = std::numeric_limits<double>::infinity();

  for (std::size_t i = 0; i < trajectory.points.size(); ++i) {
    const double dx =
      trajectory.points[i].pose.position.x - x;
    const double dy =
      trajectory.points[i].pose.position.y - y;
    const double d2 = dx * dx + dy * dy;

    if (d2 < nearest_sq) {
      nearest_sq = d2;
      nearest_index = i;
    }
  }

  nearest_distance = std::sqrt(nearest_sq);

  // Path heading around the nearest point.
  std::size_t heading_index_a = nearest_index;
  std::size_t heading_index_b =
    std::min(nearest_index + 1, trajectory.points.size() - 1);

  if (heading_index_a == heading_index_b && heading_index_a > 0) {
    heading_index_a -= 1;
  }

  const double path_dx =
    trajectory.points[heading_index_b].pose.position.x -
    trajectory.points[heading_index_a].pose.position.x;
  const double path_dy =
    trajectory.points[heading_index_b].pose.position.y -
    trajectory.points[heading_index_a].pose.position.y;

  const double path_yaw =
    std::atan2(path_dy, path_dx);

  heading_error =
    normalizeAngle(path_yaw - yaw);

  // Find a lookahead target by accumulating distance along the trajectory.
  std::size_t target_index = nearest_index;
  double accumulated = 0.0;

  for (
    std::size_t i = nearest_index;
    i + 1 < trajectory.points.size();
    ++i)
  {
    const double segment_dx =
      trajectory.points[i + 1].pose.position.x -
      trajectory.points[i].pose.position.x;
    const double segment_dy =
      trajectory.points[i + 1].pose.position.y -
      trajectory.points[i].pose.position.y;

    accumulated +=
      std::hypot(segment_dx, segment_dy);

    target_index = i + 1;

    if (accumulated >= kLookaheadDistanceM) {
      break;
    }
  }

  const double target_x =
    trajectory.points[target_index].pose.position.x;
  const double target_y =
    trajectory.points[target_index].pose.position.y;

  const double dx = target_x - x;
  const double dy = target_y - y;

  const double lookahead_sq =
    std::max(dx * dx + dy * dy, 0.01);

  // Transform target into vehicle coordinates.
  const double target_y_vehicle =
    -std::sin(yaw) * dx +
    std::cos(yaw) * dy;

  // Pure Pursuit steering.
  double steering =
    std::atan2(
      2.0 * kWheelBaseM * target_y_vehicle,
      lookahead_sq);

  steering =
    std::clamp(
      steering,
      -kMaxSteeringRad,
      kMaxSteeringRad);

  steering_angle =
    static_cast<float>(steering);

  return true;
}

double StuckRecoveryController::yawFromOdometry() const
{
  const auto & q =
    latest_odom_.value().pose.pose.orientation;

  const double siny_cosp =
    2.0 * (q.w * q.z + q.x * q.y);

  const double cosy_cosp =
    1.0 - 2.0 * (q.y * q.y + q.z * q.z);

  return std::atan2(siny_cosp, cosy_cosp);
}

double StuckRecoveryController::normalizeAngle(
  double angle)
{
  while (angle > M_PI) {
    angle -= 2.0 * M_PI;
  }

  while (angle < -M_PI) {
    angle += 2.0 * M_PI;
  }

  return angle;
}

void StuckRecoveryController::publishCommand(
  float speed,
  float acceleration,
  float steering_angle)
{
  const auto stamp = this->now();

  AckermannControlCommand msg;
  msg.stamp = stamp;

  msg.lateral.stamp = stamp;
  msg.lateral.steering_tire_angle = steering_angle;
  msg.lateral.steering_tire_rotation_rate = 2.0F;

  msg.longitudinal.stamp = stamp;
  msg.longitudinal.speed = speed;
  msg.longitudinal.acceleration = acceleration;

  control_pub_->publish(msg);
}

void StuckRecoveryController::publishGear(
  std::uint8_t command)
{
  GearCommand msg;
  msg.stamp = this->now();
  msg.command = command;

  gear_pub_->publish(msg);
}

}  // namespace stuck_recovery_controller

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  rclcpp::spin(
    std::make_shared<
      stuck_recovery_controller::StuckRecoveryController>());

  rclcpp::shutdown();
  return 0;
}