// Copyright 2023 Tier IV, Inc. All rights reserved.

#include <rclcpp/rclcpp.hpp>
#include <autoware_auto_planning_msgs/msg/trajectory.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <autoware_auto_mapping_msgs/msg/had_map_bin.hpp>
#include <deque>
#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_extension/utility/message_conversion.hpp>
#include <lanelet2_routing/RoutingGraph.h>
#include <lanelet2_traffic_rules/TrafficRulesFactory.h>

class DynamicTrajectoryGenerator : public rclcpp::Node
{
public:
  DynamicTrajectoryGenerator() : Node("dynamic_trajectory_generator_node")
  {
    const auto rb_qos = rclcpp::QoS(rclcpp::KeepLast(1)).durability_volatile().best_effort();
    pub_trajectory_ = this->create_publisher<autoware_auto_planning_msgs::msg::Trajectory>("trajectory", rb_qos);

    sub_kinematic_state_ = this->create_subscription<nav_msgs::msg::Odometry>(
      "/localization/kinematic_state", rclcpp::QoS(1),
      std::bind(&DynamicTrajectoryGenerator::onKinematicState, this, std::placeholders::_1));

    auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).transient_local().reliable();
    sub_vector_map_ = this->create_subscription<autoware_auto_mapping_msgs::msg::HADMapBin>(
      "/map/vector_map", map_qos,
      std::bind(&DynamicTrajectoryGenerator::onVectorMap, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(), "=== Dynamic Trajectory Generator Initialized ===");
    // ▼▼▼ ここにテスト用のログを追加します ▼▼▼
    RCLCPP_INFO(this->get_logger(), "!!! VSCODE EDIT TEST OK !!!");
  
  }

private:
  void onKinematicState(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    if (!is_map_ready_ || !lanelet_map_ptr_ || !routing_graph_ptr_) {
      return;
    }

    double x = msg->pose.pose.position.x;
    double y = msg->pose.pose.position.y;
    lanelet::BasicPoint2d search_point(x, y);

    auto nearest_lanelets = lanelet_map_ptr_->laneletLayer.nearest(search_point, 1);
    if (nearest_lanelets.empty()) return;

    lanelet::ConstLanelet current_lanelet = nearest_lanelets.front();

    // 距離計算用のラムダ関数
    auto calc_lane_length = [](const lanelet::ConstLanelet& lane) {
      double len = 0.0;
      auto cl = lane.centerline2d();
      for (size_t i = 1; i < cl.size(); ++i) {
        len += std::hypot(cl[i].x() - cl[i-1].x(), cl[i].y() - cl[i-1].y());
      }
      return len;
    };

    std::deque<lanelet::ConstLanelet> backward_lanelets;
    double backward_dist = 0.0;
    const double target_half_length = 75.0;

    lanelet::ConstLanelet prev_lane = current_lanelet;
    while (backward_dist < target_half_length) {
      auto previous = routing_graph_ptr_->previous(prev_lane);
      if (previous.empty()) break;
      prev_lane = previous.front();
      backward_lanelets.push_front(prev_lane);
      backward_dist += calc_lane_length(prev_lane);
    }

    std::vector<lanelet::ConstLanelet> forward_lanelets;
    double forward_dist = 0.0;
    lanelet::ConstLanelet next_lane = current_lanelet;
    while (forward_dist < target_half_length) {
      auto following = routing_graph_ptr_->following(next_lane);
      if (following.empty()) break;
      next_lane = following.front();
      forward_lanelets.push_back(next_lane);
      forward_dist += calc_lane_length(next_lane);
    }

    std::vector<lanelet::ConstLanelet> all_ordered_lanelets;
    all_ordered_lanelets.insert(all_ordered_lanelets.end(), backward_lanelets.begin(), backward_lanelets.end());
    all_ordered_lanelets.push_back(current_lanelet);
    all_ordered_lanelets.insert(all_ordered_lanelets.end(), forward_lanelets.begin(), forward_lanelets.end());

    std::vector<lanelet::BasicPoint2d> combined_centerline;
    double total_length = 0.0;

    for (const auto & lane : all_ordered_lanelets) {
      auto centerline = lane.centerline2d();
      for (size_t i = 0; i < centerline.size(); ++i) {
        if (!combined_centerline.empty() &&
            std::hypot(combined_centerline.back().x() - centerline[i].x(),
                       combined_centerline.back().y() - centerline[i].y()) < 0.1) {
          continue;
        }

        if (!combined_centerline.empty()) {
          auto p_prev = combined_centerline.back();
          total_length += std::hypot(centerline[i].x() - p_prev.x(), centerline[i].y() - p_prev.y());
        }

        combined_centerline.push_back(centerline[i]);
      }
    }

    if (combined_centerline.size() < 2) return;

    autoware_auto_planning_msgs::msg::Trajectory trajectory_msg;
    trajectory_msg.header.stamp = this->now();
    trajectory_msg.header.frame_id = "map";

    for (size_t i = 0; i < combined_centerline.size(); ++i) {
      autoware_auto_planning_msgs::msg::TrajectoryPoint point;
      point.pose.position.x = combined_centerline[i].x();
      point.pose.position.y = combined_centerline[i].y();
      point.longitudinal_velocity_mps = 2.0f;

      double yaw = 0.0;
      if (i + 1 < combined_centerline.size()) {
        double dx = combined_centerline[i + 1].x() - combined_centerline[i].x();
        double dy = combined_centerline[i + 1].y() - combined_centerline[i].y();
        yaw = std::atan2(dy, dx);
      } else if (i > 0) {
        double dx = combined_centerline[i].x() - combined_centerline[i - 1].x();
        double dy = combined_centerline[i].y() - combined_centerline[i - 1].y();
        yaw = std::atan2(dy, dx);
      }

      point.pose.orientation.w = std::cos(yaw / 2.0);
      point.pose.orientation.z = std::sin(yaw / 2.0);
      point.pose.orientation.x = 0.0;
      point.pose.orientation.y = 0.0;

      trajectory_msg.points.push_back(point);
    }

    pub_trajectory_->publish(trajectory_msg);

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
                         "[Publish] Symmetric Trajectory created! Total Length: %.1f m, Points: %zu",
                         total_length, trajectory_msg.points.size());
  }

  void onVectorMap(const autoware_auto_mapping_msgs::msg::HADMapBin::SharedPtr msg)
  {
    lanelet_map_ptr_ = std::make_shared<lanelet::LaneletMap>();
    lanelet::utils::conversion::fromBinMsg(*msg, lanelet_map_ptr_);

    lanelet::traffic_rules::TrafficRulesPtr traffic_rules =
      lanelet::traffic_rules::TrafficRulesFactory::create(
        lanelet::Locations::Germany, lanelet::Participants::Vehicle);
    
    routing_graph_ptr_ = lanelet::routing::RoutingGraph::build(*lanelet_map_ptr_, *traffic_rules);

    is_map_ready_ = true; 
    RCLCPP_INFO(this->get_logger(), "LaneletMap & RoutingGraph are successfully loaded!");
  }

  rclcpp::Publisher<autoware_auto_planning_msgs::msg::Trajectory>::SharedPtr pub_trajectory_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_kinematic_state_;
  rclcpp::Subscription<autoware_auto_mapping_msgs::msg::HADMapBin>::SharedPtr sub_vector_map_;

  lanelet::LaneletMapPtr lanelet_map_ptr_;
  lanelet::routing::RoutingGraphPtr routing_graph_ptr_;
  bool is_map_ready_ = false;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<DynamicTrajectoryGenerator>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}