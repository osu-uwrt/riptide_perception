// Selector: decides, frame by frame, whether FoundationPose estimates or tracks.
//
// All decisions live in SelectorCore (plain C++, unit-testable). This node only
// does ROS I/O: each callback turns an incoming message into a core event, then
// performs the Action the core returns using the helpers below.
//
// Forked from NVIDIA's isaac_ros_foundationpose Selector (release-3.2, Apache-2.0).

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "message_filters/subscriber.h"
#include "message_filters/synchronizer.h"
#include "message_filters/sync_policies/exact_time.h"

#include "isaac_ros_managed_nitros/managed_nitros_message_filters_subscriber.hpp"
#include "isaac_ros_managed_nitros/managed_nitros_publisher.hpp"
#include "isaac_ros_nitros_image_type/nitros_image.hpp"
#include "isaac_ros_nitros_image_type/nitros_image_view.hpp"
#include "isaac_ros_tensor_list_interfaces/msg/tensor_list.hpp"

#include "foundationpose_selector/selector_core.hpp"

namespace riptide::foundationpose
{

namespace nitros = nvidia::isaac_ros::nitros;

using CameraInfo = sensor_msgs::msg::CameraInfo;
using Image = nitros::NitrosImage;
using ImagePub = nitros::ManagedNitrosPublisher<Image>;
using TensorList = isaac_ros_tensor_list_interfaces::msg::TensorList;
using Trigger = std_srvs::srv::Trigger;

class Selector : public rclcpp::Node
{
public:
  explicit Selector(const rclcpp::NodeOptions & options)
  : Node("selector", options),
    core_(
      declare_parameter<std::int64_t>("estimate_timeout_ms", 6000),
      declare_parameter<std::int64_t>("tracking_timeout_ms", 1000),
      declare_parameter<std::int64_t>("reset_period_ms", 0),
      declare_parameter<std::int64_t>("nudge_after_ms", 500))
  {
    const std::int64_t nudge_after_ms = get_parameter("nudge_after_ms").as_int();
    const std::int64_t tracking_timeout_ms = get_parameter("tracking_timeout_ms").as_int();
    if (nudge_after_ms <= 0 || nudge_after_ms >= tracking_timeout_ms) {
      throw std::invalid_argument(
        "nudge_after_ms (" + std::to_string(nudge_after_ms) +
        ") must be > 0 and less than tracking_timeout_ms (" + std::to_string(tracking_timeout_ms) +
        ")");
    }

    using std::placeholders::_1;
    using std::placeholders::_2;
    using std::placeholders::_3;

    // Estimator inputs. Its mask comes straight from yolo_2d (a launch remap), not from here.
    estimator_image_pub_ = std::make_shared<ImagePub>(
      this, "pose_estimation/image", nitros::nitros_image_rgb8_t::supported_type_name);
    estimator_depth_pub_ = std::make_shared<ImagePub>(
      this, "pose_estimation/depth_image", nitros::nitros_image_32FC1_t::supported_type_name);
    estimator_info_pub_ = create_publisher<CameraInfo>("pose_estimation/camera_info", 1);

    // Tracker inputs.
    tracker_image_pub_ = std::make_shared<ImagePub>(
      this, "tracking/image", nitros::nitros_image_rgb8_t::supported_type_name);
    tracker_depth_pub_ = std::make_shared<ImagePub>(
      this, "tracking/depth_image", nitros::nitros_image_32FC1_t::supported_type_name);
    tracker_info_pub_ = create_publisher<CameraInfo>("tracking/camera_info", 1);
    tracker_pose_pub_ = create_publisher<TensorList>("tracking/pose_input", 1);

    // Tells yolo_2d to produce a mask. Reliable, depth 1, volatile (the estimate_now contract).
    estimate_now_pub_ =
      create_publisher<std_msgs::msg::Empty>("estimate_now", rclcpp::QoS(1).reliable());

    // RGB + depth + camera_info with identical stamps arrive together as one frame.
    sync_ = std::make_shared<Sync>(SyncPolicy(20), image_sub_, depth_sub_, info_sub_);
    sync_->registerCallback(std::bind(&Selector::FrameCallback, this, _1, _2, _3));
    image_sub_.subscribe(this, "image");
    depth_sub_.subscribe(this, "depth_image");
    info_sub_.subscribe(this, "camera_info");

    estimator_pose_sub_ = create_subscription<TensorList>(
      "pose_estimation/pose_matrix_output", 1,
      std::bind(&Selector::EstimatorPoseCallback, this, _1));
    tracker_pose_sub_ = create_subscription<TensorList>(
      "tracking/pose_matrix_output", 1, std::bind(&Selector::TrackerPoseCallback, this, _1));

    // Ticks only check timeouts, so the period just sets their resolution.
    timer_ =
      create_wall_timer(std::chrono::milliseconds(100), std::bind(&Selector::TimerCallback, this));

    reset_srv_ =
      create_service<Trigger>("~/reset", std::bind(&Selector::ResetCallback, this, _1, _2));

    RCLCPP_INFO(get_logger(), "selector started in ESTIMATING");
  }

private:
  // ---------------------------------------------------------------------------
  // Callbacks: ask the core, then act on the returned Action.
  // ---------------------------------------------------------------------------

  void FrameCallback(
    const Image::ConstSharedPtr & image, const Image::ConstSharedPtr & depth,
    const CameraInfo::ConstSharedPtr & info)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    Action action = core_.ProcessFrame(StampNs(info->header.stamp), NowNs());
    switch (action) {
      case Action::kSendToEstimator:
        SendToEstimator(image, depth, info);
        break;
      case Action::kSendToTracker:
        SendToTracker(image, depth, info);
        break;
      case Action::kNudgeTracker:
        SendToTracker(image, depth, info);
        RCLCPP_WARN(
          get_logger(), "nudge: tracker result overdue after %.0f ms, sent frame %d.%09u",
          core_.last_nudge_wait_ns() / 1e6, info->header.stamp.sec, info->header.stamp.nanosec);
        break;
      default:
        break;
    }
  }

  void EstimatorPoseCallback(const TensorList::ConstSharedPtr & pose)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (core_.ProcessEstimatorPose(NowNs()) == Action::kStorePose) {
      StorePose(pose);
    }
  }

  void TrackerPoseCallback(const TensorList::ConstSharedPtr & pose)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (core_.ProcessTrackerPose(StampNs(pose->header.stamp)) == Action::kStorePose) {
      StorePose(pose);
    }
  }

  void TimerCallback()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (core_.ProcessTimer(NowNs()) == Action::kTriggerEstimate) {
      TriggerEstimate();
    }
  }

  void ResetCallback(
    const Trigger::Request::SharedPtr /*request*/, Trigger::Response::SharedPtr response)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (core_.ProcessReset(NowNs()) == Action::kTriggerEstimate) {
      TriggerEstimate();
      response->success = true;
      response->message = "re-estimating";
      return;
    }
    response->success = false;
    response->message = "already estimating";
  }

  // ---------------------------------------------------------------------------
  // Helpers: one per Action that does something
  // ---------------------------------------------------------------------------

  // Node clock, in nanoseconds. Pass as `now` to the core.
  std::int64_t NowNs()
  {
    return now().nanoseconds();
  }

  // A message stamp, in nanoseconds. Pass as `stamp` to the core.
  static std::int64_t StampNs(const builtin_interfaces::msg::Time & stamp)
  {
    return rclcpp::Time(stamp).nanoseconds();
  }

  // Action::kSendToEstimator
  void SendToEstimator(
    const Image::ConstSharedPtr & image, const Image::ConstSharedPtr & depth,
    const CameraInfo::ConstSharedPtr & info)
  {
    estimator_image_pub_->publish(*image);
    estimator_depth_pub_->publish(*depth);
    estimator_info_pub_->publish(*info);
  }

  // Action::kSendToTracker. The stored pose goes out restamped with this frame's
  // stamp: the tracker copies that stamp onto its output, which is how the
  // output can be matched to the in-flight frame.
  void SendToTracker(
    const Image::ConstSharedPtr & image, const Image::ConstSharedPtr & depth,
    const CameraInfo::ConstSharedPtr & info)
  {
    if (!pose_) {
      RCLCPP_ERROR(get_logger(), "tracking without a stored pose; tracking timeout will recover");
      return;
    }
    TensorList pose = *pose_;
    pose.header.stamp = info->header.stamp;
    tracker_pose_pub_->publish(pose);
    tracker_image_pub_->publish(*image);
    tracker_depth_pub_->publish(*depth);
    tracker_info_pub_->publish(*info);
  }

  // Action::kStorePose
  void StorePose(const TensorList::ConstSharedPtr & pose)
  {
    pose_ = pose;
    LogIfStateChanged();
  }

  // Action::kTriggerEstimate
  void TriggerEstimate()
  {
    estimate_now_pub_->publish(std_msgs::msg::Empty());
    RCLCPP_INFO(get_logger(), "estimate_now sent");
    LogIfStateChanged();
  }

  // Every state change comes with kStorePose or kTriggerEstimate, so the two
  // helpers above call this and the callbacks don't have to.
  void LogIfStateChanged()
  {
    const State state = core_.state();
    if (state != logged_state_) {
      RCLCPP_INFO(
        get_logger(), "state -> %s", state == State::kTracking ? "TRACKING" : "ESTIMATING");
      logged_state_ = state;
    }
  }

  // ---------------------------------------------------------------------------
  // Members
  // ---------------------------------------------------------------------------

  SelectorCore core_;
  State logged_state_ = State::kEstimating;
  TensorList::ConstSharedPtr pose_;  // latest accepted pose (estimator or tracker)
  std::mutex mutex_;                 // lock first thing in every callback

  std::shared_ptr<ImagePub> estimator_image_pub_;
  std::shared_ptr<ImagePub> estimator_depth_pub_;
  rclcpp::Publisher<CameraInfo>::SharedPtr estimator_info_pub_;

  std::shared_ptr<ImagePub> tracker_image_pub_;
  std::shared_ptr<ImagePub> tracker_depth_pub_;
  rclcpp::Publisher<CameraInfo>::SharedPtr tracker_info_pub_;
  rclcpp::Publisher<TensorList>::SharedPtr tracker_pose_pub_;

  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr estimate_now_pub_;

  nitros::message_filters::Subscriber<nitros::NitrosImageView> image_sub_;
  nitros::message_filters::Subscriber<nitros::NitrosImageView> depth_sub_;
  message_filters::Subscriber<CameraInfo> info_sub_;
  using SyncPolicy = message_filters::sync_policies::ExactTime<Image, Image, CameraInfo>;
  using Sync = message_filters::Synchronizer<SyncPolicy>;
  std::shared_ptr<Sync> sync_;

  rclcpp::Subscription<TensorList>::SharedPtr estimator_pose_sub_;
  rclcpp::Subscription<TensorList>::SharedPtr tracker_pose_sub_;

  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Service<Trigger>::SharedPtr reset_srv_;
};

}  // namespace riptide::foundationpose

RCLCPP_COMPONENTS_REGISTER_NODE(riptide::foundationpose::Selector)
