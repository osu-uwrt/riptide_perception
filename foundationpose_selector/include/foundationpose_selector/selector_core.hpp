#pragma once

#include <cstdint>
#include <optional>

namespace riptide::foundationpose
{

enum class State
{
  kTracking,
  kEstimating
};

enum class Action
{
  kDoNothing,
  kSendToEstimator,
  kSendToTracker,
  kStorePose,
  kTriggerEstimate
};

class SelectorCore
{
public:
  SelectorCore(
    std::int64_t estimate_timeout_ms, std::int64_t tracking_timeout_ms,
    std::int64_t reset_period_ms);
  State state() const;
  Action ProcessFrame(std::int64_t stamp, std::int64_t now);
  Action ProcessEstimatorPose(std::int64_t now);
  Action ProcessTrackerPose(std::int64_t stamp);
  Action ProcessTimer(std::int64_t now);
  Action ProcessReset(std::int64_t now);

private:
  Action EnterEstimating(std::int64_t now);

  State state_ = State::kEstimating;
  std::optional<std::int64_t> in_flight_;

  const std::int64_t estimate_timeout_ns_;
  const std::int64_t tracking_timeout_ns_;
  const std::int64_t reset_period_ns_;

  std::optional<std::int64_t> trigger_sent_at_;
  std::int64_t in_flight_sent_at_ = 0;
  std::int64_t tracking_started_at_ = 0;
};

}  // namespace riptide::foundationpose
