#include "foundationpose_selector/selector_core.hpp"

namespace riptide::foundationpose
{
SelectorCore::SelectorCore(
  std::int64_t estimate_timeout_ms, std::int64_t tracking_timeout_ms, std::int64_t reset_period_ms,
  std::int64_t nudge_after_ms)
: estimate_timeout_ns_(estimate_timeout_ms * 1'000'000),
  tracking_timeout_ns_(tracking_timeout_ms * 1'000'000),
  reset_period_ns_(reset_period_ms * 1'000'000),
  nudge_after_ns_(nudge_after_ms * 1'000'000)
{
}

std::int64_t SelectorCore::last_nudge_wait_ns() const
{
  return last_nudge_wait_ns_;
}

State SelectorCore::state() const
{
  return state_;
}

Action SelectorCore::ProcessFrame(std::int64_t stamp, std::int64_t now)
{
  switch (state_) {
    case State::kEstimating:
      return Action::kSendToEstimator;
    case State::kTracking:
      if (in_flight_.sent_at.size() == 0) {
        in_flight_.stamp.push_back(stamp);
        in_flight_.sent_at.push_back(now);
        return Action::kSendToTracker;
      } else if (
        now - in_flight_.sent_at.front() >= nudge_after_ns_ && in_flight_.stamp.size() < 2) {
        last_nudge_wait_ns_ = now - in_flight_.sent_at.front();
        in_flight_.stamp.push_back(stamp);
        in_flight_.sent_at.push_back(now);
        return Action::kNudgeTracker;
      } else {
        return Action::kDoNothing;
      }
  }
  return Action::kDoNothing;
}

Action SelectorCore::ProcessEstimatorPose(std::int64_t now)
{
  if (state_ == State::kEstimating) {
    state_ = State::kTracking;
    tracking_started_at_ = now;
    return Action::kStorePose;
  }
  return Action::kDoNothing;
}

Action SelectorCore::ProcessTrackerPose(std::int64_t stamp)
{
  if (in_flight_.stamp.size() != 0) {
    if (in_flight_.stamp.front() == stamp) {
      in_flight_.stamp.pop_front();
      in_flight_.sent_at.pop_front();
      return Action::kStorePose;
    } else if (in_flight_.stamp.back() == stamp) {
      in_flight_.stamp.clear();
      in_flight_.sent_at.clear();
      return Action::kStorePose;
    }
  }
  return Action::kDoNothing;
}

Action SelectorCore::ProcessTimer(std::int64_t now)
{
  switch (state_) {
    case State::kEstimating:
      if (!trigger_sent_at_ || now - *trigger_sent_at_ >= estimate_timeout_ns_) {
        trigger_sent_at_ = now;
        return Action::kTriggerEstimate;
      }
      return Action::kDoNothing;
    case State::kTracking:
      if (
        in_flight_.stamp.size() != 0 && now - in_flight_.sent_at.front() >= tracking_timeout_ns_) {
        return EnterEstimating(now);
      }
      if (reset_period_ns_ > 0 && now - tracking_started_at_ >= reset_period_ns_) {
        return EnterEstimating(now);
      }
      return Action::kDoNothing;
  }
  return Action::kDoNothing;
}

Action SelectorCore::ProcessReset(std::int64_t now)
{
  switch (state_) {
    case State::kEstimating:
      return Action::kDoNothing;
    case State::kTracking:
      return EnterEstimating(now);
  }
  return Action::kDoNothing;
}

Action SelectorCore::EnterEstimating(std::int64_t now)
{
  state_ = State::kEstimating;
  in_flight_.stamp.clear();
  in_flight_.sent_at.clear();
  trigger_sent_at_ = now;
  return Action::kTriggerEstimate;
}
}  // namespace riptide::foundationpose
