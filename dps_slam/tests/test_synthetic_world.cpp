// Example synthetic-graph tests: the harness builds a graph, optimizes it and reads it back, and
// a run is bit-for-bit repeatable (the bar plan.md sets for synthetic tests).

#include <gtest/gtest.h>

#include <vector>

#include "synthetic_world.hpp"

namespace
{

double maxPositionError(const std::vector<synth::Pose> & a, const std::vector<synth::Pose> & b)
{
  double worst = 0.0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    worst = std::max(worst, (a[i].translation() - b[i].translation()).norm());
  }
  return worst;
}

// The main graph's keyframes and the true poses at the same raw (odometry) poses, without the
// graph's anchor nodes (raw pose at the odometry origin, which the trajectory never visits).
struct Matched
{
  std::vector<synth::Pose> slam, raw, truth;
};

Matched matchKeyframes(
  synth::Run & run, const std::vector<synth::Pose> & truth, const std::vector<synth::Pose> & odom)
{
  Matched out;
  const auto slam = run.keyframePoses();
  const auto raws = run.keyframeRawPoses();
  for (size_t i = 0; i < raws.size() && i < slam.size(); ++i) {
    const auto & raw = raws[i];
    if (raw.translation().isZero()) {continue;}
    size_t best = 0;
    for (size_t k = 0; k < odom.size(); ++k) {
      if ((odom[k].translation() - raw.translation()).norm() <
        (odom[best].translation() - raw.translation()).norm())
      {
        best = k;
      }
    }
    out.slam.push_back(slam[i]);
    out.raw.push_back(raw);
    out.truth.push_back(truth[best]);
  }
  return out;
}

const std::vector<synth::Pose> kTruth = synth::rectangleLoop(2.0, 1.5, 8.0, 4.5, 1.0, 0.1);
const std::vector<synth::Wall> kRoom = synth::room(10.0, 6.0);

TEST(SyntheticWorld, PerfectDataGivesTheTruthBack)
{
  synth::Run run;
  run.drive(kTruth, kTruth, kRoom);

  const Matched kf = matchKeyframes(run, kTruth, kTruth);
  ASSERT_GT(kf.slam.size(), 30u);  // 18 m loop, a keyframe every 0.5 m
  EXPECT_LT(maxPositionError(kf.slam, kf.truth), 1e-6);
  for (const auto & w : kRoom) {
    auto est = run.wall(w.id);
    ASSERT_TRUE(est.has_value()) << w.id << " never reached the main graph";
    auto [angle, distance] = synth::planeError(*est, w.plane);
    EXPECT_LT(angle, 1e-6) << w.id;
    EXPECT_LT(distance, 1e-6) << w.id;
  }
  EXPECT_LT(run.health().total.chi2, 1e-9);
}

TEST(SyntheticWorld, WallsCorrectYawDrift)
{
  const auto odom = synth::withYawDrift(kTruth, 2e-3);  // ~20 deg over the loop
  synth::Run run;
  run.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});

  const Matched kf = matchKeyframes(run, kTruth, odom);
  const double raw_error = maxPositionError(kf.raw, kf.truth);
  const double slam_error = maxPositionError(kf.slam, kf.truth);
  EXPECT_GT(raw_error, 1.0);                // the drift is real
  EXPECT_LT(slam_error, 0.25 * raw_error);  // and the walls take most of it out
  std::cout << "max keyframe error: odometry " << raw_error << " m, slam " << slam_error
            << " m; chi2/dim " << run.health().total.perDim() << std::endl;
}

TEST(SyntheticWorld, RunsAreBitForBitRepeatable)
{
  const auto odom = synth::withYawDrift(kTruth, 2e-3);
  synth::Run a, b;
  a.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});
  b.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});
  const auto pa = a.keyframePoses(), pb = b.keyframePoses();
  ASSERT_EQ(pa.size(), pb.size());
  for (size_t i = 0; i < pa.size(); ++i) {
    EXPECT_TRUE(pa[i].matrix() == pb[i].matrix()) << "keyframe " << i;
  }
  EXPECT_EQ(a.health().total.chi2, b.health().total.chi2);
}

}  // namespace
