// Example synthetic-graph tests: the harness builds a graph, optimizes it and reads it back, and
// a run is bit-for-bit repeatable (the bar plan.md sets for synthetic tests).

#include <gtest/gtest.h>

#include <vector>

#include <g2o/types/slam3d/edge_se3.h>

#include "dps_slam/odom_cov.hpp"
#include "g2o/g2o_edge_types.hpp"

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

// odom_covariance_mode drift_full (plan.md A1.4): every odometry edge of both graphs carries the
// information of driftToEdgeCov() between its two keyframes' P_drift, rotated into the first.
// The drift grows along the map's x 25 times faster than along y, so the edges of the loop's
// x-going and y-going sides see it along their body x and body y in turn.
size_t checkDriftEdges(
  GraphG2O & graph, const std::vector<synth::Pose> & odom, const synth::Cov6 & per_step,
  double floor, size_t & mismatched)
{
  std::vector<Eigen::Matrix<double, 6, 6>> infos;
  for (auto * e : graph.graph_->edges()) {
    if (auto * se3 = dynamic_cast<g2o::EdgeSE3 *>(e)) {infos.push_back(se3->information());}
  }
  auto index = [&](const synth::Pose & raw) -> long {
      for (size_t k = 0; k < odom.size(); ++k) {
        if (odom[k].translation() == raw.translation()) {return static_cast<long>(k);}
      }
      return -1;
    };
  const auto raws = graph.getOdomKeyframeRawPoses();
  size_t checked = 0;
  for (size_t n = 1; n < raws.size(); ++n) {
    const long i = index(raws[n - 1]), j = index(raws[n]);
    if (i < 0 || j < 0) {continue;}  // the graph's anchors at the origin
    const Eigen::Matrix<double, 6, 6> expected = g2o_custom::se3InformationFromCovariance(
      dps_slam::driftToEdgeCov(i * per_step, j * per_step, raws[n - 1].rotation(), floor));
    bool found = false;
    for (const auto & info : infos) {
      if ((info - expected).norm() <= 1e-9 * expected.norm()) {found = true; break;}
    }
    mismatched += found ? 0 : 1;
    ++checked;
  }
  return checked;
}

TEST(SyntheticWorld, DriftFullOdometryEdges)
{
  synth::Cov6 per_step = synth::Cov6::Zero();
  per_step.diagonal() << 2.5e-5, 1e-6, 1e-6, 1e-7, 1e-7, 4e-7;
  OptimizerG2OParameters params = synth::realParameters();
  params.odom_covariance_mode = "drift_full";
  params.odom_drift_covariance_floor = 1e-8;
  synth::Run run(params);
  run.drift_per_step_ = per_step;
  const auto odom = synth::withYawDrift(kTruth, 2e-3);
  run.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});

  size_t main_bad = 0, temp_bad = 0;
  const size_t main_n = checkDriftEdges(*run.optimizer().main_graph, odom, per_step, 1e-8, main_bad);
  const size_t temp_n = checkDriftEdges(*run.optimizer().temp_graph, odom, per_step, 1e-8, temp_bad);
  EXPECT_GT(main_n, 25u);
  EXPECT_EQ(main_bad, 0u) << "of " << main_n << " main-graph odometry edges";
  EXPECT_GT(temp_n, 0u);
  EXPECT_EQ(temp_bad, 0u) << "of " << temp_n << " temp-graph odometry edges";

  // And the corrections still work with these weights.
  const Matched kf = matchKeyframes(run, kTruth, odom);
  EXPECT_LT(maxPositionError(kf.slam, kf.truth), 0.25 * maxPositionError(kf.raw, kf.truth));
  std::cout << "drift_full: " << main_n << " main and " << temp_n << " temp edges checked; max "
            << "keyframe error " << maxPositionError(kf.slam, kf.truth) << " m" << std::endl;
}

// The message's covariance stays the default: no mode and no drift is the run before A1.4.
TEST(SyntheticWorld, DriftIsIgnoredOutsideDriftFull)
{
  synth::Cov6 per_step = synth::Cov6::Zero();
  per_step.diagonal() << 2.5e-5, 1e-6, 1e-6, 1e-7, 1e-7, 4e-7;
  const auto odom = synth::withYawDrift(kTruth, 2e-3);
  synth::Run plain, with_drift;
  with_drift.drift_per_step_ = per_step;
  plain.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});
  with_drift.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});
  const auto a = plain.keyframePoses(), b = with_drift.keyframePoses();
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_TRUE(a[i].matrix() == b[i].matrix()) << "keyframe " << i;
  }
}

}  // namespace
