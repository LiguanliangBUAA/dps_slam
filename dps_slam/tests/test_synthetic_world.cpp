// Example synthetic-graph tests: the harness builds a graph, optimizes it and reads it back, and
// a run is bit-for-bit repeatable (the bar plan.md sets for synthetic tests).

#include <gtest/gtest.h>
#include <algorithm>
#include <random>
#include <set>

#include <iostream>
#include <map>
#include <memory>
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

// A3.7: a floor on the merged wall edges' distance std (3-4 cm on the lab bag, where odometry hardly
// drifts) must leave the walls able to take real drift out.
TEST(SyntheticWorld, WallsCorrectYawDriftWithDistanceFloor)
{
  const auto odom = synth::withYawDrift(kTruth, 2e-3);
  for (double floor : {0.0, 0.03, 0.04}) {
    OptimizerG2OParameters params = synth::realParameters();
    params.wall_merge_distance_floor_m = floor;
    synth::Run run(params);
    run.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});
    const Matched kf = matchKeyframes(run, kTruth, odom);
    const double raw_error = maxPositionError(kf.raw, kf.truth);
    const double slam_error = maxPositionError(kf.slam, kf.truth);
    std::cout << "distance floor " << floor << " m: max keyframe error odometry " << raw_error <<
      " m, slam " << slam_error << " m" << std::endl;
    EXPECT_LT(slam_error, 0.25 * raw_error) << floor;
  }
}

// optimizer_gain_threshold stops LM early: fewer iterations, the drift still taken out.
TEST(SyntheticWorld, GainThresholdStopsEarly)
{
  const auto odom = synth::withYawDrift(kTruth, 2e-3);
  double error[2];
  long iterations[2];
  for (int k = 0; k < 2; ++k) {
    OptimizerG2OParameters params = synth::realParameters();
    params.optimizer_gain_threshold = k ? 1e-3 : 0.0;
    synth::Run run(params);
    iterations[k] = 0;
    for (size_t i = 0; i < kTruth.size(); ++i) {
      if (run.odometry(odom[i])) {iterations[k] += run.optimizer().main_graph->lastIterations();}
      std::vector<std::pair<std::string, g2o::Plane3D>> seen;
      for (const auto & w : kRoom) {
        const g2o::Plane3D body = kTruth[i].inverse() * w.plane;
        if (std::abs(body.distance()) <= 8.0) {seen.emplace_back(w.id, body);}
      }
      run.detections(seen);
    }
    const Matched kf = matchKeyframes(run, kTruth, odom);
    error[k] = maxPositionError(kf.slam, kf.truth);
  }
  std::cout << "gain threshold off: " << iterations[0] << " iterations, max error " << error[0] <<
    " m; 1e-3: " << iterations[1] << ", " << error[1] << " m" << std::endl;
  EXPECT_LT(iterations[1], iterations[0]);
  EXPECT_LT(error[1], error[0] + 0.02);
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

// The marginals the gate reads, on a wall seen once from keyframe 1: predicted from keyframe 1
// again, the observation's covariance is R (the plane follows the keyframe), so S = 2 R; it is
// far more without the keyframe-plane cross block. From keyframe 2, the odometry edge adds its
// own.
TEST(SyntheticWorld, GateMarginalsKeepTheCrossBlock)
{
  GraphG2O graph("gate");
  graph.initGraph();
  dps_slam::GateConfig gate;
  gate.enable = true;
  graph.setGate(gate);
  synth::Cov6 c = synth::Cov6::Zero();
  c.diagonal() << 4e-4, 4e-4, 1e-4, 1e-5, 1e-5, 4e-4;
  const synth::Pose kf1 = synth::pose(1.0, 0.0, 0.0, 0.1);
  graph.addNewKeyframe(kf1, kf1, c);
  const Eigen::Matrix3d R = Eigen::Vector3d(1e-4, 1e-4, 4e-4).asDiagonal();
  const g2o::Plane3D world(Eigen::Vector4d(1.0, 0.0, 0.0, -4.0));
  auto observe = [&](const synth::Pose & from, double offset) {
      OdometryInfo info;
      info.map_ref = from;
      g2o::Plane3D body = from.inverse() * world;
      body.oplus(Eigen::Vector3d(0.0, 0.0, offset));
      auto * det = new ObjectDetectionPlane("w", body, R, false);
      det->prepareMeasurements(info);
      graph.addNewObjectDetection(det);
    };
  observe(kf1, 0.0);
  ASSERT_TRUE(graph.optimizeGraph());
  ASSERT_GE(graph.cacheMarginals({"w"}), 0.0);
  const size_t edges = graph.graph_->edges().size();

  observe(kf1, 0.5);
  auto records = graph.takeGateRecords();
  ASSERT_EQ(records.size(), 1u);
  EXPECT_TRUE(records[0].rejected);
  EXPECT_EQ(graph.graph_->edges().size(), edges);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(records[0].S_diag(i), 2.0 * R(i, i), 0.01 * R(i, i)) << i;
  }
  EXPECT_NEAR(records[0].d2, 0.25 / (2.0 * R(2, 2)), 0.01 * 0.25 / (2.0 * R(2, 2)));

  const synth::Pose inc2 = synth::pose(0.5, 0.2, 0.0, 0.3);
  graph.addNewKeyframe(kf1 * inc2, inc2, c);
  ASSERT_TRUE(graph.optimizeGraph());
  ASSERT_GE(graph.cacheMarginals({"w"}), 0.0);
  observe(kf1 * inc2, 0.0);
  records = graph.takeGateRecords();
  ASSERT_EQ(records.size(), 1u);
  EXPECT_FALSE(records[0].rejected);
  EXPECT_LT(records[0].d2, 1e-6);
  synth::Cov6 c_mqt = c;
  c_mqt.bottomRows<3>() *= 0.5;
  c_mqt.rightCols<3>() *= 0.5;
  const auto expected = dps_slam::wallInnovation(
    kf1, inc2, c_mqt, world, Eigen::Matrix<double, 9, 9>::Zero(), (kf1 * inc2).inverse() * world,
    R);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(records[0].S_diag(i), expected.S(i, i) + R(i, i), 0.01 * expected.S(i, i)) << i;
  }
  EXPECT_EQ(graph.takeGateUntested(), 0);

  // As the optimizer merges: the next keyframe is in, not optimized yet. Its pose is predicted
  // from keyframe 2's through the odometry edge, which adds its covariance to R and to that of
  // keyframe 2 and the plane.
  ASSERT_TRUE(graph.optimizeGraph());
  const synth::Pose kf3 = kf1 * inc2 * inc2;
  graph.addNewKeyframe(kf3, inc2, c);
  ASSERT_GE(graph.cacheMarginals({"w"}), 0.0);
  observe(kf3, 0.0);
  records = graph.takeGateRecords();
  ASSERT_EQ(records.size(), 1u);
  EXPECT_FALSE(records[0].rejected);
  EXPECT_LT(records[0].d2, 1e-6);
  const auto increment_only = dps_slam::wallInnovation(
    kf1 * inc2, inc2, c_mqt, world, Eigen::Matrix<double, 9, 9>::Zero(), kf3.inverse() * world, R);
  for (int i = 0; i < 3; ++i) {
    EXPECT_GT(records[0].S_diag(i), increment_only.S(i, i)) << i;
  }
  // Yaw and position drift, which elevation hardly has.
  EXPECT_GT(increment_only.S(0, 0), 1.2 * R(0, 0));
  EXPECT_GT(increment_only.S(2, 2), 1.2 * R(2, 2));
  EXPECT_EQ(graph.takeGateUntested(), 0);
  // Marginals of other walls only: untested.
  ASSERT_TRUE(graph.optimizeGraph());
  graph.addNewKeyframe(kf3 * inc2, inc2, c);
  ASSERT_GE(graph.cacheMarginals({"other"}), 0.0);
  observe(kf3 * inc2, 0.0);
  EXPECT_TRUE(graph.takeGateRecords().empty());
  EXPECT_EQ(graph.takeGateUntested(), 1);
}

// A wall seen 50 cm off from keyframe 1 on (struct_slam matched another wall to it): rejected
// twice, the third rejection starts w/1, and from then on each observation goes to the node it
// fits.
TEST(SyntheticWorld, GateSplitsAWallRejectedThreeTimesInARow)
{
  GraphG2O graph("split");
  graph.initGraph();
  dps_slam::GateConfig gate;
  gate.enable = true;
  gate.split_after = 3;
  graph.setGate(gate);
  synth::Cov6 c = synth::Cov6::Zero();
  c.diagonal() << 4e-4, 4e-4, 1e-4, 1e-5, 1e-5, 4e-4;
  const Eigen::Matrix3d R = Eigen::Vector3d(1e-4, 1e-4, 4e-4).asDiagonal();
  const g2o::Plane3D world(Eigen::Vector4d(1.0, 0.0, 0.0, -4.0));
  auto observe = [&](const synth::Pose & from, double offset) {
      OdometryInfo info;
      info.map_ref = from;
      g2o::Plane3D body = from.inverse() * world;
      body.oplus(Eigen::Vector3d(0.0, 0.0, offset));
      auto * det = new ObjectDetectionPlane("w", body, R, false);
      det->prepareMeasurements(info);
      graph.addNewObjectDetection(det);
    };
  synth::Pose kf = synth::pose(1.0, 0.0, 0.0, 0.0);
  graph.addNewKeyframe(kf, kf, c);
  observe(kf, 0.0);
  ASSERT_TRUE(graph.optimizeGraph());
  const synth::Pose step = synth::pose(0.2, 0.0, 0.0, 0.0);
  const std::vector<double> offsets = {0.5, 0.5, 0.5, 0.5, 0.0, 0.5};
  std::vector<dps_slam::GateRecord> seen;
  for (double offset : offsets) {
    kf = kf * step;
    graph.addNewKeyframe(kf, step, c);
    ASSERT_GE(graph.cacheMarginals({"w"}), 0.0);
    observe(kf, offset);
    const auto records = graph.takeGateRecords();
    ASSERT_EQ(records.size(), 1u);
    seen.push_back(records[0]);
    ASSERT_TRUE(graph.optimizeGraph());
  }
  EXPECT_EQ(graph.takeGateUntested(), 0);
  for (int i = 0; i < 3; ++i) {EXPECT_TRUE(seen[i].rejected) << i;}
  EXPECT_FALSE(seen[1].split);
  EXPECT_TRUE(seen[2].split);
  EXPECT_EQ(seen[2].node, "w/1");
  EXPECT_FALSE(seen[3].rejected);
  EXPECT_EQ(seen[3].node, "w/1");
  EXPECT_FALSE(seen[4].rejected);
  EXPECT_EQ(seen[4].node, "w");
  EXPECT_FALSE(seen[5].rejected);
  EXPECT_EQ(seen[5].node, "w/1");
  const auto nodes = graph.getObjectNodes();
  ASSERT_EQ(nodes.count("w/1"), 1u);
  auto * w = dynamic_cast<GraphNodePlane *>(nodes.at("w"));
  auto * w1 = dynamic_cast<GraphNodePlane *>(nodes.at("w/1"));
  ASSERT_TRUE(w && w1);
  EXPECT_NEAR(w->getPlane().distance(), 4.0, 0.01);
  EXPECT_NEAR(w1->getPlane().distance(), 4.5, 0.01);
}

// A3.5: with huber_delta_by_dof every edge's Huber delta is sqrt(chi2(its dof, 0.95)) (an odometry
// edge's 3.55, a wall's 2.80); without, the one robust_kernel_delta.
TEST(SyntheticWorld, HuberDeltaFollowsTheEdgeDof)
{
  for (bool by_dof : {false, true}) {
    GraphG2O graph("huber");
    graph.initGraph();
    graph.setRobustKernelDelta(3.0);
    graph.setHuberDeltaByDof(by_dof);
    synth::Cov6 c = synth::Cov6::Zero();
    c.diagonal() << 4e-4, 4e-4, 1e-4, 1e-5, 1e-5, 4e-4;
    const synth::Pose kf = synth::pose(1.0, 0.0, 0.0, 0.0);
    graph.addNewKeyframe(kf, kf, c);
    OdometryInfo info;
    info.map_ref = kf;
    const g2o::Plane3D world(Eigen::Vector4d(1.0, 0.0, 0.0, -4.0));
    auto * det = new ObjectDetectionPlane(
      "w", kf.inverse() * world, Eigen::Matrix3d::Identity() * 1e-4, false);
    det->prepareMeasurements(info);
    graph.addNewObjectDetection(det);
    std::set<int> dims;
    for (auto * hyper_edge : graph.graph_->edges()) {
      auto * e = static_cast<g2o::OptimizableGraph::Edge *>(hyper_edge);
      if (!e->robustKernel()) {continue;}
      dims.insert(e->dimension());
      const double expected = by_dof ? dps_slam::huberDelta(e->dimension()) : 3.0;
      EXPECT_DOUBLE_EQ(e->robustKernel()->delta(), expected) << by_dof << " dim " << e->dimension();
    }
    EXPECT_EQ(dims.count(6), 1u) << by_dof;
    EXPECT_EQ(dims.count(3), 1u) << by_dof;
  }
}

// A split wall seen just the once: taken out split_confirm_keyframes later, and the next split of
// the same wall gets a name of its own.
TEST(SyntheticWorld, GatePrunesASplitWallSeenOnce)
{
  GraphG2O graph("prune");
  graph.initGraph();
  dps_slam::GateConfig gate;
  gate.enable = true;
  gate.split_after = 3;
  gate.split_confirm_keyframes = 3;
  graph.setGate(gate);
  synth::Cov6 c = synth::Cov6::Zero();
  c.diagonal() << 4e-4, 4e-4, 1e-4, 1e-5, 1e-5, 4e-4;
  const Eigen::Matrix3d R = Eigen::Vector3d(1e-4, 1e-4, 4e-4).asDiagonal();
  const g2o::Plane3D world(Eigen::Vector4d(1.0, 0.0, 0.0, -4.0));
  auto observe = [&](const synth::Pose & from, double offset) {
      OdometryInfo info;
      info.map_ref = from;
      g2o::Plane3D body = from.inverse() * world;
      body.oplus(Eigen::Vector3d(0.0, 0.0, offset));
      auto * det = new ObjectDetectionPlane("w", body, R, false);
      det->prepareMeasurements(info);
      graph.addNewObjectDetection(det);
    };
  synth::Pose kf = synth::pose(1.0, 0.0, 0.0, 0.0);
  graph.addNewKeyframe(kf, kf, c);
  observe(kf, 0.0);
  ASSERT_TRUE(graph.optimizeGraph());
  const synth::Pose step = synth::pose(0.2, 0.0, 0.0, 0.0);
  const std::vector<double> offsets = {0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5};
  std::vector<dps_slam::GateRecord> seen;
  int split_vertex = -1;
  int pruned = 0;
  for (double offset : offsets) {
    kf = kf * step;
    graph.addNewKeyframe(kf, step, c);
    ASSERT_GE(graph.cacheMarginals({"w"}), 0.0);
    observe(kf, offset);
    const auto records = graph.takeGateRecords();
    ASSERT_EQ(records.size(), 1u);
    seen.push_back(records[0]);
    if (records[0].node == "w/1" && records[0].split) {
      split_vertex = graph.getObjectNodes().at("w/1")->getVertex()->id();
    }
    ASSERT_TRUE(graph.optimizeGraph());
    pruned += graph.takeGatePruned();
  }
  EXPECT_TRUE(seen[2].split);
  EXPECT_EQ(seen[2].node, "w/1");
  for (int i = 3; i < 7; ++i) {
    EXPECT_FALSE(seen[i].rejected) << i;
    EXPECT_EQ(seen[i].node, "w") << i;
  }
  EXPECT_TRUE(seen[9].split);
  EXPECT_EQ(seen[9].node, "w/2");
  EXPECT_EQ(pruned, 1);
  const auto nodes = graph.getObjectNodes();
  EXPECT_EQ(nodes.count("w/1"), 0u);
  EXPECT_EQ(nodes.count("w/2"), 1u);
  ASSERT_GE(split_vertex, 0);
  EXPECT_EQ(graph.graph_->vertex(split_vertex), nullptr);
  // Its edge's wrapper went too: every one left wraps a distinct edge of the graph (a stale one
  // would wrap a deleted edge, or one a later edge took the memory of).
  std::set<g2o::HyperGraph::Edge *> wrapped;
  for (auto * e : graph.getEdges()) {
    EXPECT_EQ(graph.graph_->edges().count(e->getEdge()), 1u);
    EXPECT_TRUE(wrapped.insert(e->getEdge()).second);
  }
  for (auto * e : graph.graph_->edges()) {
    for (auto * v : e->vertices()) {EXPECT_NE(v->id(), split_vertex);}
  }
}

// A3.4: one wall observation 30 cm off, which nothing gates (gate off). Over outlier_chi2 after
// the optimization it is added in and the next one, it is switched off at the third, and the
// keyframe it hangs on goes back to the truth.
TEST(SyntheticWorld, OutlierEdgeSwitchedOffAtTheThirdOptimization)
{
  GraphG2O graph("outliers");
  graph.initGraph();
  dps_slam::OutlierConfig outliers;
  outliers.enable = true;
  graph.setOutlierRemoval(outliers);
  synth::Cov6 c = synth::Cov6::Zero();
  c.diagonal() << 4e-4, 4e-4, 1e-4, 1e-5, 1e-5, 4e-4;
  const Eigen::Matrix3d R = Eigen::Vector3d(1e-4, 1e-4, 4e-4).asDiagonal();
  const std::vector<std::pair<std::string, g2o::Plane3D>> walls = {
    {"w", g2o::Plane3D(Eigen::Vector4d(1.0, 0.0, 0.0, -4.0))},
    {"v", g2o::Plane3D(Eigen::Vector4d(0.0, 1.0, 0.0, -3.0))}};
  auto observe = [&](const synth::Pose & from, double offset) {
      OdometryInfo info;
      info.map_ref = from;
      for (const auto & w : walls) {
        g2o::Plane3D body = from.inverse() * w.second;
        if (w.first == "w") {body.oplus(Eigen::Vector3d(0.0, 0.0, offset));}
        auto * det = new ObjectDetectionPlane(w.first, body, R, false);
        det->prepareMeasurements(info);
        graph.addNewObjectDetection(det);
      }
    };
  synth::Pose kf = synth::pose(1.0, 0.0, 0.0, 0.0);
  graph.addNewKeyframe(kf, kf, c);
  observe(kf, 0.0);
  ASSERT_TRUE(graph.optimizeGraph());
  const synth::Pose step = synth::pose(0.2, 0.0, 0.0, 0.0);
  g2o_custom::EdgeSE3Plane3D * outlier = nullptr;
  synth::Pose outlier_truth;
  std::vector<int> levels;
  double shift_before = 0.0;
  auto off_truth = [&]() {
      const auto * v = static_cast<g2o::VertexSE3 *>(outlier->vertex(0));
      return (v->estimate().translation() - outlier_truth.translation()).norm();
    };
  for (int k = 0; k < 6; ++k) {
    kf = kf * step;
    graph.addNewKeyframe(kf, step, c);
    observe(kf, k == 1 ? 0.3 : 0.0);
    if (k == 1) {
      // The "w" edge: added before "v"'s, the second last.
      const auto edges = graph.getEdges();
      outlier = dynamic_cast<g2o_custom::EdgeSE3Plane3D *>(edges[edges.size() - 2]->getEdge());
      outlier_truth = kf;
    }
    ASSERT_TRUE(graph.optimizeGraph());
    if (outlier) {
      levels.push_back(outlier->level());
      if (levels.size() == 1u) {
        shift_before = off_truth();
      }
    }
  }
  ASSERT_NE(outlier, nullptr);
  ASSERT_EQ(levels.size(), 5u);
  EXPECT_EQ(levels[0], 0);
  EXPECT_EQ(levels[1], 0);
  EXPECT_EQ(levels[2], 1);
  EXPECT_EQ(levels[4], 1);
  const auto records = graph.takeOutlierRecords();
  ASSERT_EQ(records.size(), 1u);
  EXPECT_EQ(records[0].node, "w");
  EXPECT_GT(records[0].chi2, outliers.chi2);
  const double shift_after = off_truth();
  EXPECT_GT(shift_before, 0.01);
  EXPECT_LT(shift_after, 1e-3);
  int off = 0;
  for (auto * e : graph.graph_->edges()) {
    off += static_cast<g2o::OptimizableGraph::Edge *>(e)->level() != 0 ? 1 : 0;
  }
  EXPECT_EQ(off, 1);
  std::cout << "outlier keyframe off the truth: " << shift_before << " m, then " << shift_after
            << " m; edge chi2 " << records[0].chi2 << std::endl;
}

// One wall seen 50 cm off for 3 m of the loop: with the gate its merged edges are rejected, then
// split off into a node of their own, and the trajectory keeps the truth. The offset starts and
// ends at keyframes here; a temp graph that saw the wall both ways would average the two in the
// temp graph, which is not gated, and its edge would pass a few cm off (k in [60, 66) does that:
// the error only drops from 1.6 to 1.3 cm).
TEST(SyntheticWorld, GateRejectsAWallOffBy50cm)
{
  auto run_with = [](bool gate_on, OptimizerG2O::GateCounts & counts) {
      OptimizerG2OParameters p = synth::realParameters();
      p.gate_enable = gate_on;
      synth::Run run(p);
      for (size_t k = 0; k < kTruth.size(); ++k) {
        run.odometry(kTruth[k]);
        std::vector<std::pair<std::string, g2o::Plane3D>> seen;
        for (const auto & w : kRoom) {
          g2o::Plane3D body = kTruth[k].inverse() * w.plane;
          if (std::abs(body.distance()) > 8.0) {continue;}
          if (w.id == "wall_x1" && k >= 60 && k < 90) {body.oplus(Eigen::Vector3d(0, 0, 0.5));}
          seen.emplace_back(w.id, body);
        }
        run.detections(seen);
      }
      counts = run.optimizer().gateCounts();
      const Matched kf = matchKeyframes(run, kTruth, kTruth);
      return maxPositionError(kf.slam, kf.truth);
    };
  OptimizerG2O::GateCounts off, on;
  const double error_off = run_with(false, off);
  const double error_on = run_with(true, on);
  EXPECT_EQ(off.tested, 0);
  EXPECT_GT(on.tested, 50);
  EXPECT_GE(on.rejected, 3);
  EXPECT_GE(on.split, 1);
  EXPECT_GT(error_off, 0.01);
  EXPECT_LT(error_on, 0.1 * error_off);
  std::cout << "max position error: gate off " << error_off << " m, on " << error_on << " m;"
            << " gated " << on.tested << ", scaled " << on.scaled << ", rejected " << on.rejected
            << ", untested " << on.untested << ", split " << on.split << std::endl;
}

// Loop closure through the gate: a 46 m loop in a 20 x 10 m room seen to 2.5 m only, so the left
// wall x0 is seen at the start and then again only on the last leg, ~75 keyframes later. The yaw
// drift is a bias the odometry covariance leaves out (0.02 deg a keyframe against ~0.08 deg of
// drift), as FR-LIO's P_drift leaves out a bias: the marginals say the closure is far too far and
// the gate rejects it, then splits x0. With gate_revisit_keyframes the revisit is kept, scaled.
TEST(SyntheticWorld, GateKeepsALoopClosureTheCovarianceCallsImpossible)
{
  const auto truth = synth::rectangleLoop(2.0, 1.5, 18.0, 8.5, 1.0, 0.1);
  const auto walls = synth::room(20.0, 10.0);
  const auto odom = synth::withYawDrift(truth, 1.5e-4);
  auto run_with = [&](int revisit, OptimizerG2O::GateCounts & counts, double & end_error) {
      OptimizerG2OParameters p = synth::realParameters();
      p.gate_enable = true;
      p.gate_revisit_keyframes = revisit;
      synth::Run run(p);
      run.odom_covariance_.diagonal() << 1e-4, 1e-4, 1e-4, 1e-7, 1e-7, 1e-7;
      run.drive(truth, odom, walls, {0.005, 0.005, 0.01}, 2.5);
      counts = run.optimizer().gateCounts();
      const Matched kf = matchKeyframes(run, truth, odom);
      end_error = (kf.slam.back().translation() - kf.truth.back().translation()).norm();
      const double raw = (kf.raw.back().translation() - kf.truth.back().translation()).norm();
      std::cout << "revisit " << revisit << ": end error odometry " << raw << " m, slam " <<
        end_error << " m; gated " << counts.tested << ", scaled " << counts.scaled <<
        ", rejected " << counts.rejected << ", split " << counts.split << std::endl;
      return maxPositionError(kf.slam, kf.truth);
    };
  OptimizerG2O::GateCounts off, on;
  double end_off = 0.0, end_on = 0.0;
  run_with(0, off, end_off);
  run_with(30, on, end_on);
  EXPECT_GT(off.split, 0);
  EXPECT_EQ(on.split, 0);
  EXPECT_LT(on.rejected, off.rejected);
  EXPECT_LT(end_on, 0.5 * end_off);
}

// Heading error through the gate: the odometry turns 5 deg too far at once, a jump its covariance
// calls impossible, so every wall seen after it is rejected (and split off): the graph keeps the
// wrong heading. All of them are off the same way, which no wrong wall does: with
// gate_consensus_window they go in, and the walls take the jump out.
TEST(SyntheticWorld, GateConsensusTakesAHeadingJumpOut)
{
  std::vector<synth::Pose> odom{kTruth.front()};
  for (size_t k = 1; k < kTruth.size(); ++k) {
    const double jump = k == 100 ? 5.0 * M_PI / 180.0 : 0.0;
    odom.push_back(
      odom.back() * kTruth[k - 1].inverse() * kTruth[k] *
      Eigen::AngleAxisd(jump, Eigen::Vector3d::UnitZ()));
  }
  auto run_with = [&](int window, OptimizerG2O::GateCounts & counts) {
      OptimizerG2OParameters p = synth::realParameters();
      p.gate_enable = true;
      p.gate_consensus_window = window;
      synth::Run run(p);
      run.odom_covariance_.diagonal() << 1e-4, 1e-4, 1e-4, 1e-7, 1e-7, 1e-7;
      run.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});
      counts = run.optimizer().gateCounts();
      const Matched kf = matchKeyframes(run, kTruth, odom);
      const double end = (kf.slam.back().translation() - kf.truth.back().translation()).norm();
      const double raw = (kf.raw.back().translation() - kf.truth.back().translation()).norm();
      std::cout << "consensus window " << window << ": end error odometry " << raw << " m, slam " <<
        end << " m; gated " << counts.tested << ", scaled " << counts.scaled << ", rejected " <<
        counts.rejected << ", split " << counts.split << std::endl;
      return end;
    };
  OptimizerG2O::GateCounts off, on;
  const double end_off = run_with(0, off);
  const double end_on = run_with(10, on);
  EXPECT_GT(off.split, 0);
  EXPECT_EQ(on.split, 0);
  EXPECT_LT(end_on, 0.5 * end_off);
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

// Module B: a 30 m corridor whose walls (y = 0 and y = 3) are cut into 5 m pieces, each seen only
// from the keyframes beside it under an id of its own: no two pieces share a keyframe, so only
// relations carry the heading from one to the next. Pieces in `tilted` are built `tilt` rad off
// (about their middle): a relation to them is wrong.
struct Corridor
{
  double length = 30.0, piece = 5.0, width = 3.0;
  std::set<int> tilted;
  double tilt = 0.0;

  int pieces() const {return static_cast<int>(std::round(length / piece));}
  g2o::Plane3D plane(int i, bool far) const
  {
    const double a = tilted.count(i) ? tilt : 0.0;
    const Eigen::Vector3d middle((i + 0.5) * piece, far ? width : 0.0, 0.0);
    Eigen::Vector3d n(-std::sin(a), std::cos(a), 0.0);
    if (far) {n = -n;}
    return g2o::Plane3D(Eigen::Vector4d(n.x(), n.y(), n.z(), -n.dot(middle)));
  }
  std::vector<synth::Pose> truth(double step = 0.1) const
  {
    std::vector<synth::Pose> out;
    for (int k = 0; k * step <= length - 0.05; ++k) {out.push_back(synth::pose(k * step, 1.5, 1.0, 0.0));}
    return out;
  }
  // Every piece beside truth[k], in the robot frame, with noise.
  void drive(synth::Run & run, const std::vector<synth::Pose> & truth,
    const std::vector<synth::Pose> & odom, double az_std, double d_std) const
  {
    std::mt19937 rng(7);
    std::normal_distribution<double> gauss(0.0, 1.0);
    for (size_t k = 0; k < truth.size(); ++k) {
      run.odometry(odom[k]);
      const int i = std::min(static_cast<int>(truth[k].translation().x() / piece), pieces() - 1);
      std::vector<std::pair<std::string, g2o::Plane3D>> seen;
      for (bool far : {false, true}) {
        g2o::Plane3D body = truth[k].inverse() * plane(i, far);
        body.oplus(Eigen::Vector3d(az_std * gauss(rng), 0.0, d_std * gauss(rng)));
        seen.emplace_back(std::string(far ? "b" : "a") + std::to_string(i), body);
      }
      run.detections(seen);
    }
  }
};

struct CorridorResult
{
  double end_error = 0.0, max_error = 0.0, end_yaw_error = 0.0;
  GraphG2O::RelationCounts counts;
  std::vector<GraphG2O::RelationState> states;
};

CorridorResult runCorridor(
  const Corridor & corridor, bool relations, double yaw_per_step, int max_per_type = 0,
  double inject_wrong = 0.0, double azimuth_floor_deg = 0.0)
{
  OptimizerG2OParameters params = synth::realParameters();
  params.wall_merge_azimuth_floor_deg = azimuth_floor_deg;
  params.relations_enable = relations;
  params.relation_max_per_type = max_per_type;
  params.relation_inject_wrong = inject_wrong;
  synth::Run run(params);
  const auto truth = corridor.truth();
  const auto odom = synth::withYawDrift(truth, yaw_per_step);
  corridor.drive(run, truth, odom, 0.2 * M_PI / 180.0, 0.01);
  const Matched kf = matchKeyframes(run, truth, odom);
  CorridorResult r;
  r.max_error = maxPositionError(kf.slam, kf.truth);
  r.end_error = (kf.slam.back().translation() - kf.truth.back().translation()).norm();
  r.end_yaw_error = std::abs(synth::yawOf(kf.truth.back().inverse() * kf.slam.back()));
  r.counts = run.optimizer().main_graph->relationCounts();
  r.states = run.optimizer().main_graph->relationStates();
  return r;
}

TEST(SyntheticWorld, RelationsCarryTheHeadingDownACorridor)
{
  Corridor corridor;
  // 0.6 deg a piece, 3.4 deg over the corridor. Each piece takes out the drift along it (its
  // keyframes all see it); what is left is the heading each new piece starts from, which only
  // relations to the pieces before it can correct: 0.7 deg and 16 cm at the end without.
  const double drift = 2e-4;
  const CorridorResult off = runCorridor(corridor, false, drift);
  const CorridorResult on = runCorridor(corridor, true, drift);
  std::cout << "corridor end error: relations off " << off.end_error << " m / " <<
    off.end_yaw_error * 180.0 / M_PI << " deg, on " << on.end_error << " m / " <<
    on.end_yaw_error * 180.0 / M_PI << " deg; relations added " << on.counts.added <<
    ", rejected " << on.counts.rejected << ", pruned " << on.counts.pruned << std::endl;
  EXPECT_EQ(off.counts.added, 0);
  EXPECT_GT(off.end_error, 0.1);  // the drift between pieces is real
  // Each piece to the next on both sides, and across: 5 boundaries, at least 2 relations each;
  // at most k proposed by each of the 12 pieces.
  EXPECT_GE(on.counts.added, 10);
  EXPECT_LE(on.counts.added, 12 * 5);
  EXPECT_EQ(on.counts.pruned, 0);
  // 16 cm / 0.71 deg to 5.7 cm / 0.25 deg with k = 5 (32 relations).
  EXPECT_LT(on.end_error, 0.4 * off.end_error);
  EXPECT_LT(on.end_yaw_error, 0.4 * off.end_yaw_error);
}

// Task 3 1-2 (lab bag): a floor on the merged wall edges' azimuth std stops the graph from turning
// the robot to follow wall angles that disagree with the walls' positions by ~0.3 deg (2 deg takes
// that 0.7 deg correction down to 0.15 deg), but it also takes away the heading information the walls
// correct real drift with. Config as config/real/dps_slam_walls.yaml. Measured: room loop max error
// 4.8 / 19.3 / 32.5 cm and corridor end 16 / 35 / 39 cm at 0 / 1 / 2 deg, so the floor stays off
// (default 0); only 0 must pass, the others are printed.
TEST(SyntheticWorld, WallsCorrectYawDriftWithAzimuthFloor)
{
  const auto odom = synth::withYawDrift(kTruth, 2e-3);
  Corridor corridor;
  for (double floor : {0.0, 1.0, 2.0}) {
    OptimizerG2OParameters params = synth::realParameters();
    params.wall_merge_distance_floor_m = 0.04;
    params.optimizer_gain_threshold = 1e-3;
    params.wall_merge_azimuth_floor_deg = floor;
    synth::Run run(params);
    run.drive(kTruth, odom, kRoom, {0.005, 0.005, 0.01});
    const Matched kf = matchKeyframes(run, kTruth, odom);
    const double raw_error = maxPositionError(kf.raw, kf.truth);
    const double slam_error = maxPositionError(kf.slam, kf.truth);
    const CorridorResult c = runCorridor(corridor, false, 2e-4, 0, 0.0, floor);
    std::cout << "azimuth floor " << floor << " deg: room loop max keyframe error odometry " <<
      raw_error << " m, slam " << slam_error << " m; corridor end " << c.end_error << " m / " <<
      c.end_yaw_error * 180.0 / M_PI << " deg, max " << c.max_error << " m" << std::endl;
    if (floor == 0.0) {EXPECT_LT(slam_error, 0.25 * raw_error);}
  }
}

// Pieces next to each other share the keyframe their merge hangs on (dual graph), so a piece
// relates to the pieces two away, all parallel: two behind (both sides) and two ahead. A cap of 2
// fills up with the ones behind and breaks the chain (8 relations, 16 -> 12 cm); 4 keeps it.
TEST(SyntheticWorld, RelationsCappedPerWallAndType)
{
  Corridor corridor;
  const CorridorResult off = runCorridor(corridor, false, 2e-4);
  const CorridorResult on = runCorridor(corridor, true, 2e-4, 4);
  std::map<std::pair<std::string, dps_slam::RelationType>, int> per_wall;
  for (const auto & r : on.states) {
    ++per_wall[{r.a, r.type}];
    ++per_wall[{r.b, r.type}];
  }
  int most = 0;
  for (const auto & w : per_wall) {most = std::max(most, w.second);}
  std::cout << "capped at 4 a type: " << on.states.size() << " relations, end error " <<
    on.end_error << " m (off " << off.end_error << ")" << std::endl;
  EXPECT_LE(most, 4);
  EXPECT_LT(on.states.size(), 32u);  // uncapped
  EXPECT_LT(on.end_error, 0.5 * off.end_error);
}

TEST(SyntheticWorld, RelationsOffChangeNothing)
{
  Corridor corridor;
  OptimizerG2OParameters params = synth::realParameters();
  synth::Run a(params);
  params.relations_enable = false;
  params.relation_sigma_angle_deg = 0.1;  // ignored while off
  synth::Run b(params);
  const auto truth = corridor.truth();
  const auto odom = synth::withYawDrift(truth, 2e-4);
  corridor.drive(a, truth, odom, 0.2 * M_PI / 180.0, 0.01);
  corridor.drive(b, truth, odom, 0.2 * M_PI / 180.0, 0.01);
  const auto pa = a.keyframePoses(), pb = b.keyframePoses();
  ASSERT_EQ(pa.size(), pb.size());
  for (size_t i = 0; i < pa.size(); ++i) {
    EXPECT_EQ((pa[i].matrix() - pb[i].matrix()).norm(), 0.0);
  }
}

// The order relations are proposed in, and so edge ids, must not follow vertex addresses.
TEST(SyntheticWorld, RelationRunsAreBitForBitRepeatable)
{
  Corridor corridor;
  corridor.tilted = {1, 4};
  corridor.tilt = 2.5 * M_PI / 180.0;
  OptimizerG2OParameters params = synth::realParameters();
  params.relations_enable = true;
  const auto truth = corridor.truth();
  const auto odom = synth::withYawDrift(truth, 2e-4);
  std::vector<std::vector<synth::Pose>> poses;
  for (int r = 0; r < 3; ++r) {
    auto run = std::make_unique<synth::Run>(params);
    std::vector<char> spacer(1024 * (r + 1));  // moves the next run's heap
    corridor.drive(*run, truth, odom, 0.2 * M_PI / 180.0, 0.01);
    poses.push_back(run->keyframePoses());
  }
  for (int r = 1; r < 3; ++r) {
    ASSERT_EQ(poses[r].size(), poses[0].size());
    for (size_t i = 0; i < poses[0].size(); ++i) {
      ASSERT_EQ((poses[r][i].matrix() - poses[0][i].matrix()).norm(), 0.0) << r << " " << i;
    }
  }
}

// 30% of the pieces built 2.5 deg off: inside angle_tol, so they are taken for parallel or
// coplanar. The chi2 test and the DCS kernel must keep them from bending the trajectory: it is no
// worse than without relations, and still better than odometry.
TEST(SyntheticWorld, WrongRelationsDoNotBendTheTrajectory)
{
  Corridor corridor;
  corridor.tilted = {1, 4};  // of 6 pieces a side: 2 of 6 = 33%
  corridor.tilt = 2.5 * M_PI / 180.0;
  const double drift = 2e-4;
  const CorridorResult off = runCorridor(corridor, false, drift);
  const CorridorResult on = runCorridor(corridor, true, drift);
  int down = 0;
  for (const auto & s : on.states) {down += s.scale < 0.5 ? 1 : 0;}
  std::cout << "tilted corridor end error: relations off " << off.end_error << " m, on " <<
    on.end_error << " m (max " << off.max_error << " / " << on.max_error << "); added " <<
    on.counts.added << ", rejected " << on.counts.rejected << ", pruned " << on.counts.pruned <<
    ", kept down " << down << std::endl;
  EXPECT_LT(on.end_error, off.end_error);
  EXPECT_LT(on.max_error, 1.1 * off.max_error);
  EXPECT_GT(on.counts.rejected + on.counts.pruned + down, 0);
}

// C7's switch: 30% of the relations made 3 deg wrong and let past the chi2 test; DCS has to keep
// the corridor no worse than without relations.
TEST(SyntheticWorld, InjectedWrongRelationsAreHeldOffByDcs)
{
  Corridor corridor;
  const double drift = 2e-4;
  const CorridorResult off = runCorridor(corridor, false, drift);
  const CorridorResult on = runCorridor(corridor, true, drift);
  const CorridorResult wrong = runCorridor(corridor, true, drift, 0, 0.3);
  std::cout << "injected wrong relations: end error off " << off.end_error << " m, on " <<
    on.end_error << " m, 30% wrong " << wrong.end_error << " m (max " << off.max_error << " / " <<
    on.max_error << " / " << wrong.max_error << "); added " << wrong.counts.added << ", pruned " <<
    wrong.counts.pruned << std::endl;
  EXPECT_LT(wrong.end_error, off.end_error);
  EXPECT_LT(wrong.max_error, 1.1 * off.max_error);
}

}  // namespace
