// Consistency experiment (plan.md task 3, 1-2): is a back end fed the right covariances at least
// as good as one fed constant or wrong ones? The real optimizer on synthetic data whose noise is
// drawn from the very model the estimator is told (white Gaussian odometry increments, white
// Gaussian wall detections), against the same data with the covariances mis-scaled the way the
// lab bag's are measured to be (nees.py: FR-LIO P_drift ~5x the true std, walls ~1.9x under),
// and against data that breaks the model (walls with correlated errors, a yaw bias per step).
//
// Disabled: an experiment, not a check. Run with
//   build/dps_slam/dps_slam_matched_test --gtest_also_run_disabled_tests

#include <gtest/gtest.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "synthetic_world.hpp"

namespace
{

using synth::Cov6;
using synth::Pose;

constexpr double kDeg = M_PI / 180.0;

struct OdomNoise
{
  double xy, yaw, yaw_bias;  // per 0.1 m step: std (m), std (rad), bias (rad)
};

struct WallNoise
{
  double az, el, d, rho;  // std (rad, rad, m); rho: AR(1) correlation of one wall's errors per step
};

struct Estimator
{
  std::string name;
  bool drift_full;     // else message mode with odom_cov
  double odom_scale;   // times the true per-step covariance
  double wall_scale;   // times the true detection covariance
  bool constant;       // the harness's hand-picked constants (1e-4 / 1e-5 odometry, 1e-4 walls)
};

std::vector<Pose> laps(int n)
{
  const auto one = synth::rectangleLoop(2.0, 1.5, 8.0, 4.5, 1.0, 0.1);
  std::vector<Pose> out;
  for (int i = 0; i < n; ++i) {out.insert(out.end(), one.begin() + (i ? 1 : 0), one.end());}
  return out;
}

std::vector<Pose> noisyOdometry(const std::vector<Pose> & truth, const OdomNoise & n, std::mt19937 & rng)
{
  std::normal_distribution<double> g(0.0, 1.0);
  std::vector<Pose> odom{truth.front()};
  for (size_t k = 1; k < truth.size(); ++k) {
    const Pose e = synth::pose(n.xy * g(rng), n.xy * g(rng), 0.0, n.yaw * g(rng) + n.yaw_bias);
    odom.push_back(odom.back() * truth[k - 1].inverse() * truth[k] * e);
  }
  return odom;
}

// Detections per step: every wall within range, as seen from the truth, with its noise.
using Detections = std::vector<std::vector<std::pair<std::string, g2o::Plane3D>>>;

Detections wallDetections(
  const std::vector<Pose> & truth, const std::vector<synth::Wall> & walls, const WallNoise & n,
  double range, std::mt19937 & rng)
{
  std::normal_distribution<double> g(0.0, 1.0);
  std::map<std::string, Eigen::Vector3d> state;
  const double innov = std::sqrt(1.0 - n.rho * n.rho);
  Detections out(truth.size());
  for (size_t k = 0; k < truth.size(); ++k) {
    for (const auto & w : walls) {
      g2o::Plane3D body = truth[k].inverse() * w.plane;
      const Eigen::Vector3d fresh(g(rng), g(rng), g(rng));
      auto it = state.find(w.id);
      Eigen::Vector3d z = it == state.end() ? fresh : Eigen::Vector3d(n.rho * it->second + innov * fresh);
      state[w.id] = z;
      if (std::abs(body.distance()) > range) {continue;}
      body.oplus(Eigen::Vector3d(n.az * z.x(), n.el * z.y(), n.d * z.z()));
      out[k].emplace_back(w.id, body);
    }
  }
  return out;
}

// RMS xy error of the main graph's keyframes (final estimate) against the truth at the same
// odometry sample, and the same for the raw odometry.
std::pair<double, double> keyframeRms(
  synth::Run & run, const std::vector<Pose> & truth, const std::vector<Pose> & odom)
{
  const auto slam = run.keyframePoses();
  const auto raws = run.keyframeRawPoses();
  double s2 = 0.0, r2 = 0.0;
  size_t n = 0;
  for (size_t i = 0; i < raws.size() && i < slam.size(); ++i) {
    if (raws[i].translation().isZero()) {continue;}
    size_t best = 0;
    for (size_t k = 0; k < odom.size(); ++k) {
      if ((odom[k].translation() - raws[i].translation()).squaredNorm() <
        (odom[best].translation() - raws[i].translation()).squaredNorm()) {best = k;}
    }
    s2 += (slam[i].translation() - truth[best].translation()).head<2>().squaredNorm();
    r2 += (raws[i].translation() - truth[best].translation()).head<2>().squaredNorm();
    ++n;
  }
  return {std::sqrt(s2 / n), std::sqrt(r2 / n)};
}

struct Result
{
  double slam, raw, chi2;
};

Result runOnce(
  const Estimator & est, const std::vector<Pose> & truth, const std::vector<Pose> & odom,
  const Detections & dets, const OdomNoise & on, const WallNoise & wn)
{
  Cov6 q = Cov6::Zero();
  q.diagonal() << on.xy * on.xy, on.xy * on.xy, 1e-10, 1e-10, 1e-10, on.yaw * on.yaw;
  OptimizerG2OParameters params = synth::realParameters();
  params.wall_merge_distance_floor_m = 0.0;
  if (est.drift_full) {
    params.odom_covariance_mode = "drift_full";
    params.odom_drift_covariance_floor = 1e-10;
  }
  synth::Run run(params);
  if (!est.constant) {
    run.odom_covariance_ = 5.0 * est.odom_scale * q;  // a keyframe is ~5 steps: message mode
    run.odom_covariance_.diagonal() = run.odom_covariance_.diagonal().cwiseMax(1e-9);
    run.wall_covariance_ =
      est.wall_scale * Eigen::Vector3d(wn.az * wn.az, wn.el * wn.el, wn.d * wn.d).asDiagonal();
  }
  for (size_t k = 0; k < truth.size(); ++k) {
    if (est.drift_full) {
      const Cov6 p = static_cast<double>(k) * est.odom_scale * q;
      run.odometry(odom[k], &p);
    } else {
      run.odometry(odom[k]);
    }
    run.detections(dets[k]);
  }
  const auto rms = keyframeRms(run, truth, odom);
  return {rms.first, rms.second, run.health().total.perDim()};
}

}  // namespace

TEST(MatchedModel, DISABLED_RightCovariancesAreNoWorse)
{
  const auto truth = laps(3);
  const auto room = synth::room(10.0, 6.0);
  const std::vector<Estimator> estimators = {
    {"constant (harness)", false, 1, 1, true},
    {"message, true scale", false, 1, 1, false},
    {"drift_full, matched", true, 1, 1, false},
    {"drift_full, odom x25", true, 25, 1, false},
    {"drift_full, walls /3.5", true, 1, 1 / 3.5, false},
    {"drift_full, both", true, 25, 1 / 3.5, false}};
  struct Scenario
  {
    std::string name;
    OdomNoise odom;
    WallNoise walls;
  };
  const OdomNoise on{0.003, 0.1 * kDeg, 0.0};
  const WallNoise wn{0.5 * kDeg, 0.1 * kDeg, 0.02, 0.0};
  const std::vector<Scenario> scenarios = {
    {"matched noise", on, wn},
    {"walls correlated (rho 0.9 / step)", on, {wn.az, wn.el, wn.d, 0.9}},
    {"yaw bias 0.005 deg / step", {on.xy, on.yaw, 0.005 * kDeg}, wn}};
  const int seeds = 10;
  const double range = 4.0;
  for (const auto & sc : scenarios) {
    std::vector<double> raw(seeds);
    std::vector<std::vector<Result>> res(estimators.size(), std::vector<Result>(seeds));
    for (int s = 0; s < seeds; ++s) {
      std::mt19937 rng(1000 + s);
      const auto odom = noisyOdometry(truth, sc.odom, rng);
      const auto dets = wallDetections(truth, room, sc.walls, range, rng);
      for (size_t e = 0; e < estimators.size(); ++e) {
        res[e][s] = runOnce(estimators[e], truth, odom, dets, sc.odom, sc.walls);
        raw[s] = res[e][s].raw;
      }
    }
    double raw_mean = 0.0;
    for (double r : raw) {raw_mean += r / seeds;}
    std::cout << "=== " << sc.name << ": " << truth.size() << " steps, " << seeds
              << " seeds, odometry keyframe RMS " << std::fixed << std::setprecision(2)
              << 100 * raw_mean << " cm" << std::endl;
    const double base = [&] {
        double m = 0.0;
        for (const auto & r : res[2]) {m += r.slam / seeds;}
        return m;
      }();
    for (size_t e = 0; e < estimators.size(); ++e) {
      double m = 0.0, c = 0.0, worst = 0.0, best = 1e9;
      int beats = 0;
      for (int s = 0; s < seeds; ++s) {
        m += res[e][s].slam / seeds;
        c += res[e][s].chi2 / seeds;
        worst = std::max(worst, res[e][s].slam);
        best = std::min(best, res[e][s].slam);
        beats += res[e][s].slam < res[2][s].slam - 1e-9 ? 1 : 0;
      }
      std::cout << "  " << std::left << std::setw(24) << estimators[e].name << std::right
                << " RMS " << std::setw(6) << 100 * m << " cm [" << 100 * best << ", "
                << 100 * worst << "]  vs matched " << std::showpos << std::setprecision(0)
                << 100 * (m / base - 1) << std::noshowpos << std::setprecision(2) << " %, better than matched in "
                << beats << "/" << seeds << " seeds; chi2/dim " << c << std::endl;
    }
  }
}
