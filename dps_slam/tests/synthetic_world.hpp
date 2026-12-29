// Synthetic-graph test harness: drives the real OptimizerG2O (dual graph, merges, priors, kernels)
// with odometry and wall observations made up in a few lines, without ROS. It feeds the optimizer
// what SemanticSlam's callbacks would: handleNewOdom() per odometry message, then per detection
// array checkAddingNewDetection() and one handleNewObjectDetection() per wall.
//
//   synth::Run run;                                        // config/real/dps_slam_walls.yaml values
//   auto walls = synth::room(10.0, 6.0);                   // four walls of a 10 x 6 m room
//   auto truth = synth::rectangleLoop(2, 1.5, 8, 4.5, 1.0, 0.1);
//   run.drive(truth, synth::withYawDrift(truth, 1e-3), walls);
//   run.keyframePoses(); run.wall("wall_x0"); run.health();

#ifndef DPS_SLAM__TESTS__SYNTHETIC_WORLD_HPP_
#define DPS_SLAM__TESTS__SYNTHETIC_WORLD_HPP_

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <g2o/types/slam3d_addons/vertex_plane.h>

#include "dps_slam/graph_health.hpp"
#include "dps_slam/object_detection_types.hpp"
#include "dps_slam/optimizer_g2o.hpp"

namespace synth
{

using Pose = Eigen::Isometry3d;
using Cov6 = Eigen::Matrix<double, 6, 6>;

inline Pose pose(double x, double y, double z, double yaw)
{
  Pose p = Pose::Identity();
  p.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  p.translation() = Eigen::Vector3d(x, y, z);
  return p;
}

inline double yawOf(const Pose & p)
{
  return std::atan2(p.linear()(1, 0), p.linear()(0, 0));
}

// The values of config/real/dps_slam_walls.yaml that reach the optimizer.
inline OptimizerG2OParameters realParameters()
{
  OptimizerG2OParameters p;
  p.main_graph_odometry_distance_threshold = 0.5;
  p.main_graph_odometry_orientation_threshold = 2.0;
  p.temp_graph_odometry_distance_threshold = 0.1;
  p.temp_graph_odometry_orientation_threshold = 0.1;
  p.main_graph_odometry_distance_threshold_if_detections = 0.5;
  p.map_odom_security_threshold = 5.0;
  p.map_odom_transform_alpha = 1.0;
  p.odometry_is_relative = false;
  p.generate_odom_map_transform = true;
  p.calculate_odom_covariance_ = false;
  p.restrict_map_odom_correction_to_xy_yaw = true;
  p.throttle_detections = true;
  p.use_dual_graph = true;
  p.robust_kernel_delta = 3.0;
  p.odom_covariance_floor = 1e-9;
  p.earth_to_map_transform = Pose::Identity();
  return p;
}

struct Wall
{
  std::string id;
  g2o::Plane3D plane;  // in the world (true) frame, n . p + d = 0
};

// The four walls of an axis-aligned room [0, size_x] x [0, size_y], normals pointing inwards.
inline std::vector<Wall> room(double size_x, double size_y)
{
  return {
    {"wall_x0", g2o::Plane3D(Eigen::Vector4d(1, 0, 0, 0))},
    {"wall_x1", g2o::Plane3D(Eigen::Vector4d(-1, 0, 0, size_x))},
    {"wall_y0", g2o::Plane3D(Eigen::Vector4d(0, 1, 0, 0))},
    {"wall_y1", g2o::Plane3D(Eigen::Vector4d(0, -1, 0, size_y))}};
}

// Counter-clockwise loop around the rectangle [x0, x1] x [y0, y1] at height z, facing the direction
// of travel, one pose every `step` m, back to the start.
inline std::vector<Pose> rectangleLoop(
  double x0, double y0, double x1, double y1, double z, double step)
{
  const Eigen::Vector2d corners[5] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}};
  std::vector<Pose> out;
  for (int s = 0; s < 4; ++s) {
    const Eigen::Vector2d a = corners[s], b = corners[s + 1];
    const double yaw = std::atan2(b.y() - a.y(), b.x() - a.x());
    const int n = static_cast<int>(std::round((b - a).norm() / step));
    for (int i = 0; i < n; ++i) {
      const Eigen::Vector2d q = a + (b - a) * (static_cast<double>(i) / n);
      out.push_back(pose(q.x(), q.y(), z, yaw));
    }
  }
  out.push_back(pose(x0, y0, z, 0.0));
  return out;
}

// Odometry that integrates the true increments and adds `yaw_per_step` rad of yaw error at each
// one: the drift walls are meant to correct.
inline std::vector<Pose> withYawDrift(const std::vector<Pose> & truth, double yaw_per_step)
{
  std::vector<Pose> odom{truth.front()};
  for (size_t k = 1; k < truth.size(); ++k) {
    odom.push_back(
      odom.back() * truth[k - 1].inverse() * truth[k] *
      Eigen::AngleAxisd(yaw_per_step, Eigen::Vector3d::UnitZ()));
  }
  return odom;
}

struct WallNoise
{
  double azimuth_std = 0.0;    // rad
  double elevation_std = 0.0;  // rad
  double distance_std = 0.0;   // m
};

class Run
{
public:
  explicit Run(const OptimizerG2OParameters & _params = realParameters())
  {
    optimizer_.setParameters(_params);
    odom_covariance_.setZero();
    odom_covariance_.diagonal() << 1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5;
    wall_covariance_ = Eigen::Vector3d(1e-4, 1e-4, 1e-4).asDiagonal();
  }

  // What each odometry message carries (calculate_odom_covariance off: the edge covariance).
  Cov6 odom_covariance_;
  // The covariance (azimuth, elevation, distance) each wall detection carries.
  Eigen::Matrix3d wall_covariance_;

  OptimizerG2O & optimizer() {return optimizer_;}

  // When set, drive() sends with odometry k FR-LIO's accumulated drift covariance P_drift = k *
  // drift_per_step_ (world tangent, as odom_drift), for odom_covariance_mode drift_full.
  std::optional<Cov6> drift_per_step_;

  // One odometry message, with its P_drift if given; true when it added a main-graph keyframe.
  bool odometry(const Pose & _odom, const Cov6 * _drift = nullptr)
  {
    last_odom_ = OdometryWithCovariance();
    last_odom_.odometry = _odom;
    last_odom_.covariance = odom_covariance_;
    if (_drift) {
      last_odom_.drift = *_drift;
      last_odom_.has_drift = true;
    }
    return optimizer_.handleNewOdom(last_odom_);
  }

  // One detection array taken at the last odometry pose: walls given in the robot frame.
  void detections(const std::vector<std::pair<std::string, g2o::Plane3D>> & _walls)
  {
    OdometryInfo info;
    if (!optimizer_.checkAddingNewDetection(last_odom_, info)) {return;}
    for (const auto & w : _walls) {
      optimizer_.handleNewObjectDetection(
        new ObjectDetectionPlane(w.first, w.second, wall_covariance_, false, boundary(w.second)),
        info);
    }
  }

  // Walks the true trajectory, sending odom[k] and then every wall within `max_range` of truth[k],
  // as seen from truth[k] with the given noise (seeded: the same run every time).
  void drive(
    const std::vector<Pose> & _truth, const std::vector<Pose> & _odom,
    const std::vector<Wall> & _walls, const WallNoise & _noise = {},
    double _max_range = 8.0, unsigned _seed = 1)
  {
    std::mt19937 rng(_seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    for (size_t k = 0; k < _truth.size(); ++k) {
      if (drift_per_step_) {
        const Cov6 drift = static_cast<double>(k) * *drift_per_step_;
        odometry(_odom[k], &drift);
      } else {
        odometry(_odom[k]);
      }
      std::vector<std::pair<std::string, g2o::Plane3D>> seen;
      for (const auto & w : _walls) {
        g2o::Plane3D body = _truth[k].inverse() * w.plane;
        if (std::abs(body.distance()) > _max_range) {continue;}
        body.oplus(
          Eigen::Vector3d(
            _noise.azimuth_std * gauss(rng), _noise.elevation_std * gauss(rng),
            _noise.distance_std * gauss(rng)));
        seen.emplace_back(w.id, body);
      }
      detections(seen);
    }
  }

  std::vector<Pose> keyframePoses() {return optimizer_.getMainGraphKeyframePoses();}
  std::vector<Pose> keyframeRawPoses() {return optimizer_.getMainGraphKeyframeRawPoses();}

  // The main graph's estimate of a wall, in the map frame; empty until the wall is merged.
  std::optional<g2o::Plane3D> wall(const std::string & _id)
  {
    auto nodes = optimizer_.main_graph->getObjectNodes();
    auto it = nodes.find(_id);
    if (it == nodes.end()) {return std::nullopt;}
    auto * v = dynamic_cast<g2o::VertexPlane *>(it->second->getVertex());
    if (!v) {return std::nullopt;}
    return v->estimate();
  }

  dps_slam::GraphChi2 health() {return dps_slam::graphChi2(*optimizer_.main_graph->graph_);}

private:
  // A 2 x 2 m patch around the plane's closest point to the robot, as struct_slam's boundary.
  static std::vector<Eigen::Vector3d> boundary(const g2o::Plane3D & _plane)
  {
    const Eigen::Vector3d n = _plane.normal();
    const Eigen::Vector3d c = -_plane.distance() * n;
    Eigen::Vector3d u = n.cross(Eigen::Vector3d::UnitZ());
    if (u.norm() < 1e-6) {u = n.cross(Eigen::Vector3d::UnitX());}
    u.normalize();
    const Eigen::Vector3d v = n.cross(u);
    return {c + u + v, c - u + v, c - u - v, c + u - v};
  }

  OptimizerG2O optimizer_;
  OdometryWithCovariance last_odom_;
};

// Angle (rad) between two planes' normals and difference of their distances (m).
inline std::pair<double, double> planeError(const g2o::Plane3D & _a, const g2o::Plane3D & _b)
{
  const double cosine = std::clamp(_a.normal().dot(_b.normal()), -1.0, 1.0);
  return {std::acos(cosine), std::abs(_a.distance() - _b.distance())};
}

}  // namespace synth

#endif  // DPS_SLAM__TESTS__SYNTHETIC_WORLD_HPP_
