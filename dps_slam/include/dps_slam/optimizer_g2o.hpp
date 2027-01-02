// Copyright 2024 Universidad Politécnica de Madrid
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the Universidad Politécnica de Madrid nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.


/********************************************************************************************
 *  \file       optimizer_g2o.hpp
 *  \brief      An state estimation server for AeroStack2
 *  \authors    David Pérez Saura
 *              Miguel Fernández Cortizas
 *
 *  \copyright  Copyright (c) 2024 Universidad Politécnica de Madrid
 *              All Rights Reserved
 ********************************************************************************/

#ifndef AS2_SLAM__OPTIMIZER_G2O_HPP_
#define AS2_SLAM__OPTIMIZER_G2O_HPP_

#include <Eigen/Dense>
#include <Eigen/src/Geometry/Transform.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/types/slam3d/types_slam3d.h>
#include <g2o/types/slam3d/vertex_se3.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_set>

#include "dps_slam/graph_g2o.hpp"
#include "dps_slam/object_detection_types.hpp"
#include "utils/conversions.hpp"
#include "utils/general_utils.hpp"

struct OptimizerG2OParameters
{
  double main_graph_odometry_distance_threshold;     // meters
  double main_graph_odometry_orientation_threshold;  // radians
  double temp_graph_odometry_distance_threshold;     // meters
  double temp_graph_odometry_orientation_threshold;  // radians
  double main_graph_odometry_distance_threshold_if_detections;     // meters
  double map_odom_security_threshold;                // meters
  double map_odom_transform_alpha;
  bool odometry_is_relative;
  bool generate_odom_map_transform;
  bool calculate_odom_covariance_;
  bool restrict_map_odom_correction_to_xy_yaw;
  bool level_keyframes_to_odometry = false;
  bool throttle_detections;
  bool use_dual_graph;
  double robust_kernel_delta;  // Huber delta applied to every graph edge
  // A3.5: each edge's Huber delta is sqrt(chi2(its dof, 0.95)) instead (both graphs).
  bool huber_delta_by_dof = false;
  // Minimum variance of every odometry edge DOF (m^2 / rad^2).
  double odom_covariance_floor = 1e-4;
  // < 0 uses odom_covariance_floor.
  double odom_yaw_covariance_floor = -1.0;
  // x, y, z only; < 0 uses odom_covariance_floor.
  double odom_translation_covariance_floor = -1.0;
  // How an odometry edge's covariance is made: "message" (the message's, as is), "diag_diff"
  // (difference of the diagonals of two messages') or "drift_full" (driftToEdgeCov() of the two
  // poses' odom_drift P_drift, full matrix). Empty: calculate_odom_covariance picks diag_diff or
  // message, as before the parameter existed.
  std::string odom_covariance_mode = "";
  // drift_full: lower bound of the edge covariance's eigenvalues (m^2 / rad^2).
  double odom_drift_covariance_floor = 1e-6;
  // Main-graph wall edges from the temp graph: the covariance moved into the keyframe frame
  // of the edge's error (planeEdgeCovariance) instead of the plane's map-frame marginal.
  // Off reproduces the edges before the fix.
  bool plane_merge_covariance_transform = true;
  // A3 consistency gate of the main graph's wall edges (consistency_gate.hpp): d2 over
  // azimuth and distance up to gate_chi2_wall goes in as is, past it scaled down, past
  // gate_reject_chi2 (<= 0: never) left out.
  bool gate_enable = false;
  double gate_chi2_wall = 9.21;
  double gate_reject_chi2 = 18.4;
  // A wall rejected this many times in a row is split into a new node (<= 0: never).
  int gate_split_after = 3;
  // A split node with no second edge this many keyframes on is taken out (<= 0: kept).
  int gate_split_confirm_keyframes = 10;
  // Loop closure: a wall unseen for gate_revisit_keyframes keyframes or more (<= 0: off) is not
  // rejected, only scaled down, for gate_revisit_window keyframes (GateConfig).
  int gate_revisit_keyframes = 0;
  int gate_revisit_window = 20;
  // Heading error: a rejected wall observation goes in when another wall was rejected with an
  // azimuth innovation of the same sign within gate_consensus_tol_deg, in the last
  // gate_consensus_window keyframes (<= 0: off; GateConfig).
  int gate_consensus_window = 0;
  double gate_consensus_tol_deg = 3.0;
  // A3.4: a wall edge over outlier_chi2 after outlier_streak optimizations in a row is
  // switched off and the graph optimized again (main graph only).
  bool outlier_removal_enable = false;
  double outlier_chi2 = 16.3;
  int outlier_streak = 3;
  // Main graph: stop an optimization when an iteration gains less than this share of the robust
  // chi2 (<= 0: g2o's own stop and the 100-iteration cap only).
  double optimizer_gain_threshold = 0.0;
  // A3.7: floor (std) of a merged wall edge's azimuth and distance; <= 0: none.
  double wall_merge_azimuth_floor_deg = 0.0;
  double wall_merge_distance_floor_m = 0.0;
  // Module B: relation edges between walls (main graph only, relation_manager.hpp).
  bool relations_enable = false;
  std::vector<std::string> relation_types = {"parallel", "orthogonal", "coplanar"};
  double relation_angle_tol_deg = 3.0;
  double relation_sigma_angle_deg = 1.0;
  double relation_sigma_dist_m = 0.05;
  int relation_k_candidates = 5;
  int relation_max_per_type = 0;  // per wall and type; 0: no cap
  double relation_coplanar_gap_m = 2.0;
  double relation_dcs_phi = 1.0;
  int relation_prune_streak = 5;
  double relation_inject_wrong = 0.0;  // C7: fraction of wrong relations (test only)
  double relation_inject_angle_deg = 3.0;
  // Std (deg) of a prior keeping every wall (plane) landmark vertical; <= 0 disables it.
  double wall_vertical_prior_std_deg = 0.0;
  double wall_manhattan_prior_std_deg = 0.0;
  double wall_manhattan_reference_yaw_deg = 0.0;
  double wall_manhattan_max_deviation_deg = 10.0;
  Eigen::Isometry3d earth_to_map_transform;
  std::vector<FixedObject> fixed_objects;
};

class CsvLogger;

class OptimizerG2O
{
public:
  OptimizerG2O();
  ~OptimizerG2O() {}
  void setCsvLogger(CsvLogger * logger) { csv_logger_ = logger; }
  // Wall edges the gate has seen so far.
  struct GateCounts
  {
    int tested = 0, scaled = 0, rejected = 0, untested = 0, split = 0, pruned = 0, outliers = 0;
  };
  const GateCounts & gateCounts() const {return gate_counts_;}
  bool relationsEnabled() const {return relations_.enable;}
  const dps_slam::RelationConfig & relationConfig() const {return relations_;}
  std::shared_ptr<GraphG2O> main_graph;
  std::shared_ptr<GraphG2O> temp_graph;
  std::mutex graph_mutex_;
  void setParameters(const OptimizerG2OParameters & _params);
  // Thread-safe: acquire graph_mutex_ internally. earth_map_transform_/map_odom_tranform_
  // and the main graph's optimized vertex estimates are read/written from both the
  // odometry-callback thread and the 100 Hz TF-publish timer thread (separate callback
  // groups under the MultiThreadedExecutor), so these must not be read unlocked.
  Eigen::Isometry3d getMapOdomTransform();
  Eigen::Isometry3d getMapTransform();
  // Per-keyframe optimized trajectory, in main_graph's internal (map-anchored)
  // frame -- compose with getMapTransform() to express in earth frame.
  std::vector<Eigen::Isometry3d> getMainGraphKeyframePoses();
  // Raw odometry pose each keyframe was created with, same order as above.
  std::vector<Eigen::Isometry3d> getMainGraphKeyframeRawPoses();
  // The keyframes handleNewOdom() added, stamp (ns) and current optimized pose in the earth
  // frame (the graph's frame), in insertion order: the final trajectory (trajectory_output).
  std::vector<std::pair<int64_t, Eigen::Isometry3d>> getKeyframeTrajectory();
  Eigen::Isometry3d filterTransform(Eigen::Isometry3d _last_transform, Eigen::Isometry3d _new_transform);

  bool handleNewOdom(
    const OdometryWithCovariance & _new_odometry);
  void handleNewObjectDetection(
    ObjectDetection * _object,
    const OdometryInfo & _detection_odometry_info);
  bool generateOdometryInfo(
    const OdometryWithCovariance & _new_odometry,
    const OdometryWithCovariance & _last_odometry_added,
    OdometryInfo & _odometry_info);
  void updateOdomMapTransform();
  bool checkAddingNewDetection(
    const OdometryWithCovariance & _detection_odometry,
    OdometryInfo & _detection_odometry_info);
  bool checkAddingConditions(
    const OdometryInfo & _odometry, const double distance_threshold,
    const double orientation_threshold = 999.0);
  bool generateDetectionOdometryInfo(
    const OdometryWithCovariance & _detection_odometry,
    OdometryInfo & _detection_odometry_info);

private:
  // Precondition: graph_mutex_ must already be held by the caller.
  Eigen::Isometry3d getOptimizedPose();
  Eigen::Isometry3d getOptimizedMapPose();
  void updateOdomMapTransformLocked();

  bool first_odom_ = true;
  // Set by the detections callback group under graph_mutex_, read by the odometry one before
  // it takes the lock (to pick the keyframe threshold).
  std::atomic<bool> temp_graph_generated_{false};
  bool init_main_graph_ = true;
  // TODO(dps): add time_threshold_
  double translation_distance_from_last_node_ = 0.0;
  double rotation_distance_from_last_node_ = 0.0;
  double map_odom_transform_alpha_ = 1.0;
  OdometryWithCovariance last_odometry_added_;
  // Stamp of each keyframe handleNewOdom() added to main_graph, in order: they are the last
  // keyframe_stamps_ns_.size() of main_graph's odometry keyframes.
  std::vector<int64_t> keyframe_stamps_ns_;
  OdometryWithCovariance last_detection_odometry_added_;
  Eigen::Isometry3d map_odom_tranform_;
  Eigen::Isometry3d earth_map_transform_;
  // Copies of the two transforms above for readers that must not wait out an optimization
  // (the 100 Hz TF timer, the corrected-pose publisher): graph_mutex_ is held for the whole
  // optimize, which takes hundreds of ms on a large graph.
  std::mutex transform_cache_mutex_;
  Eigen::Isometry3d cached_map_odom_ = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d cached_earth_map_ = Eigen::Isometry3d::Identity();
  void storeTransformCache();
  Eigen::Isometry3d initial_earth_to_map_transform_;
  Eigen::MatrixXd main_graph_object_covariance;

  // PARAMETERS
  double main_graph_odometry_distance_threshold_ = 1.0;     // meters
  double main_graph_odometry_orientation_threshold_ = 1.0;  // radians
  double temp_graph_odometry_distance_threshold_ = 0.1;     // meters
  double temp_graph_odometry_orientation_threshold_ = 0.1;  // radians
  double main_graph_odometry_distance_threshold_if_detections_ = 0.5;     // meters
  double map_odom_security_threshold_ = 2.0;                // meters
  bool odometry_is_relative_ = false;
  bool generate_odom_map_transform_ = false;
  bool calculate_odom_covariance_ = false;
  bool restrict_map_odom_correction_to_xy_yaw_ = true;
  bool level_keyframes_to_odometry_ = false;
  bool throttle_detections_ = true;
  bool use_dual_graph_ = true;
  double robust_kernel_delta_ = 3.0;
  bool huber_delta_by_dof_ = false;
  double odom_covariance_floor_ = 1e-4;
  double odom_yaw_covariance_floor_ = -1.0;
  double odom_translation_covariance_floor_ = -1.0;
  enum class OdomCovarianceMode {Message, DiagDiff, DriftFull};
  OdomCovarianceMode odom_covariance_mode_ = OdomCovarianceMode::Message;
  double odom_drift_covariance_floor_ = 1e-6;
  bool plane_merge_covariance_transform_ = true;
  dps_slam::GateConfig gate_;
  dps_slam::OutlierConfig outliers_;
  dps_slam::RelationConfig relations_;
  double wall_merge_azimuth_floor_rad_ = 0.0;
  double wall_merge_distance_floor_ = 0.0;
  GateCounts gate_counts_;
  double marginals_ms_ = 0.0;  // of the last merge, for its keyframe's health row
  size_t odom_without_drift_ = 0;  // drift_full: odometry that came without a P_drift
  double wall_vertical_prior_std_rad_ = 0.0;
  double wall_manhattan_prior_std_rad_ = 0.0;
  double wall_manhattan_reference_yaw_rad_ = 0.0;
  double wall_manhattan_max_deviation_rad_ = 0.0;
  std::vector<FixedObject> fixed_objects_;
  std::unordered_set<std::string> detections_since_last_keyframe_;
  CsvLogger * csv_logger_ = nullptr;
};

#endif  // AS2_SLAM__OPTIMIZER_G2O_HPP_
