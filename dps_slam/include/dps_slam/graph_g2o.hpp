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
 *  \file       graph_g2o.hpp
 *  \brief      An state estimation server for AeroStack2
 *  \authors    David Pérez Saura
 *              Miguel Fernández Cortizas
 *
 *  \copyright  Copyright (c) 2024 Universidad Politécnica de Madrid
 *              All Rights Reserved
 ********************************************************************************/

#ifndef AS2_SLAM__GRAPH_G2O_HPP_
#define AS2_SLAM__GRAPH_G2O_HPP_

#include <g2o/core/optimizable_graph.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/types/slam3d/types_slam3d.h>
#include <g2o/types/slam3d/vertex_se3.h>
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>

#include "dps_slam/consistency_gate.hpp"
#include "dps_slam/graph_edge_types.hpp"
#include "dps_slam/graph_node_types.hpp"
#include "dps_slam/object_detection_types.hpp"
#include "utils/general_utils.hpp"

struct ObjectNodeInfo
{
  ObjectNodeInfo(
    const std::string & _id,
    g2o::HyperGraph::Vertex * _node,
    const Eigen::MatrixXd & _covariance);
  ~ObjectNodeInfo() {}

  std::string object_id;
  g2o::HyperGraph::Vertex * node;
  Eigen::MatrixXd covariance;
};

class GraphG2O
{
public:
  explicit GraphG2O(std::string _name);
  ~GraphG2O() {}

  std::string getName();
  std::vector<GraphNode *> getNodes();
  std::vector<GraphEdge *> getEdges();
  std::unordered_map<std::string, GraphNode *> getObjectNodes();
  // Current optimized pose of every odometry keyframe, in insertion order -- the
  // full corrected trajectory, unlike getLastOdomNode() (most recent only).
  std::vector<Eigen::Isometry3d> getOdomKeyframePoses();
  // Raw odometry pose each keyframe was created with, before optimization, same
  // order as getOdomKeyframePoses().
  std::vector<Eigen::Isometry3d> getOdomKeyframeRawPoses();
  OdomNode * getLastOdomNode();
  OdomNode * getMapNode();
  void setMapNode(OdomNode * _map_node);

  void addNode(GraphNode & _node);
  void addEdge(GraphEdge & _edge);
  void addNewKeyframe(
    const Eigen::Isometry3d & _absolute_pose,
    const Eigen::Isometry3d & _relative_pose,
    const Eigen::MatrixXd & _relative_covariance);
  void addNewObjectDetection(ObjectDetection * _object);
  Eigen::MatrixXd computeNodeCovariance(GraphNode * _node);

  bool optimizeGraph();
  void reportNanEdges();
  void setFixedObjects(const std::vector<FixedObject> & _fixed_objects);
  void initGraph(const Eigen::Isometry3d & _initial_pose = Eigen::Isometry3d::Identity());
  // Huber delta applied to every edge added from now on (addEdge()). Without a robust
  // kernel, a single mismatched/outlier observation has unbounded influence on the
  // optimized trajectory under plain least-squares. Needs empirical tuning against
  // real data; roughly, smaller = rejects outliers more aggressively.
  void setRobustKernelDelta(double _delta);
  // true: the Huber delta of an edge added from now on is sqrt(chi2(its dof, 0.95)) instead of
  // the one delta above (dps_slam::huberDelta()).
  void setHuberDeltaByDof(bool _by_dof);
  // When true (default), every keyframe added from now on gets a HeightPriorEdge
  // pinning its z to raw odometry. See graph_edge_types.hpp.
  void setRestrictKeyframeHeightToOdometry(bool _restrict);
  void setLevelKeyframesToOdometry(bool _level);
  // Std (rad) of a prior keeping every plane landmark added from now on vertical
  // (g2o_custom::EdgePlaneVertical); <= 0 disables it.
  void setWallVerticalPriorStd(double _std_rad);
  void setWallManhattanPrior(double _std_rad, double _reference_yaw_rad, double _max_deviation_rad);
  // A3 consistency gate of the wall edges to planes already in the graph (main graph only):
  // the innovation of a new edge, against the marginals cacheMarginals() keeps, scales the
  // edge's information down or leaves the edge out (consistency_gate.hpp).
  void setGate(const dps_slam::GateConfig & _gate) {gate_ = _gate;}
  void setOutlierRemoval(const dps_slam::OutlierConfig & _outliers) {outliers_ = _outliers;}
  // Before merging the walls _ids into the graph, after addNewKeyframe(): the marginal
  // covariances of the keyframe the last optimizeGraph() ended at and of every node of these
  // walls (split ones too), with the keyframe-plane cross blocks, in one computeMarginals() of
  // that optimization's Hessian. The time it took (ms), < 0 if it failed (the walls then go in
  // ungated).
  double cacheMarginals(const std::vector<std::string> & _ids);
  // The gated edges since the last call, and how many could not be gated (no marginal).
  std::vector<dps_slam::GateRecord> takeGateRecords();
  int takeGateUntested();
  // Split nodes taken out since the last call (gate_.split_confirm_keyframes).
  int takeGatePruned();
  // Wall edges switched off since the last call (A3.4).
  std::vector<dps_slam::OutlierRecord> takeOutlierRecords();
  std::shared_ptr<g2o::SparseOptimizer> graph_;  // g2o graph

  std::unordered_map<std::string, GraphNode *> obj_id2node_;
  std::vector<ObjectNodeInfo> obj_nodes_info_;

private:
  int n_vertices_ = 0;
  int n_edges_ = 0;
  std::string name_;
  OdomNode * last_odom_node_;
  OdomNode * map_node_;
  std::vector<OdomNode *> odom_keyframes_;
  std::vector<Eigen::Isometry3d> odom_keyframe_raw_poses_;
  std::vector<GraphNode *> graph_nodes_;
  std::vector<GraphEdge *> graph_edges_;
  double robust_kernel_delta_ = 3.0;
  bool huber_delta_by_dof_ = false;
  bool restrict_keyframe_height_to_odometry_ = true;
  bool level_keyframes_to_odometry_ = false;
  double wall_vertical_prior_std_rad_ = 0.0;
  double wall_manhattan_prior_std_rad_ = 0.0;
  double wall_manhattan_reference_yaw_rad_ = 0.0;
  double wall_manhattan_max_deviation_rad_ = 0.0;

  void addPlanePriors(GraphNodePlane * _plane);
  void extendPlaneBoundary(GraphNode * _node, ObjectDetection * _detection);
  // An observation of a wall the graph has: to the node of it that fits best, scaled, or left
  // out; split off into a new node after gate_.split_after rejections in a row.
  void addGatedWallObservation(ObjectDetection * _detection);
  // Take out the split nodes that never got a second edge (gate_.split_confirm_keyframes).
  void pruneSplitNodes();
  // A3.4, after an optimization: count the wall edges over outliers_.chi2, switch off those
  // over it outliers_.streak times in a row. true: some were.
  bool switchOffOutliers();
  // false: no marginal of the node, or no prediction of last_odom_node_.
  bool predictWall(GraphNode * _node, GraphEdge * _edge, dps_slam::WallInnovation & _w);
  struct PlaneMarginal
  {
    Eigen::Matrix3d cov;
    Eigen::Matrix<double, 6, 3> cross;  // with marginal_keyframe_
  };
  dps_slam::GateConfig gate_;
  std::unordered_map<const g2o::VertexPlane *, PlaneMarginal> plane_marginals_;
  OdomNode * optimized_keyframe_ = nullptr;  // last_odom_node_ at the last optimizeGraph()
  OdomNode * marginal_keyframe_ = nullptr;
  Eigen::Matrix<double, 6, 6> keyframe_marginal_ = Eigen::Matrix<double, 6, 6>::Zero();
  // The last keyframe's odometry edge: from, measurement, covariance in the edge's error.
  OdomNode * increment_from_ = nullptr;
  Eigen::Isometry3d increment_ = Eigen::Isometry3d::Identity();
  Eigen::Matrix<double, 6, 6> increment_cov_ = Eigen::Matrix<double, 6, 6>::Zero();
  std::vector<dps_slam::GateRecord> gate_records_;
  int gate_untested_ = 0;
  // Split walls: the nodes of a wall (its id, then id/1, ...), the one its last edge went to,
  // and its rejections in a row.
  std::unordered_map<std::string, std::vector<std::string>> wall_keys_;
  std::unordered_map<std::string, std::string> wall_active_;
  std::unordered_map<std::string, int> reject_streak_;
  std::unordered_map<std::string, int> wall_splits_;  // split nodes made so far: names them
  struct SplitNode
  {
    std::string id;
    int keyframe = 0;  // odom_keyframes_.size() when it was made
    GraphEdge * first_edge = nullptr;
  };
  std::unordered_map<std::string, SplitNode> unconfirmed_splits_;  // by key, until a 2nd edge
  int gate_pruned_ = 0;
  dps_slam::OutlierConfig outliers_;
  std::unordered_map<const g2o::OptimizableGraph::Edge *, int> outlier_streak_;
  std::vector<dps_slam::OutlierRecord> outlier_records_;
};

#endif  // AS2_SLAM__GRAPH_G2O_HPP_
