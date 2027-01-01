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

/**
 * @file graph_g2o.cpp
 *
 * OptimizerG2O class implementation for AeroStack2
 *
 * @author David Pérez Saura
 *         Miguel Fernández Cortizas
 */

#include "dps_slam/graph_g2o.hpp"
#include <typeinfo>
#include <sstream>

#include <Eigen/src/Core/Matrix.h>
#include <Eigen/src/Core/util/IndexedViewHelper.h>
#include <Eigen/src/Geometry/Transform.h>
#include <g2o/core/optimization_algorithm_factory.h>
#include <g2o/core/robust_kernel_impl.h>

#include <g2o/core/parameter.h>
#include <g2o/types/slam3d/parameter_se3_offset.h>
#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <iostream>
#include <chrono>
#include <utility>

#include "dps_slam/graph_edge_types.hpp"
#include "dps_slam/graph_node_types.hpp"
#include "dps_slam/object_detection_types.hpp"
#include "utils/conversions.hpp"
#include "utils/general_utils.hpp"
#include "utils/debug_utils.hpp"

G2O_USE_OPTIMIZATION_LIBRARY(pcg)
G2O_USE_OPTIMIZATION_LIBRARY(cholmod)
G2O_USE_OPTIMIZATION_LIBRARY(csparse)

GraphG2O::GraphG2O(std::string _name)
{
  name_ = _name;
  FLAG_GRAPH("Create " << name_);

  graph_ = std::make_shared<g2o::SparseOptimizer>();                   // g2o graph
  std::string solver_type = "lm_var_cholmod";                          // Check list of solver types
  // INFO("construct solver: " << solver_type);
  g2o::OptimizationAlgorithmFactory * solver_factory =
    g2o::OptimizationAlgorithmFactory::instance();
  g2o::OptimizationAlgorithmProperty solver_property;
  g2o::OptimizationAlgorithm * solver = solver_factory->construct(solver_type, solver_property);
  graph_->setAlgorithm(solver);

  g2o::ParameterSE3Offset * sensorOffset = new g2o::ParameterSE3Offset;
  sensorOffset->setOffset(Eigen::Isometry3d().Identity());
  sensorOffset->setId(0);
  graph_->addParameter(sensorOffset);


  if (!graph_->solver()) {
    std::cerr << std::endl;
    std::cerr << "error : failed to allocate main solver!!" << std::endl;
    solver_factory->listSolvers(std::cerr);
    std::cerr << "-------------" << std::endl;
    std::cin.ignore(1);
    return;
  }

  n_vertices_ = 0;
  n_edges_ = 0;
}

std::string GraphG2O::getName() {return name_;}
std::vector<GraphNode *> GraphG2O::getNodes() {return graph_nodes_;}
std::vector<Eigen::Isometry3d> GraphG2O::getOdomKeyframePoses()
{
  std::vector<Eigen::Isometry3d> poses;
  poses.reserve(odom_keyframes_.size());
  for (auto * node : odom_keyframes_) {
    poses.push_back(node->getPose());
  }
  return poses;
}
std::vector<Eigen::Isometry3d> GraphG2O::getOdomKeyframeRawPoses() {return odom_keyframe_raw_poses_;}
std::vector<GraphEdge *> GraphG2O::getEdges() {return graph_edges_;}
std::unordered_map<std::string, GraphNode *> GraphG2O::getObjectNodes() {return obj_id2node_;}
OdomNode * GraphG2O::getLastOdomNode() {return last_odom_node_;}
OdomNode * GraphG2O::getMapNode() {return map_node_;}

void GraphG2O::setMapNode(OdomNode * _map_node)
{
  map_node_ = _map_node;
}

void GraphG2O::setFixedObjects(const std::vector<FixedObject> & _fixed_objects)
{
  for (auto object : _fixed_objects) {
    GraphNode * fixed_node = nullptr;

    if (object.type == "aruco") {
      fixed_node = new ArucoNode(object.isometry);
    } else if (object.type == "gate") {
      fixed_node = new GateNode(object.isometry.translation());
    }

    if (fixed_node) {   // Check if the pointer was initialized
      fixed_node->setFixed();
      // fixed_node->setCovariance(aruco_covariance);
      addNode(*fixed_node);
      obj_id2node_[object.id] = fixed_node;
      FLAG_GRAPH("Added fixed object ID: " << object.id);
    } else {
      FLAG_GRAPH("Warning: Unrecognized object type: " << object.type);
    }
  }
}

void GraphG2O::initGraph(const Eigen::Isometry3d & _initial_pose)
{
  // this position will help to find the correct solution (like the prior)
  // Initial_pose is set to (0,0,0) by default
  Eigen::Isometry3d node_pose = _initial_pose;
  OdomNode * fixed_node(new OdomNode(node_pose));
  fixed_node->setFixed();
  addNode(*fixed_node);
  last_odom_node_ = fixed_node;
  odom_keyframes_.push_back(fixed_node);
  odom_keyframe_raw_poses_.push_back(node_pose);
}

bool GraphG2O::optimizeGraph()
{
  if (graph_->vertices().size() == 0) {
    ERROR_GRAPH("No vertices in the optimizer! Skipping optimization.");
    return false;
  }
  if (graph_->edges().size() == 0) {
    ERROR_GRAPH("No edges in the optimizer! Skipping optimization.");
    return false;
  }

  DEBUG_START_TIMER
  // The gate's marginals belong to the last optimization: drop them before this one.
  plane_marginals_.clear();
  marginal_keyframe_ = nullptr;
  optimized_keyframe_ = nullptr;
  if (gate_.enable) {pruneSplitNodes();}
  if (relations_.enable) {removePrunedRelations();}
  const int num_iterations = 100;
  // INFO_GRAPH("--- optimizing graph ---");
  INFO_GRAPH("nodes: " << graph_->vertices().size() << "   edges: " << graph_->edges().size());
  // std::cout << "optimizing... " << std::flush;
  // std::cout << "init" << std::endl;
  graph_->initializeOptimization();
  graph_->setVerbose(false);

  // chi2() sums the error vectors the edges currently hold; initializeOptimization()
  // does not fill them, so on an edge added since the last optimization it reads an
  // uninitialized vector. Compute the errors first, or the check below fires on
  // garbage rather than on the graph.
  graph_->computeActiveErrors();
  double chi2 = graph_->chi2();
  if (std::isnan(chi2)) {
    ERROR_GRAPH("GRAPH RETURNED A NAN BEFORE OPTIMIZATION");
    reportNanEdges();
    // return false;
  }
  // std::cout << "Start optimization" << std::endl;
  const auto g2o_start = std::chrono::steady_clock::now();
  last_iterations_ = graph_->optimize(num_iterations);
  last_iterations_again_ = 0;
  if (outliers_.enable && switchOffOutliers()) {
    // Without them: the estimate, and the Hessian the gate's marginals come from.
    graph_->initializeOptimization();
    graph_->computeActiveErrors();
    last_iterations_again_ = graph_->optimize(num_iterations);
  }
  last_g2o_ms_ = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - g2o_start).count();
  // int iterations = graph_->optimize(num_iterations);
  // FLAG_GRAPH("Optimization done");
  // std::cout << "iterations: " << iterations << " / " << num_iterations << std::endl;
  // std::cout << "chi2: (before)" << chi2 << " -> (after)" << graph->chi2() << std::endl;
  if (std::isnan(graph_->chi2())) {
    // FIXME(dps): If temp graph, reset
    // throw std::invalid_argument("GRAPH RETURNED A NAN...STOPPING THE EXPERIMENT");
    ERROR_GRAPH("GRAPH RETURNED A NAN AFTER OPTIMIZATION");
    return false;
  }
  optimized_keyframe_ = last_odom_node_;
  if (relations_.enable) {
    // On this optimization's Hessian: before anything changes the graph.
    const auto start = std::chrono::steady_clock::now();
    proposeRelations();
    pruneRelations();
    relations_ms_ += std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
  }
  DEBUG_LOG_DURATION_GRAPH
  return true;
}

// Diagnostic for the NaN chi2 above: name the edges responsible, so a
// non-finite information matrix or a non-finite estimate can be traced to the
// measurement that produced it instead of being reported as an anomaly.
void GraphG2O::reportNanEdges()
{
  int reported = 0;
  for (auto * hedge : graph_->edges()) {
    auto * e = dynamic_cast<g2o::OptimizableGraph::Edge *>(hedge);
    if (e == nullptr) {continue;}
    e->computeError();
    const int d = e->dimension();
    const double * info = e->informationData();
    bool info_bad = false;
    for (int i = 0; info != nullptr && i < d * d; ++i) {
      if (!std::isfinite(info[i])) {info_bad = true; break;}
    }
    const bool chi_bad = !std::isfinite(e->chi2());
    if (!info_bad && !chi_bad) {continue;}
    std::ostringstream os;
    os << "NAN SOURCE edge id=" << e->id() << " type=" << typeid(*e).name()
       << " dim=" << d << " chi2=" << e->chi2()
       << " info_finite=" << (info_bad ? 0 : 1) << " info_diag=[";
    for (int i = 0; info != nullptr && i < d; ++i) {
      os << info[i * d + i] << " ";
    }
    os << "] vertices=[";
    for (auto * hv : e->vertices()) {
      auto * v = dynamic_cast<g2o::OptimizableGraph::Vertex *>(hv);
      os << (v ? v->id() : -1) << " ";
    }
    os << "]";
    ERROR_GRAPH(os.str());
    if (++reported >= 3) {break;}
  }
}

void GraphG2O::addNode(GraphNode & _node)
{
  int id = n_vertices_++;
  _node.getVertex()->setId(id);
  if (!graph_){
    WARN_GRAPH("Graph is null");
    return;
  }
  if (!graph_->addVertex(_node.getVertex())) {
    WARN_GRAPH("Vertex not added");
    return;
  }
  graph_nodes_.emplace_back(&_node);
}

void GraphG2O::setRobustKernelDelta(double _delta)
{
  robust_kernel_delta_ = _delta;
}

void GraphG2O::setHuberDeltaByDof(bool _by_dof)
{
  huber_delta_by_dof_ = _by_dof;
}

void GraphG2O::setLevelKeyframesToOdometry(bool _level)
{
  level_keyframes_to_odometry_ = _level;
}

void GraphG2O::setRestrictKeyframeHeightToOdometry(bool _restrict)
{
  restrict_keyframe_height_to_odometry_ = _restrict;
}

void GraphG2O::setWallManhattanPrior(
  double _std_rad, double _reference_yaw_rad, double _max_deviation_rad)
{
  wall_manhattan_prior_std_rad_ = _std_rad;
  wall_manhattan_reference_yaw_rad_ = _reference_yaw_rad;
  wall_manhattan_max_deviation_rad_ = _max_deviation_rad;
}

void GraphG2O::setWallVerticalPriorStd(double _std_rad)
{
  wall_vertical_prior_std_rad_ = _std_rad;
}

void GraphG2O::setGainThreshold(double _threshold)
{
  if (_threshold <= 0.0) {
    if (terminate_action_) {
      graph_->removePostIterationAction(terminate_action_);
      delete terminate_action_;
      terminate_action_ = nullptr;
    }
    return;
  }
  if (!terminate_action_) {
    terminate_action_ = new g2o::SparseOptimizerTerminateAction();
    graph_->addPostIterationAction(terminate_action_);
  }
  terminate_action_->setGainThreshold(_threshold);
}

void GraphG2O::addEdge(GraphEdge & _edge)
{
  int id = n_edges_++;
  if (!graph_){
    WARN_GRAPH("Graph is null");
    return;
  }
  if (_edge.getEdge() == nullptr) {
    ERROR_GRAPH("Edge is null");
    return;
  }
  _edge.getEdge()->setId(id);

  auto * optimizable_edge = dynamic_cast<g2o::OptimizableGraph::Edge *>(_edge.getEdge());
  if (optimizable_edge) {
    g2o::RobustKernelHuber * robust_kernel = new g2o::RobustKernelHuber();
    // By dof: sqrt(chi2(dof, 0.95)), the same tail share for every edge type (3.55 for an
    // odometry edge, 2.80 for a wall's); else one delta for all.
    robust_kernel->setDelta(
      huber_delta_by_dof_ ? dps_slam::huberDelta(optimizable_edge->dimension()) :
      robust_kernel_delta_);
    optimizable_edge->setRobustKernel(robust_kernel);
  } else {
    WARN_GRAPH("Edge is not an OptimizableGraph::Edge, robust kernel not set");
  }

  if (!graph_->addEdge(_edge.getEdge())) {
    WARN_GRAPH("Edge not added");
    return;
  }
  graph_edges_.emplace_back(&_edge);
  if (relations_.enable) {
    if (auto * wall = dynamic_cast<GraphEdgeSE3Plane *>(&_edge)) {
      relation_dirty_.insert(static_cast<const g2o::VertexPlane *>(wall->getEdgeSE3Plane()->vertex(1)));
    }
  }
}

void GraphG2O::addNewKeyframe(
  const Eigen::Isometry3d & _absolute_pose,
  const Eigen::Isometry3d & _relative_pose,
  const Eigen::MatrixXd & _relative_covariance)
{
  OdomNode * odom_node(new OdomNode(_absolute_pose));
  addNode(*odom_node);

  Eigen::MatrixXd information_matrix = g2o_custom::se3InformationFromCovariance(_relative_covariance);
  OdomEdge * odom_edge(new OdomEdge(
      last_odom_node_, odom_node, _relative_pose,
      information_matrix));
  if (odom_edge == nullptr) {
    ERROR_GRAPH("Odom edge is null");
    return;
  }
  addEdge(*odom_edge);

  if (restrict_keyframe_height_to_odometry_) {
    // Index 2 (z) of EdgeSE3Prior's error is a plain translation delta, decoupled
    // from rotation, so this pins only z to _absolute_pose -- x, y, and orientation
    // stay free for the rest of the graph to determine.
    Eigen::MatrixXd height_information = Eigen::MatrixXd::Zero(6, 6);
    height_information(2, 2) = 1e6;
    HeightPriorEdge * height_prior_edge(new HeightPriorEdge(
        odom_node, _absolute_pose, height_information));
    addEdge(*height_prior_edge);
    // This is a hard constraint, not a fallible observation; addEdge() attaches a
    // Huber kernel by default, which would cap its pull after a few mm of residual.
    height_prior_edge->getEdgeSE3Prior()->setRobustKernel(nullptr);
  }
  if (level_keyframes_to_odometry_) {
    auto * gravity = new g2o_custom::EdgeSE3Gravity();
    gravity->setId(n_edges_++);
    gravity->setVertex(0, odom_node->getVertexSE3());
    gravity->setMeasurement(g2o_custom::EdgeSE3Gravity::up(_absolute_pose));
    gravity->setInformation(Eigen::Matrix2d::Identity() * 1e6);
    graph_->addEdge(gravity);
  }

  // The covariance of EdgeSE3's error: the rotation's is the quaternion vector part, half
  // the angle (se3InformationFromCovariance()).
  increment_from_ = last_odom_node_;
  increment_ = _relative_pose;
  increment_cov_ = _relative_covariance;
  increment_cov_.bottomRows<3>() *= 0.5;
  increment_cov_.rightCols<3>() *= 0.5;

  last_odom_node_ = odom_node;
  odom_keyframes_.push_back(odom_node);
  odom_keyframe_raw_poses_.push_back(_absolute_pose);
}

void GraphG2O::addNewObjectDetection(
  ObjectDetection * _object_detection)
{
  if (_object_detection == nullptr) {
    return;
  }
  GraphNode * object_node;
  // Get object node from list
  object_node = obj_id2node_[_object_detection->getId()];
  const bool known = object_node != nullptr;
  if (!object_node) {
    object_node = _object_detection->createNode();
    addNode(*object_node);

    obj_id2node_[_object_detection->getId()] = object_node;
    wall_last_keyframe_[_object_detection->getId()] = static_cast<int>(odom_keyframes_.size()) - 1;
    FLAG_GRAPH("Added new object ID: " << _object_detection->getId());
    addPlanePriors(dynamic_cast<GraphNodePlane *>(object_node));
  } else if (!gate_.enable) {
    // Already known: grow a plane's drawn extent with this observation's, so it covers
    // everything seen of it rather than only its first sighting. With the gate, the node the
    // observation goes to grows (addGatedWallObservation()).
    extendPlaneBoundary(object_node, _object_detection);
  }
  if (_object_detection == nullptr) {
    return;
  }

  if (last_odom_node_ == nullptr) {
    ERROR_GRAPH("Last odom node is null, skipping edge creation");
    return;
  }
  if (gate_.enable && known && dynamic_cast<GraphNodePlane *>(object_node)) {
    addGatedWallObservation(_object_detection);
    return;
  }
  GraphEdge * object_edge = _object_detection->createEdge(last_odom_node_, object_node);
  if (object_edge == nullptr) {
    ERROR_GRAPH("Object edge is null");
    return;
  }
  addEdge(*object_edge);
}

void GraphG2O::addPlanePriors(GraphNodePlane * _plane)
{
  if (!_plane) {return;}
  if (wall_vertical_prior_std_rad_ > 0.0) {
    // Keep the wall vertical. Added straight to the g2o graph (no GraphEdge wrapper, so
    // it is not drawn) and with no robust kernel: it is a hard fact, not an observation.
    auto * vertical = new g2o_custom::EdgePlaneVertical();
    vertical->setId(n_edges_++);
    vertical->setVertex(0, _plane->getVertexPlane());
    Eigen::Matrix<double, 1, 1> information;
    information(0, 0) = 1.0 / (wall_vertical_prior_std_rad_ * wall_vertical_prior_std_rad_);
    vertical->setInformation(information);
    graph_->addEdge(vertical);
  }
  // Keep the wall on the building axes, unless it was first seen too far from them.
  if (wall_manhattan_prior_std_rad_ > 0.0 &&
    std::abs(
      g2o_custom::EdgePlaneManhattan::deviation(
        _plane->getPlane().normal(), wall_manhattan_reference_yaw_rad_)) <
    wall_manhattan_max_deviation_rad_)
  {
    auto * manhattan = new g2o_custom::EdgePlaneManhattan();
    manhattan->setId(n_edges_++);
    manhattan->setVertex(0, _plane->getVertexPlane());
    manhattan->setMeasurement(wall_manhattan_reference_yaw_rad_);
    Eigen::Matrix<double, 1, 1> information;
    information(0, 0) = 1.0 / (wall_manhattan_prior_std_rad_ * wall_manhattan_prior_std_rad_);
    manhattan->setInformation(information);
    graph_->addEdge(manhattan);
  }
}

void GraphG2O::extendPlaneBoundary(GraphNode * _node, ObjectDetection * _detection)
{
  auto * plane_node = dynamic_cast<GraphNodePlane *>(_node);
  auto * plane_detection = dynamic_cast<ObjectDetectionPlane *>(_detection);
  if (plane_node && plane_detection) {
    plane_node->extendBoundary(plane_detection->getNodeBoundary());
  }
}

void GraphG2O::addGatedWallObservation(ObjectDetection * _detection)
{
  const std::string id = _detection->getId();
  std::vector<std::string> & keys = wall_keys_[id];
  if (keys.empty()) {keys.push_back(id);}
  const int now = static_cast<int>(odom_keyframes_.size()) - 1;
  bool revisit = false;
  if (gate_.revisit_keyframes > 0) {
    const auto last = wall_last_keyframe_.find(id);
    if (last != wall_last_keyframe_.end() && now - last->second >= gate_.revisit_keyframes) {
      revisit_until_[id] = now + gate_.revisit_window;
      INFO_GRAPH(
        "Wall " << id << " seen again after " << now - last->second << " keyframes: loop closure");
    }
    const auto until = revisit_until_.find(id);
    if (until != revisit_until_.end()) {
      revisit = now <= until->second;
      if (!revisit) {revisit_until_.erase(until);}
    }
  }
  struct Candidate
  {
    std::string key;
    GraphNode * node = nullptr;
    GraphEdge * edge = nullptr;
    bool tested = false;
    dps_slam::WallInnovation w;
    dps_slam::GateDecision g;
  };
  std::vector<Candidate> candidates;
  for (const auto & key : keys) {
    auto node = obj_id2node_.find(key);
    if (node == obj_id2node_.end() || !node->second) {continue;}
    Candidate c;
    c.key = key;
    c.node = node->second;
    c.edge = _detection->createEdge(last_odom_node_, c.node);
    if (!c.edge) {continue;}
    c.tested = predictWall(c.node, c.edge, c.w);
    if (c.tested) {c.g = dps_slam::gateScale(c.w.d2, gate_.accept, gate_.reject);}
    candidates.push_back(c);
  }
  if (candidates.empty()) {return;}

  // The accepted node that fits best. If none is accepted but one could not be tested (no
  // marginal yet), that one, the wall's current node first, ungated; else it is rejected.
  int chosen = -1, closest = -1;
  for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
    const Candidate & c = candidates[i];
    if (!c.tested) {continue;}
    if (closest < 0 || c.w.d2 < candidates[closest].w.d2) {closest = i;}
    if (!c.g.reject && (chosen < 0 || c.w.d2 < candidates[chosen].w.d2)) {chosen = i;}
  }
  // Revisited (loop closure): the closest node, scaled, rather than none.
  bool kept = false;
  if (chosen < 0 && revisit && closest >= 0) {
    chosen = closest;
    kept = true;
  }
  // A heading error, not a wrong wall: another wall was rejected the same way.
  bool agreed = false;
  if (chosen < 0 && !kept && closest >= 0 && gate_.consensus_window > 0 &&
    rejectionConsensus(id, now, candidates[closest].w.error(0)))
  {
    chosen = closest;
    candidates[chosen].g.scale = 1.0;
    agreed = true;
  }
  if (chosen < 0) {
    const auto active = wall_active_.find(id);
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
      if (candidates[i].tested) {continue;}
      if (chosen < 0 || (active != wall_active_.end() && candidates[i].key == active->second)) {
        chosen = i;
      }
    }
  }

  const Candidate * reported = nullptr;
  if (chosen >= 0 && candidates[chosen].tested) {reported = &candidates[chosen];}
  if (chosen < 0) {reported = &candidates[closest];}
  dps_slam::GateRecord r;
  if (reported) {
    r.id = id;
    r.node = reported->key;
    r.keyframe = static_cast<int>(odom_keyframes_.size()) - 1;
    r.d2 = reported->w.d2;
    r.scale = reported->g.scale;
    r.rejected = chosen < 0;
    r.revisit = kept;
    r.consensus = agreed;
    r.error = reported->w.error;
    r.S_diag = reported->w.S.diagonal();
  }

  GraphEdge * added = nullptr;
  if (chosen >= 0) {
    Candidate & c = candidates[chosen];
    if (!c.tested) {
      ++gate_untested_;
    } else if (c.g.scale < 1.0) {
      auto * e = dynamic_cast<GraphEdgeSE3Plane *>(c.edge)->getEdgeSE3Plane();
      e->setInformation(e->information() * c.g.scale);
    }
    extendPlaneBoundary(c.node, _detection);
    unconfirmed_splits_.erase(c.key);  // a second edge: it stays
    added = c.edge;
    addEdge(*added);
    reject_streak_[id] = 0;
    wall_active_[id] = c.key;
    wall_last_keyframe_[id] = now;
    if (c.tested && !kept && !agreed) {revisit_until_.erase(id);}  // passed the gate: closed
  } else if (gate_.split_after > 0 && ++reject_streak_[id] >= gate_.split_after) {
    // Every node of the wall has rejected it split_after times in a row: these observations
    // are of something else (a wall struct_slam matched to the wrong one, or a first estimate
    // that was off). Start a node of their own; the old one keeps its edges.
    const std::string key = id + "/" + std::to_string(++wall_splits_[id]);
    GraphNode * node = _detection->createNode();
    addNode(*node);
    obj_id2node_[key] = node;
    addPlanePriors(dynamic_cast<GraphNodePlane *>(node));
    GraphEdge * edge = _detection->createEdge(last_odom_node_, node);
    if (edge) {addEdge(*edge);}
    if (gate_.split_confirm_keyframes > 0) {
      unconfirmed_splits_[key] = SplitNode{id, static_cast<int>(odom_keyframes_.size()), edge};
    }
    keys.push_back(key);
    WARN_GRAPH(
      "Wall " << id << " rejected " << reject_streak_[id] << " times in a row: split into " <<
        key);
    reject_streak_[id] = 0;
    wall_active_[id] = key;
    wall_last_keyframe_[id] = now;
    r.split = true;
    r.node = key;
  }
  for (auto & c : candidates) {
    if (c.edge == added) {continue;}
    delete c.edge->getEdge();  // never added: the graph does not own it
    delete c.edge;
  }
  if (reported) {gate_records_.push_back(r);}
}

bool GraphG2O::rejectionConsensus(const std::string & _id, int _keyframe, double _azimuth)
{
  auto & log = recent_rejections_;
  log.erase(
    std::remove_if(
      log.begin(), log.end(), [&](const RejectedAzimuth & _r) {
        return _keyframe - _r.keyframe > gate_.consensus_window;
      }), log.end());
  const double tol = gate_.consensus_tol_rad;
  bool agreed = false;
  if (std::abs(_azimuth) >= 0.5 * tol) {
    for (const auto & r : log) {
      if (r.id == _id || std::abs(r.azimuth) < 0.5 * tol) {continue;}
      if ((r.azimuth > 0.0) == (_azimuth > 0.0) && std::abs(r.azimuth - _azimuth) <= tol) {
        agreed = true;
        break;
      }
    }
  }
  log.push_back(RejectedAzimuth{_id, _keyframe, _azimuth});
  if (agreed) {
    INFO_GRAPH(
      "Wall " << _id << " rejected with azimuth innovation " << _azimuth * 180.0 / M_PI <<
        " deg, as another wall was: a heading error, kept");
  }
  return agreed;
}

void GraphG2O::pruneSplitNodes()
{
  if (gate_.split_confirm_keyframes <= 0) {return;}
  const int now = static_cast<int>(odom_keyframes_.size());
  for (auto it = unconfirmed_splits_.begin(); it != unconfirmed_splits_.end(); ) {
    if (now - it->second.keyframe < gate_.split_confirm_keyframes) {
      ++it;
      continue;
    }
    const std::string key = it->first;
    const SplitNode split = it->second;
    it = unconfirmed_splits_.erase(it);
    const auto node = obj_id2node_.find(key);
    if (node == obj_id2node_.end()) {continue;}
    auto * plane = dynamic_cast<GraphNodePlane *>(node->second);
    if (!plane) {continue;}
    g2o::VertexPlane * vertex = plane->getVertexPlane();
    for (auto * e : vertex->edges()) {
      outlier_streak_.erase(static_cast<g2o::OptimizableGraph::Edge *>(e));
    }
    forgetRelations(vertex);
    graph_edges_.erase(
      std::remove(graph_edges_.begin(), graph_edges_.end(), split.first_edge), graph_edges_.end());
    graph_nodes_.erase(
      std::remove(graph_nodes_.begin(), graph_nodes_.end(), node->second), graph_nodes_.end());
    graph_->removeVertex(vertex);  // with its edge and priors: g2o deletes them
    delete split.first_edge;
    delete plane;
    obj_id2node_.erase(node);
    std::vector<std::string> & keys = wall_keys_[split.id];
    keys.erase(std::remove(keys.begin(), keys.end(), key), keys.end());
    if (wall_active_[split.id] == key) {wall_active_[split.id] = keys.back();}
    ++gate_pruned_;
    INFO_GRAPH("Split wall " << key << " still on one edge after " <<
      gate_.split_confirm_keyframes << " keyframes: taken out");
  }
}

bool GraphG2O::switchOffOutliers()
{
  bool any = false;
  for (auto * hyper_edge : graph_->edges()) {
    auto * wall = dynamic_cast<g2o_custom::EdgeSE3Plane3D *>(hyper_edge);
    if (!wall || wall->level() != 0) {continue;}
    wall->computeError();
    const double chi2 = wall->chi2();  // of its information: no robust kernel
    if (chi2 <= outliers_.chi2) {
      outlier_streak_.erase(wall);
      continue;
    }
    if (++outlier_streak_[wall] < outliers_.streak) {continue;}
    outlier_streak_.erase(wall);
    wall->setLevel(1);
    any = true;
    dps_slam::OutlierRecord r;
    r.keyframe = static_cast<int>(odom_keyframes_.size()) - 1;
    r.edge_keyframe = -1;
    for (size_t i = 0; i < odom_keyframes_.size(); ++i) {
      if (odom_keyframes_[i]->getVertexSE3() == wall->vertex(0)) {
        r.edge_keyframe = static_cast<int>(i);
      }
    }
    for (const auto & object : obj_id2node_) {
      auto * plane = dynamic_cast<GraphNodePlane *>(object.second);
      if (plane && plane->getVertexPlane() == wall->vertex(1)) {r.node = object.first;}
    }
    r.chi2 = chi2;
    r.error = wall->error();
    outlier_records_.push_back(r);
  }
  return any;
}

bool GraphG2O::predictWall(GraphNode * _node, GraphEdge * _edge, dps_slam::WallInnovation & _w)
{
  auto * plane = dynamic_cast<GraphNodePlane *>(_node);
  auto * wall = dynamic_cast<GraphEdgeSE3Plane *>(_edge);
  if (!plane || !wall || marginal_keyframe_ == nullptr) {return false;}
  const auto it = plane_marginals_.find(plane->getVertexPlane());
  if (it == plane_marginals_.end()) {return false;}
  // The edge hangs on last_odom_node_: its pose is predicted from marginal_keyframe_'s, by the
  // odometry edge in between if there is one.
  Eigen::Isometry3d increment = Eigen::Isometry3d::Identity();
  Eigen::Matrix<double, 6, 6> increment_cov = Eigen::Matrix<double, 6, 6>::Zero();
  if (last_odom_node_ != marginal_keyframe_) {
    if (increment_from_ != marginal_keyframe_) {return false;}
    increment = increment_;
    increment_cov = increment_cov_;
  }
  auto * e = wall->getEdgeSE3Plane();
  Eigen::Matrix<double, 9, 9> joint;
  joint.topLeftCorner<6, 6>() = keyframe_marginal_;
  joint.topRightCorner<6, 3>() = it->second.cross;
  joint.bottomLeftCorner<3, 6>() = it->second.cross.transpose();
  joint.bottomRightCorner<3, 3>() = it->second.cov;
  const Eigen::Matrix3d R = e->information().inverse();
  _w = dps_slam::wallInnovation(
    marginal_keyframe_->getVertexSE3()->estimate(), increment, increment_cov,
    plane->getVertexPlane()->estimate(), joint, e->measurement(), R);
  return true;
}

double GraphG2O::cacheMarginals(const std::vector<std::string> & _ids)
{
  const auto start = std::chrono::steady_clock::now();
  plane_marginals_.clear();
  keyframe_marginal_.setZero();
  marginal_keyframe_ = optimized_keyframe_;
  if (marginal_keyframe_ == nullptr) {return -1.0;}
  // Vertices added since the optimization have no Hessian block yet (index -1), nor has a
  // fixed one: its marginal is zero.
  const int k = marginal_keyframe_->getVertexSE3()->hessianIndex();
  std::vector<std::pair<int, int>> blocks;
  std::vector<std::pair<const g2o::VertexPlane *, int>> planes;
  if (k >= 0) {blocks.emplace_back(k, k);}
  for (const auto & id : _ids) {
    const auto split = wall_keys_.find(id);
    const std::vector<std::string> keys =
      split == wall_keys_.end() ? std::vector<std::string>{id} : split->second;
    for (const auto & key : keys) {
      const auto node = obj_id2node_.find(key);
      if (node == obj_id2node_.end()) {continue;}
      auto * plane = dynamic_cast<GraphNodePlane *>(node->second);
      if (!plane) {continue;}
      const int p = plane->getVertexPlane()->hessianIndex();
      if (p < 0) {continue;}
      planes.emplace_back(plane->getVertexPlane(), p);
      blocks.emplace_back(p, p);
      if (k >= 0) {blocks.emplace_back(std::min(k, p), std::max(k, p));}
    }
  }
  if (planes.empty()) {return 0.0;}
  g2o::SparseBlockMatrix<Eigen::MatrixXd> spinv;
  if (!graph_->computeMarginals(spinv, blocks)) {
    WARN_GRAPH("computeMarginals failed: the next wall edges go in ungated");
    marginal_keyframe_ = nullptr;
    return -1.0;
  }
  if (k >= 0 && spinv.block(k, k)) {keyframe_marginal_ = *spinv.block(k, k);}
  for (const auto & plane : planes) {
    const int p = plane.second;
    if (!spinv.block(p, p)) {continue;}
    PlaneMarginal m;
    m.cov = *spinv.block(p, p);
    m.cross.setZero();
    if (k >= 0 && k < p && spinv.block(k, p)) {m.cross = *spinv.block(k, p);}
    if (k >= 0 && k > p && spinv.block(p, k)) {m.cross = spinv.block(p, k)->transpose();}
    plane_marginals_[plane.first] = m;
  }
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void GraphG2O::forgetRelations(const g2o::VertexPlane * _plane)
{
  relation_dirty_.erase(_plane);
  for (auto it = blacklist_.begin(); it != blacklist_.end(); ) {
    it = (it->first == _plane || it->second == _plane) ? blacklist_.erase(it) : std::next(it);
  }
  relations_list_.erase(
    std::remove_if(relations_list_.begin(), relations_list_.end(),
    [&](const Relation & r) {
      const bool mine = r.planes.first == _plane || r.planes.second == _plane;
      if (mine) {related_.erase(r.planes);}
      return mine;  // the edge is the graph's: removeVertex() deletes it
    }), relations_list_.end());
}

void GraphG2O::proposeRelations()
{
  if (relation_dirty_.empty()) {return;}
  // The walls in the graph with a Hessian block (not new since the optimization), and not an
  // unconfirmed split (it may be taken out).
  struct Wall
  {
    std::string key;
    GraphNodePlane * node = nullptr;
    int index = -1;
    std::set<const g2o::HyperGraph::Vertex *> keyframes;  // O_k: the keyframes it has edges to
    Eigen::Vector3d middle = Eigen::Vector3d::Zero();
    bool has_middle = false;
  };
  // In key order, as the dirty walls and candidates below: edge ids, and so the optimization,
  // must not depend on where the vertices happen to be in memory.
  std::vector<Wall> list;
  for (const auto & object : obj_id2node_) {
    auto * plane = dynamic_cast<GraphNodePlane *>(object.second);
    if (!plane || unconfirmed_splits_.count(object.first)) {continue;}
    const g2o::VertexPlane * v = plane->getVertexPlane();
    if (v->hessianIndex() < 0) {continue;}
    Wall w;
    w.key = object.first;
    w.node = plane;
    w.index = v->hessianIndex();
    for (auto * e : v->edges()) {
      auto * edge = dynamic_cast<g2o_custom::EdgeSE3Plane3D *>(e);
      if (edge && edge->level() == 0) {w.keyframes.insert(edge->vertex(0));}
    }
    const auto & boundary = plane->getBoundary();
    if (boundary.size() >= 2) {
      w.middle = 0.5 * (boundary[0] + boundary[1]);
      w.has_middle = true;
    }
    list.push_back(w);
  }
  std::sort(list.begin(), list.end(), [](const Wall & a, const Wall & b) {return a.key < b.key;});
  std::unordered_map<const g2o::VertexPlane *, Wall> walls;
  for (const auto & w : list) {walls[w.node->getVertexPlane()] = w;}

  // Candidates of each dirty wall: the k nearest walls it shares no keyframe with.
  std::vector<PlanePair> pairs;
  std::set<PlanePair> queued;
  for (const auto & k : list) {
    const g2o::VertexPlane * kv = k.node->getVertexPlane();
    if (!relation_dirty_.erase(kv)) {continue;}  // the rest stay dirty: no Hessian block yet
    if (!k.has_middle) {continue;}
    std::vector<std::pair<double, const Wall *>> near;
    for (const auto & j : list) {
      const g2o::VertexPlane * jv = j.node->getVertexPlane();
      if (jv == kv || !j.has_middle) {continue;}
      bool shared = false;
      for (const auto * kf : k.keyframes) {
        if (j.keyframes.count(kf)) {shared = true; break;}
      }
      if (shared) {continue;}
      near.emplace_back((j.middle - k.middle).norm(), &j);
    }
    const size_t n = std::min(near.size(), static_cast<size_t>(std::max(relations_.k_candidates, 0)));
    std::partial_sort(near.begin(), near.begin() + n, near.end(),
      [](const auto & a, const auto & b) {
        return a.first < b.first || (a.first == b.first && a.second->key < b.second->key);
      });
    // The k nearest first, then those not related yet: a wall seen again does not reach further
    // out each time, so it proposes at most k relations (others may propose more to it).
    for (size_t i = 0; i < n; ++i) {
      // The sets hold pairs in pointer order (planePair()); the edge's vertices go in key order.
      const g2o::VertexPlane * jv = near[i].second->node->getVertexPlane();
      const PlanePair key = planePair(kv, jv);
      if (related_.count(key) || blacklist_.count(key) || queued.count(key)) {continue;}
      queued.insert(key);
      pairs.push_back(k.key < near[i].second->key ? PlanePair(kv, jv) : PlanePair(jv, kv));
    }
  }
  if (pairs.empty()) {return;}

  // Relation edges of each type per wall, for max_per_type: the hypotheses come nearest first for
  // each wall, so a full wall keeps its nearest relations. Per type, so that a wall full of
  // parallel relations across a corridor still takes the coplanar one to its next piece.
  std::map<std::pair<const g2o::VertexPlane *, dps_slam::RelationType>, int> count;
  for (const auto & r : relations_list_) {
    ++count[{r.planes.first, r.type}];
    ++count[{r.planes.second, r.type}];
  }
  // Classify first: only the pairs that look related need marginals.
  struct Hypothesis
  {
    PlanePair pair;
    dps_slam::RelationClass cls;
  };
  std::vector<Hypothesis> hypotheses;
  for (const auto & pair : pairs) {
    const Wall & a = walls[pair.first];
    const Wall & b = walls[pair.second];
    const g2o::Plane3D pa = pair.first->estimate(), pb = pair.second->estimate();
    Eigen::Vector3d along = pa.normal().cross(Eigen::Vector3d::UnitZ());
    const double gap = along.norm() > 1e-6 ?
      dps_slam::alongWallGap(a.node->getBoundary(), b.node->getBoundary(), along.normalized()) :
      std::numeric_limits<double>::infinity();
    // The coplanar distance test uses sigma_rel only here; the chi2 test below adds the walls'.
    const dps_slam::RelationClass cls = dps_slam::classifyRelation(
      pa.normal(), pa.distance(), pb.normal(), pb.distance(), gap, relations_.sigma_dist,
      relations_);
    if (cls.type == dps_slam::RelationType::kNone) {continue;}
    if (relations_.max_per_type > 0 &&  // full already: no marginals for it
      (count[{pair.first, cls.type}] >= relations_.max_per_type ||
      count[{pair.second, cls.type}] >= relations_.max_per_type))
    {
      continue;
    }
    hypotheses.push_back({pair, cls});
  }
  if (hypotheses.empty()) {return;}

  std::vector<std::pair<int, int>> blocks;
  std::set<int> diagonal;
  for (const auto & h : hypotheses) {
    const int ia = walls[h.pair.first].index, ib = walls[h.pair.second].index;
    diagonal.insert(ia);
    diagonal.insert(ib);
    blocks.emplace_back(std::min(ia, ib), std::max(ia, ib));
  }
  for (int i : diagonal) {blocks.emplace_back(i, i);}
  g2o::SparseBlockMatrix<Eigen::MatrixXd> spinv;
  if (!graph_->computeMarginals(spinv, blocks)) {
    WARN_GRAPH("computeMarginals failed: no relations this time");
    return;
  }
  const int keyframe = static_cast<int>(odom_keyframes_.size()) - 1;
  for (const auto & h : hypotheses) {
    if (relations_.max_per_type > 0 &&
      (count[{h.pair.first, h.cls.type}] >= relations_.max_per_type ||
      count[{h.pair.second, h.cls.type}] >= relations_.max_per_type))
    {
      continue;
    }
    const Wall & a = walls[h.pair.first];
    const Wall & b = walls[h.pair.second];
    if (!spinv.block(a.index, a.index) || !spinv.block(b.index, b.index)) {continue;}
    const Eigen::Matrix3d sa = *spinv.block(a.index, a.index);
    const Eigen::Matrix3d sb = *spinv.block(b.index, b.index);
    Eigen::Matrix3d sab = Eigen::Matrix3d::Zero();  // cov(a, b)
    if (a.index < b.index && spinv.block(a.index, b.index)) {sab = *spinv.block(a.index, b.index);}
    if (a.index > b.index && spinv.block(b.index, a.index)) {sab = spinv.block(b.index, a.index)->transpose();}
    const Eigen::Vector3d na = h.pair.first->estimate().normal();
    const Eigen::Vector3d nb = h.pair.second->estimate().normal();
    const double sa2 = relations_.sigma_angle * relations_.sigma_angle;
    const double sd2 = relations_.sigma_dist * relations_.sigma_dist;

    dps_slam::RelationRecord r;
    r.keyframe = keyframe;
    r.a = a.key;
    r.b = b.key;
    r.type = h.cls.type;
    g2o::OptimizableGraph::Edge * edge = nullptr;
    bool accept = false;
    // Robustness test: a wrong relation, the classified offset turned by inject_angle.
    const bool wrong = relations_.inject_wrong > 0.0 &&
      dps_slam::relationDraw(a.key, b.key) < relations_.inject_wrong;
    const double offset = !wrong ? h.cls.offset :
      h.cls.offset + (dps_slam::relationDraw(a.key, b.key, 1) < 0.5 ? -1.0 : 1.0) *
      relations_.inject_angle;
    if (h.cls.type == dps_slam::RelationType::kCoplanar) {
      auto * e = new g2o_custom::EdgePlaneCoplanar();
      e->setMeasurement(Eigen::Vector2d(offset, h.cls.sense));
      e->setVertex(0, const_cast<g2o::VertexPlane *>(h.pair.first));
      e->setVertex(1, const_cast<g2o::VertexPlane *>(h.pair.second));
      e->computeError();
      Eigen::Matrix<double, 2, 3> ja = Eigen::Matrix<double, 2, 3>::Zero(), jb = ja;
      ja.row(0) = -g2o_custom::planeAzimuthJacobian(na);
      jb.row(0) = g2o_custom::planeAzimuthJacobian(nb);
      ja(1, 2) = 1.0;
      jb(1, 2) = -h.cls.sense;
      const Eigen::Vector2d err = e->error();
      r.error_angle = err(0);
      r.error_dist = err(1);
      r.d2 = dps_slam::relationD2<2>(err, ja, jb, sa, sb, sab, Eigen::Vector2d(sa2, sd2).asDiagonal());
      accept = r.d2 < relations_.chi2_2;
      e->setInformation(Eigen::Vector2d(1.0 / sa2, 1.0 / sd2).asDiagonal());
      edge = e;
    } else {
      auto * e = new g2o_custom::EdgePlaneParallel();
      e->setMeasurement(offset);
      e->setVertex(0, const_cast<g2o::VertexPlane *>(h.pair.first));
      e->setVertex(1, const_cast<g2o::VertexPlane *>(h.pair.second));
      e->computeError();
      const Eigen::Matrix<double, 1, 3> ja = -g2o_custom::planeAzimuthJacobian(na);
      const Eigen::Matrix<double, 1, 3> jb = g2o_custom::planeAzimuthJacobian(nb);
      const Eigen::Matrix<double, 1, 1> err(e->error()[0]);
      r.error_angle = err(0);
      r.d2 = dps_slam::relationD2<1>(err, ja, jb, sa, sb, sab, Eigen::Matrix<double, 1, 1>(sa2));
      accept = r.d2 < relations_.chi2_1;
      e->setInformation(Eigen::Matrix<double, 1, 1>(1.0 / sa2));
      edge = e;
    }
    accept = accept || wrong;
    if (!accept) {
      // Tried again when either wall is seen anew (it is among the same k nearest).
      delete edge;
      r.status = "rejected";
      relation_records_.push_back(r);
      ++relation_counts_.rejected;
      continue;
    }
    edge->setId(n_edges_++);
    auto * dcs = new g2o::RobustKernelDCS();
    dcs->setDelta(relations_.dcs_phi);
    edge->setRobustKernel(dcs);
    if (!graph_->addEdge(edge)) {
      delete edge;
      continue;
    }
    Relation rel;
    rel.planes = planePair(h.pair.first, h.pair.second);
    rel.a = a.key;
    rel.b = b.key;
    rel.node_a = a.node;
    rel.node_b = b.node;
    rel.type = h.cls.type;
    rel.edge = edge;
    relations_list_.push_back(rel);
    related_.insert(rel.planes);
    ++count[{h.pair.first, h.cls.type}];
    ++count[{h.pair.second, h.cls.type}];
    r.status = wrong ? "added_wrong" : "added";
    relation_records_.push_back(r);
    ++relation_counts_.added;
  }
}

void GraphG2O::pruneRelations()
{
  for (auto & rel : relations_list_) {
    if (!rel.optimized) {  // added after this optimization
      rel.optimized = true;
      continue;
    }
    rel.edge->computeError();
    rel.chi2 = rel.edge->chi2();  // of its information: no kernel
    rel.scale = dps_slam::dcsScale(rel.chi2, relations_.dcs_phi);
    rel.low_streak = rel.scale < relations_.prune_scale ? rel.low_streak + 1 : 0;
  }
}

void GraphG2O::removePrunedRelations()
{
  // Before initializeOptimization(): the optimizer's active edges still hold the edge until then.
  const int keyframe = static_cast<int>(odom_keyframes_.size()) - 1;
  for (auto it = relations_list_.begin(); it != relations_list_.end(); ) {
    if (it->low_streak < relations_.prune_streak) {++it; continue;}
    dps_slam::RelationRecord r;
    r.keyframe = keyframe;
    r.a = it->a;
    r.b = it->b;
    r.type = it->type;
    r.status = "pruned";
    ++relation_counts_.pruned;
    r.error_angle = it->edge->errorData()[0];
    if (it->edge->dimension() > 1) {r.error_dist = it->edge->errorData()[1];}
    r.d2 = it->chi2;
    r.scale = it->scale;
    relation_records_.push_back(r);
    blacklist_.insert(it->planes);
    related_.erase(it->planes);
    graph_->removeEdge(it->edge);  // deletes it
    it = relations_list_.erase(it);
  }
}

std::vector<dps_slam::RelationRecord> GraphG2O::takeRelationRecords()
{
  std::vector<dps_slam::RelationRecord> out;
  out.swap(relation_records_);
  return out;
}

double GraphG2O::takeRelationsMs()
{
  const double ms = relations_ms_;
  relations_ms_ = 0.0;
  return ms;
}

std::vector<dps_slam::GateRecord> GraphG2O::takeGateRecords()
{
  std::vector<dps_slam::GateRecord> out;
  out.swap(gate_records_);
  return out;
}

int GraphG2O::takeGatePruned()
{
  const int n = gate_pruned_;
  gate_pruned_ = 0;
  return n;
}

std::vector<dps_slam::OutlierRecord> GraphG2O::takeOutlierRecords()
{
  std::vector<dps_slam::OutlierRecord> out;
  out.swap(outlier_records_);
  return out;
}

int GraphG2O::takeGateUntested()
{
  const int n = gate_untested_;
  gate_untested_ = 0;
  return n;
}

Eigen::MatrixXd GraphG2O::computeNodeCovariance(GraphNode * _node)
{
  // ERROR_GRAPH("Compute node covariance");
  // if (!_node->getVertex()) {
  //   ERROR_GRAPH("Node has no vertex");
  //   return Eigen::MatrixXd();
  // }
  // ERROR_GRAPH("Node has vertex");
  int node_id = _node->getVertex()->id();   // Get the g2o vertex ID
  g2o::SparseBlockMatrix<Eigen::MatrixXd> spinv;
  // ERROR_GRAPH("Node has id");

  auto node_se3 = dynamic_cast<g2o::VertexSE3 *>(_node->getVertex());
  if (node_se3) {
    graph_->computeMarginals(spinv, node_se3);
  }
  auto node_point3d = dynamic_cast<g2o::VertexPointXYZ *>(_node->getVertex());
  if (node_point3d) {
    graph_->computeMarginals(spinv, node_point3d);
  }
  auto node_plane = dynamic_cast<g2o::VertexPlane *>(_node->getVertex());
  if (node_plane) {
    graph_->computeMarginals(spinv, node_plane);
  }
  auto node_cylinder = dynamic_cast<g2o_custom::VertexCylinderAxis *>(_node->getVertex());
  if (node_cylinder) {
    graph_->computeMarginals(spinv, node_cylinder);
  }
  auto node_line = dynamic_cast<g2o_custom::VertexLine3D *>(_node->getVertex());
  if (node_line) {
    graph_->computeMarginals(spinv, node_line);
  }
  // WARN_GRAPH("COVARIANCE\n" << spinv);

  // ERROR_GRAPH("Computer Marginals");
  if (spinv.nonZeroBlocks() < 1) {
    // std::cout << spinv.nonZeros() << std::endl;
    // WARN_GRAPH("No covariance block found for node ID " << node_id);
    return Eigen::MatrixXd();     // Return an empty matrix
  }

  // ERROR_GRAPH("Covariance block found");
  // for (size_t c = 0; c < spinv.blockCols().size(); ++c) {
  //   for (auto it = spinv.blockCols()[c].begin(); it != spinv.blockCols()[c].end(); ++it) {
  //     int row = it->first;
  //     // ERROR_GRAPH("Covariance block available at (" << row << ", " << c << ")");
  //   }
  // }

  // ERROR_GRAPH(PRINT_VAR(node_id));

  Eigen::MatrixXd covariance;
  auto block_cols = spinv.blockCols();
  // ERROR_GRAPH("Covariance block cols size: " << block_cols.size());
  if (node_id - 1 >= block_cols.size()) {
    ERROR_GRAPH("Node ID " << node_id << " is out of bounds for block_cols");
    return Eigen::MatrixXd();     // Return an empty matrix
  }
  auto it = block_cols[node_id - 1].find(node_id - 1);
  // ERROR_GRAPH("Covariance block found for node ID " << node_id);
  // std::cout << "CHECK IT" << (block_cols[node_id - 1].end() == block_cols[node_id-1].end()) << std::endl;
  if (it != block_cols[node_id-1].end()) {
    covariance = *it->second;
  }
  // if (it != block_cols[node_id].end()) {
  //   covariance = *it->second;
  // }
  // auto* block = spinv.block(node_id, node_id);
  // if (block) {
  //   covariance = *block;
  //   // ERROR_GRAPH("Covariance block successfully retrieved");
  // } else {
  //   ERROR_GRAPH("Covariance block not found for node ID " << node_id);
  //   return Eigen::MatrixXd();     // Return an empty matrix
  // }
  // if (spinv.block(node_id, node_id, false)) {
  //   covariance = *spinv.block(node_id, node_id, false);
  //   // ERROR_GRAPH("Covariance block successfully retrieved for node ID " << node_id);
  // } else {
  //   ERROR_GRAPH("Covariance block NOT found for node ID " << node_id);
  //   return Eigen::MatrixXd();     // Return an empty matrix
  // }

  return covariance;
}
