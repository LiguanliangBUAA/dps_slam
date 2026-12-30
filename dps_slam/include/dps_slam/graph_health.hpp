// Copyright 2026 Universidad Politécnica de Madrid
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

// Chi2 of a g2o graph by edge type, for the graph-health log (slam_health.csv).

#ifndef DPS_SLAM__GRAPH_HEALTH_HPP_
#define DPS_SLAM__GRAPH_HEALTH_HPP_

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include <Eigen/Core>

#include <g2o/core/optimizable_graph.h>
#include <g2o/types/slam3d/edge_se3.h>

#include "g2o/g2o_edge_types.hpp"

namespace dps_slam
{

struct Chi2Group
{
  double chi2 = 0.0;  // sum of the edges' plain (no robust kernel) chi2
  int dim = 0;        // sum of the edges' error dimensions
  int edges = 0;

  // ~1 when the edges' information matrices match the residuals they actually see
  double perDim() const
  {
    return dim > 0 ? chi2 / dim : std::numeric_limits<double>::quiet_NaN();
  }

  void add(double _chi2, int _dim)
  {
    chi2 += _chi2;
    dim += _dim;
    ++edges;
  }
};

// The wall edges' chi2 by error component (azimuth, elevation, distance): e^T W e split as
// sum_i e_i (W e)_i, whose parts add up to the chi2 (W e_i^2 each with a diagonal W); the raw
// errors' squares; and each edge's chi2, to tell many edges a little off from a few far off.
struct WallBreakdown
{
  Eigen::Vector3d chi2 = Eigen::Vector3d::Zero();
  Eigen::Vector3d error_sq = Eigen::Vector3d::Zero();  // rad^2, rad^2, m^2
  std::vector<double> edge_chi2;

  void add(const Eigen::Vector3d & _error, const Eigen::Matrix3d & _information)
  {
    const Eigen::Vector3d weighted = _information * _error;
    chi2 += _error.cwiseProduct(weighted);
    error_sq += _error.cwiseAbs2();
    edge_chi2.push_back(_error.dot(weighted));
  }

  // RMS of component i over the edges
  double rms(int _i) const
  {
    return edge_chi2.empty() ? std::numeric_limits<double>::quiet_NaN() :
           std::sqrt(error_sq(_i) / edge_chi2.size());
  }

  // The edges' chi2 at quantile q (nearest rank)
  double quantile(double _q) const
  {
    if (edge_chi2.empty()) {return std::numeric_limits<double>::quiet_NaN();}
    std::vector<double> v = edge_chi2;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(_q * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
  }

  // Share of the wall chi2 in its worst _fraction of edges
  double worstShare(double _fraction) const
  {
    if (edge_chi2.empty()) {return std::numeric_limits<double>::quiet_NaN();}
    std::vector<double> v = edge_chi2;
    std::sort(v.begin(), v.end(), std::greater<double>());
    const size_t n = std::max<size_t>(1, static_cast<size_t>(_fraction * v.size() + 0.5));
    double worst = 0.0, all = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {all += v[i]; if (i < n) {worst += v[i];}}
    return all > 0.0 ? worst / all : std::numeric_limits<double>::quiet_NaN();
  }
};

struct GraphChi2
{
  Chi2Group total;
  Chi2Group odometry;  // g2o::EdgeSE3 (keyframe to keyframe)
  Chi2Group wall;      // g2o_custom::EdgeSE3Plane3D (keyframe to plane)
  Chi2Group other;     // priors and every other landmark edge
  WallBreakdown wall_parts;
};

// Recomputes every edge's error from the current vertex estimates before reading its chi2.
// SparseOptimizer::chi2() only sums the errors the edges hold, and computeActiveErrors() only
// fills those of the active set that initializeOptimization() builds, so an edge added since the
// last optimization would otherwise contribute uninitialized memory.
// The edges are summed in the order they were added: the graph's edge set is ordered by address,
// which would make the sums' last bits depend on the heap.
inline GraphChi2 graphChi2(g2o::OptimizableGraph & _graph)
{
  std::vector<g2o::OptimizableGraph::Edge *> edges;
  edges.reserve(_graph.edges().size());
  for (auto * hyper_edge : _graph.edges()) {
    edges.push_back(static_cast<g2o::OptimizableGraph::Edge *>(hyper_edge));
  }
  std::sort(
    edges.begin(), edges.end(),
    [](const g2o::OptimizableGraph::Edge * a, const g2o::OptimizableGraph::Edge * b) {
      return a->internalId() < b->internalId();
    });
  GraphChi2 out;
  for (auto * edge : edges) {
    if (edge->level() != 0) {continue;}  // switched off (A3.4): not optimized
    edge->computeError();
    const double chi2 = edge->chi2();
    const int dim = edge->dimension();
    out.total.add(chi2, dim);
    if (dynamic_cast<g2o::EdgeSE3 *>(edge)) {
      out.odometry.add(chi2, dim);
    } else if (auto * wall = dynamic_cast<g2o_custom::EdgeSE3Plane3D *>(edge)) {
      out.wall.add(chi2, dim);
      out.wall_parts.add(wall->error(), wall->information());
    } else {
      out.other.add(chi2, dim);
    }
  }
  return out;
}

}  // namespace dps_slam

#endif  // DPS_SLAM__GRAPH_HEALTH_HPP_
