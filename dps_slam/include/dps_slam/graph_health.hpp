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
#include <limits>
#include <vector>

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

struct GraphChi2
{
  Chi2Group total;
  Chi2Group odometry;  // g2o::EdgeSE3 (keyframe to keyframe)
  Chi2Group wall;      // g2o_custom::EdgeSE3Plane3D (keyframe to plane)
  Chi2Group other;     // priors and every other landmark edge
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
    edge->computeError();
    const double chi2 = edge->chi2();
    const int dim = edge->dimension();
    out.total.add(chi2, dim);
    if (dynamic_cast<g2o::EdgeSE3 *>(edge)) {
      out.odometry.add(chi2, dim);
    } else if (dynamic_cast<g2o_custom::EdgeSE3Plane3D *>(edge)) {
      out.wall.add(chi2, dim);
    } else {
      out.other.add(chi2, dim);
    }
  }
  return out;
}

}  // namespace dps_slam

#endif  // DPS_SLAM__GRAPH_HEALTH_HPP_
