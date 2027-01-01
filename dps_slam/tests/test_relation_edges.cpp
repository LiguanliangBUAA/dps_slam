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

// Wall relation edges (module B): residuals of parallel, orthogonal and coplanar walls, and
// their analytic Jacobians against numeric ones under g2o::Plane3D::oplus().

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include <Eigen/Geometry>
#include <g2o/core/jacobian_workspace.h>
#include <g2o/types/slam3d_addons/vertex_plane.h>

#include "dps_slam/relation_manager.hpp"
#include "g2o/g2o_edge_types.hpp"

namespace
{

constexpr double kDeg = M_PI / 180.0;

// A plane with normal at azimuth _az and elevation _el, at distance _d from the origin.
g2o::Plane3D plane(double _az, double _el, double _d)
{
  const Eigen::Vector3d n(std::cos(_el) * std::cos(_az), std::cos(_el) * std::sin(_az), std::sin(_el));
  return g2o::Plane3D(Eigen::Vector4d(n.x(), n.y(), n.z(), -_d));
}

// The edge with its Jacobians readable.
template<class Edge>
struct Exposed : Edge
{
  using Edge::_jacobianOplusXi;
  using Edge::_jacobianOplusXj;
};

struct Pair
{
  g2o::VertexPlane a, b;
  Pair(const g2o::Plane3D & _a, const g2o::Plane3D & _b)
  {
    a.setEstimate(_a);
    b.setEstimate(_b);
  }
};

// Central differences of the edge's error over each vertex's 3-dof update.
template<class Edge>
void numericJacobians(
  Edge & _edge, g2o::VertexPlane & _a, g2o::VertexPlane & _b,
  Eigen::Matrix<double, Edge::Dimension, 3> & _ja, Eigen::Matrix<double, Edge::Dimension, 3> & _jb)
{
  const double h = 1e-7;
  for (int side = 0; side < 2; ++side) {
    g2o::VertexPlane & v = side == 0 ? _a : _b;
    auto & J = side == 0 ? _ja : _jb;
    const g2o::Plane3D p0 = v.estimate();
    for (int k = 0; k < 3; ++k) {
      Eigen::Vector3d step = Eigen::Vector3d::Zero();
      step[k] = h;
      g2o::Plane3D plus = p0, minus = p0;
      plus.oplus(step);
      minus.oplus(-step);
      v.setEstimate(plus);
      _edge.computeError();
      const auto e_plus = _edge.error();
      v.setEstimate(minus);
      _edge.computeError();
      const auto e_minus = _edge.error();
      J.col(k) = (e_plus - e_minus) / (2 * h);
      v.setEstimate(p0);
    }
  }
  _edge.computeError();
}

}  // namespace

TEST(RelationEdges, ParallelResidualAcrossOppositeNormals)
{
  Pair p(plane(10 * kDeg, 0, 2.0), plane(188 * kDeg, 0, 5.0));  // delta = 178 deg
  g2o_custom::EdgePlaneParallel e;
  e.setVertex(0, &p.a);
  e.setVertex(1, &p.b);
  e.setMeasurement(M_PI);  // opposite normals
  e.computeError();
  EXPECT_NEAR(e.error()[0], -2 * kDeg, 1e-12);
  e.setMeasurement(-M_PI);  // the same offset, written the other way
  e.computeError();
  EXPECT_NEAR(e.error()[0], -2 * kDeg, 1e-12);
}

TEST(RelationEdges, OrthogonalResidual)
{
  Pair p(plane(30 * kDeg, 0, 2.0), plane(-58 * kDeg, 0, 1.0));  // delta = -88 deg
  g2o_custom::EdgePlaneParallel e;
  e.setVertex(0, &p.a);
  e.setVertex(1, &p.b);
  e.setMeasurement(-M_PI / 2);
  e.computeError();
  EXPECT_NEAR(e.error()[0], 2 * kDeg, 1e-12);
}

// A tipped wall (its normal 5 deg off horizontal) leaves the azimuth difference unchanged.
TEST(RelationEdges, ElevationDoesNotChangeTheAngle)
{
  Pair p(plane(10 * kDeg, 5 * kDeg, 2.0), plane(13 * kDeg, -3 * kDeg, 5.0));
  g2o_custom::EdgePlaneParallel e;
  e.setVertex(0, &p.a);
  e.setVertex(1, &p.b);
  e.computeError();
  EXPECT_NEAR(e.error()[0], 3 * kDeg, 1e-12);
}

TEST(RelationEdges, CoplanarWithOppositeNormalsIsZero)
{
  // x = 3 seen from both sides: n = (1, 0, 0), d = 3 and n = (-1, 0, 0), d = -3.
  Pair p(plane(0, 0, 3.0), plane(M_PI, 0, -3.0));
  g2o_custom::EdgePlaneCoplanar e;
  e.setVertex(0, &p.a);
  e.setVertex(1, &p.b);
  e.setSenseFrom(p.a.estimate().normal(), p.b.estimate().normal());
  EXPECT_NEAR(e.measurement()[1], -1.0, 0.0);
  e.computeError();
  EXPECT_NEAR(e.error().norm(), 0.0, 1e-12);
  // Moved 4 cm apart along the normal of the first and turned by 1 deg.
  p.b.setEstimate(plane(M_PI + 1 * kDeg, 0, -3.04));
  e.computeError();
  EXPECT_NEAR(e.error()[0], 1 * kDeg, 1e-12);
  EXPECT_NEAR(e.error()[1], -0.04, 1e-12);
  // Same sense.
  Pair q(plane(0, 0, 3.0), plane(0.5 * kDeg, 0, 3.1));
  e.setVertex(0, &q.a);
  e.setVertex(1, &q.b);
  e.setSenseFrom(q.a.estimate().normal(), q.b.estimate().normal());
  e.computeError();
  EXPECT_NEAR(e.measurement()[0], 0.0, 0.0);
  EXPECT_NEAR(e.error()[0], 0.5 * kDeg, 1e-12);
  EXPECT_NEAR(e.error()[1], -0.1, 1e-12);
}

TEST(RelationEdges, AnalyticJacobiansMatchNumeric)
{
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> az(-M_PI, M_PI), el(-8 * kDeg, 8 * kDeg), d(-6, 6);
  for (int i = 0; i < 50; ++i) {
    Pair p(plane(az(rng), el(rng), d(rng)), plane(az(rng), el(rng), d(rng)));
    {
      Exposed<g2o_custom::EdgePlaneParallel> e;
      e.setVertex(0, &p.a);
      e.setVertex(1, &p.b);
      e.setMeasurement(M_PI / 2 * std::round(
          g2o_custom::planeAzimuthDelta(p.a.estimate().normal(), p.b.estimate().normal()) / (M_PI / 2)));
      e.computeError();
      g2o::JacobianWorkspace ws;  // the Jacobians map into it
      ws.updateSize(&e);
      ws.allocate();
      static_cast<g2o::OptimizableGraph::Edge &>(e).linearizeOplus(ws);  // as the optimizer calls it
      Eigen::Matrix<double, 1, 3> ja, jb;
      numericJacobians(e, p.a, p.b, ja, jb);
      EXPECT_LT((ja - e._jacobianOplusXi).cwiseAbs().maxCoeff(), 1e-6) << i;
      EXPECT_LT((jb - e._jacobianOplusXj).cwiseAbs().maxCoeff(), 1e-6) << i;
    }
    {
      Exposed<g2o_custom::EdgePlaneCoplanar> e;
      e.setVertex(0, &p.a);
      e.setVertex(1, &p.b);
      e.setSenseFrom(p.a.estimate().normal(), p.b.estimate().normal());
      e.computeError();
      g2o::JacobianWorkspace ws;  // the Jacobians map into it
      ws.updateSize(&e);
      ws.allocate();
      static_cast<g2o::OptimizableGraph::Edge &>(e).linearizeOplus(ws);  // as the optimizer calls it
      Eigen::Matrix<double, 2, 3> ja, jb;
      numericJacobians(e, p.a, p.b, ja, jb);
      EXPECT_LT((ja - e._jacobianOplusXi).cwiseAbs().maxCoeff(), 1e-6) << i;
      EXPECT_LT((jb - e._jacobianOplusXj).cwiseAbs().maxCoeff(), 1e-6) << i;
    }
  }
}

TEST(RelationManager, Classify)
{
  dps_slam::RelationConfig cfg;
  auto n = [](double az) {return Eigen::Vector3d(std::cos(az), std::sin(az), 0.0);};
  using T = dps_slam::RelationType;
  // Parallel, same sense and opposite.
  auto c = dps_slam::classifyRelation(n(0.0), 2.0, n(2 * kDeg), 5.0, 0.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kParallel);
  EXPECT_NEAR(c.offset, 0.0, 1e-12);
  c = dps_slam::classifyRelation(n(0.0), 2.0, n(181 * kDeg), 5.0, 0.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kParallel);
  EXPECT_NEAR(std::abs(c.offset), M_PI, 1e-12);
  EXPECT_EQ(c.sense, -1.0);
  // Orthogonal both ways.
  c = dps_slam::classifyRelation(n(10 * kDeg), 2.0, n(98 * kDeg), 5.0, 0.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kOrthogonal);
  EXPECT_NEAR(c.offset, M_PI / 2, 1e-12);
  c = dps_slam::classifyRelation(n(10 * kDeg), 2.0, n(-79 * kDeg), 5.0, 0.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kOrthogonal);
  EXPECT_NEAR(c.offset, -M_PI / 2, 1e-12);
  // Neither.
  c = dps_slam::classifyRelation(n(0.0), 2.0, n(10 * kDeg), 5.0, 0.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kNone);
  // Coplanar: same d (opposite normals: d = -d), a 1 m gap; not with a 3 m gap or 30 cm apart.
  c = dps_slam::classifyRelation(n(0.0), 3.0, n(M_PI), -3.04, 1.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kCoplanar);
  EXPECT_EQ(c.sense, -1.0);
  c = dps_slam::classifyRelation(n(0.0), 3.0, n(0.0), 3.02, 3.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kParallel);
  c = dps_slam::classifyRelation(n(0.0), 3.0, n(0.0), 3.3, 0.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kParallel);
  // Types switched off.
  cfg.orthogonal = false;
  c = dps_slam::classifyRelation(n(10 * kDeg), 2.0, n(98 * kDeg), 5.0, 0.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kNone);
  cfg.coplanar = false;
  c = dps_slam::classifyRelation(n(0.0), 3.0, n(0.0), 3.02, 0.0, 0.05, cfg);
  EXPECT_EQ(c.type, T::kParallel);
}

// Two walls with 0.7 deg marginals correlated by 0.6 (seen through one chain of odometry) and a
// 1 deg building tolerance: the difference has sigma sqrt(0.49 + 0.49 - 2 * 0.294 + 1) = 1.18
// deg, not the 1.41 deg the walls would give as independent. 2 deg is accepted, 8 deg is not.
TEST(RelationManager, D2UsesTheCrossCovariance)
{
  const double s = 0.7 * kDeg, rho = 0.6;
  const Eigen::Matrix3d sa = Eigen::Vector3d(s * s, 1e-4, 1e-4).asDiagonal();
  const Eigen::Matrix3d sab = Eigen::Vector3d(rho * s * s, 0.0, 0.0).asDiagonal();
  const Eigen::Matrix<double, 1, 3> ja(-1.0, 0.0, 0.0), jb(1.0, 0.0, 0.0);
  const Eigen::Matrix<double, 1, 1> srel(kDeg * kDeg);
  auto d2 = [&](double e_deg, const Eigen::Matrix3d & cross) {
      return dps_slam::relationD2<1>(
        Eigen::Matrix<double, 1, 1>(e_deg * kDeg), ja, jb, sa, sa, cross, srel);
    };
  const double sigma = 2.0 / std::sqrt(d2(2.0, sab));  // deg
  EXPECT_NEAR(sigma, 1.18, 0.005);
  EXPECT_LT(d2(2.0, sab), 6.63);
  EXPECT_GT(d2(8.0, sab), 6.63);
  EXPECT_NEAR(2.0 / std::sqrt(d2(2.0, Eigen::Matrix3d::Zero())), 1.407, 0.005);
}

TEST(RelationManager, DcsScaleAndGap)
{
  EXPECT_EQ(dps_slam::dcsScale(0.0, 1.0), 1.0);
  EXPECT_EQ(dps_slam::dcsScale(1.0, 1.0), 1.0);
  EXPECT_NEAR(dps_slam::dcsScale(19.0, 1.0), 0.1, 1e-12);
  const Eigen::Vector3d along = Eigen::Vector3d::UnitX();
  const std::vector<Eigen::Vector3d> a = {{0, 1, 0}, {2, 1, 0}}, b = {{3.5, 1, 0}, {5, 1, 0}};
  const std::vector<Eigen::Vector3d> c = {{1, 1, 0}, {4, 1, 0}};
  EXPECT_NEAR(dps_slam::alongWallGap(a, b, along), 1.5, 1e-12);
  EXPECT_NEAR(dps_slam::alongWallGap(a, c, along), 0.0, 1e-12);
  EXPECT_TRUE(std::isinf(dps_slam::alongWallGap(a, {}, along)));
}

// The robustness test's draw: fixed for a pair, in [0, 1), about uniform, salt and order matter.
TEST(RelationManager, RelationDrawIsFixedAndUniform)
{
  EXPECT_EQ(dps_slam::relationDraw("12", "40"), dps_slam::relationDraw("12", "40"));
  EXPECT_NE(dps_slam::relationDraw("12", "40"), dps_slam::relationDraw("12", "40", 1));
  EXPECT_NE(dps_slam::relationDraw("1", "240"), dps_slam::relationDraw("12", "40"));
  int below = 0, n = 0;
  for (int i = 0; i < 100; ++i) {
    for (int j = i + 1; j < 100; ++j, ++n) {
      const double d = dps_slam::relationDraw(std::to_string(i), std::to_string(j));
      ASSERT_GE(d, 0.0);
      ASSERT_LT(d, 1.0);
      below += d < 0.3 ? 1 : 0;
    }
  }
  EXPECT_NEAR(static_cast<double>(below) / n, 0.3, 0.02);
}
