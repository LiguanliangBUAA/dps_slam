// graphChi2() must give each edge's chi2 from the current estimates even for edges added since the
// last optimization (no initializeOptimization() yet), and sort the edges into their groups.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include <Eigen/Dense>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/types/slam3d/edge_se3.h>
#include <g2o/types/slam3d/vertex_se3.h>
#include <g2o/types/slam3d_addons/vertex_plane.h>

#include "dps_slam/graph_health.hpp"
#include "g2o/g2o_edge_types.hpp"

namespace
{

// Two keyframes 1 m apart along x, odometry saying 0.9 m, translation std 0.1 m: chi2 = 1, dim 6.
// Plus a wall at x = 3 seen from the second keyframe at 1.8 m instead of 2 m, distance std 0.1 m:
// chi2 = 4 (in the distance component), dim 3.
struct Fixture
{
  g2o::SparseOptimizer graph;

  Fixture()
  {
    auto * a = new g2o::VertexSE3();
    a->setId(0);
    a->setEstimate(Eigen::Isometry3d::Identity());
    a->setFixed(true);
    auto * b = new g2o::VertexSE3();
    b->setId(1);
    Eigen::Isometry3d pb = Eigen::Isometry3d::Identity();
    pb.translation().x() = 1.0;
    b->setEstimate(pb);
    auto * plane = new g2o::VertexPlane();
    plane->setId(2);
    plane->setEstimate(g2o::Plane3D(Eigen::Vector4d(1.0, 0.0, 0.0, -3.0)));
    graph.addVertex(a);
    graph.addVertex(b);
    graph.addVertex(plane);

    auto * odom = new g2o::EdgeSE3();
    odom->setVertex(0, a);
    odom->setVertex(1, b);
    Eigen::Isometry3d z = Eigen::Isometry3d::Identity();
    z.translation().x() = 0.9;
    odom->setMeasurement(z);
    Eigen::Matrix<double, 6, 6> info = Eigen::Matrix<double, 6, 6>::Identity();
    info.topLeftCorner<3, 3>() *= 100.0;
    odom->setInformation(info);
    graph.addEdge(odom);

    auto * wall = new g2o_custom::EdgeSE3Plane3D();
    wall->setVertex(0, b);
    wall->setVertex(1, plane);
    wall->setMeasurement(g2o::Plane3D(Eigen::Vector4d(1.0, 0.0, 0.0, -1.8)));
    Eigen::Matrix3d wall_info = Eigen::Matrix3d::Identity();
    wall_info(2, 2) = 100.0;
    wall->setInformation(wall_info);
    graph.addEdge(wall);
  }
};

TEST(GraphHealth, EdgesAddedSinceTheLastOptimizationCount)
{
  Fixture f;  // no initializeOptimization(): the case chi2_before used to read garbage in
  const dps_slam::GraphChi2 c = dps_slam::graphChi2(f.graph);
  EXPECT_NEAR(c.odometry.chi2, 1.0, 1e-9);
  EXPECT_EQ(c.odometry.dim, 6);
  EXPECT_EQ(c.odometry.edges, 1);
  EXPECT_NEAR(c.wall.chi2, 4.0, 1e-9);
  EXPECT_EQ(c.wall.dim, 3);
  EXPECT_EQ(c.other.edges, 0);
  EXPECT_NEAR(c.total.chi2, 5.0, 1e-9);
  EXPECT_EQ(c.total.dim, 9);
  EXPECT_NEAR(c.total.perDim(), 5.0 / 9.0, 1e-12);
}

TEST(GraphHealth, FollowsTheCurrentEstimate)
{
  Fixture f;
  dps_slam::graphChi2(f.graph);
  // Move the second keyframe to where the odometry puts it: the odometry error vanishes and the
  // wall, now 2.1 m away against 1.8 m measured, gets chi2 = 0.3^2 * 100 = 9.
  auto * b = static_cast<g2o::VertexSE3 *>(f.graph.vertex(1));
  Eigen::Isometry3d pb = Eigen::Isometry3d::Identity();
  pb.translation().x() = 0.9;
  b->setEstimate(pb);
  const dps_slam::GraphChi2 c = dps_slam::graphChi2(f.graph);
  EXPECT_NEAR(c.odometry.chi2, 0.0, 1e-12);
  EXPECT_NEAR(c.wall.chi2, 9.0, 1e-9);
}

// The breakdown: the wall is 0.3 m off in distance only, information 100 there: all its chi2 is
// the distance part, the raw error 30 cm.
TEST(GraphHealth, WallChi2ByComponent)
{
  Fixture f;
  Eigen::Isometry3d pb = Eigen::Isometry3d::Identity();
  pb.translation().x() = 0.9;
  static_cast<g2o::VertexSE3 *>(f.graph.vertex(1))->setEstimate(pb);
  const dps_slam::GraphChi2 c = dps_slam::graphChi2(f.graph);
  EXPECT_NEAR(c.wall_parts.chi2.sum(), c.wall.chi2, 1e-9);
  EXPECT_NEAR(c.wall_parts.chi2(2), 9.0, 1e-9);
  EXPECT_NEAR(c.wall_parts.chi2(0), 0.0, 1e-12);
  EXPECT_NEAR(c.wall_parts.rms(2), 0.3, 1e-9);
  EXPECT_NEAR(c.wall_parts.quantile(1.0), 9.0, 1e-9);
  EXPECT_NEAR(c.wall_parts.worstShare(0.1), 1.0, 1e-12);
}

// With correlated information the parts still add up to the edge's chi2.
TEST(GraphHealth, WallPartsAddUpWithCorrelation)
{
  dps_slam::WallBreakdown w;
  Eigen::Matrix3d info;
  info << 4.0, 0.0, -1.5, 0.0, 1.0, 0.0, -1.5, 0.0, 2.0;
  const Eigen::Vector3d e(0.3, -0.1, 0.5);
  w.add(e, info);
  EXPECT_NEAR(w.chi2.sum(), e.dot(info * e), 1e-12);
  EXPECT_NEAR(w.edge_chi2[0], e.dot(info * e), 1e-12);
}

TEST(GraphHealth, EmptyGroupHasNoRatio)
{
  dps_slam::Chi2Group g;
  EXPECT_TRUE(std::isnan(g.perDim()));
}

}  // namespace
