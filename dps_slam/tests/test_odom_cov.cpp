// driftToEdgeCov(): FR-LIO's world-tangent P_drift growth to the covariance of an odometry edge in
// the first keyframe's body frame (plan.md A1.3).

#include <gtest/gtest.h>

#include <cmath>

#include <Eigen/Dense>
#include <g2o/types/slam3d/edge_se3.h>
#include <g2o/types/slam3d/vertex_se3.h>

#include "dps_slam/odom_cov.hpp"
#include "g2o/g2o_edge_types.hpp"

namespace
{

using Mat6 = Eigen::Matrix<double, 6, 6>;

Eigen::Matrix3d yaw(double angle)
{
  return Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

Mat6 diagonal(double x, double y, double z, double roll, double pitch, double yaw_var)
{
  Mat6 m = Mat6::Zero();
  m.diagonal() << x, y, z, roll, pitch, yaw_var;
  return m;
}

// Facing +y (yaw 90 deg), a drift of 1 cm along the map's x and 4 cm along its y is 4 cm ahead
// (body x) and 1 cm to the side (body y).
TEST(DriftToEdgeCov, RotatesIntoTheKeyframeBody)
{
  const Mat6 dp = diagonal(1e-4, 16e-4, 1e-6, 1e-6, 1e-6, 1e-6);
  const Mat6 c = dps_slam::driftToEdgeCov(dp, yaw(M_PI / 2), 1e-12);
  EXPECT_NEAR(c(0, 0), 16e-4, 1e-15);
  EXPECT_NEAR(c(1, 1), 1e-4, 1e-15);
  EXPECT_NEAR(c(0, 1), 0.0, 1e-15);
  EXPECT_NEAR(c(2, 2), 1e-6, 1e-15);
}

// A corridor along the map's 45 deg diagonal, the drift long along it (10 cm) and short across
// it (1 cm): seen from a keyframe facing the corridor the covariance is diagonal, from one facing
// the map's x it keeps the full coupling, which a per-axis floor of the diagonal would lose.
TEST(DriftToEdgeCov, KeepsTheCorridorCoupling)
{
  const Eigen::Matrix3d corridor = yaw(M_PI / 4);
  Mat6 dp = diagonal(0, 0, 1e-6, 1e-6, 1e-6, 1e-6);
  dp.topLeftCorner<3, 3>() =
    corridor * Eigen::Vector3d(1e-2, 1e-4, 1e-6).asDiagonal() * corridor.transpose();

  const Mat6 along = dps_slam::driftToEdgeCov(dp, corridor, 1e-12);
  EXPECT_NEAR(along(0, 0), 1e-2, 1e-15);
  EXPECT_NEAR(along(1, 1), 1e-4, 1e-15);
  EXPECT_NEAR(along(0, 1), 0.0, 1e-15);

  const Mat6 map_x = dps_slam::driftToEdgeCov(dp, Eigen::Matrix3d::Identity(), 1e-12);
  EXPECT_NEAR(map_x(0, 0), 0.5 * (1e-2 + 1e-4), 1e-15);
  EXPECT_NEAR(map_x(0, 1), 0.5 * (1e-2 - 1e-4), 1e-15);
  EXPECT_GT(map_x(0, 1) / std::sqrt(map_x(0, 0) * map_x(1, 1)), 0.98);  // correlation kept
}

// Rounding can leave the difference of two P_drift slightly indefinite: the eigenvalues are raised
// to the floor, the rest left alone.
TEST(DriftToEdgeCov, RaisesEigenvaluesToTheFloor)
{
  Mat6 dp = diagonal(1e-2, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3);
  dp(0, 1) = dp(1, 0) = 1.1e-2;  // the (x, y) block has eigenvalues 2.1e-2 and -1e-3
  const double floor = 1e-6;
  const Mat6 c = dps_slam::driftToEdgeCov(dp, Eigen::Matrix3d::Identity(), floor);
  Eigen::SelfAdjointEigenSolver<Mat6> eigen(c);
  EXPECT_NEAR(eigen.eigenvalues().minCoeff(), floor, 1e-12);
  EXPECT_NEAR(eigen.eigenvalues().maxCoeff(), 2.1e-2, 1e-12);
  EXPECT_NEAR((c - c.transpose()).norm(), 0.0, 1e-18);
  EXPECT_NEAR(c(5, 5), 1e-3, 1e-12);  // a positive block is not touched
}

// The function returns rad^2 and leaves the half angle to se3InformationFromCovariance(): a yaw
// error of one std on the resulting edge gives a chi2 of 1 (4 if the 1/4 were applied twice).
TEST(DriftToEdgeCov, OneStdOfYawGivesChi2One)
{
  const double std = 0.02;
  const Mat6 dp = diagonal(1e-4, 1e-4, 1e-4, 1e-4, 1e-4, std * std);
  const Mat6 c = dps_slam::driftToEdgeCov(dp, yaw(0.7), 1e-12);

  g2o::VertexSE3 from, to;
  from.setEstimate(Eigen::Isometry3d::Identity());
  Eigen::Isometry3d error = Eigen::Isometry3d::Identity();
  error.linear() = yaw(std);
  to.setEstimate(error);
  g2o::EdgeSE3 edge;
  edge.vertices()[0] = &from;
  edge.vertices()[1] = &to;
  edge.setMeasurement(Eigen::Isometry3d::Identity());
  edge.setInformation(g2o_custom::se3InformationFromCovariance(c));
  edge.computeError();
  EXPECT_NEAR(edge.chi2(), 1.0, 1e-3);
}

TEST(DriftToEdgeCov, TwoSnapshotsAreTheirDifference)
{
  const Mat6 pi = diagonal(1e-3, 2e-3, 3e-3, 1e-4, 2e-4, 3e-4);
  const Mat6 pj = pi + diagonal(1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4);
  const Mat6 a = dps_slam::driftToEdgeCov(pi, pj, yaw(1.0), 1e-9);
  const Mat6 b = dps_slam::driftToEdgeCov(pj - pi, yaw(1.0), 1e-9);
  EXPECT_TRUE(a == b);
}

// No drift between the keyframes (FR-LIO's first messages, a stationary robot): the floor alone.
TEST(DriftToEdgeCov, NoDriftGivesTheFloor)
{
  const Mat6 c = dps_slam::driftToEdgeCov(Mat6::Zero(), yaw(0.3), 1e-6);
  EXPECT_NEAR((c - 1e-6 * Mat6::Identity()).norm(), 0.0, 1e-18);
}

}  // namespace
