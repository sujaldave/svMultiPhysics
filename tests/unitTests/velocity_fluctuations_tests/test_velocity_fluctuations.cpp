// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

#include "../test_common.h"
#include "FE/Common/FEException.h"
#include "VelocityFluctuations.h"

#include <cmath>
#include <numbers>
#include <vector>

// A unit square face in the plane z = 0 with a regular grid of nodes. The flow
// enters along -z, with a velocity that vanishes on the edges.
class VelocityFluctuationsTest : public ::testing::Test {
protected:
  static constexpr int n = 21;
  static constexpr int n_nodes = n * n;
  static constexpr double h = 1.0 / (n - 1);
  static constexpr double dt = 0.01;

  Vector<int> ids = Vector<int>(n_nodes);
  Array<double> normal_areas = Array<double>(3, n_nodes);
  Vector<double> areas = Vector<double>(n_nodes);
  Array<double> mean = Array<double>(3, n_nodes);
  std::vector<VelocityFluctuations::FaceNode> nodes;
  cmType cm;

  void SetUp() override {
    cm.nProcs = 1;
    for (int j = 0; j < n; j++) {
      for (int i = 0; i < n; i++) {
        const int a = j * n + i;
        const double x = i * h;
        const double y = j * h;
        ids(a) = a;
        areas(a) = h * h * (i % (n - 1) == 0 ? 0.5 : 1.0) *
                   (j % (n - 1) == 0 ? 0.5 : 1.0);
        normal_areas(2, a) = areas(a);
        mean(2, a) = -50.0 * x * (1.0 - x) * y * (1.0 - y);
        nodes.push_back({a, {x, y, 0.0}, areas(a)});
      }
    }
  }

  // Velocity and acceleration with fluctuations at one time step.
  std::pair<Array<double>, Array<double>>
  inlet(const VelocityFluctuations &fluctuations, const int time_step) const {
    Array<double> velocity = mean;
    Array<double> acceleration(3, n_nodes);
    fluctuations.add(cm, time_step, dt, acceleration, velocity);
    return {velocity, acceleration};
  }

  double flow(const Array<double> &velocity) const {
    double sum = 0.0;
    for (int a = 0; a < n_nodes; a++) {
      sum += normal_areas(2, a) * velocity(2, a);
    }
    return sum;
  }

  // Root mean square of the fluctuations over the components, the face and
  // time, divided by the mean velocity.
  double intensity(const VelocityFluctuations &fluctuations,
                   const int n_steps) const {
    double sum = 0.0;
    for (int step = 1; step <= n_steps; step++) {
      const auto velocity = inlet(fluctuations, step).first;
      for (int a = 0; a < n_nodes; a++) {
        for (int i = 0; i < 3; i++) {
          sum += areas(a) * std::pow(velocity(i, a) - mean(i, a), 2);
        }
      }
    }
    return std::sqrt(sum / (3.0 * n_steps)) / std::abs(flow(mean));
  }
};

TEST_F(VelocityFluctuationsTest, RandomNumbersAreIndependentWithUnitVariance) {
  const int count = 200000;
  const double tolerance = 5.0 / std::sqrt(count);
  double sum = 0.0;
  double sum_of_squares = 0.0;
  std::array<double, 4> products{};

  for (int k = 0; k < count; k++) {
    const int node = k % 500;
    const int step = k / 500;
    const double value = VelocityFluctuations::random_number(1, node, step, 0);
    EXPECT_LE(std::abs(value), std::sqrt(3.0));
    sum += value;
    sum_of_squares += value * value;
    products[0] += value * VelocityFluctuations::random_number(1, node + 1, step, 0);
    products[1] += value * VelocityFluctuations::random_number(1, node, step - 1, 0);
    products[2] += value * VelocityFluctuations::random_number(1, node, step, 1);
    products[3] += value * VelocityFluctuations::random_number(2, node, step, 0);
  }

  EXPECT_NEAR(sum / count, 0.0, tolerance);
  EXPECT_NEAR(sum_of_squares / count, 1.0, tolerance);
  for (const double product : products) {
    EXPECT_NEAR(product / count, 0.0, tolerance);
  }
}

TEST_F(VelocityFluctuationsTest, RejectsInvalidParameters) {
  using svmp::FE::InvalidArgumentException;
  EXPECT_THROW(VelocityFluctuations(5.0, 0.0, 0.0, 1), InvalidArgumentException);
  EXPECT_THROW(VelocityFluctuations(-0.1, 0.0, 0.0, 1), InvalidArgumentException);
  EXPECT_THROW(VelocityFluctuations(0.1, -1.0, 0.0, 1), InvalidArgumentException);
  EXPECT_THROW(VelocityFluctuations(0.1, 0.0, -1.0, 1), InvalidArgumentException);
  EXPECT_FALSE(VelocityFluctuations(0.0, 0.0, 0.0, 1).defined());
}

TEST_F(VelocityFluctuationsTest, KeepsFlowRateAndWallVelocity) {
  for (const double scale : {0.0, 0.2}) {
    VelocityFluctuations fluctuations(0.1, scale, scale, 1);
    fluctuations.set_nodes(ids, normal_areas, areas, nodes);
    for (int step = 1; step <= 20; step++) {
      const auto [velocity, acceleration] = inlet(fluctuations, step);
      EXPECT_NEAR(flow(velocity), flow(mean), 1e-13);
      EXPECT_NEAR(flow(acceleration), 0.0, 1e-11);
      EXPECT_EQ(velocity(0, 0), 0.0);
      EXPECT_EQ(velocity(2, n - 1), 0.0);
      EXPECT_NE(velocity(0, n_nodes / 2), 0.0);
    }
  }
}

TEST_F(VelocityFluctuationsTest, HasRequestedIntensity) {
  VelocityFluctuations white(0.05, 0.0, 0.0, 1);
  white.set_nodes(ids, normal_areas, areas, nodes);
  EXPECT_NEAR(intensity(white, 1000), 0.05, 0.05 * 0.01);

  VelocityFluctuations correlated(0.05, 0.1, 2.0 * dt, 1);
  correlated.set_nodes(ids, normal_areas, areas, nodes);
  EXPECT_NEAR(intensity(correlated, 2000), 0.05, 0.05 * 0.03);
}

TEST_F(VelocityFluctuationsTest, AccelerationIsChangeOfVelocity) {
  VelocityFluctuations fluctuations(0.1, 0.1, 2.0 * dt, 1);
  fluctuations.set_nodes(ids, normal_areas, areas, nodes);
  const auto previous = inlet(fluctuations, 6).first;
  const auto [velocity, acceleration] = inlet(fluctuations, 7);
  for (int a = 0; a < n_nodes; a++) {
    for (int i = 0; i < 3; i++) {
      EXPECT_NEAR(acceleration(i, a), (velocity(i, a) - previous(i, a)) / dt, 1e-10);
    }
  }
}

TEST_F(VelocityFluctuationsTest, FollowsRampOfMeanFlow) {
  // While the mean flow grows linearly from rest, so do the fluctuations.
  VelocityFluctuations fluctuations(0.1, 0.0, 0.0, 1);
  fluctuations.set_nodes(ids, normal_areas, areas, nodes);

  Array<double> velocity = mean * 0.25;
  Array<double> acceleration(3, n_nodes);
  fluctuations.add(cm, 3, dt, acceleration, velocity);
  const auto full = inlet(fluctuations, 3).first;
  for (int a = 0; a < n_nodes; a++) {
    EXPECT_NEAR(velocity(0, a), 0.25 * full(0, a), 1e-14);
  }

  Array<double> at_rest(3, n_nodes);
  fluctuations.add(cm, 3, dt, acceleration, at_rest);
  for (int a = 0; a < n_nodes; a++) {
    EXPECT_EQ(at_rest(0, a), 0.0);
  }
}

TEST_F(VelocityFluctuationsTest, HasRequestedCorrelation) {
  const double length_scale = 2.0 * h;
  const double time_scale = 4.0 * dt;
  VelocityFluctuations fluctuations(0.1, length_scale, time_scale, 1);
  fluctuations.set_nodes(ids, normal_areas, areas, nodes);

  // Products of neighbours at one length scale and one time scale.
  const int n_steps = 4000;
  double variance = 0.0;
  double in_space = 0.0;
  double in_time = 0.0;
  int count = 0;
  for (int step = 0; step < n_steps; step += 4) {
    const auto field = fluctuations.random_field(1, step, dt);
    const auto later = fluctuations.random_field(1, step + 4, dt);
    for (int j = 0; j < n; j++) {
      for (int i = 0; i + 2 < n; i++) {
        const int a = j * n + i;
        variance += field(0, a) * field(0, a);
        in_space += field(0, a) * field(0, a + 2);
        in_time += field(0, a) * later(0, a);
        count++;
      }
    }
  }
  EXPECT_NEAR(variance / count, 1.0, 0.03);
  EXPECT_NEAR(in_space / count, std::exp(-std::numbers::pi / 4.0), 0.03);
  EXPECT_NEAR(in_time / count, std::exp(-1.0), 0.03);
}

TEST_F(VelocityFluctuationsTest, DoesNotDependOnDistributionOfNodes) {
  // Give each of two processes a part of the nodes, with a shared column.
  for (const double scale : {0.0, 0.15}) {
    VelocityFluctuations whole(0.1, scale, scale, 7);
    whole.set_nodes(ids, normal_areas, areas, nodes);
    const auto expected = whole.random_field(3, 12, dt);

    for (const auto &[first, last] : {std::pair{0, 11}, std::pair{10, n}}) {
      std::vector<int> part;
      for (int a = n_nodes - 1; a >= 0; a--) {
        if (a % n >= first && a % n < last) {
          part.push_back(a);
        }
      }
      Vector<int> part_ids(part.size());
      for (std::size_t b = 0; b < part.size(); b++) {
        part_ids(b) = part[b];
      }
      VelocityFluctuations fluctuations(0.1, scale, scale, 7);
      fluctuations.set_nodes(part_ids, Array<double>(3, part.size()),
                             Vector<double>(part.size()), nodes);
      const auto field = fluctuations.random_field(3, 12, dt);
      for (std::size_t b = 0; b < part.size(); b++) {
        for (int i = 0; i < 3; i++) {
          EXPECT_EQ(field(i, b), expected(i, part[b]));
        }
      }
    }
  }
}
