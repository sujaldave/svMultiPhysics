// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file test_face_and_volume_integrals.cpp
 * @brief Tests of the overloads of all_fun::integ that integrate over a
 * boundary face or over a domain.
 *
 * @par Setup
 * A mesh of one linear tetrahedron with one face, opposite to the last node.
 * The solution has a row before and a row after the integrated velocity. All
 * values that must not be used are NaN: these rows, and all values at the last
 * node, which is not on the face.
 *
 * @test FaceAndVolumeIntegrals.FluxOfConstantVelocity and
 * FaceAndVolumeIntegrals.FaceIntegralOfLinearScalar compare the face integrals
 * with their exact values, which do not depend on the nodes off the face.
 *
 * @test FaceAndVolumeIntegrals.FaceOverloadsAgree compares the overload that
 * takes a range of rows with the ones that take a separate vector or scalar.
 *
 * @test FaceAndVolumeIntegrals.VolumeIntegralOfLinearScalar compares the
 * integral over the tetrahedron with its exact value.
 *
 * @par Running the tests
 * @code{.sh}
 * ./run_all_unit_tests --gtest_filter='FaceAndVolumeIntegrals*'
 * @endcode
 */

#include "ComMod.h"
#include "SolutionStates.h"
#include "all_fun.h"
#include "fs.h"

#include <gtest/gtest.h>

#include <limits>
#include <optional>

namespace {

class FaceAndVolumeIntegrals : public testing::Test {
protected:
  void SetUp() override
  {
    com_mod.cm.nProcs = 1;
    com_mod.nsd = 3;
    com_mod.tnNo = 4;
    com_mod.nMsh = 1;
    com_mod.mvMsh = false;
    com_mod.iblank.resize(4);

    // The face (nodes 0 to 2) is in the plane z = 0 and has the area 3. Its
    // outward normal is (0, 0, -1).
    const double positions[4][3] = {{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.5, 0.5, 4.0}};
    com_mod.x.resize(3, 4);
    for (int a = 0; a < 4; a++) {
      for (int i = 0; i < 3; i++) {
        com_mod.x(i, a) = positions[a][i];
      }
    }
    solutions.old.get_displacement().resize(3, 4);

    com_mod.msh.resize(1);
    auto& mesh = com_mod.msh[0];
    mesh.name = "mesh";
    mesh.nEl = 1;
    mesh.eNoN = 4;
    mesh.nFs = 1;
    // In this order the element has a positive volume.
    mesh.IEN.resize(4, 1);
    mesh.IEN(0, 0) = 1;
    mesh.IEN(1, 0) = 0;
    mesh.IEN(2, 0) = 2;
    mesh.IEN(3, 0) = 3;
    mesh.eType = consts::ElementType::TET4;
    mesh.fs.resize(1);
    fs::set_thood_fs(mesh.fs[0], consts::ElementType::TET10);
    fs::init_fs(mesh.fs[0], 3, 3);

    face.name = "face";
    face.iM = 0;
    face.nEl = 1;
    face.eNoN = 3;
    face.nFs = 1;
    face.eType = consts::ElementType::TRI3;
    face.gE.resize(1);
    face.gE(0) = 0;
    face.IEN.resize(3, 1);
    for (int a = 0; a < 3; a++) {
      face.IEN(a, 0) = a;
    }
    face.fs.resize(1);
    fs::set_thood_fs(face.fs[0], consts::ElementType::TRI6);
    fs::init_fs(face.fs[0], 3, 2);
    face.nG = face.fs[0].nG;
    face.w = face.fs[0].w;
    face.N = face.fs[0].N;
    face.Nx = face.fs[0].Nx;
  }

  const double nan = std::numeric_limits<double>::quiet_NaN();
  ComMod com_mod;
  CmMod cm_mod;
  faceType face;
  SolutionStates solutions;
};

TEST_F(FaceAndVolumeIntegrals, FluxOfConstantVelocity)
{
  // Rows 1 to 3 are the velocity (5, 7, 2) at the nodes of the face.
  Array<double> values(5, 4);
  values = nan;
  for (int a = 0; a < 3; a++) {
    values(1, a) = 5.0;
    values(2, a) = 7.0;
    values(3, a) = 2.0;
  }

  const double flux = all_fun::integ(com_mod, cm_mod, face, values, 1, solutions, 3, false);

  EXPECT_NEAR(flux, -6.0, 1e-13);
}

TEST_F(FaceAndVolumeIntegrals, FaceIntegralOfLinearScalar)
{
  // Row 4 is the linear function 1 + x + 2 y at the nodes of the face.
  Array<double> values(5, 4);
  values = nan;
  for (int a = 0; a < 3; a++) {
    values(4, a) = 1.0 + com_mod.x(0, a) + 2.0 * com_mod.x(1, a);
  }

  const double integral = all_fun::integ(com_mod, cm_mod, face, values, 4, solutions, std::nullopt, false);

  // Area times the value at the centroid (2/3, 1, 0).
  EXPECT_NEAR(integral, 3.0 * (1.0 + 2.0 / 3.0 + 2.0), 1e-13);
}

TEST_F(FaceAndVolumeIntegrals, FaceOverloadsAgree)
{
  Array<double> values(3, 4);
  Vector<double> scalar(4);
  for (int a = 0; a < 4; a++) {
    for (int i = 0; i < 3; i++) {
      values(i, a) = 0.3 * (i + 1) - 0.7 * a * (i - 1);
    }
    scalar(a) = values(1, a);
  }

  EXPECT_EQ(all_fun::integ(com_mod, cm_mod, face, values, 0, solutions, 2, false),
            all_fun::integ(com_mod, cm_mod, face, values, solutions));
  EXPECT_EQ(all_fun::integ(com_mod, cm_mod, face, values, 1, solutions, std::nullopt, false),
            all_fun::integ(com_mod, cm_mod, face, scalar, solutions, false));
}

TEST_F(FaceAndVolumeIntegrals, VolumeIntegralOfLinearScalar)
{
  // Row 1 is the linear function 1 + x + 2 y + 3 z.
  Array<double> values(2, 4);
  values = nan;
  for (int a = 0; a < 4; a++) {
    values(1, a) = 1.0 + com_mod.x(0, a) + 2.0 * com_mod.x(1, a) + 3.0 * com_mod.x(2, a);
  }

  const double integral = all_fun::integ(com_mod, cm_mod, -1, values, 1, 1, solutions, false);

  // Volume 4 times the value at the centroid (0.625, 0.875, 1).
  EXPECT_NEAR(integral, 4.0 * (1.0 + 0.625 + 1.75 + 3.0), 1e-12);
}

} // namespace
