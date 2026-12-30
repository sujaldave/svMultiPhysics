// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef FLUID_ELEMENT_KERNEL_H
#define FLUID_ELEMENT_KERNEL_H

// Gauss point kernel of the 3D VMS fluid element (fluid::fluid_3d_m,
// fluid::fluid_3d_c and fluid::get_viscosity, with equal-order velocity and
// pressure, vmsFlag = 1) for the Kokkos element loop.
//
// The operations follow fluid_3d_m and fluid_3d_c line by line, including
// the zero RIS terms, so results match the host loop to rounding. The host
// loop calls fluid_3d_m for all Gauss points and then fluid_3d_c for all
// Gauss points; the two write disjoint rows of lK and lR, so calling them
// one after the other at each Gauss point gives the same sums.
//
// This file is a second copy of the formulas in physics/fluid/src/fluid.cpp.
// Always change both. The host functions are used for all other cases, for
// example 2D, FSI, moving meshes, Taylor-Hood elements and the other linear
// algebra packages.
//
// Names at one Gauss point, as in the host functions. i, j and k are space
// directions, a and b are nodes.
//
//   ud[i]          acceleration minus the body forces f and Bf
//   u[i], p        velocity and pressure
//   ux[i][j]       du_j/dx_i
//   uxx[i][j][k]   d2u_j/(dx_i dx_k)
//   d2u2[i]        Laplacian of u_i
//   px[i]          dp/dx_i
//   es[i][j]       du_i/dx_j + du_j/dx_i (twice the strain rate)
//   es_x[i][j][k]  d(es[i][j])/dx_k
//   esNx[i][a]     sum over k of es[k][i] * dN_a/dx_k
//   gam            shear rate
//   mu             dynamic viscosity
//   mu_g           (dmu/dgam) / gam
//   mu_x[i]        dmu/dx_i
//   Kxi(i,j)       element metric tensor G: sum over k of dxi_k/dx_i * dxi_k/dx_j
//   tauM           stabilization parameter of the momentum equation
//   tauC           stabilization parameter of the continuity equation
//   up[i]          fine-scale velocity: -tauM times the residual of the momentum equation
//   ua[i]          u + up
//   pa             p - tauC * div(u)
//   updu[.][.][a]  derivative of up with respect to the velocity of node a, without the
//                  factor tauM and without the acceleration term
//   uNx, upNx,     u, up and ua times grad(N_a)
//   uaNx[a]
//   amd            am / (af * gam * dt), factor of the acceleration in the tangent matrix
//
// rV, rS, rM, T1 and T2 are work variables. Some of them are used again with
// another meaning; the comments in the code say which.

#include "TrilinosKokkosDriver.hpp"

namespace trilinos_kokkos {

/// @brief Material and time integration parameters of one domain.
struct FluidParams {
  double dt;          // time step
  double T1;          // af * gam * dt
  double amd;         // am / T1
  double rho;         // fluid_density
  double f[3];        // f_x, f_y, f_z
  double brinkman;    // brinkman_inverse_permeability
  int visc_type;      // 0 constant, 1 Carreau-Yasuda, 2 Casson
  // Parameters of the viscosity model (fluidViscModelType in ComMod.h).
  double mu_i;        // constant viscosity; Carreau-Yasuda: limit at high shear rate; Casson: asymptotic viscosity
  double mu_o;        // Carreau-Yasuda: limit at zero shear rate; Casson: yield stress
  double lam;         // Carreau-Yasuda: factor of the shear rate; Casson: lowest shear rate that is used
  double a;           // Carreau-Yasuda: exponent of the shear rate
  double n;           // Carreau-Yasuda: power-law exponent
};

/// @brief fluid::get_viscosity. gamma may be changed (Casson), as on the host.
/// @param p      Viscosity model and its parameters.
/// @param gamma  Shear rate.
/// @param mu     Dynamic viscosity.
/// @param mu_s   Limit of mu at high shear rate (not used by this kernel).
/// @param mu_x   Derivative of mu with respect to gamma.
KOKKOS_INLINE_FUNCTION
void fluid_viscosity(const FluidParams& p, double& gamma, double& mu, double& mu_s, double& mu_x)
{
  mu = 0.0;
  mu_s = 0.0;
  mu_x = 0.0;
  double mu_i, mu_o, lam, a, n, T1, T2;

  switch (p.visc_type) {
    // Constant
    case 0:
      mu = p.mu_i;
      mu_s = mu;
      mu_x = 0.0;
    break;

    // Carreau-Yasuda
    case 1:
      mu_i = p.mu_i;
      mu_o = p.mu_o;
      lam = p.lam;
      a = p.a;
      n = p.n;

      T1 = 1.0 + Kokkos::pow(lam*gamma, a);
      T2 = Kokkos::pow(T1,((n-1.0)/a));
      mu = mu_i + (mu_o - mu_i)*T2;
      mu_s = mu_i;

      T1 = T2 / T1;
      T2 = Kokkos::pow(lam,a) * Kokkos::pow(gamma,(a-1.0)) * T1;
      mu_x = (mu_o - mu_i) * (n - 1.0) * T2;
    break;

    // Casson
    case 2:
      mu_i = p.mu_i;
      mu_o = p.mu_o;
      lam  = p.lam;

      if (gamma < lam) {
         mu_o = mu_o / Kokkos::sqrt(lam);
         gamma = lam;
      } else {
         mu_o = mu_o / Kokkos::sqrt(gamma);
      }

      mu  = (mu_i + mu_o) * (mu_i + mu_o);
      mu_s = mu_i * mu_i;
      mu_x = 2.0 * mu_o * (mu_o + mu_i) / gamma;
    break;
  }
}

/// @brief utils::is_zero(value)
KOKKOS_INLINE_FUNCTION
bool is_zero(const double value)
{
  constexpr double eps = 2.220446049250313e-16;
  const double a = Kokkos::fabs(value);
  return a / Kokkos::fmax(a, eps) < 10.0 * eps;
}

/// @brief Fluid element with N nodes (see TrilinosKokkosDriver.hpp for the
/// interface of a kernel).
///
/// Nodal state rows: 0..2 acceleration (Ag), 3..5 body force (Bf),
/// 6..9 velocity and pressure (Yg).
template <int N, class ParamsView>
struct FluidKernel {
  static constexpr int eNoN = N;
  static constexpr int dof = 4;
  static constexpr int state_width = 10;

  ParamsView params;  // one entry per equation domain

  KOKKOS_FORCEINLINE_FUNCTION
  void gauss(const int domain, const GaussPoint& gp, const double* KOKKOS_RESTRICT yl, double* KOKKOS_RESTRICT lK,
      double* KOKKOS_RESTRICT lR) const
  {
    const FluidParams& p = params(domain);
    momentum(p, gp, yl, lK, lR);
    continuity(p, gp, yl, lK, lR);
  }

  // Element array access with the host index order. In K, c = 4*i + j is the
  // derivative of equation i of node a (0..2 momentum, 3 continuity) with
  // respect to unknown j of node b (0..2 velocity, 3 pressure).
  KOKKOS_INLINE_FUNCTION static double& K(double* lK, int c, int a, int b) { return lK[(a * N + b) * 16 + c]; }
  KOKKOS_INLINE_FUNCTION static double& R(double* lR, int i, int a) { return lR[a * 4 + i]; }
  KOKKOS_INLINE_FUNCTION static double al(const double* yl, int i, int a) { return yl[i * N + a]; }
  KOKKOS_INLINE_FUNCTION static double bfl(const double* yl, int i, int a) { return yl[(3 + i) * N + a]; }
  KOKKOS_INLINE_FUNCTION static double ylv(const double* yl, int i, int a) { return yl[(6 + i) * N + a]; }

  /// @brief Momentum rows of lK and lR: fluid::fluid_3d_m with vmsFlag = 1,
  /// eNoNw = eNoNq = N, Nq = Nw, Nqx = Nwx, no RIS.
  KOKKOS_FORCEINLINE_FUNCTION
  void momentum(const FluidParams& prm, const GaussPoint& gp, const double* KOKKOS_RESTRICT yl, double* KOKKOS_RESTRICT lK,
      double* KOKKOS_RESTRICT lR) const
  {
    const double w = gp.w;
    const double* Nw = gp.N;
    const double* Nwx_ = gp.Nx;
    const double* Kxi_ = gp.ksix;
    const double* Nwxx_ = gp.Nxx;
    auto Nwx = [&](int i, int a) { return Nwx_[i + 3 * a]; };
    auto Kxi = [&](int i, int j) { return Kxi_[i + 3 * j]; };
    auto Nwxx = [&](int k, int a) { return Nwxx_[k + 6 * a]; };
    const double* Nq = Nw;
    auto Nqx = Nwx;
    // RIS and unfitted RIS terms: always zero here. They stay in the formulas so that
    // the lines match the host function.
    const double urisFactorTotal = 0.0;
    const double urisValveVelTermTotal[3] = {0.0, 0.0, 0.0};
    const double brinkman_inverse_permeability = prm.brinkman;

    const double dt = prm.dt;
    // Constants of tauM
    double ctM  = 1.0;
    double ctC  = 36.0;
    double rho = prm.rho;
    const double* f = prm.f;

    // T1 = af * gam * dt here; below it is a work variable.
    // wl is the weight of the tangent matrix, wr the weight of the inertia terms in the residual.
    double T1 = prm.T1;
    double amd = prm.amd;
    double wl = w*T1;
    double wr = w*rho;

    // Velocity and its gradients, inertia (acceleration & body force)
    double ud[3] = {-f[0], -f[1], -f[2]};
    double u[3] = {};
    double ux[3][3] = {};
    double uxx[3][3][3] = {};

    for (int a = 0; a < N; a++) {
      ud[0] = ud[0] + Nw[a]*(al(yl,0,a)-bfl(yl,0,a));
      ud[1] = ud[1] + Nw[a]*(al(yl,1,a)-bfl(yl,1,a));
      ud[2] = ud[2] + Nw[a]*(al(yl,2,a)-bfl(yl,2,a));

      u[0] = u[0] + Nw[a]*ylv(yl,0,a);
      u[1] = u[1] + Nw[a]*ylv(yl,1,a);
      u[2] = u[2] + Nw[a]*ylv(yl,2,a);

      ux[0][0] += Nwx(0,a)*ylv(yl,0,a);
      ux[1][0] += Nwx(1,a)*ylv(yl,0,a);
      ux[2][0] += Nwx(2,a)*ylv(yl,0,a);
      ux[0][1] += Nwx(0,a)*ylv(yl,1,a);
      ux[1][1] += Nwx(1,a)*ylv(yl,1,a);
      ux[2][1] += Nwx(2,a)*ylv(yl,1,a);
      ux[0][2] += Nwx(0,a)*ylv(yl,2,a);
      ux[1][2] += Nwx(1,a)*ylv(yl,2,a);
      ux[2][2] += Nwx(2,a)*ylv(yl,2,a);

      // Rows of Nwxx: xx, yy, zz, xy, yz, zx
      uxx[0][0][0] += Nwxx(0,a)*ylv(yl,0,a);
      uxx[1][0][1] += Nwxx(1,a)*ylv(yl,0,a);
      uxx[2][0][2] += Nwxx(2,a)*ylv(yl,0,a);
      uxx[1][0][0] += Nwxx(3,a)*ylv(yl,0,a);
      uxx[2][0][1] += Nwxx(4,a)*ylv(yl,0,a);
      uxx[0][0][2] += Nwxx(5,a)*ylv(yl,0,a);

      uxx[0][1][0] += Nwxx(0,a)*ylv(yl,1,a);
      uxx[1][1][1] += Nwxx(1,a)*ylv(yl,1,a);
      uxx[2][1][2] += Nwxx(2,a)*ylv(yl,1,a);
      uxx[1][1][0] += Nwxx(3,a)*ylv(yl,1,a);
      uxx[2][1][1] += Nwxx(4,a)*ylv(yl,1,a);
      uxx[0][1][2] += Nwxx(5,a)*ylv(yl,1,a);

      uxx[0][2][0] += Nwxx(0,a)*ylv(yl,2,a);
      uxx[1][2][1] += Nwxx(1,a)*ylv(yl,2,a);
      uxx[2][2][2] += Nwxx(2,a)*ylv(yl,2,a);
      uxx[1][2][0] += Nwxx(3,a)*ylv(yl,2,a);
      uxx[2][2][1] += Nwxx(4,a)*ylv(yl,2,a);
      uxx[0][2][2] += Nwxx(5,a)*ylv(yl,2,a);
    }

    double divU = ux[0][0] + ux[1][1] + ux[2][2];

    // The other half of the symmetric second derivatives
    uxx[0][0][1] = uxx[1][0][0];
    uxx[1][0][2] = uxx[2][0][1];
    uxx[2][0][0] = uxx[0][0][2];

    uxx[0][1][1] = uxx[1][1][0];
    uxx[1][1][2] = uxx[2][1][1];
    uxx[2][1][0] = uxx[0][1][2];

    uxx[0][2][1] = uxx[1][2][0];
    uxx[1][2][2] = uxx[2][2][1];
    uxx[2][2][0] = uxx[0][2][2];

    // Laplacian of the velocity
    double d2u2[3] = {0.0, 0.0, 0.0};
    d2u2[0] = uxx[0][0][0] + uxx[1][0][1] + uxx[2][0][2];
    d2u2[1] = uxx[0][1][0] + uxx[1][1][1] + uxx[2][1][2];
    d2u2[2] = uxx[0][2][0] + uxx[1][2][1] + uxx[2][2][2];

    // Pressure and its gradient
    double p = 0.0;
    double px[3] = {};

    for (int a = 0; a < N; a++) {
      p  = p + Nq[a]*ylv(yl,3,a);
      px[0] = px[0] + Nqx(0,a)*ylv(yl,3,a);
      px[1] = px[1] + Nqx(1,a)*ylv(yl,3,a);
      px[2] = px[2] + Nqx(2,a)*ylv(yl,3,a);
    }

    // Strain rate tensor 2*e_ij := (u_i,j + u_j,i)
    double es[3][3] = {};
    es[0][0] = ux[0][0] + ux[0][0];
    es[1][1] = ux[1][1] + ux[1][1];
    es[2][2] = ux[2][2] + ux[2][2];
    es[1][0] = ux[1][0] + ux[0][1];
    es[2][1] = ux[2][1] + ux[1][2];
    es[0][2] = ux[0][2] + ux[2][0];
    es[0][1] = es[1][0];
    es[1][2] = es[2][1];
    es[2][0] = es[0][2];

    // Strain rate tensor times the gradient of each shape function
    double esNx[3][N];

    for (int a = 0; a < N; a++) {
      esNx[0][a] = es[0][0]*Nwx(0,a) + es[1][0]*Nwx(1,a) + es[2][0]*Nwx(2,a);
      esNx[1][a] = es[0][1]*Nwx(0,a) + es[1][1]*Nwx(1,a) + es[2][1]*Nwx(2,a);
      esNx[2][a] = es[0][2]*Nwx(0,a) + es[1][2]*Nwx(1,a) + es[2][2]*Nwx(2,a);
    }

    // Gradient of the strain rate tensor
    double es_x[3][3][3];

    for (int k = 0; k < 3; k++) {
       es_x[0][0][k] = uxx[0][0][k] + uxx[0][0][k];
       es_x[1][1][k] = uxx[1][1][k] + uxx[1][1][k];
       es_x[2][2][k] = uxx[2][2][k] + uxx[2][2][k];
       es_x[1][0][k] = uxx[1][0][k] + uxx[0][1][k];
       es_x[2][1][k] = uxx[2][1][k] + uxx[1][2][k];
       es_x[0][2][k] = uxx[0][2][k] + uxx[2][0][k];

       es_x[0][1][k] = es_x[1][0][k];
       es_x[1][2][k] = es_x[2][1][k];
       es_x[2][0][k] = es_x[0][2][k];
    }

    // gam * d(gam)/dx_i, from gam^2 = (es:es)/2. It becomes d(mu)/dx_i below.
    double mu_x[3] = {0.0, 0.0, 0.0};

    mu_x[0] = (es_x[0][0][0]*es[0][0] + es_x[1][1][0]*es[1][1]
            +  es_x[2][2][0]*es[2][2])*0.5
            +  es_x[1][0][0]*es[1][0] + es_x[2][1][0]*es[2][1]
            +  es_x[0][2][0]*es[0][2];

    mu_x[1] = (es_x[0][0][1]*es[0][0] + es_x[1][1][1]*es[1][1]
            +  es_x[2][2][1]*es[2][2])*0.5
            +  es_x[1][0][1]*es[1][0] + es_x[2][1][1]*es[2][1]
            +  es_x[0][2][1]*es[0][2];

    mu_x[2] = (es_x[0][0][2]*es[0][0] + es_x[1][1][2]*es[1][1]
            +  es_x[2][2][2]*es[2][2])*0.5
            +  es_x[1][0][2]*es[1][0] + es_x[2][1][2]*es[2][1]
            +  es_x[0][2][2]*es[0][2];

    // Shear-rate := (2*e_ij*e_ij)^.5
    double gam = es[0][0]*es[0][0] + es[1][0]*es[1][0] + es[2][0]*es[2][0]
               + es[0][1]*es[0][1] + es[1][1]*es[1][1] + es[2][1]*es[2][1]
               + es[0][2]*es[0][2] + es[1][2]*es[1][2] + es[2][2]*es[2][2];
    gam = Kokkos::sqrt(0.5*gam);

    // Compute viscosity based on shear-rate and chosen viscosity model
    // The returned mu_g := (d\mu / d\gamma)
    double mu, mu_s, mu_g;
    fluid_viscosity(prm, gam, mu, mu_s, mu_g);

    // From here on, mu_g = (dmu/dgam) / gam and mu_x = grad(mu).
    if (is_zero(gam)) {
       mu_g = 0.0;
    } else {
       mu_g = mu_g / gam;
    }
    for (int i = 0; i < 3; i++) {
      mu_x[i] = mu_g*mu_x[i];
    }

    // Stabilization parameters
    //
    // tauM = 1 / (rho * sqrt(kT + kU + kS)): kT is the part of the time step (with the
    // Brinkman and RIS terms), kU the part of the velocity, kS the part of the viscosity.
    double kT = 4.0 * Kokkos::pow(ctM/dt,2.0);
    kT = kT + Kokkos::pow(brinkman_inverse_permeability*mu/rho, 2.0);
    kT = kT + Kokkos::pow(urisFactorTotal, 2.0);

    double kU = u[0]*u[0]*Kxi(0,0) + u[1]*u[0]*Kxi(1,0) + u[2]*u[0]*Kxi(2,0)
              + u[0]*u[1]*Kxi(0,1) + u[1]*u[1]*Kxi(1,1) + u[2]*u[1]*Kxi(2,1)
              + u[0]*u[2]*Kxi(0,2) + u[1]*u[2]*Kxi(1,2) + u[2]*u[2]*Kxi(2,2);

    double kS = Kxi(0,0)*Kxi(0,0) + Kxi(1,0)*Kxi(1,0) + Kxi(2,0)*Kxi(2,0)
              + Kxi(0,1)*Kxi(0,1) + Kxi(1,1)*Kxi(1,1) + Kxi(2,1)*Kxi(2,1)
              + Kxi(0,2)*Kxi(0,2) + Kxi(1,2)*Kxi(1,2) + Kxi(2,2)*Kxi(2,2);
    kS = ctC * kS * Kokkos::pow(mu/rho,2.0);
    double tauM = 1.0 / (rho * Kokkos::sqrt( kT + kU + kS ));

    // Residual of the momentum equation at the Gauss point:
    // rV = acceleration, body force and convection, rS = viscous part
    double rV[3] = {};
    rV[0] = ud[0] + u[0]*ux[0][0] + u[1]*ux[1][0] + u[2]*ux[2][0];
    rV[1] = ud[1] + u[0]*ux[0][1] + u[1]*ux[1][1] + u[2]*ux[2][1];
    rV[2] = ud[2] + u[0]*ux[0][2] + u[1]*ux[1][2] + u[2]*ux[2][2];

    double rS[3] = {};
    rS[0] = mu_x[0]*es[0][0] + mu_x[1]*es[1][0] + mu_x[2]*es[2][0] + mu*d2u2[0];
    rS[1] = mu_x[0]*es[0][1] + mu_x[1]*es[1][1] + mu_x[2]*es[2][1] + mu*d2u2[1];
    rS[2] = mu_x[0]*es[0][2] + mu_x[1]*es[1][2] + mu_x[2]*es[2][2] + mu*d2u2[2];

    // Fine-scale velocity
    double up[3] = {};
    up[0] = -tauM*(rho*rV[0] + px[0] - rS[0] + mu*brinkman_inverse_permeability * u[0]
                   + urisFactorTotal * u[0] - urisValveVelTermTotal[0]);
    up[1] = -tauM*(rho*rV[1] + px[1] - rS[1] + mu*brinkman_inverse_permeability * u[1]
                   + urisFactorTotal * u[1] - urisValveVelTermTotal[1]);
    up[2] = -tauM*(rho*rV[2] + px[2] - rS[2] + mu*brinkman_inverse_permeability * u[2]
                   + urisFactorTotal * u[2] - urisValveVelTermTotal[2]);

    // tauC belongs to the continuity equation, tauB to the term
    // (up . grad N_a) (up . grad) u of the residual.
    constexpr double eps = 2.220446049250313e-16;
    double ua[3] = {};

    double tauC = 1.0 / (tauM * (Kxi(0,0) + Kxi(1,1) + Kxi(2,2)));
    double tauB = up[0]*up[0]*Kxi(0,0) + up[1]*up[0]*Kxi(1,0)
                + up[2]*up[0]*Kxi(2,0) + up[0]*up[1]*Kxi(0,1)
                + up[1]*up[1]*Kxi(1,1) + up[2]*up[1]*Kxi(2,1)
                + up[0]*up[2]*Kxi(0,2) + up[1]*up[2]*Kxi(1,2)
                + up[2]*up[2]*Kxi(2,2);

    if (is_zero(tauB)) {
      tauB = eps;
    }
    tauB = rho / Kokkos::sqrt(tauB);

    // Velocity and pressure with their fine-scale parts
    ua[0] = u[0] + up[0];
    ua[1] = u[1] + up[1];
    ua[2] = u[2] + up[2];
    double pa = p - tauC*divU;

    // rV is now tauB * (up . grad) u.
    rV[0] = tauB*(up[0]*ux[0][0] + up[1]*ux[1][0] + up[2]*ux[2][0]);
    rV[1] = tauB*(up[0]*ux[0][1] + up[1]*ux[1][1] + up[2]*ux[2][1]);
    rV[2] = tauB*(up[0]*ux[0][2] + up[1]*ux[1][2] + up[2]*ux[2][2]);

    // Tensor that multiplies grad(N_a) in the residual
    double rM[3][3];
    rM[0][0] = mu*es[0][0] - rho*up[0]*ua[0] + rV[0]*up[0] - pa;
    rM[1][0] = mu*es[1][0] - rho*up[0]*ua[1] + rV[0]*up[1];
    rM[2][0] = mu*es[2][0] - rho*up[0]*ua[2] + rV[0]*up[2];

    rM[0][1] = mu*es[0][1] - rho*up[1]*ua[0] + rV[1]*up[0];
    rM[1][1] = mu*es[1][1] - rho*up[1]*ua[1] + rV[1]*up[1] - pa;
    rM[2][1] = mu*es[2][1] - rho*up[1]*ua[2] + rV[1]*up[2];

    rM[0][2] = mu*es[0][2] - rho*up[2]*ua[0] + rV[2]*up[0];
    rM[1][2] = mu*es[1][2] - rho*up[2]*ua[1] + rV[2]*up[1];
    rM[2][2] = mu*es[2][2] - rho*up[2]*ua[2] + rV[2]*up[2] - pa;

    // rV is now the acceleration and body force with convection by ua.
    rV[0] = ud[0] + ua[0]*ux[0][0] + ua[1]*ux[1][0] + ua[2]*ux[2][0];
    rV[1] = ud[1] + ua[0]*ux[0][1] + ua[1]*ux[1][1] + ua[2]*ux[2][1];
    rV[2] = ud[2] + ua[0]*ux[0][2] + ua[1]*ux[1][2] + ua[2]*ux[2][2];

    double updu[3][3][N];
    double uNx[N];
    double upNx[N];
    double uaNx[N];

    // Local residual
    for (int a = 0; a < N; a++) {
      R(lR,0,a) = R(lR,0,a) + wr*Nw[a]*rV[0] + w*(Nwx(0,a)*rM[0][0] + Nwx(1,a)*rM[1][0] + Nwx(2,a)*rM[2][0]);
      R(lR,1,a) = R(lR,1,a) + wr*Nw[a]*rV[1] + w*(Nwx(0,a)*rM[0][1] + Nwx(1,a)*rM[1][1] + Nwx(2,a)*rM[2][1]);
      R(lR,2,a) = R(lR,2,a) + wr*Nw[a]*rV[2] + w*(Nwx(0,a)*rM[0][2] + Nwx(1,a)*rM[1][2] + Nwx(2,a)*rM[2][2]);

      // Quantities used for stiffness matrix
      uNx[a]  = u[0]*Nwx(0,a)  + u[1]*Nwx(1,a)  + u[2]*Nwx(2,a);
      upNx[a] = up[0]*Nwx(0,a) + up[1]*Nwx(1,a) + up[2]*Nwx(2,a);
      uaNx[a] = uNx[a] + upNx[a];

      // T1 is the part of updu that is the same for the three velocity components.
      T1 = -rho*uNx[a] + mu*(Nwxx(0,a) + Nwxx(1,a) + Nwxx(2,a))
           + mu_x[0]*Nwx(0,a) + mu_x[1]*Nwx(1,a) + mu_x[2]*Nwx(2,a)
           - mu*brinkman_inverse_permeability*Nw[a]
           - urisFactorTotal*Nw[a];

      updu[0][0][a] = mu_x[0]*Nwx(0,a) + d2u2[0]*mu_g*esNx[0][a] + T1;
      updu[1][0][a] = mu_x[1]*Nwx(0,a) + d2u2[1]*mu_g*esNx[0][a];
      updu[2][0][a] = mu_x[2]*Nwx(0,a) + d2u2[2]*mu_g*esNx[0][a];

      updu[0][1][a] = mu_x[0]*Nwx(1,a) + d2u2[0]*mu_g*esNx[1][a];
      updu[1][1][a] = mu_x[1]*Nwx(1,a) + d2u2[1]*mu_g*esNx[1][a] + T1;
      updu[2][1][a] = mu_x[2]*Nwx(1,a) + d2u2[2]*mu_g*esNx[1][a];

      updu[0][2][a] = mu_x[0]*Nwx(2,a) + d2u2[0]*mu_g*esNx[2][a];
      updu[1][2][a] = mu_x[1]*Nwx(2,a) + d2u2[1]*mu_g*esNx[2][a];
      updu[2][2][a] = mu_x[2]*Nwx(2,a) + d2u2[2]*mu_g*esNx[2][a] + T1;
    }

    // Tangent (stiffness) matrices
    for (int b = 0; b < N; b++) {
      for (int a = 0; a < N; a++) {
        // rM[i][j] is now dN_a/dx_i * dN_b/dx_j.
        rM[0][0] = Nwx(0,a)*Nwx(0,b);
        rM[1][0] = Nwx(1,a)*Nwx(0,b);
        rM[2][0] = Nwx(2,a)*Nwx(0,b);
        rM[0][1] = Nwx(0,a)*Nwx(1,b);
        rM[1][1] = Nwx(1,a)*Nwx(1,b);
        rM[2][1] = Nwx(2,a)*Nwx(1,b);
        rM[0][2] = Nwx(0,a)*Nwx(2,b);
        rM[1][2] = Nwx(1,a)*Nwx(2,b);
        rM[2][2] = Nwx(2,a)*Nwx(2,b);

        // T1 is the part that is the same for dRm_a1/du_b1, dRm_a2/du_b2 and dRm_a3/du_b3.
        double NxNx = Nwx(0,a)*Nwx(0,b) + Nwx(1,a)*Nwx(1,b) + Nwx(2,a)*Nwx(2,b);
        T1 = mu*NxNx + rho*amd*Nw[b]*(Nw[a] + rho*tauM*uaNx[a]) + rho*Nw[a]*(uNx[b]+upNx[b]) + tauB*upNx[a]*upNx[b];

        // dRm_a1/du_b1
        double T2 = (mu + tauC)*rM[0][0] + esNx[0][a]*mu_g*esNx[0][b] - rho*tauM*uaNx[a]*updu[0][0][b];
        K(lK,0,a,b)  = K(lK,0,a,b)  + wl*(T2 + T1);
        K(lK,0,a,b)  = K(lK,0,a,b)  + mu*brinkman_inverse_permeability*wl*Nw[b]*Nw[a]
                                    + urisFactorTotal*wl*Nw[b]*Nw[a];

        // dRm_a1/du_b2
        T2 = mu*rM[1][0] + tauC*rM[0][1] + esNx[0][a]*mu_g*esNx[1][b] - rho*tauM*uaNx[a]*updu[1][0][b];
        K(lK,1,a,b)  = K(lK,1,a,b)  + wl*(T2);

        // dRm_a1/du_b3
        T2 = mu*rM[2][0] + tauC*rM[0][2] + esNx[0][a]*mu_g*esNx[2][b] - rho*tauM*uaNx[a]*updu[2][0][b];
        K(lK,2,a,b)  = K(lK,2,a,b)  + wl*(T2);

        // dRm_a2/du_b1
        T2 = mu*rM[0][1] + tauC*rM[1][0] + esNx[1][a]*mu_g*esNx[0][b] - rho*tauM*uaNx[a]*updu[0][1][b];
        K(lK,4,a,b) = K(lK,4,a,b)  + wl*(T2);

        // dRm_a2/du_b2
        T2 = (mu + tauC)*rM[1][1] + esNx[1][a]*mu_g*esNx[1][b] - rho*tauM*uaNx[a]*updu[1][1][b];
        K(lK,5,a,b)  = K(lK,5,a,b)  + wl*(T2 + T1);
        K(lK,5,a,b)  = K(lK,5,a,b)  + mu*brinkman_inverse_permeability*wl*Nw[b]*Nw[a]
                                    + urisFactorTotal*wl*Nw[b]*Nw[a];

        // dRm_a2/du_b3
        T2 = mu*rM[2][1] + tauC*rM[1][2] + esNx[1][a]*mu_g*esNx[2][b] - rho*tauM*uaNx[a]*updu[2][1][b];
        K(lK,6,a,b)  = K(lK,6,a,b)  + wl*(T2);

        // dRm_a3/du_b1
        T2 = mu*rM[0][2] + tauC*rM[2][0] + esNx[2][a]*mu_g*esNx[0][b] - rho*tauM*uaNx[a]*updu[0][2][b];
        K(lK,8,a,b)  = K(lK,8,a,b)  + wl*(T2);

        // dRm_a3/du_b2
        T2 = mu*rM[1][2] + tauC*rM[2][1] + esNx[2][a]*mu_g*esNx[1][b] - rho*tauM*uaNx[a]*updu[1][2][b];
        K(lK,9,a,b) = K(lK,9,a,b) + wl*(T2);

        // dRm_a3/du_b3
        T2 = (mu + tauC)*rM[2][2] + esNx[2][a]*mu_g*esNx[2][b] - rho*tauM*uaNx[a]*updu[2][2][b];
        K(lK,10,a,b) = K(lK,10,a,b) + wl*(T2 + T1);
        K(lK,10,a,b) = K(lK,10,a,b) + mu*brinkman_inverse_permeability*wl*Nw[b]*Nw[a]
                                    + urisFactorTotal*wl*Nw[b]*Nw[a];
      }
    }

    for (int b = 0; b < N; b++) {
      for (int a = 0; a < N; a++) {
        T1 = rho*tauM*uaNx[a];
        // dRm_a1/dp_b, dRm_a2/dp_b, dRm_a3/dp_b
        K(lK,3,a,b)  = K(lK,3,a,b)  - wl*(Nwx(0,a)*Nq[b] - Nqx(0,b)*T1);
        K(lK,7,a,b)  = K(lK,7,a,b)  - wl*(Nwx(1,a)*Nq[b] - Nqx(1,b)*T1);
        K(lK,11,a,b) = K(lK,11,a,b) - wl*(Nwx(2,a)*Nq[b] - Nqx(2,b)*T1);
      }
    }

    // Residual contribution of the Brinkman term (and of the RIS terms)
    for (int a = 0; a < N; a++) {
        R(lR,0,a) = R(lR,0,a) + mu*brinkman_inverse_permeability*w*Nw[a]*(u[0]+up[0])
                              + w*Nw[a]*(urisFactorTotal*u[0] - urisValveVelTermTotal[0]);
        R(lR,1,a) = R(lR,1,a) + mu*brinkman_inverse_permeability*w*Nw[a]*(u[1]+up[1])
                              + w*Nw[a]*(urisFactorTotal*u[1] - urisValveVelTermTotal[1]);
        R(lR,2,a) = R(lR,2,a) + mu*brinkman_inverse_permeability*w*Nw[a]*(u[2]+up[2])
                              + w*Nw[a]*(urisFactorTotal*u[2] - urisValveVelTermTotal[2]);
    }
  }

  /// @brief Continuity row of lK and lR: fluid::fluid_3d_c with vmsFlag = 1,
  /// eNoNw = eNoNq = N, Nq = Nw, Nqx = Nwx, no RIS.
  KOKKOS_FORCEINLINE_FUNCTION
  void continuity(const FluidParams& prm, const GaussPoint& gp, const double* KOKKOS_RESTRICT yl, double* KOKKOS_RESTRICT lK,
      double* KOKKOS_RESTRICT lR) const
  {
    const double w = gp.w;
    const double* Nw = gp.N;
    const double* Nwx_ = gp.Nx;
    const double* Kxi_ = gp.ksix;
    const double* Nwxx_ = gp.Nxx;
    auto Nwx = [&](int i, int a) { return Nwx_[i + 3 * a]; };
    auto Kxi = [&](int i, int j) { return Kxi_[i + 3 * j]; };
    auto Nwxx = [&](int k, int a) { return Nwxx_[k + 6 * a]; };
    const double* Nq = Nw;
    auto Nqx = Nwx;
    // RIS and unfitted RIS terms: always zero here. They stay in the formulas so that
    // the lines match the host function.
    const double urisFactorTotal = 0.0;
    const double urisValveVelTermTotal[3] = {0.0, 0.0, 0.0};
    const double brinkman_inverse_permeability = prm.brinkman;

    const double dt = prm.dt;
    // Constants of tauM
    const double ctM  = 1.0;
    const double ctC  = 36.0;
    double rho = prm.rho;
    const double* f = prm.f;

    // T1 = af * gam * dt here; below it is a work variable.
    double T1 = prm.T1;
    double amd = prm.amd;
    double wl = w*T1;

    // Velocity and its gradients, inertia (acceleration & body force)
    double ud[3] = {-f[0], -f[1], -f[2]};
    double u[3] = {};
    double ux[3][3] = {};
    double uxx[3][3][3] = {};

    for (int a = 0; a < N; a++) {
      ud[0] = ud[0] + Nw[a]*(al(yl,0,a)-bfl(yl,0,a));
      ud[1] = ud[1] + Nw[a]*(al(yl,1,a)-bfl(yl,1,a));
      ud[2] = ud[2] + Nw[a]*(al(yl,2,a)-bfl(yl,2,a));

      u[0] = u[0] + Nw[a]*ylv(yl,0,a);
      u[1] = u[1] + Nw[a]*ylv(yl,1,a);
      u[2] = u[2] + Nw[a]*ylv(yl,2,a);

      ux[0][0] = ux[0][0] + Nwx(0,a)*ylv(yl,0,a);
      ux[1][0] = ux[1][0] + Nwx(1,a)*ylv(yl,0,a);
      ux[2][0] = ux[2][0] + Nwx(2,a)*ylv(yl,0,a);
      ux[0][1] = ux[0][1] + Nwx(0,a)*ylv(yl,1,a);
      ux[1][1] = ux[1][1] + Nwx(1,a)*ylv(yl,1,a);
      ux[2][1] = ux[2][1] + Nwx(2,a)*ylv(yl,1,a);
      ux[0][2] = ux[0][2] + Nwx(0,a)*ylv(yl,2,a);
      ux[1][2] = ux[1][2] + Nwx(1,a)*ylv(yl,2,a);
      ux[2][2] = ux[2][2] + Nwx(2,a)*ylv(yl,2,a);

      // Rows of Nwxx: xx, yy, zz, xy, yz, zx
      uxx[0][0][0] += Nwxx(0,a)*ylv(yl,0,a);
      uxx[1][0][1] += Nwxx(1,a)*ylv(yl,0,a);
      uxx[2][0][2] += Nwxx(2,a)*ylv(yl,0,a);
      uxx[1][0][0] += Nwxx(3,a)*ylv(yl,0,a);
      uxx[2][0][1] += Nwxx(4,a)*ylv(yl,0,a);
      uxx[0][0][2] += Nwxx(5,a)*ylv(yl,0,a);

      uxx[0][1][0] += Nwxx(0,a)*ylv(yl,1,a);
      uxx[1][1][1] += Nwxx(1,a)*ylv(yl,1,a);
      uxx[2][1][2] += Nwxx(2,a)*ylv(yl,1,a);
      uxx[1][1][0] += Nwxx(3,a)*ylv(yl,1,a);
      uxx[2][1][1] += Nwxx(4,a)*ylv(yl,1,a);
      uxx[0][1][2] += Nwxx(5,a)*ylv(yl,1,a);

      uxx[0][2][0] += Nwxx(0,a)*ylv(yl,2,a);
      uxx[1][2][1] += Nwxx(1,a)*ylv(yl,2,a);
      uxx[2][2][2] += Nwxx(2,a)*ylv(yl,2,a);
      uxx[1][2][0] += Nwxx(3,a)*ylv(yl,2,a);
      uxx[2][2][1] += Nwxx(4,a)*ylv(yl,2,a);
      uxx[0][2][2] += Nwxx(5,a)*ylv(yl,2,a);
    }

    double divU = ux[0][0] + ux[1][1] + ux[2][2];

    // The other half of the symmetric second derivatives
    uxx[0][0][1] = uxx[1][0][0];
    uxx[1][0][2] = uxx[2][0][1];
    uxx[2][0][0] = uxx[0][0][2];

    uxx[0][1][1] = uxx[1][1][0];
    uxx[1][1][2] = uxx[2][1][1];
    uxx[2][1][0] = uxx[0][1][2];

    uxx[0][2][1] = uxx[1][2][0];
    uxx[1][2][2] = uxx[2][2][1];
    uxx[2][2][0] = uxx[0][2][2];

    // Laplacian of the velocity
    double d2u2[3] = {};
    d2u2[0] = uxx[0][0][0] + uxx[1][0][1] + uxx[2][0][2];
    d2u2[1] = uxx[0][1][0] + uxx[1][1][1] + uxx[2][1][2];
    d2u2[2] = uxx[0][2][0] + uxx[1][2][1] + uxx[2][2][2];

    // Pressure gradient
    double px[3] = {};

    for (int a = 0; a < N; a++) {
      px[0] = px[0] + Nqx(0,a)*ylv(yl,3,a);
      px[1] = px[1] + Nqx(1,a)*ylv(yl,3,a);
      px[2] = px[2] + Nqx(2,a)*ylv(yl,3,a);
    }

    // Strain rate tensor 2*e_ij := (u_i,j + u_j,i)
    double es[3][3] = {};
    es[0][0] = ux[0][0] + ux[0][0];
    es[1][1] = ux[1][1] + ux[1][1];
    es[2][2] = ux[2][2] + ux[2][2];
    es[1][0] = ux[1][0] + ux[0][1];
    es[2][1] = ux[2][1] + ux[1][2];
    es[0][2] = ux[0][2] + ux[2][0];
    es[0][1] = es[1][0];
    es[1][2] = es[2][1];
    es[2][0] = es[0][2];

    // Strain rate tensor times the gradient of each shape function
    double esNx[3][N];

    for (int a = 0; a < N; a++) {
      esNx[0][a] = es[0][0]*Nwx(0,a) + es[1][0]*Nwx(1,a) + es[2][0]*Nwx(2,a);
      esNx[1][a] = es[0][1]*Nwx(0,a) + es[1][1]*Nwx(1,a) + es[2][1]*Nwx(2,a);
      esNx[2][a] = es[0][2]*Nwx(0,a) + es[1][2]*Nwx(1,a) + es[2][2]*Nwx(2,a);
    }

    // Gradient of the strain rate tensor
    double es_x[3][3][3] = {};

    for (int k = 0; k < 3; k++) {
       es_x[0][0][k] = uxx[0][0][k] + uxx[0][0][k];
       es_x[1][1][k] = uxx[1][1][k] + uxx[1][1][k];
       es_x[2][2][k] = uxx[2][2][k] + uxx[2][2][k];
       es_x[1][0][k] = uxx[1][0][k] + uxx[0][1][k];
       es_x[2][1][k] = uxx[2][1][k] + uxx[1][2][k];
       es_x[0][2][k] = uxx[0][2][k] + uxx[2][0][k];

       es_x[0][1][k] = es_x[1][0][k];
       es_x[1][2][k] = es_x[2][1][k];
       es_x[2][0][k] = es_x[0][2][k];
    }

    // gam * d(gam)/dx_i, from gam^2 = (es:es)/2. It becomes d(mu)/dx_i below.
    double mu_x[3];

    mu_x[0] = (es_x[0][0][0]*es[0][0] + es_x[1][1][0]*es[1][1]
            +  es_x[2][2][0]*es[2][2])*0.5
            +  es_x[1][0][0]*es[1][0] + es_x[2][1][0]*es[2][1]
            +  es_x[0][2][0]*es[0][2];

    mu_x[1] = (es_x[0][0][1]*es[0][0] + es_x[1][1][1]*es[1][1]
            +  es_x[2][2][1]*es[2][2])*0.5
            +  es_x[1][0][1]*es[1][0] + es_x[2][1][1]*es[2][1]
            +  es_x[0][2][1]*es[0][2];

    mu_x[2] = (es_x[0][0][2]*es[0][0] + es_x[1][1][2]*es[1][1]
            +  es_x[2][2][2]*es[2][2])*0.5
            +  es_x[1][0][2]*es[1][0] + es_x[2][1][2]*es[2][1]
            +  es_x[0][2][2]*es[0][2];

    // Shear-rate := (2*e_ij*e_ij)^.5
    double gam = es[0][0]*es[0][0] + es[1][0]*es[1][0] + es[2][0]*es[2][0]
               + es[0][1]*es[0][1] + es[1][1]*es[1][1] + es[2][1]*es[2][1]
               + es[0][2]*es[0][2] + es[1][2]*es[1][2] + es[2][2]*es[2][2];
    gam = Kokkos::sqrt(0.5*gam);

    // Compute viscosity based on shear-rate and chosen viscosity model
    // The returned mu_g := (d\mu / d\gamma)
    double mu, mu_s, mu_g;
    fluid_viscosity(prm, gam, mu, mu_s, mu_g);

    // From here on, mu_g = (dmu/dgam) / gam and mu_x = grad(mu).
    if (is_zero(gam)) {
       mu_g = 0.0;
    } else {
       mu_g = mu_g / gam;
    }

    for (int i = 0; i < 3; i++) {
      mu_x[i] = mu_g * mu_x[i];
    }

    // Fine-scale velocity and its derivative, as in momentum()
    double up[3] = {};
    double updu[3][3][N];
    double tauM = 0.0;

    {
      // Stabilization parameters
      double kT = 4.0 * Kokkos::pow(ctM/dt,2.0);
      kT = kT + Kokkos::pow(brinkman_inverse_permeability*mu/rho, 2.0);
      kT = kT + Kokkos::pow(urisFactorTotal, 2.0);

      double kU = u[0]*u[0]*Kxi(0,0) + u[1]*u[0]*Kxi(1,0) + u[2]*u[0]*Kxi(2,0)
                + u[0]*u[1]*Kxi(0,1) + u[1]*u[1]*Kxi(1,1) + u[2]*u[1]*Kxi(2,1)
                + u[0]*u[2]*Kxi(0,2) + u[1]*u[2]*Kxi(1,2) + u[2]*u[2]*Kxi(2,2);

      double kS = Kxi(0,0)*Kxi(0,0) + Kxi(1,0)*Kxi(1,0) + Kxi(2,0)*Kxi(2,0)
                + Kxi(0,1)*Kxi(0,1) + Kxi(1,1)*Kxi(1,1) + Kxi(2,1)*Kxi(2,1)
                + Kxi(0,2)*Kxi(0,2) + Kxi(1,2)*Kxi(1,2) + Kxi(2,2)*Kxi(2,2);

      kS = ctC * kS * Kokkos::pow(mu/rho,2.0);
      tauM = 1.0 / (rho * Kokkos::sqrt( kT + kU + kS ));

      // Residual of the momentum equation at the Gauss point:
      // rV = acceleration, body force and convection, rS = viscous part
      double rV[3];
      rV[0] = ud[0] + u[0]*ux[0][0] + u[1]*ux[1][0] + u[2]*ux[2][0];
      rV[1] = ud[1] + u[0]*ux[0][1] + u[1]*ux[1][1] + u[2]*ux[2][1];
      rV[2] = ud[2] + u[0]*ux[0][2] + u[1]*ux[1][2] + u[2]*ux[2][2];

      double rS[3];
      rS[0] = mu_x[0]*es[0][0] + mu_x[1]*es[1][0] + mu_x[2]*es[2][0] + mu*d2u2[0];
      rS[1] = mu_x[0]*es[0][1] + mu_x[1]*es[1][1] + mu_x[2]*es[2][1] + mu*d2u2[1];
      rS[2] = mu_x[0]*es[0][2] + mu_x[1]*es[1][2] + mu_x[2]*es[2][2] + mu*d2u2[2];

      // Fine-scale velocity
      up[0] = -tauM*(rho*rV[0] + px[0] - rS[0] + mu*brinkman_inverse_permeability*u[0]
                     + urisFactorTotal*u[0] - urisValveVelTermTotal[0]);
      up[1] = -tauM*(rho*rV[1] + px[1] - rS[1] + mu*brinkman_inverse_permeability*u[1]
                     + urisFactorTotal*u[1] - urisValveVelTermTotal[1]);
      up[2] = -tauM*(rho*rV[2] + px[2] - rS[2] + mu*brinkman_inverse_permeability*u[2]
                     + urisFactorTotal*u[2] - urisValveVelTermTotal[2]);

      // Quantities used for stiffness matrix
      for (int a = 0; a < N; a++) {
        double uNx = u[0]*Nwx(0,a) + u[1]*Nwx(1,a) + u[2]*Nwx(2,a);

        T1 = -rho*uNx + mu*(Nwxx(0,a) + Nwxx(1,a) + Nwxx(2,a))
             + mu_x[0]*Nwx(0,a) + mu_x[1]*Nwx(1,a) + mu_x[2]*Nwx(2,a)
             - mu*brinkman_inverse_permeability*Nw[a]
             - urisFactorTotal*Nw[a];

        updu[0][0][a] = mu_x[0]*Nwx(0,a) + d2u2[0]*mu_g*esNx[0][a] + T1;
        updu[1][0][a] = mu_x[1]*Nwx(0,a) + d2u2[1]*mu_g*esNx[0][a];
        updu[2][0][a] = mu_x[2]*Nwx(0,a) + d2u2[2]*mu_g*esNx[0][a];

        updu[0][1][a] = mu_x[0]*Nwx(1,a) + d2u2[0]*mu_g*esNx[1][a];
        updu[1][1][a] = mu_x[1]*Nwx(1,a) + d2u2[1]*mu_g*esNx[1][a] + T1;
        updu[2][1][a] = mu_x[2]*Nwx(1,a) + d2u2[2]*mu_g*esNx[1][a];

        updu[0][2][a] = mu_x[0]*Nwx(2,a) + d2u2[0]*mu_g*esNx[2][a];
        updu[1][2][a] = mu_x[1]*Nwx(2,a) + d2u2[1]*mu_g*esNx[2][a];
        updu[2][2][a] = mu_x[2]*Nwx(2,a) + d2u2[2]*mu_g*esNx[2][a] + T1;
      }
    }

    // Local residual
    for (int a = 0; a < N; a++) {
      double upNx = up[0]*Nqx(0,a) + up[1]*Nqx(1,a) + up[2]*Nqx(2,a);
      R(lR,3,a) = R(lR,3,a) + w*(Nq[a]*divU - upNx);
    }

    // Tangent (stiffness) matrices
    for (int b = 0; b < N; b++) {
      T1 = rho*amd*Nw[b];

      for (int a = 0; a < N; a++) {
        // dRc_a/du_b1
        double T2 = Nqx(0,a)*(updu[0][0][b] - T1) + Nqx(1,a)*updu[0][1][b] + Nqx(2,a)*updu[0][2][b];
        K(lK,12,a,b) = K(lK,12,a,b) + wl*(Nq[a]*Nwx(0,b) - tauM*T2);

        // dRc_a/du_b2
        T2 = Nqx(0,a)*updu[1][0][b] + Nqx(1,a)*(updu[1][1][b] - T1) + Nqx(2,a)*updu[1][2][b];
        K(lK,13,a,b) = K(lK,13,a,b) + wl*(Nq[a]*Nwx(1,b) - tauM*T2);

        // dRc_a/du_b3
        T2 = Nqx(0,a)*updu[2][0][b] + Nqx(1,a)*updu[2][1][b] + Nqx(2,a)*(updu[2][2][b] - T1);
        K(lK,14,a,b) = K(lK,14,a,b) + wl*(Nq[a]*Nwx(2,b) - tauM*T2);
      }
    }

    for (int b = 0; b < N; b++) {
      for (int a = 0; a < N; a++) {
        // dRc_a/dp_b
        double NxNx = Nqx(0,a)*Nqx(0,b) + Nqx(1,a)*Nqx(1,b) + Nqx(2,a)*Nqx(2,b);
        K(lK,15,a,b) = K(lK,15,a,b) + wl*tauM*NxNx;
      }
    }
  }
};

} // namespace trilinos_kokkos

#endif // FLUID_ELEMENT_KERNEL_H
