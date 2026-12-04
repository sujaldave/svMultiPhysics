// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef TRILINOS_KOKKOS_PHYSICS_H
#define TRILINOS_KOKKOS_PHYSICS_H

// Entry points of the Kokkos element kernels, one per physics. Each returns
// false, with the reason in unsupported, if the mesh or the equation options
// are not covered by its kernel.

#ifdef WITH_TRILINOS

#include "ComMod.h"

#include <string>

struct SolutionStates;
struct Trilinos;

namespace trilinos_kokkos {

class Cache;

bool assemble_fluid(ComMod& com_mod, const mshType& lM, const SolutionStates& solutions, Trilinos& trilinos,
    Cache& cache, std::string& unsupported);

bool assemble_heatf(ComMod& com_mod, const mshType& lM, const SolutionStates& solutions, Trilinos& trilinos,
    Cache& cache, std::string& unsupported);

} // namespace trilinos_kokkos

#endif // WITH_TRILINOS

#endif // TRILINOS_KOKKOS_PHYSICS_H
