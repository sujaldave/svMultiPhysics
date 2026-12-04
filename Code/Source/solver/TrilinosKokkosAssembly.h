// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef TRILINOS_KOKKOS_ASSEMBLY_H
#define TRILINOS_KOKKOS_ASSEMBLY_H

// Volume assembly with Kokkos element kernels for the Trilinos backend.
//
// A physics' construct_* function calls LinearAlgebra::assemble_volume()
// first. With Trilinos assembly this lands in assemble_volume() below, which
// runs a Kokkos element kernel when one exists for the physics and the mesh
// and returns true. Otherwise it returns false and the host element loop runs.
//
// The environment variable SV_TRILINOS_ASSEMBLY selects the path:
//   auto   (default) Kokkos where supported, host loop elsewhere
//   host   always the host element loop
//   kokkos Kokkos, and an error where it is not supported
// SV_TRILINOS_ASSEMBLY_STATS=1 prints the time spent in each assembly.

#ifdef WITH_TRILINOS

#include "ComMod.h"
#include "consts.h"

#include <memory>

struct SolutionStates;
struct Trilinos;

namespace trilinos_kokkos {

/// @brief Device data kept between assemblies (one per equation).
class Cache;

/// @brief Assemble the volume terms of physics phys on mesh lM into the
/// Trilinos system of the current equation.
///
/// @return true if a Kokkos kernel assembled them, false if the caller must
/// run its host element loop.
bool assemble_volume(ComMod& com_mod, const mshType& lM, const SolutionStates& solutions,
    consts::EquationType phys, Trilinos& trilinos);

} // namespace trilinos_kokkos

#endif // WITH_TRILINOS

#endif // TRILINOS_KOKKOS_ASSEMBLY_H
