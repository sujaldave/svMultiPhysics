// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

//--------------------------------------------------------------------
//
// Interface to Trilinos linear solver library.
//
//--------------------------------------------------------------------

/*!
  \file    trilinos_linear_solver.cpp
  \brief   wrap Trilinos solver functions
*/

#include "trilinos_impl.h"
#include "TrilinosAssembly.h"
#include "TrilinosDeviceAdditions.h"
#include "TrilinosKokkosAssembly.h"
#include "TrilinosBipartitionNS.h"
#include "TrilinosPreconditionerFactory.h"
#include "TrilinosResistanceOperator.h"
#include "ComMod.h"

#include <fstream>
#include "Teuchos_CommHelpers.hpp"
#include "Teuchos_XMLParameterListHelpers.hpp"
#define NOOUTPUT

// The variables below describe the equation being assembled or solved. All
// equations share them, so trilinos_lhs_create() sets them on every call.

/// Nodal degrees of freedom
int dof;

/// Total number of nodes including the ghost nodes
int ghostAndLocalNodes;

/// Nodes owned by processor
int localNodes;

/// Converts local indices to global indices in unsorted ghost node order
std::vector<int> localToGlobalUnsorted;

int timecount = 0;

bool coupledBC;

// ----------------------------------------------------------------------------
/**
 * Define the matrix vector multiplication operation to do at each iteration of
 * an iterative linear solver. This function is called by the AztecOO
 * (K + l1*r1' + l2*r2' + ...) *x = K*x + l1*(r1'*x) + l2*(r2'*x),
 * where [l1, l2, ...] = bdryPressureLoadVec_list
 * and   [r1, r2, ...] = bdryFlowrateDerivativeVec_list
 *
 * For coupled Neumann boundary terms (l1*r1', l2*r2'), we use efficient and vectorized
 * operation rather than explicitly forming the rank 1 outer product matrix and 
 * adding it to the global stiffness matrix K.
 *
 * \param x vector to be applied on the operator
 * \param y result of sprase matrix vector multiplication
 */
void TrilinosMatVec::apply(const Tpetra_MultiVector& x, Tpetra_MultiVector& y,
           Teuchos::ETransp mode, Scalar_d alpha, Scalar_d beta) const
{
  // Store initial matrix vector product result in y (y = K*x if alpha = 1.0, beta = 0.0) 
  trilinos_->K->apply(x, y, mode, alpha, beta); //Y = beta*Y + alpha*K*X 

  // Now add on the coupled Neumann boundary contribution y += l1*(r1'*x) + l2*(r2'*x) + ...
  if (coupledBC)
  {
    for (size_t i = 0; i < trilinos_->bdryPressureLoadVec_list.size(); ++i)
    {
      Teuchos::Array<Scalar_d> dots(1);

      auto bdryFlowrateDerivativeVec = trilinos_->bdryFlowrateDerivativeVec_list[i];
      x.dot(*bdryFlowrateDerivativeVec, dots());

      auto bdryPressureLoadVec = trilinos_->bdryPressureLoadVec_list[i];
      y.update(dots[0], *bdryPressureLoadVec, 1.0);
    }
  }
}

// ----------------------------------------------------------------------------
/**
 * make the graph global and optimize storage on it
 * this function creates the LHS structure topology and RHS vector based on the
 * block map
 * \param numGlobalNodes total/global number of nodes each node can have dof
 *                       for the spatial dim
 * \param numLocalNodes  number of nodes owned by this proc in block coordiantes
 * \param numGhostAndLocalNodes number of nodes owned and shared by this
 *                              processor includes ghost nodes
 * \param nnz            number of nonzeros in LHS matrix of calling proc
 * \param ltgSorted      integer pointer of size numLocalNodes returns global
 *                       node number of local node a to give blockrow
 * \param ltgUnsorted    unsorted/not-reordered version
 * \param rowPtr         CSR row ptr of size numLocalNodes + 1 to block rows
 * \param colInd         CSR column indices ptr (size nnz points) to block rows
 * \param Dof            size of each block element to give dim of each block
 * 
 * \param numCoupledNeumannBC number of coupled Neumann BCs

 */

void trilinos_lhs_create(const Teuchos::RCP<Trilinos> &trilinos_, const int numGlobalNodes, const int numLocalNodes,
        const int numGhostAndLocalNodes, const int nnz, const Vector<int>& ltgSorted,
        const Vector<int>& ltgUnsorted, const Vector<int>& rowPtr, const Vector<int>& colInd,
        const int Dof, const int cpp_index, const int proc_id, const int numCoupledNeumannBC)
{
  #ifdef debug_trilinos_lhs_create
  std::string msg_prefix;
  msg_prefix = std::string("[trilinos_lhs_create:") + std::to_string(proc_id) + "] ";
  std::cout << msg_prefix << std::endl;
  std::cout << msg_prefix << "========== trilinos_lhs_create ==========" << std::endl;
  std::cout << msg_prefix << "Dof: " << Dof << std::endl;
  std::cout << msg_prefix << "cpp_index: " << cpp_index << std::endl;
  #endif

  if (cpp_index != 1) {
    throw std::runtime_error("[trilinos_lhs_create] Only 0-based (C++) indices are supported.");
  }

  dof = Dof; //constant size dof blocks
  ghostAndLocalNodes = numGhostAndLocalNodes;
  localNodes = numLocalNodes;
  localToGlobalUnsorted.assign(ltgUnsorted.data(), ltgUnsorted.data() + numGhostAndLocalNodes);

  if (trilinos_->comm == Teuchos::null) {
    trilinos_->comm = Tpetra::getDefaultComm();
  }
  if (!trilinos_->topology) {
    trilinos_->topology = std::make_shared<trilinos_assembly::Topology>();
    trilinos_->assembler = std::make_shared<trilinos_assembly::Assembler>();
  }

  // Maps, graphs and communication plans are built only when the matrix
  // layout changes (first call or remeshing), not every Newton iteration.
  const bool rebuilt = trilinos_->topology->ensure(trilinos_->comm, numLocalNodes, numGhostAndLocalNodes,
      nnz, ltgSorted, ltgUnsorted, rowPtr, colInd, Dof);

  #ifdef debug_trilinos_lhs_create
  std::cout << msg_prefix << "topology rebuilt: " << rebuilt << std::endl;
  #endif

  if (rebuilt || trilinos_->F == Teuchos::null) {
    const auto& topology = *trilinos_->topology;
    trilinos_->Map = topology.map();
    trilinos_->ghostMap = topology.ghost_map();
    trilinos_->K_graph = topology.owned_graph();
    trilinos_->Importer = topology.importer();

    trilinos_->F = Teuchos::rcp(new Tpetra_MultiVector(trilinos_->Map, 1));
    trilinos_->ghostF = Teuchos::rcp(new Tpetra_MultiVector(trilinos_->ghostMap, 1));
    trilinos_->X = Teuchos::rcp(new Tpetra_Vector(trilinos_->Map));
    trilinos_->ghostX = Teuchos::rcp(new Tpetra_Vector(trilinos_->ghostMap));
    trilinos_->bdryPressureLoadVec_list.clear();
    trilinos_->bdryFlowrateDerivativeVec_list.clear();
  }

  // The two boundary vectors of each coupled Neumann boundary condition
  if (static_cast<int>(trilinos_->bdryPressureLoadVec_list.size()) != numCoupledNeumannBC) {
    trilinos_->bdryPressureLoadVec_list.clear();
    trilinos_->bdryFlowrateDerivativeVec_list.clear();
    for (int i = 0; i < numCoupledNeumannBC; ++i) {
      trilinos_->bdryPressureLoadVec_list.push_back(Teuchos::rcp(new Tpetra_MultiVector(trilinos_->Map, 1)));
      trilinos_->bdryFlowrateDerivativeVec_list.push_back(Teuchos::rcp(new Tpetra_MultiVector(trilinos_->Map, 1)));
    }
  }
  for (auto& vec : trilinos_->bdryPressureLoadVec_list) {
    vec->putScalar(0.0);
  }
  for (auto& vec : trilinos_->bdryFlowrateDerivativeVec_list) {
    vec->putScalar(0.0);
  }
  trilinos_->F->putScalar(0.0);
  trilinos_->X->putScalar(0.0);

  // Zero the matrix values and the overlap right-hand side for this assembly.
  trilinos_->assembler->begin(*trilinos_->topology, *trilinos_->ghostF);

} // trilinos_lhs_create_

// ----------------------------------------------------------------------------
/**
 * This function assembles the dense element block stiffness matrix and element
 * block force vector into the global block stiffness K and global block force
 * vector F.
 * Happens on a single element and will be called repeatedly as we loop over
 * all the elements.
 *
 * \param numNodesPerElement number of nodes (d) for element e
 * \param eqN                converts local element node number to local proc
 *                           equation number-size is numNodesPerElement
 * \param lK                 element local stiffness of size
 *                           (dof*dof, numNodesPerElement, numNodesPerElement)
 * \param lR                 element local force vector of size
 *                           (dof, numNodesPerElement)
 */
void trilinos_doassem_(const Teuchos::RCP<Trilinos> &trilinos_, int &numNodesPerElement, const int *eqN, const double *lK, double *lR)
{
  #ifdef debug_trilinos_doassem
  std::cout << "[trilinos_doassem_] ========== trilinos_doassem_ ===========" << std::endl;
  std::cout << "[trilinos_doassem_] dof: " << dof << std::endl;
  std::cout << "[trilinos_doassem_] numNodesPerElement: " << numNodesPerElement << std::endl;
  #endif

  // Adds into the overlap matrix and right-hand side fetched by
  // trilinos_lhs_create(); rows of ghost nodes are summed with their owning
  // process in trilinos_solve_().
  trilinos_->assembler->add_element(numNodesPerElement, eqN, lK, lR);
} // trilinos_doassem_

// ----------------------------------------------------------------------------
/**
 * Tthis function creates the LHS structure topology and RHS vector based on
 * the block map using the global stiffness matrix and global force vector
 * assuming the assembly part has been done in svFSI
 *
 * \param Val         nonzero values of assembled global stiffness
 * \param RHS         global force vector
 * \param x           solution vector
 * \param dirW        gives information about the Dirichlet BC
 * \param resNorm     norm of solution
 * \param initNorm    initial norm of RHS
 * \param numIters    linear solver number of iterations
 * \param solverTime  time in linear solver
 * \param dB          log ratio for output
 * \param converged   neither or not converged in the max number of iterations
 * \param lsType      defines type of linear solver to use
 * \param relTol      default relative tolerance or as set in input file
 * \param maxIters    default max number of iterations for gmres per restart
 * \param kspace      specific for gmres dim of the stored Krylov space vectors
 * \param precondType defines type of preconditioner to use
 */

void trilinos_global_solve_(const Teuchos::RCP<Trilinos> &trilinos_, const double *Val, const double *RHS, double *x,
        const double *dirW, double &resNorm, double &initNorm, int &numIters,
        double &solverTime, double &dB, bool &converged, int &lsType,
        double &relTol, int &maxIters, int &kspace, int &precondType)
{
  // Val holds this process's contributions only, so shared rows are summed
  // over processes in trilinos_solve_(). RHS is already communicated and
  // replaces the right-hand side.
  trilinos_->assembler->add_nodal_csr(Val, RHS);

  // Call solver code which assembles K and F for shared processors
  bool flagFassem = false;

  trilinos_solve_(trilinos_, x, dirW, resNorm, initNorm, numIters,
          solverTime, dB, converged, lsType,
          relTol, maxIters, kspace, precondType, flagFassem);

} // trilinos_global_solve_

// ----------------------------------------------------------------------------
/**
 * This function uses the established data structure to solve the block linear
 * system and passes the solution vector back to fortran with the ghost nodes
 * filled in
 *
 * \param x           solution vector
 * \param dirW        gives information about Dirichlet BC
 * \param resNorm     norm of the final residual
 * \param initNorm    norm of initial resiual x_init = 0 ||b||
 * \param numIters    number of iterations in the linear solver
 * \param solverTime  time in the linear solver
 * \param dB          log ratio for output
 * \param converged   can pass in solver and preconditioner type too
 * \param lsType      defines type of linear solver to use
 * \param relTol      default relative tolerance or as set in input file
 * \param maxIters    default max number of iterations for gmres per restart
 * \param kspace      specific for gmres dim of the stored Krylov space vectors
 * \param precondType defines type of preconditioner to use
 * \param isFassem    determines if F is already assembled at ghost nodes
 */
void trilinos_solve_(const Teuchos::RCP<Trilinos> &trilinos_, double *x, const double *dirW, double &resNorm,
        double &initNorm, int &numIters, double &solverTime, double &dB,
        bool &converged, int &lsType, double &relTol, int &maxIters,
        int &kspace, int &precondType, bool &isFassem)
{
  #define n_debug_trilinos_solve
  #ifdef debug_trilinos_solve
  std::cout << "[trilinos_solve] ========== trilinos_solve ==========" << std::endl;
  std::cout << "[trilinos_solve] resNorm: " << resNorm << std::endl;
  std::cout << "[trilinos_solve] initNorm: " << initNorm << std::endl;
  std::cout << "[trilinos_solve] lsType: " << lsType << std::endl;
  std::cout << "[trilinos_solve] precondType: " << precondType << std::endl;
  std::cout << "[trilinos_solve] isFassem: " << isFassem << std::endl;
  #endif
  bool flagFassem = isFassem;

  // Already filled from graph so does not need to call fillcomplete
  // routine will sum in contributions from elements on shared nodes amongst
  // processors
  //
  trilinos_->K = trilinos_->assembler->finish();

  const auto& exporter = *trilinos_->topology->exporter();
  if (flagFassem) {
    trilinos_->F->doExport(*trilinos_->ghostF, exporter, Tpetra::ADD);
  } else { // RHS when using fsils assembly is already assembled and communicated
           // correctly among processors. REPLACE allows to create the correct
           // RHS vector of owned nodes only (no ghosts nodes)
    trilinos_->F->doExport(*trilinos_->ghostF, exporter, Tpetra::REPLACE);
  }

  // Construct Jacobi scaling vector which uses dirW to take the Dirichlet BC
  // into account
  //
  Teuchos::RCP<Tpetra_Vector> diagonal = Teuchos::rcp(new Tpetra_Vector(trilinos_->Map));
  constructJacobiScaling(trilinos_, dirW, *diagonal);

  // Compute norm of preconditioned multivector F
  Teuchos::Array<double> norms(1);
  trilinos_->F->norm2(norms());
  initNorm = norms[0];

  Teuchos::RCP<TrilinosMatVec> K_bdry = Teuchos::rcp(new TrilinosMatVec(trilinos_));

  // Define Belos linear problem if v is 0 does standard matvec product with K
  /*
    K_bdry -> Tpetra operator to include resistance boundary terms in LHS
    X -> Tpetra vector for the solution
    F -> Tpetra vector for the RHS
  */
  auto BelosProblem = Teuchos::rcp(new Belos_LinearProblem(K_bdry, trilinos_->X, trilinos_->F));

  setPreconditioner(trilinos_, precondType, BelosProblem);

  bool set = BelosProblem->setProblem();
  if (!set) {
    std::cerr << "ERROR: Belos LinearProblem setup failed!" << std::endl;
    exit(1);
  }
  
  Teuchos::ParameterList belosParams;
  int verbosity = Belos::Errors 
                + Belos::Warnings   
                + Belos::TimingDetails   
                + Belos::StatusTestDetails  
                + Belos::IterationDetails;         

  int maxRestarts = int(maxIters / kspace)+1;

  belosParams.set("Verbosity", verbosity);
  belosParams.set("Output Frequency", 1);
  belosParams.set("Output Style", 1);  
  belosParams.set("Convergence Tolerance", relTol);
  belosParams.set("Maximum Iterations", maxIters); 
  belosParams.set("Maximum Restarts", maxRestarts);
  
  std::string solverType;

  #ifdef NOOUTPUT
    belosParams.set("Verbosity", Belos::Errors);
  #endif

  // Solver is GMRES by default
  if (lsType == TRILINOS_GMRES_SOLVER) {
    solverType = "Block GMRES";
    belosParams.set("Num Blocks", kspace); 
    belosParams.set("Orthogonalization", "DGKS"); // DGKS orthogonalization is the most general
                                                  // and is recommended for most problems
  }
  else if (lsType == TRILINOS_BICGSTAB_SOLVER) {
    solverType = "BiCGStab";
  }
  else if (lsType == TRILINOS_CG_SOLVER) {
    solverType = "Pseudoblock CG";
  }
  else {
    throw std::runtime_error("Unknown solver type requested");
  }
  
  //checkStatus to calculate residual norm
  Belos_SolverFactory factory;
  auto solverManager = factory.create(solverType, Teuchos::rcpFromRef(belosParams));
  solverManager->setProblem(BelosProblem);

  // Run the solver (solve() handles restarts internally)
  converged = false;

  Teuchos::Time timer("Belos Solve Timer");
  timer.start();

  Belos::ReturnType result = solverManager->solve();
  
  timer.stop();

  solverTime = timer.totalElapsedTime();

  if (result == Belos::Converged) {
    converged = true;
  }

  // Get number of iterations performed
  numIters = solverManager->getNumIters();

  // Get relative residual norm from the convergence test
  // Compute residual r = b - A*x manually since Belos does not provide it directly
  auto r = Teuchos::rcp(new Tpetra_MultiVector(trilinos_->F->getMap(), trilinos_->F->getNumVectors()));
  K_bdry->apply(*trilinos_->X, *r);
  r->update(1.0, *trilinos_->F, -1.0); // r = b - A*x

  // Compute residual norm
  Teuchos::Array<double> normR(1);
  r->norm2(normR());
  resNorm = normR[0];

  // Compute relative residual norm using precomputed initNorm
  double relRes = resNorm / initNorm;

  // Convert to decibel scale
  dB = 10.0 * log10(relRes);

  //Right scaling so need to multiply x by diagonal
  trilinos_->X->elementWiseMultiply(1.0, *trilinos_->X, *diagonal, 0.0);

  //Fill ghost X with x communicating ghost nodes amongst processors
  trilinos_->ghostX->doImport(*trilinos_->X, *trilinos_->Importer, Tpetra::INSERT);

  auto localView = trilinos_->ghostX->getLocalViewHost(Tpetra::Access::ReadOnly);
  size_t localLength = trilinos_->ghostX->getLocalLength();
  if (localLength == 0) {
    std::cout << "ERROR: Extracting copy of solution vector!" << std::endl;
    exit(1);
  }
  for (size_t i = 0; i < localLength; ++i) {
    x[i] = localView(i, 0);
  }

  // Zero out residual and solution vectors, lhs and, if used,
  // any preconditioner objects
  trilinos_->ghostF->putScalar(0.0);
  trilinos_->F->putScalar(0.0);
  if (coupledBC) {
    for (auto bdryPressureLoadVec : trilinos_->bdryPressureLoadVec_list)
      bdryPressureLoadVec->putScalar(0.0);
    for (auto bdryFlowrateDerivativeVec : trilinos_->bdryFlowrateDerivativeVec_list)
      bdryFlowrateDerivativeVec->putScalar(0.0);

  }
  trilinos_->X->putScalar(0.0);

  if (trilinos_->MueluPrec != Teuchos::null) trilinos_->MueluPrec = Teuchos::null;
  if (trilinos_->ifpackPrec != Teuchos::null) trilinos_->ifpackPrec = Teuchos::null;
  trilinos_->resistancePrec = Teuchos::null;

  trilinos_->K = Teuchos::null;

} // trilinos_solve_

// ----------------------------------------------------------------------------
void setPreconditioner(const Teuchos::RCP<Trilinos> &trilinos_, int precondType, 
  Teuchos::RCP<Belos_LinearProblem>& BelosProblem)
{
  if (precondType == TRILINOS_DIAGONAL_PRECONDITIONER ||
      precondType == NO_PRECONDITIONER) {
    BelosProblem->setLeftPrec(Teuchos::null);
    return;
  }

  // Resistance preconditioner: the Sherman-Morrison inverse of the coupled
  // outlet terms (see TrilinosResistanceOperator.h), on the full system.
  if (precondType == TRILINOS_RESISTANCE_PRECONDITIONER) {
    auto resistancePrec = Teuchos::rcp(new TrilinosResistanceOperator(trilinos_->K->getDomainMap(),
        trilinos_->bdryPressureLoadVec_list, trilinos_->bdryFlowrateDerivativeVec_list,
        trilinos_->resistanceFaces));
    resistancePrec->compute();
    trilinos_->resistanceFaces = resistancePrec->resistance_faces();
    trilinos_->resistancePrec = resistancePrec;
    BelosProblem->setLeftPrec(trilinos_->resistancePrec);
    return;
  }

  // Create Ifpack2 preconditioner
  Ifpack2::Factory factory;
  Teuchos::ParameterList precParams;    // Parameter list setup

  if (precondType == TRILINOS_BLOCK_JACOBI_PRECONDITIONER) {
    checkDiagonalIsZero(trilinos_);
    trilinos_->ifpackPrec = factory.create<Tpetra_CrsMatrix>("RELAXATION", trilinos_->K);
    precParams.set("relaxation: type", "Jacobi");
    precParams.set("relaxation: sweeps", 1);

  } else if (precondType == TRILINOS_ILU_PRECONDITIONER) {
    checkDiagonalIsZero(trilinos_);
    trilinos_->ifpackPrec = factory.create<Tpetra_CrsMatrix>("SCHWARZ", trilinos_->K);
    precParams.set("schwarz: inner preconditioner name", "ILUT");
    precParams.set("schwarz: combine mode", "Add");
    precParams.set("schwarz: overlap level", 1);
    precParams.set("fact: level-of-fill", 0); // Classic ILU(0)
     precParams.set("fact: relax value", 0.0);

  } else if (precondType == TRILINOS_ILUT_PRECONDITIONER) {
    checkDiagonalIsZero(trilinos_);
    trilinos_->ifpackPrec = factory.create<Tpetra_CrsMatrix>("SCHWARZ", trilinos_->K);
    precParams.set("schwarz: overlap level", 1);
    precParams.set("schwarz: inner preconditioner name", "ILUT");
    precParams.set("schwarz: combine mode", "Add");
    precParams.set("fact: ilut level-of-fill", 2.0);
    precParams.set("fact: drop tolerance", 1e-2);
    precParams.set("fact: relax value", 0.0);

  } else if (precondType == TRILINOS_RILUK0_PRECONDITIONER) {
    checkDiagonalIsZero(trilinos_);
    trilinos_->ifpackPrec = factory.create<Tpetra_CrsMatrix>("SCHWARZ", trilinos_->K);
    precParams.set("schwarz: inner preconditioner name", "RILUK"); 
    precParams.set("fact: level-of-fill", 0);
    precParams.set("fact: drop tolerance", 0.0);                   
    precParams.set("fact: relax value", 0.0);

  } else if (precondType == TRILINOS_RILUK1_PRECONDITIONER) {
    checkDiagonalIsZero(trilinos_);
    trilinos_->ifpackPrec = factory.create<Tpetra_CrsMatrix>("SCHWARZ", trilinos_->K);
    precParams.set("schwarz: inner preconditioner name", "RILUK"); 
    precParams.set("fact: level-of-fill", 1); 
    precParams.set("fact: drop tolerance", 1e-3);
    precParams.set("fact: relax value", 0.0);

  } else if (precondType == TRILINOS_ML_PRECONDITIONER) {
    checkDiagonalIsZero(trilinos_);
    setMueLuPreconditioner(trilinos_->MueluPrec, trilinos_->K);
    BelosProblem->setLeftPrec(trilinos_->MueluPrec);
    return;
  } else {
    throw std::runtime_error("[ERROR Trilinos] Unsupported preconditioner type.");
  }

  trilinos_->ifpackPrec->setParameters(precParams);
  trilinos_->ifpackPrec->initialize();
  trilinos_->ifpackPrec->compute();

  BelosProblem->setLeftPrec(trilinos_->ifpackPrec);

} // setPreconditioner

// ----------------------------------------------------------------------------
/*
 * Tune parameters for ML preconditioner using MueLu package
 * For a complete guide, refer to the MueLu documentation:
 * https://trilinos.github.io/pdfs/mueluguide.pdf
 */
void setMueLuPreconditioner(Teuchos::RCP<MueLu_Preconditioner> &MueLuPrec,
                            const Teuchos::RCP<Tpetra_CrsMatrix> &A)
{
  // MueLuPrec is now a Tpetra::Operator that can be plug into BelosProblem
  std::string optionsFile = "mueluOptions.xml";

  // The following built-in parameters proved to be generally good for big FSI problems
  Teuchos::ParameterList mueluParams;

  mueluParams.set("verbosity", "none");
  mueluParams.set("max levels", 6);   // number of multigrid levels
  mueluParams.set("cycle type", "V"); // V-cycle is standard
  mueluParams.set("fuse prolongation and update", true);

  // Problem type
  mueluParams.set("problem: type", "unknown"); // FSI is generally nonsymmetric
  mueluParams.set("number of equations", dof); // dof for this equation

  // Aggregation
  mueluParams.set("aggregation: type", "uncoupled");
  mueluParams.set("aggregation: min agg size", 2);
  mueluParams.set("aggregation: max agg size", 8);
  mueluParams.set("aggregation: ordering", "natural");
  // MueLu's Kokkos (GPU) path rejects the old "classical" drop scheme
  // combined with the new strength-of-connection measure, so CUDA builds
  // leave both at their defaults (as the NS bi-partition solver's MueLu does).
#if !defined(KOKKOS_ENABLE_CUDA)
  mueluParams.set("aggregation: drop scheme", "classical");
  mueluParams.set("aggregation: strength-of-connection: measure", "smoothed aggregation");
#endif
  mueluParams.set("aggregation: number of random vectors", 5);
  mueluParams.set("aggregation: number of times to pre or post smooth", 3);

  // Smoothed Aggregation-specific parameters
  mueluParams.set("sa: damping factor", 1.0);
  mueluParams.set("sa: use filtered matrix", false);

  // Smoother
  mueluParams.set("smoother: type", "RELAXATION");
  mueluParams.set("smoother: pre or post", "both");
  mueluParams.set("smoother: overlap", 0);

  Teuchos::ParameterList &smootherParams = mueluParams.sublist("smoother: params");
  smootherParams.set("relaxation: type", "Gauss-Seidel");
  smootherParams.set("relaxation: sweeps", 2);

  // Coarse solver
  mueluParams.set("coarse: type", "KLU"); // robust direct solver for FSI
  mueluParams.set("coarse: max size", 2000);

  // Create the MueLu preconditioner from the matrix and a parameter list, as a Tpetra::Operator.
  //
  // Reading the options file and building the hierarchy are kept apart. Only a file that
  // cannot be read or parsed falls back to the built-in parameters, and all ranks decide
  // that together. A failure while building the hierarchy (for example, a GPU running out
  // of memory in SpGEMM on one rank) aborts the run: that rank leaves MueLu's collective
  // setup while the others wait in it, so a per-rank fallback deadlocks, and it would also
  // silently swap the preconditioner.
  const auto comm = A->getComm();
  const int rank = comm->getRank();

  // Same parameters as MueLu::CreateTpetraPreconditioner(A, file), which parses the file
  // into a ParameterList (on rank 0, then broadcast) and calls the ParameterList overload.
  // Here every rank parses it, so a parse error on one rank cannot leave the others
  // waiting in a broadcast.
  Teuchos::ParameterList fileParams;
  const int exists = std::ifstream(optionsFile.c_str()).good() ? 1 : 0;
  int fileOk = 0;
  std::string fileError = "file not found or not readable";
  if (exists)
  {
    try
    {
      Teuchos::updateParametersFromXmlFile(optionsFile, Teuchos::Ptr<Teuchos::ParameterList>(&fileParams));
      fileOk = 1;
    }
    catch (std::exception &e)
    {
      fileError = e.what();
    }
  }
  int allFileOk = 0, anyExists = 0;
  Teuchos::reduceAll<int, int>(*comm, Teuchos::REDUCE_MIN, fileOk, Teuchos::outArg(allFileOk));
  Teuchos::reduceAll<int, int>(*comm, Teuchos::REDUCE_MAX, exists, Teuchos::outArg(anyExists));
  // No file anywhere is the normal built-in case and stays silent. A file that exists but
  // cannot be used on every rank is reported once per run (this runs at every solve), by
  // rank 0, with rank 0's reason (rank 0 may have read it fine if another rank could not).
  static bool warned = false;
  if (anyExists && !allFileOk && !warned)
  {
    warned = true;
    if (rank == 0)
    {
      std::cerr << "[MueLu Warning]: cannot use '" << optionsFile << "': "
                << (fileOk ? "not readable on every rank" : fileError)
                << "\n  Using the built-in MueLu parameters on all ranks.\n";
    }
  }
  Teuchos::ParameterList &params = allFileOk ? fileParams : mueluParams;  // MueLu takes it non-const

  try
  {
    MueLuPrec = MueLu::CreateTpetraPreconditioner(
        Teuchos::rcp_static_cast<Tpetra_Operator>(A), params);
  }
  catch (std::exception &e)
  {
    std::cerr << "[MueLu Error] (rank " << rank << "): setup failed with the "
              << (allFileOk ? "'" + optionsFile + "'" : std::string("built-in")) << " parameters: "
              << e.what() << "\n  Aborting all ranks (the other ranks cannot leave MueLu's setup).\n"
              << std::flush;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

// ----------------------------------------------------------------------------
/**
 * This routine is to be used with preconditioners such as BlockJacobi/ILU/ILUT
 * which require 1s on the diagonal
 */
void checkDiagonalIsZero(const Teuchos::RCP<Trilinos> &trilinos_)
{
  Teuchos::RCP<const Tpetra_Map> rowMap = trilinos_->K->getRowMap();
  Tpetra_Vector diagonal(rowMap);
  trilinos_->K->getLocalDiagCopy(diagonal);
  bool isZeroDiag = false;
  // The host view must be released before the matrix reads the vector on the
  // device (a CUDA build refuses to use both at once).
  {
    auto diagData = diagonal.getLocalViewHost(Tpetra::Access::ReadWrite);
    for (size_t i = 0; i < diagData.extent(0); ++i)
    {
      if (diagData(i, 0) == 0.0)
      {
        diagData(i, 0) = 1.0;
        isZeroDiag = true;
      }
    }
  }
  Tpetra::replaceDiagonalCrsMatrix(*trilinos_->K, diagonal);

} // void checkDiagonalIsZero()

// ----------------------------------------------------------------------------
/**
 * In FSI, the nodes of the solid have no pressure equation: their pressure
 * rows are empty. Put 1 on the diagonal of these rows, so that the pressure
 * block has no zero row and the Schur complement preconditioners can use its
 * diagonal. Their right-hand side is 0, and so is their solution. A zero
 * diagonal in a row with other entries (Taylor-Hood elements) is not changed.
 *
 * This runs on the device. Reading the matrix on the host would copy all of
 * it from the device and back.
 *
 * \param K        matrix with its shared rows already summed
 * \param diagonal diagonal of K; set to 1 on the same rows
 */
void set_unit_diagonal_on_empty_pressure_rows(Tpetra_CrsMatrix& K, Tpetra_Vector& diagonal)
{
  if (dof < 2) return;

  using execution_space = typename Node::execution_space;
  const auto matrix = K.getLocalMatrixDevice();
  const auto row_map = K.getRowMap()->getLocalMap();
  const auto column_map = K.getColMap()->getLocalMap();
  const auto values = diagonal.getLocalViewDevice(Tpetra::Access::ReadWrite);
  const int num_dof = dof;

  Kokkos::parallel_for("svmp_empty_pressure_rows",
      Kokkos::RangePolicy<execution_space>(0, values.extent(0) / num_dof),
      KOKKOS_LAMBDA(const int node) {
        const LO lid = node * num_dof + num_dof - 1;
        if (values(lid, 0) != 0.0) return;
        const LO diagonal_column = column_map.getLocalElement(row_map.getGlobalElement(lid));
        const auto row = matrix.row(lid);
        int diagonal_entry = -1;
        for (int k = 0; k < row.length; ++k) {
          if (row.value(k) != 0.0) return;
          if (row.colidx(k) == diagonal_column) diagonal_entry = k;
        }
        if (diagonal_entry >= 0) {
          row.value(diagonal_entry) = 1.0;
          values(lid, 0) = 1.0;
        }
      });
}

// ----------------------------------------------------------------------------
/**
 * Replace each diagonal entry d of K by 1/sqrt(|d|), and a zero entry by 1.
 */
void invert_square_root_of_diagonal(Tpetra_Vector& diagonal)
{
  using execution_space = typename Node::execution_space;
  const auto values = diagonal.getLocalViewDevice(Tpetra::Access::ReadWrite);
  Kokkos::parallel_for("svmp_jacobi_scaling", Kokkos::RangePolicy<execution_space>(0, values.extent(0)),
      KOKKOS_LAMBDA(const int lid) {
        const double d = values(lid, 0);
        values(lid, 0) = d == 0.0 ? 1.0 : 1.0 / Kokkos::sqrt(Kokkos::fabs(d));
      });
}

// ----------------------------------------------------------------------------
/**
 * To be called within solve-output diagonal from here
 *
 * \param dirW    pass in array with Dirichlet boundary face nodes marked
 * \paramdiagonal diagonal scaling vector need to output to multiply solution by
 */
void constructJacobiScaling(const Teuchos::RCP<Trilinos> &trilinos_, const double *dirW, Tpetra_Vector& diagonal)
{
  // Set Dirichlet weights. The owned map lists the owned nodes in linear
  // solver order with dof rows each, so the local row of (i, j) is i*dof + j.
  {
    using HostWeights = Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const auto weights = diagonal.getLocalViewDevice(Tpetra::Access::OverwriteAll);
    if (weights.extent(0) != static_cast<size_t>(localNodes) * dof) {
      throw std::runtime_error("[constructJacobiScaling] Unexpected size of the owned map.");
    }
    Kokkos::deep_copy(Kokkos::subview(weights, Kokkos::ALL(), 0), HostWeights(dirW, weights.extent(0)));
  }

  // Extract and modify diagonal of K
  Tpetra_Vector Kdiag(trilinos_->K->getRowMap());
  trilinos_->K->getLocalDiagCopy(Kdiag);
  set_unit_diagonal_on_empty_pressure_rows(*trilinos_->K, Kdiag);
  invert_square_root_of_diagonal(Kdiag);

  // diagonal = diagonal * Kdiag (element-wise)
  diagonal.elementWiseMultiply(1.0, diagonal, Kdiag, 0.0);

  // Apply scaling to K and F
  trilinos_->K->leftScale(diagonal);
  trilinos_->F->elementWiseMultiply(1.0, diagonal, *trilinos_->F, 0.0);
  trilinos_->K->rightScale(diagonal);

  // Scale boundary vectors if coupledBC is set. The vectors of the faces that
  // are not coupled are 0.
  if (coupledBC) {
    const auto& faces = trilinos_->resistanceFaces;
    for (std::size_t k = 0; k < trilinos_->bdryPressureLoadVec_list.size(); ++k) {
      if (k < faces.size() && faces[k].resistance == 0.0) {
        continue;
      }
      auto& pressure_load = *trilinos_->bdryPressureLoadVec_list[k];
      auto& flowrate_derivative = *trilinos_->bdryFlowrateDerivativeVec_list[k];
      pressure_load.elementWiseMultiply(1.0, diagonal, pressure_load, 0.0);
      flowrate_derivative.elementWiseMultiply(1.0, diagonal, flowrate_derivative, 0.0);
    }
  }
} // void constructJacobiScaling()

// ----------------------------------------------------------------------------
void trilinos_bc_create_(const Teuchos::RCP<Trilinos> &trilinos_, const HostAdditions &entries,
    const std::vector<std::size_t> &offsets, bool isCoupledBC)
{
  // store as global to determine which matvec multiply to use in solver
  coupledBC = isCoupledBC;

  if (!isCoupledBC) {
    return;
  }

  const DeviceAdditions device_entries(entries);
  auto add_entries = [&](Tpetra_MultiVector& vector, std::size_t begin, std::size_t end) {
    if (begin != end) {
      const auto values = vector.getLocalViewDevice(Tpetra::Access::ReadWrite);
      device_entries.add_to("svmp_outlet_vector", Kokkos::subview(values, Kokkos::ALL(), 0), begin, end);
    }
  };

  for (std::size_t k = 0; 2 * k + 2 < offsets.size(); ++k) {
    add_entries(*trilinos_->bdryPressureLoadVec_list[k], offsets[2 * k], offsets[2 * k + 1]);
    add_entries(*trilinos_->bdryFlowrateDerivativeVec_list[k], offsets[2 * k + 1], offsets[2 * k + 2]);
  }
}

// ----------------------------------------------------------------------------
/**
 * for debugging purposes here are routines to print the matrix and RHS vector
 */
void printMatrixToFile(const Teuchos::RCP<Trilinos> &trilinos_)
{
  std::ofstream Kfile("K.txt");
  Kfile << std::scientific;
  Kfile.precision(17);

  Teuchos::RCP<const Tpetra_CrsMatrix> K = trilinos_->K;
  Teuchos::RCP<const Tpetra_Map> rowMap = K->getRowMap();

  for (int i = 0; i < ghostAndLocalNodes; ++i)
  {
    int nodeGlobalID = localToGlobalUnsorted[i];

    // Loop over each DoF in the block row
    for (int d = 0; d < dof; ++d)
    {
      int rowGID = nodeGlobalID * dof + d;

      // Get number of entries in the row
      size_t maxEntries = K->getNumEntriesInGlobalRow(rowGID);
      Tpetra_CrsMatrix::nonconst_global_inds_host_view_type indices("indices", maxEntries);
      Tpetra_CrsMatrix::nonconst_values_host_view_type values("values", maxEntries);

      size_t numEntries = 0;

      // Now get the actual data
      K->getGlobalRowCopy(rowGID, indices, values, numEntries);

      for (size_t j = 0; j < numEntries; ++j)
      {
        int colGID = indices(j);
        double val = values(j);
        Kfile << "Row " << rowGID << " Col " << colGID << " Val " << val << std::endl;
      }
    }
  }

  Kfile.close();
}

void printRHSToFile(const Teuchos::RCP<Trilinos> &trilinos_)
{
  std::ofstream Ffile("F.txt");
  Ffile.precision(17);

  // Get the local length of the Tpetra::MultiVector (assumes single vector)
  Teuchos::RCP<const Tpetra_MultiVector> F = trilinos_->F;
  std::size_t localLength = F->getLocalLength();

  // Create a view of the local data
  Teuchos::ArrayRCP<const double> F_local = F->getData(0); // 0 = first vector in MultiVector

  // Print each value to file
  for (std::size_t i = 0; i < localLength; ++i)
    Ffile << F_local[i] << std::endl;

  Ffile.close();
}

// ----------------------------------------------------------------------------
/**
 */
void printSolutionToFile(const Teuchos::RCP<Trilinos> &trilinos_)
{
  std::ofstream Xfile("X.txt");
  Xfile.precision(17);

  // Get the local length of the Tpetra::MultiVector (assumes single vector)
  Teuchos::RCP<const Tpetra_MultiVector> X = trilinos_->X;
  std::size_t localLength = X->getLocalLength();

  // Create a view of the local data
  Teuchos::ArrayRCP<const double> X_local = X->getData(0); // 0 = first vector in MultiVector

  // Print each value to file
  for (std::size_t i = 0; i < localLength; ++i)
    Xfile << X_local[i] << std::endl;

  Xfile.close();
}

/////////////////////////////////////////////////////////////////
//                  T r i l i n o s I m p l                    //
/////////////////////////////////////////////////////////////////

//--------------
// TrilinosImpl 
//--------------
// The TrilinosImpl private class hides Trilinos data structures
// and functions.
//
class TrilinosLinearAlgebra::TrilinosImpl {
  public:
    TrilinosImpl():trilinos_(Teuchos::rcp(new Trilinos())) {}
    void alloc(ComMod& com_mod, eqType& lEq);
    void assemble(ComMod& com_mod, const int num_elem_nodes, const Vector<int>& eqN,
        const Array3<double>& lK, const Array<double>& lR);
    bool assemble_volume(ComMod& com_mod, const mshType& lM, const SolutionStates& solutions,
        consts::EquationType phys);
    void initialize(ComMod& com_mod);
    void solve(ComMod& com_mod, eqType& lEq, const Vector<int>& incL, const Vector<double>& res);
    void solve_assembled(ComMod& com_mod, eqType& lEq, const Vector<int>& incL, const Vector<double>& res);
    void init_dir_and_coup_neu(ComMod& com_mod, const Vector<int>& incL, const Vector<double>& res);
    void set_preconditioner(consts::PreconditionerType preconditioner);
    void finalize();

    consts::PreconditionerType preconditioner_;

    /// @brief Local to global mapping
    Vector<int> ltg_;

    /// @brief Factor for Dirichlet BCs
    Array<double> W_;

    /// @brief Residual
    Array<double> R_;
  
  private:
    Teuchos::RCP<Trilinos> trilinos_;

    /// @brief Copy the solution R_ to com_mod.R, in local node order.
    void copy_solution(ComMod& com_mod) const;

    /// @brief Solve with the NS bi-partition solver (LS type="NS").
    /// fsils_assembled: the system was assembled by FSILS (Val and R).
    void solve_bipartition(ComMod& com_mod, eqType& lEq, bool fsils_assembled);

    // State of the NS bi-partition solver kept across Newton iterations and
    // time steps: the momentum and pressure AMG hierarchies and the
    // velocity/pressure block maps, graphs and communication plans.
    Teuchos::RCP<trilinos_bipartition::preconditioners::MueLuReuseCache> momentum_muelu_cache_;
    Teuchos::RCP<trilinos_bipartition::preconditioners::MueLuReuseCache> pressure_muelu_cache_;
    Teuchos::RCP<trilinos_bipartition::TrilinosNSBlockTopologyCache> block_topology_cache_;

    /// @brief Whether this equation counts in kokkos_users_.
    bool kokkos_user_ = false;
    /// @brief Number of equations that use Kokkos.
    static inline int kokkos_users_ = 0;
};

/// @brief Allocate Trilinos arrays.
void TrilinosLinearAlgebra::TrilinosImpl::alloc(ComMod& com_mod, eqType& lEq) 
{
  int dof = com_mod.dof;
  int tnNo = com_mod.tnNo;
  int gtnNo = com_mod.gtnNo;
  auto& lhs = com_mod.lhs;
  #ifdef n_debug_alloc
  std::cout << "[TrilinosImpl.alloc] dof: " << dof << std::endl;
  std::cout << "[TrilinosImpl.alloc] tnNo: " << tnNo << std::endl;
  std::cout << "[TrilinosImpl.alloc] gtnNo: " << gtnNo << std::endl;
  std::cout << "[TrilinosImpl.alloc] ltg_.size(): " << ltg_.size() << std::endl;
  #endif

  if (W_.size() != 0) {
    W_.clear();
    R_.clear();
  }

  W_.resize(dof,tnNo); 
  R_.resize(dof,tnNo);

  int cpp_index = 1;
  int task_id = com_mod.cm.idcm();

  trilinos_lhs_create(trilinos_, gtnNo, lhs.mynNo, tnNo, lhs.nnz, ltg_, com_mod.ltg, com_mod.rowPtr, 
      com_mod.colPtr, dof, cpp_index, task_id, com_mod.lhs.nFaces);
}

/// @brief Assemble local element arrays.
void TrilinosLinearAlgebra::TrilinosImpl::assemble(ComMod& com_mod, const int num_elem_nodes, const Vector<int>& eqN,
        const Array3<double>& lK, const Array<double>& lR)
{
  trilinos_doassem_(trilinos_, const_cast<int&>(num_elem_nodes), eqN.data(), lK.data(), lR.data());
}

/// @brief Assemble volume terms with a Kokkos element kernel when one applies.
bool TrilinosLinearAlgebra::TrilinosImpl::assemble_volume(ComMod& com_mod, const mshType& lM,
    const SolutionStates& solutions, consts::EquationType phys)
{
  return trilinos_kokkos::assemble_volume(com_mod, lM, solutions, phys, *trilinos_);
}

/// @brief Set data for Dirichlet and coupled Neumann boundary conditions.
void TrilinosLinearAlgebra::TrilinosImpl::init_dir_and_coup_neu(ComMod& com_mod, const Vector<int>& incL, const Vector<double>& res)
{
  using namespace consts;
  using namespace fsi_linear_solver;

  int dof = com_mod.dof;
  int gtnNo = com_mod.gtnNo;
  int tnNo = com_mod.tnNo;
  auto& lhs = com_mod.lhs;

  if (lhs.nFaces != 0) {
    for (auto& face : lhs.face) {
      face.incFlag = true;
    }

    for (int faIn = 0; faIn < lhs.nFaces; faIn++) {
      if (incL(faIn) == 0)  {
        lhs.face[faIn].incFlag = false;
      }
    }

    for (int faIn = 0; faIn < lhs.nFaces; faIn++) {
      auto& face = lhs.face[faIn];
      face.coupledFlag = false;
      if (!face.incFlag) {
        continue;
      }

      bool flag = (face.bGrp == BcType::BC_TYPE_Neu);
      if (flag && res(faIn) != 0.0) {
        face.res = res(faIn);
        face.coupledFlag = true;
      }
    }
  }

  W_ = 1.0;

  for (int faIn = 0; faIn < lhs.nFaces; faIn++) {
    auto& face = lhs.face[faIn];
    if (!face.incFlag) {
      continue;
    }

    int faDof = std::min(face.dof,dof);

    if (face.bGrp == BcType::BC_TYPE_Dir) {
      for (int a = 0; a < face.nNo; a++) {
        int Ac = face.glob(a);
        for (int i = 0; i < faDof; i++) {
          W_(i,Ac) = W_(i,Ac) * face.free_component_mask(i,a);
        }
      }
    }
  }

  // The two vectors of each coupled Neumann face, scaled by sqrt(|res|). Only
  // the rows of the face nodes that this process owns are listed: they come
  // first in linear solver order, so node Ac has the local rows Ac*dof + i.
  HostAdditions entries;
  std::vector<std::size_t> offsets(1, 0);
  bool isCoupledBC = false;
  trilinos_->resistanceFaces.clear();

  auto add_node_values = [&](int Ac, const Array<double>& values, int column, int num_components, double scale) {
    if (Ac >= lhs.mynNo) {
      return;
    }
    for (int i = 0; i < num_components; i++) {
      entries.add(Ac*dof + i, scale * values(i,column));
    }
  };

  for (int faIn = 0; faIn < lhs.nFaces; faIn++) {
    const auto& face = lhs.face[faIn];

    Trilinos::ResistanceFaceData face_data;
    face_data.face_id = faIn;
    face_data.resistance = face.coupledFlag ? res(faIn) : 0.0;
    trilinos_->resistanceFaces.push_back(face_data);

    const int faDof = std::min(face.dof,dof);
    const double scale = face.coupledFlag ? sqrt(fabs(res(faIn))) : 0.0;

    if (face.coupledFlag) {
      isCoupledBC = true;
      for (int a = 0; a < face.nNo; a++) {
        add_node_values(face.glob(a), face.unit_pressure_load, a, faDof, scale);
      }
    }
    offsets.push_back(entries.size());

    // A node index may repeat in flowrate_derivative_node_indices: its
    // values add up.
    if (face.coupledFlag) {
      for (int a = 0; a < face.flowrate_derivative.ncols(); a++) {
        add_node_values(face.flowrate_derivative_node_indices(a), face.flowrate_derivative, a, faDof, scale);
      }
    }
    offsets.push_back(entries.size());
  }

  // Store them in bdryPressureLoadVec_list and bdryFlowrateDerivativeVec_list
  trilinos_bc_create_(trilinos_, entries, offsets, isCoupledBC);
}

/// @brief Initialze an array used for something.
void TrilinosLinearAlgebra::TrilinosImpl::initialize(ComMod& com_mod)
{
  #ifdef n_debug_initialize
  std::cout << "[TrilinosImpl] ---------- initialize ---------- " << std::endl;
  std::cout << "[TrilinosImpl.initialize] com_mod.tnNo: " << com_mod.tnNo << std::endl;
  #endif

  if (!kokkos_user_) {
    if (!Kokkos::is_initialized()) {
      Kokkos::initialize();
    }
    kokkos_user_ = true;
    ++kokkos_users_;
  }

  ltg_.resize(com_mod.tnNo);

  for (int a = 0; a < com_mod.tnNo; a++) {
    ltg_(com_mod.lhs.map(a)) = com_mod.ltg(a);
  }
}

/// @brief Release the Trilinos objects of this equation, and finalize Kokkos
/// once no equation uses it any more.
///
/// Each equation has its own TrilinosImpl and all of them are finalized, so
/// Kokkos must outlive every equation's Tpetra objects.
void TrilinosLinearAlgebra::TrilinosImpl::finalize()
{
  if (momentum_muelu_cache_ != Teuchos::null) {
    momentum_muelu_cache_->clear();
  }
  if (pressure_muelu_cache_ != Teuchos::null) {
    pressure_muelu_cache_->clear();
  }
  if (block_topology_cache_ != Teuchos::null) {
    block_topology_cache_->clear();
  }
  momentum_muelu_cache_ = Teuchos::null;
  pressure_muelu_cache_ = Teuchos::null;
  block_topology_cache_ = Teuchos::null;
  if (trilinos_->assembler) {
    trilinos_->assembler->clear();
  }
  if (trilinos_->topology) {
    trilinos_->topology->clear();
  }
  trilinos_ = Teuchos::rcp(new Trilinos());

  if (!kokkos_user_) {
    return;
  }
  kokkos_user_ = false;
  if (--kokkos_users_ == 0 && Kokkos::is_initialized()) {
    Kokkos::finalize();
  }
}

/// @brief Set the preconditioner.
void TrilinosLinearAlgebra::TrilinosImpl::set_preconditioner(consts::PreconditionerType prec_type)
{
  preconditioner_ = prec_type;
}

void TrilinosLinearAlgebra::TrilinosImpl::copy_solution(ComMod& com_mod) const
{
  const int num_dof = com_mod.R.nrows();
  Kokkos::parallel_for("svmp_copy_solution", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, com_mod.tnNo),
      [&](const int a) {
    const int node = com_mod.lhs.map(a);
    for (int i = 0; i < num_dof; i++) {
      com_mod.R(i,a) = R_(i,node);
    }
  });
}

/// @brief Solve a system of linear equations assembled by fsils.
void TrilinosLinearAlgebra::TrilinosImpl::solve(ComMod& com_mod, eqType& lEq, const Vector<int>& incL, 
    const Vector<double>& res)
{
  init_dir_and_coup_neu(com_mod, incL, res);

  auto& Val = com_mod.Val;
  auto& R = com_mod.R;
  int solver_type = static_cast<int>(lEq.ls.LS_type);
  int prec_type = static_cast<int>(preconditioner_);
  #define n_debug_solve
  #ifdef debug_solve
  std::cout << "[TrilinosImpl::solve] ---------- solve ---------- " << std::endl;
  auto prec_name = consts::preconditioner_type_to_name.at(preconditioner_); 
  std::cout << "[TrilinosImpl::solve] solver_type: " << solver_type << std::endl;
  std::cout << "[TrilinosImpl::solve] prec_type: " << prec_name << std::endl;
  std::cout << "[TrilinosImpl::solve] Val.size(): " << Val.size() << std::endl;
  std::cout << "[TrilinosImpl::solve] R_.size(): " << R_.size() << std::endl;
  std::cout << "[TrilinosImpl::solve] W_.size(): " << W_.size() << std::endl;
  std::cout << "[TrilinosImpl::solve] Call trilinos_global_solve_ " << std::endl;
  #endif

  if (consts::trilinos_preconditioners.count(preconditioner_) == 0) {
    auto prec_name = consts::preconditioner_type_to_name.at(preconditioner_); 
    throw std::runtime_error("[TrilinosLinearAlgebra::solve] ERROR: '" + prec_name + "' is not a valid Trilinos preconditioner.");
  }

  if (lEq.ls.LS_type == consts::SolverType::lSolver_NS) {
    solve_bipartition(com_mod, lEq, true);
    return;
  }

  trilinos_global_solve_(trilinos_, Val.data(), R.data(), R_.data(), W_.data(),
                         lEq.FSILS.RI.fNorm, lEq.FSILS.RI.iNorm,
                         lEq.FSILS.RI.itr, lEq.FSILS.RI.callD, lEq.FSILS.RI.dB,
                         lEq.FSILS.RI.success, solver_type, lEq.FSILS.RI.relTol,
                         lEq.FSILS.RI.mItr, lEq.FSILS.RI.sD, prec_type);

  copy_solution(com_mod);
}

/// @brief Solve with the Navier-Stokes bi-partition (RI) solver, the Trilinos
/// counterpart of the FSILS NS solver (see TrilinosBipartitionNS.h). It is
/// used whenever an equation has LS type="NS" and Trilinos linear algebra.
void TrilinosLinearAlgebra::TrilinosImpl::solve_bipartition(ComMod& com_mod, eqType& lEq, bool fsils_assembled)
{
  using namespace trilinos_bipartition;
  if (momentum_muelu_cache_ == Teuchos::null) {
    momentum_muelu_cache_ = Teuchos::rcp(new preconditioners::MueLuReuseCache());
    pressure_muelu_cache_ = Teuchos::rcp(new preconditioners::MueLuReuseCache());
    block_topology_cache_ = Teuchos::rcp(new TrilinosNSBlockTopologyCache());
  }

  TrilinosBipartitionNSSolver ns_solver(trilinos_, com_mod.nsd, com_mod.dof, com_mod.cTS,
      momentum_muelu_cache_, pressure_muelu_cache_, block_topology_cache_);
  if (fsils_assembled) {
    ns_solver.solve_fsils_assembled(lEq, com_mod.Val.data(), com_mod.R.data(), R_.data(), W_.data());
  } else {
    ns_solver.solve_assembled(lEq, R_.data(), W_.data());
  }

  copy_solution(com_mod);
}

/// @brief Solve a system of linear equations assembled by Trilinos.
void TrilinosLinearAlgebra::TrilinosImpl::solve_assembled(ComMod& com_mod, eqType& lEq, const Vector<int>& incL, const Vector<double>& res)
{
  lEq.FSILS.RI.success = false;
  int solver_type = static_cast<int>(lEq.ls.LS_type);
  int prec_type = static_cast<int>(preconditioner_);
  bool assembled = true;
  #define n_debug_solve_assembled
  #ifdef debug_solve_assembled
  auto prec_name = consts::preconditioner_type_to_name.at(preconditioner_); 
  std::cout << "[TrilinosImpl::solve_assembled] ---------- solve_assembled ---------- " << std::endl;
  std::cout << "[TrilinosImpl::solve_assembled] solver_type: " << solver_type << std::endl;
  std::cout << "[TrilinosImpl::solve_assembled] prec_type: " << prec_name << std::endl;
  std::cout << "[TrilinosImpl::solve_assembled] R_.size(): " << R_.size() << std::endl;
  std::cout << "[TrilinosImpl::solve_assembled] W_.size(): " << W_.size() << std::endl;
  std::cout << "[TrilinosImpl::solve_assembled] lEq.FSILS.RI.success: "
            << lEq.FSILS.RI.success << std::endl;
  #endif

  if (consts::trilinos_preconditioners.count(preconditioner_) == 0) {
    auto prec_name = consts::preconditioner_type_to_name.at(preconditioner_);
    throw std::runtime_error("[TrilinosLinearAlgebra::solve_assembled] ERROR: '" + prec_name + "' is not a valid Trilinos preconditioner.");
  }

  init_dir_and_coup_neu(com_mod, incL, res);

  if (lEq.ls.LS_type == consts::SolverType::lSolver_NS) {
    solve_bipartition(com_mod, lEq, false);
    return;
  }

  trilinos_solve_(trilinos_, R_.data(), W_.data(), lEq.FSILS.RI.fNorm,
                  lEq.FSILS.RI.iNorm, lEq.FSILS.RI.itr, lEq.FSILS.RI.callD,
                  lEq.FSILS.RI.dB, lEq.FSILS.RI.success, solver_type,
                  lEq.FSILS.RI.relTol, lEq.FSILS.RI.mItr, lEq.FSILS.RI.sD,
                  prec_type, assembled);

  copy_solution(com_mod);
}