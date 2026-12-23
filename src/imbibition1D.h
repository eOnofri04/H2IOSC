#ifndef IMBIBITION1D_H
#define IMBIBITION1D_H

#include "utils.h"
#include "params.h"

/* Helpers shared by the 1D imbibition targets (currently used by water_1D_BkPB.c).
 *
 * They reproduce verbatim the blocks that are repeated in water_1D_{NN,NNo,BkP,vG,BC}.c,
 * so that those targets can adopt them without changing their results.
 */

// Auto-sets *dt (if *dt == 0) to CFL_REDUCTION_FACTOR * CFL_factor * dz^2 and *Nt = T / dt,
// checks dt / dz^2 < CFL_factor (warning otherwise) and returns the CFL number dt / dz^2.
// CFL_factor is the stability bound on dt / dz^2, e.g. n0 / (2 max B') for the explicit B-form.
double imb1D__timeStep( double *dt, unsigned long *Nt, double dz, double T, double CFL_factor );

// Initial condition on theta[0..n-1]:
//  - theta = n0 on the i0 source cells [0, i0);
//  - a Gaussian decay from n0 towards theta0 on the nSeed cells [i0, i0 + nSeed) (no seed if nSeed = 0);
//  - theta = theta0 up to n-2;
//  - theta[n-1] = AH (top node / cell, balanced with the environment).
void imb1D__initTheta( double *theta, int n, int i0, int nSeed, double dz, const es_CRG *esdata );

// Robin (second order, G. Bretti) or Dirichlet top boundary condition on the last entry theta[n-1],
// floored at AH; identical to the inline blocks of the 1D targets.
void imb1D__topBC( double *theta, int n, double dz, double K, bool isDirichlet, double AH );

#endif
