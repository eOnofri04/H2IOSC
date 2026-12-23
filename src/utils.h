#ifndef UTILS_H
#define UTILS_H

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include <stdbool.h>

#define MIN(A, B) ((A) < (B) ? (A) : (B))
#define MAX(A, B) ((A) > (B) ? (A) : (B))
#define DMOD(a, b) (a) - (int)((a)/(b)) * (b)

#define STRING_MAX 1024
#define STRING_MAX_DIR 2048
#define STRING_MAX_FN 3072

#define ROOT_DIR    "./"
#define ES_BASEDIR  "./data/experimentalSetup/"
#define MC_BASEDIR  "./data/modelConfiguration/"
#define OUT_BASEDIR "./output/"

#define DEF_LOG_FN "log.txt"
#define DEF_THETA_FN "theta.csv"
#define DEF_Q_FN "Q.csv"

#define ERR_CODE_FOPEN -2
#define ERR_CODE_ALLOC -3
#define ERR_CODE_UNEXP_BEHAVIOUR -4
#define ERR_CODE_MISSING_ARG -5
#define ERR_CODE_WRONG_SETUP -6
#define ERR_CODE_INVALID_ARGUMENT -7

#define NO_INT -424242
#define NO_DOUBLE -42.4242

// Top boundary: after the Robin update, keep theta_N >= theta_ext (1, production) or not (0, sensitivity tests).
// With a large theta_ext on a dry specimen, the bound feeds water through the top face.
#ifndef TOP_LOWER_BOUND
#define TOP_LOWER_BOUND 1
#endif

#ifndef CFL_REDUCTION_FACTOR
#define CFL_REDUCTION_FACTOR .5
#endif
// Number of dz through which the specimen is norm-filled with water after the sponge (initial Gaussian seed).
// It can be overridden at compile time, e.g. -DNDZ_INITIAL_DIFFUSION=0 (see the *_noseed.s targets in the Makefile);
// it is used by the targets only, so the objects in bin/ need not be recompiled.
#ifndef NDZ_INITIAL_DIFFUSION
#define NDZ_INITIAL_DIFFUSION 6
#endif

extern bool silent;
extern bool verbose;

double ***allocate3D(int Nx, int Ny, int Nz);
void free3D(double ***matrix, int Nx, int Ny);

bool strtobool(const char *str);

// 1D quadratures of v[0..n-1] with step h
double quad_trapz(const double *v, int n, double h);   // nodal (trapezoidal) rule
double quad_cells(const double *v, int n, double h);   // cell-centred (midpoint) rule

// Water initially present outside the i0 source cells, i.e. q(v) - q(v restricted to [0, i0)).
// It is subtracted from Q(t) so that Q measures the absorbed water only.
double initialWaterOffset(double (*q)(const double *, int, double), const double *v, int n, int i0, double h);

void completionBar(unsigned long i, unsigned long n);

#endif