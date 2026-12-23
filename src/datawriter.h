#ifndef DATAWRITER_H
#define DATAWRITER_H

#include "utils.h"

void initQFile( const char *fn );
void dumpQ( double t, double Q );

void initTheta1DFile( const char *fn, int Nz, double dz, double z0 );
void initTheta2DFile( const char *fn, int Nx, double dx, double x0, int Nz, double dz, double z0 );
void initTheta3DFile( const char *fn, int Nx, double dx, double x0, int Ny, double dy, double y0, int Nz, double dz, double z0 );
void dumpTheta1D( double t, double *theta, int Nz );
void dumpTheta2D( double t, double **theta, int Nx, int Nz );
void dumpTheta3D( double t, double ***theta, int Nx, int Ny, int Nz );

#endif