
#ifndef PARAMS_H
#define PARAMS_H

#include "utils.h"


#define SKEY_MATERIAL "material"
#define XKEY_POROSITY "porosity"

#define SKEY_EXPERIMENT "experiment"
#define XKEY_TOTAL_TIME "total_time"
#define XKEY_RESIDUAL_HUMIDITY "residual_humidity"
#define XKEY_LIQUID_DENSITY "liquid_density"
#define XKEY_LIQUID_VISCOSITY "liquid_viscosity"
#define XKEY_TEMPERATURE "temperature"
#define XKEY_RELATIVE_HUMIDITY "relative_humidity"
#define XKEY_THETA_EXT "theta_ext"            // optional: external water content [g/cm^3], overrides SVD(T) * RH
#define XKEY_DATA_INTERVAL "data_interval"
#define XKEY_DATA_NTS "nTs"
#define XKEY_DATA_TS_PREFIX "Ts_"

#define SKEY_GEOMETRY "geometry"
#define XKEY_WIDTH  "width"
#define XKEY_DEPTH  "depth"
#define XKEY_HEIGHT "height"
#define XKEY_SPONGE_HEIGHT "sponge_height"

#define SKEY_IMBIBITION_MODEL "imbibition model"
#define XKEY_A "a"
#define XKEY_B "b"
#define XKEY_C "c"
#define XKEY_N "n"
#define XKEY_ALPHA "alpha"
#define XKEY_GAMMA "gamma"
#define XKEY_LAMBDA "lambda"
#define XKEY_IMBIBITION_FORMULATION "imbibition_formulation"

#define SKEY_DISCRETISATION "discretisation"
#define XKEY_DT "dt"
#define XKEY_DX "dx"
#define XKEY_DY "dy"
#define XKEY_DH "dz"
#define XKEY_NT "Nt"
#define XKEY_NX "Nx"
#define XKEY_NY "Ny"
#define XKEY_NH "Nz"

#define SKEY_BOUNDARY_CONDITION "boundary condition"
#define XKEY_K "K"
#define XKEY_KLOG "Klog"


typedef struct experimentalSetupCartesianRegularGrid {
    // MATERIAL
    double n0;      // porosity
    double rhol;    // liquid density
    double mul;     // liquid dynamic viscosity [g/(cm s)] or [10^-2 * cP]
    // GEOMETRY
    double X;       // specimen width  [cm] (if 2D or 3D)
    double Y;       // specimen depth  [cm] (if 3D)
    double Z;       // specimen height [cm]
    double Zs;      // sponge height over specimen [cm]
    // EXPERIMENT
    double T;       // duration [s]
    double Temp;    // temperature [°C]
    double RH;      // relative humidity [%]
    double AH;      // absolute humidity [g/cm^3]
    double theta0;  // initial imbibition [g/cm^3]
    double dT;      // data interval [s] (used if nTs <= 0 or not specified)
    int    nTs;     // number of data timestamp [s]
    double *Ts;     // data timestamp array [s]
    bool   useTs;   // wether to use individual timestamps or dT for data saving
} es_CRG;

es_CRG * loadExperimentalSetup_CRG ( const char *inifile, int dims );

// Next save time after currTime (advancing *currTs); INFINITY when no save is left.
// On the first call use prevSave = currTime = 0.
double es__nextSave ( const es_CRG *esData, int *currTs, double prevSave, double currTime );

typedef struct modelConfigurationNN {
    // DISCRETISATION DELTAS
    double dx;
    double dy;
    double dz;
    double dt;
    
    // DISCRETISATION SIZES
    int Nx;
    int Ny;
    int Nz;
    unsigned long Nt;

    // BOUNDARY CONDITIONS
    double K;
    double Klog;
    bool isDirichlet;

    // IMBIBITION MODEL
    double a;
    double b;
    double c;
    // IMBIBITION MODEL DERIVED PARAMETERS
    double B1;          // 2 / 3 * (b - a) * c
    double Bcnst;       // -2 / 3 * c / (a - b)^2
    double Bpcnst;      // -4 * c / (a - b)^2
    double Ba_3b;       // a - 3b
    double Bpmax;       // max value of NN, eval as c in (a+b)/2
} mc_NN;

mc_NN * loadModelConfiguration_NN ( const char *inifile, double X, double Y, double Z, double T );

typedef struct modelConfigurationBkP {
    // DISCRETISATION DELTAS
    double dx;
    double dy;
    double dz;
    double dt;
    
    // DISCRETISATION SIZES
    int Nx;
    int Ny;
    int Nz;
    unsigned long Nt;

    // BOUNDARY CONDITIONS
    double K;
    double Klog;
    bool isDirichlet;

    // IMBIBITION MODEL
    double a;
    double b;
    double c;
    double alpha;
    double gamma;

    // IMBIBITION MODEL DERIVED PARAMETERS
    double Bpcnst;      // c / mul / (b-a)^γ
    double Bpexp;       // γ - α - 1
    double Bpadd;       // 2a - αb
    double Bpxmax;      // x-coord of B' max
    double Bpmax;       // max value of BVP, eval numerically
    double Bpfact;      // reduction factor to be applied to scale all curves the same
} mc_BkP;

mc_BkP * loadModelConfiguration_BkP ( const char *inifile, double X, double Y, double Z, double T, double mu );

typedef struct modelConfigurationMvG {
    // DISCRETISATION DELTAS
    double dx;
    double dy;
    double dz;
    double dt;
    
    // DISCRETISATION SIZES
    int Nx;
    int Ny;
    int Nz;
    unsigned long Nt;

    // BOUNDARY CONDITIONS
    double K;
    double Klog;
    bool isDirichlet;

    // IMBIBITION MODEL PARAMETERS
    double a;
    double b;
    double n;
    double alpha;
    // IMBIBITION MODEL DERIVED PARAMETERS
    double m;           // 1 - 1/n
    double b_a;         // b-a
    double m_inv;       // 1/m
    double Bpcnst;      // 1/(α m n μ (b - a))
    double bstar;       // transition value from MvG to quadric: a*.95 + b*.05 (i.e. 95° perc of [a, b])
    // Descend in [bstar, b] as $$ Bpmax - adesc ( x - bstar )^4 $$
    double Bpmax;       // MvG in bstar, i.e. maximum value
    double adesc;       // quadric coefficient s.t. eval to Bpmax in bstar and to 0 in b
} mc_MvG;

mc_MvG * loadModelConfiguration_MvG ( const char *inifile, double X, double Y, double Z, double T, double mu );

typedef struct modelConfigurationBC {
    // DISCRETISATION DELTAS
    double dx;
    double dy;
    double dz;
    double dt;
    
    // DISCRETISATION SIZES
    int Nx;
    int Ny;
    int Nz;
    unsigned long Nt;
    
    // BOUNDARY CONDITIONS
    double K;
    double Klog;
    bool isDirichlet;
    
    // IMBIBITION MODEL PARAMETERS
    double a;
    double b;
    double c;
    double lambda;
    bool useBurdine;
    bool useMualem;

    // IMBIBITION MODEL DERIVED PARAMETERS
    double b_a;         // b-a
    double Bpcnst;      // c/(μ λ (b - a))
    double Bpexp;       // 1/λ + 2
    double Bpmax;       // max value of BC, eval as Bpcnst in b
} mc_BC;

mc_BC * loadModelConfiguration_BC ( const char *inifile, double X, double Y, double Z, double T, double mu );

#endif