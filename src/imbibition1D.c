#include "imbibition1D.h"
#include "logger.h"

double imb1D__timeStep( double *dt, unsigned long *Nt, double dz, double T, double CFL_factor ){
    // auto-set dt = CFL_REDUCTION_FACTOR * CFL_factor * dz^2 if needed
    if (*dt == 0){
        *dt = CFL_REDUCTION_FACTOR * CFL_factor * dz * dz;
        lprintf("Autosetting dt to %lf [s]\n\n", *dt);
        *Nt = (unsigned long) (T / *dt);
        lprintf("Autosetting Nt to %lu\n\n", *Nt);
    }

    double CFL_number = *dt / dz / dz;

    if ( CFL_number < CFL_factor ){
        lprintf("CFL condition fulfilled -- dt/(dz^2) = %lf < %lf\n\n", CFL_number, CFL_factor );
    } else {
        fprintf(stderr, "WARNING: main CFL condition is not fullfilled -- dt/(dz^2) = %lf >= %lf\n", CFL_number, CFL_factor );
        lprintf("WARNING: main CFL condition is not fullfilled -- dt/(dz^2) = %lf >= %lf\n\n", CFL_number, CFL_factor );
    }
    return CFL_number;
}

void imb1D__initTheta( double *theta, int n, int i0, int nSeed, double dz, const es_CRG *esdata ){
    if (i0 + nSeed > n - 1){
        fprintf(stderr, "ERROR: imb1D__initTheta source (%d) and seed (%d) cells exceed the grid (%d)\n", i0, nSeed, n);
        exit( ERR_CODE_WRONG_SETUP );
    }
    // If the specimen is surrounded by the sponge, we assume it is filled of water
    for (int i = 0; i < i0; i++)  theta[i] = esdata->n0;
    // The "first adjacents" to the sponge are assumed to be partially filled in water
    if (nSeed > 0){
        double sigma = sqrt(-1/log(esdata->theta0/esdata->n0)) * (nSeed * dz);
        double x_min_mu_frac_sigma;
        for (int i = i0; i < i0 + nSeed; i++){
            x_min_mu_frac_sigma = (i - i0 + 1) * dz / sigma;
            theta[i] = esdata->n0 * exp(-0.5*x_min_mu_frac_sigma*x_min_mu_frac_sigma);
        }
    }
    // The remainder of the specimen is assumed to have constant residual humidity
    for (int i = i0 + nSeed; i < n-1; i++)  theta[i] = esdata->theta0;
    // The top node of the specimen is supposed balanced with the environmental humidity
    theta[n-1] = esdata->AH;
}

void imb1D__topBC( double *theta, int n, double dz, double K, bool isDirichlet, double AH ){
    theta[n-1] = isDirichlet ?
        AH :
        (4*theta[n-2] - theta[n-3] + 2 * dz * K * AH) / (3 + 2 * dz * K); // second order (G. Bretti)
#if TOP_LOWER_BOUND
    theta[n-1] = MAX(theta[n-1], AH);
#endif
}
