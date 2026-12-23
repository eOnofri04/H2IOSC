#include "../src/utils.h"
#include "../src/inireader.h"
#include "../src/params.h"
#include "../src/argparse.h"
#include "../src/datawriter.h"
#include "../src/logger.h"
#include "../src/imbibition1D.h"
#include "../src/bkp.h"

/* water_1D_BkPB
 *
 * BkP model in conservative B-form, on the same cell-centred grid as water_1D_BkP:
 *
 *   theta_i += dt/dz^2 ( B(s_{i+1}) - 2 B(s_i) + B(s_{i-1}) ),   s = theta / n0,
 *
 * with B the primitive of B'_kP (see src/bkp.h). Since B(1) = B(b) > 0 = B(s) for s <= a, the flux
 * from a saturated source into a dry specimen is non-zero, so neither an initial seed nor a
 * modified diffusivity in the source cell is needed. The scheme is monotone, hence stable,
 * for dt / dz^2 <= n0 / (2 max B'), as for water_1D_NNo.
 *
 * Compile-time options:
 *  - NDZ_INITIAL_DIFFUSION (src/utils.h): width of the initial Gaussian seed, in cells (0 = no seed);
 *  - BKPB_TABULATED: if > 0, B is taken from a cubic-Hermite table of BKPB_TABULATED intervals built by
 *    quadrature of B' instead of the closed form (for verification).
 */

#ifndef BKPB_TABULATED
#define BKPB_TABULATED 0
#endif

#if BKPB_TABULATED > 0
#define EVAL_B bkp__Btab
#else
#define EVAL_B bkp__B
#endif

int main( int argc, char *argv[]){

    /********************************************* VARIABLES  DECLARATION *********************************************/

    int i0;     // Index of the first non-sponge cell
    int currTs; // Current save index

    double currTime;    // Current time of the simulation
    double nextSave;    // Upcoming save time of the simulation
    double CFL_number;  // The ratio dt/dz^2 to be used in CFL check and scheme solution
    double Qtot;        // Liquid accumulator
    double Qoffset;     // Initial water outside the source cells
    double Win  = 0;    // Mass-balance check: water entered through the source face, in units of theta*dz^2/dt
    double Wtop = 0;    // Mass-balance check: water passed from the last updated cell to the top cell, same units

    double *theta = NULL;   // Solution vector on the barycentric grid (of size Nz)
    double *B = NULL;       // B-function vector on the barycentric grid (of size Nz)

    es_CRG *esdata = NULL; // Structure for experimental setup
    mc_BkP *mcdata = NULL; // Structure for model configutration
    ab_BkP *abdata = NULL; // Structure for the absorption function B

    /************************************************ PARSE  ARGUMENTS ************************************************/

    args *theArgs = parseArgs( argc, argv );

    if ( verbose ) fprintf(stdout, "Initialization phase... ");
    initLogFile( theArgs->doLog, theArgs->logFn );

    logArgs( theArgs );

    /************************************************* LOAD INI FILES *************************************************/

    lprintf("Loading Experimental Setup... ");
    esdata = loadExperimentalSetup_CRG ( theArgs->esFn, 1 );
    lprintf("OK\n\n");

    lprintf("Loading Model Configuration... ");
    mcdata = loadModelConfiguration_BkP ( theArgs->mcFn, esdata->X, esdata->Y, esdata->Z, esdata->T, esdata->mul );
    lprintf("OK\n\n");

    logEs_CRG( esdata );
    logMc_BkP( mcdata );

    abdata = bkp__initB( mcdata, esdata->mul, BKPB_TABULATED );
    lprintf("B-form: B(b) = %.10e, seed cells = %d, tabulated B = %d\n\n", abdata->Bsat, NDZ_INITIAL_DIFFUSION, BKPB_TABULATED);

    /************************************************** EVALUATE CFL **************************************************/
    // Monotonicity of the explicit B-form: dt/dz^2 <= n0 / (2 max B')
    CFL_number = imb1D__timeStep( &mcdata->dt, &mcdata->Nt, mcdata->dz, esdata->T, 0.5 * esdata->n0 / mcdata->Bpmax );

    /********************************************** EVAL  DISCRETISATION **********************************************/
    // Cells [j dz, (j+1) dz] with j < i0 form the source; the tolerance makes h0 = 0.3, dz = 0.05 give 6 cells
    // (0.3/0.05 = 5.999999999999999 in double precision; 9 Dec 2026). Unchanged for h0 = one cell.
    i0 = MAX(1, (int) floor(esdata->Zs / mcdata->dz + 1e-9));

    /************************************************* INIT OUT FILES *************************************************/
    lprintf("Initialising theta output file... ");
    if (theArgs->doTheta)  initTheta1DFile( theArgs->thetaFn, mcdata->Nz, mcdata->dz, .5*mcdata->dz );
    else                   lprintf("Skipping.\n\n");

    lprintf("Initialising Q output file... ");
    initQFile( theArgs->QFn );

    /*********************************************** INIT SOLUTION VECT ***********************************************/
    lprintf("Initializing solution vectors... ");
    if ( verbose ) fprintf(stdout, "Initializing solution vectors... \n");

    theta = (double *) malloc((mcdata->Nz) * sizeof(double));
    B     = (double *) malloc((mcdata->Nz) * sizeof(double));
    if (theta == NULL || B == NULL){
        fprintf(stderr, "ERROR: main unable to allocate theta and B of size %d", mcdata->Nz);
        exit( ERR_CODE_ALLOC );
    }
    imb1D__initTheta( theta, mcdata->Nz, i0, NDZ_INITIAL_DIFFUSION, mcdata->dz, esdata );

    // Water initially present outside the source cells (seed, residual and top cell) is not absorbed water
    Qoffset = initialWaterOffset(quad_cells, theta, mcdata->Nz, i0, mcdata->dz) * esdata->rhol;
    lprintf("Initial water outside the source, subtracted from Q: %lf [g/cm^2]\n\n", Qoffset);
    Qtot = quad_cells(theta, mcdata->Nz, mcdata->dz) * esdata->rhol - Qoffset;
    dumpQ(0, Qtot);
    if (theArgs->doTheta)  dumpTheta1D(0, theta, mcdata->Nz);
    currTs = 0;
    nextSave = es__nextSave(esdata, &currTs, 0, 0);

    lprintf("OK\n\n");
    if ( verbose ) fprintf(stdout, "OK\n");
    lprintf("Mass balance [g/cm^2]: t, Q, water in through the source face, water out to the top cell\n");

    /*************************************************** MAIN CYCLE ***************************************************/
    if ( !silent )  fprintf(stdout, "\n");
    for (unsigned long t = 0; t <= mcdata->Nt+1; t++){

        if ( !silent && (t+1)%100==0 )  completionBar(t, mcdata->Nt);

        currTime = (t+1) * mcdata->dt;

        for (int i = i0-1; i < mcdata->Nz; i++)  B[i] = EVAL_B(theta[i] / esdata->n0, abdata);

        for (int i = i0; i < mcdata->Nz-1; i++)  theta[i] += CFL_number * (B[i+1] - 2*B[i] + B[i-1]);
        Win  += B[i0-1] - B[i0];
        Wtop += B[mcdata->Nz-2] - B[mcdata->Nz-1];

        // Enforce Boundary condition
        imb1D__topBC( theta, mcdata->Nz, mcdata->dz, mcdata->K, mcdata->isDirichlet, esdata->AH );

        if ( nextSave - currTime - mcdata->dt / 2 < 0 ){
            Qtot = quad_cells(theta, mcdata->Nz, mcdata->dz) * esdata->rhol - Qoffset;
            dumpQ(currTime, Qtot);
            if (theArgs->doTheta)  dumpTheta1D(currTime, theta, mcdata->Nz);
            lprintf("MB %.6f %.10e %.10e %.10e\n", currTime, Qtot,
                Win  * mcdata->dt / mcdata->dz * esdata->rhol, Wtop * mcdata->dt / mcdata->dz * esdata->rhol);

            nextSave = es__nextSave(esdata, &currTs, nextSave, currTime);
        }
    }
    if ( !silent )  completionBar(mcdata->Nt, mcdata->Nt);
    if ( !silent )  fprintf(stdout, "\n\n");

    /************************************************* CLEANUP  PHASE *************************************************/

    bkp__freeB(abdata);
    free(esdata);
    free(mcdata);
    free(theta);
    free(B);
    free(theArgs);

    return 0;
}
