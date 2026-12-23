
#include "../src/utils.h"
#include "../src/inireader.h"
#include "../src/params.h"
#include "../src/argparse.h"
#include "../src/datawriter.h"
#include "../src/logger.h"

/* evalB
 *
 * Evaluates and returns the function B according the NN scheme, that is
 * 
 *  § x < a         0
 * 
 *                    2   (a-x)^2
 *  § a < x < b     - - c ------- (a-3b+2x)
 *                    3   (a-b)^2
 * 
 *  § x > b         2/3 (b-a) c
 */
double evalB( double x, mc_NN *mcdata ){
    if (x < mcdata->a)  return 0;
    if (x > mcdata->b)  return mcdata->B1;
    return  mcdata->Bcnst * (mcdata->a-x) * (mcdata->a-x) * (mcdata->Ba_3b + 2*x);
}

#ifndef SOURCE_INCLUSIVE
#define SOURCE_INCLUSIVE 0   // 1: source nodes z_j <= h0; 0: legacy z_j < h0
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

    double *theta = NULL;   // Solution vector on the nodal grid (of size Nz+1)
    double *B = NULL;       // B-function vector on the nodal grid (of size Nz+1)

    es_CRG *esdata = NULL; // Structure for experimental setup
    mc_NN  *mcdata = NULL; // Structure for model configutration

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
    mcdata = loadModelConfiguration_NN ( theArgs->mcFn, esdata->X, esdata->Y, esdata->Z, esdata->T );
	lprintf("OK\n\n");

	logEs_CRG( esdata );
	logMc_NN( mcdata );

    /************************************************** EVALUATE CFL **************************************************/
    {
        double CFL_factor = 0.5 * esdata->n0 / mcdata->Bpmax;
        
        // auto-set dt = 1/2 * n0/c * dz^2 if needed
        if (mcdata->dt == 0){
            mcdata->dt = CFL_REDUCTION_FACTOR * CFL_factor * mcdata->dz * mcdata->dz;
            lprintf("Autosetting dt to %lf [s]\n\n", mcdata->dt);
            mcdata->Nt = (int) (esdata->T / mcdata->dt);
            lprintf("Autosetting Nt to %d\n\n", mcdata->Nt);
        }
        
        CFL_number = mcdata->dt / mcdata->dz / mcdata->dz;
        
        // Check CFL
        if ( CFL_number < CFL_factor ){
            lprintf("CFL condition fulfilled -- dt/(dz^2) = %lf < %lf n0/(2*c)\n\n", CFL_number, CFL_factor );
        } else {
            fprintf(stderr, "WARNING: main CFL condition is not fullfilled -- dt/(dz^2) = %lf >= %lf n0/(2*c)\n",\
                CFL_number, CFL_factor\
            );
            lprintf("WARNING: main CFL condition is not fullfilled -- dt/(dz^2) = %lf >= %lf n0/(2*c)\n\n",\
                CFL_number, CFL_factor\
            );
        }
    }

    /********************************************** EVAL  DISCRETISATION **********************************************/
#if SOURCE_INCLUSIVE
    // Vertex grid z_j = j dz: saturate every node with z_j <= h0, as in the continuous condition
    // theta = n0 on (0, h0]; at least the bottom node. Note: at t = 0 the trapezoidal Q counts n0 over [0, h0 + dz/2] (half of the first unknown cell; manuscript Section 2.4, 6 Dec 2026).
    i0 = (int) floor(esdata->Zs / mcdata->dz + 1e-9) + 1;
#else
    // Legacy rule (published and 27 Nov production runs): nodes z_j < h0, i.e. the immersed region
    // is represented by (i0 - 1/2) dz; first-order error in Q.
    i0 = MAX(1, (int) (esdata->Zs / mcdata->dz));
#endif

    /************************************************* INIT OUT FILES *************************************************/
    lprintf("Initialising theta output file... ");
    if (theArgs->doTheta)  initTheta1DFile( theArgs->thetaFn, mcdata->Nz+1, mcdata->dz, 0 );
    else                   lprintf("Skipping.\n\n");

    lprintf("Initialising Q output file... ");
    initQFile( theArgs->QFn );

    /*********************************************** INIT SOLUTION VECT ***********************************************/
    lprintf("Initializing solution vectors... ");
    if ( verbose ) fprintf(stdout, "Initializing solution vectors... \n");
    
    theta = (double *) malloc((mcdata->Nz + 1) * sizeof(double));
    if (theta == NULL){
        fprintf(stderr, "ERROR: main unable to allocate theta of size %d", mcdata->Nz + 1);
        exit( ERR_CODE_ALLOC );
    }

    // If the specimen is surrounded by the sponge, we assume it is filled of water
    for (int i = 0; i < i0; i++)  theta[i] = esdata->n0; // * mcdata->b;
    // The "first adjacents" to the sponge are assumed to be partially filled in water
    {
        double sigma = sqrt(-1/log(esdata->theta0/esdata->n0)) * (NDZ_INITIAL_DIFFUSION * mcdata->dz);
        double x_min_mu_frac_sigma;
        for (int i = i0; i < i0 + NDZ_INITIAL_DIFFUSION; i++){
            x_min_mu_frac_sigma = (i - i0 + 1) * mcdata->dz / sigma;
            theta[i] = esdata->n0 * exp(-0.5*x_min_mu_frac_sigma*x_min_mu_frac_sigma); // * mcdata->b;
        }
    }
    // The top node of the specimen is supposed balanced with the environmental humidity
    theta[mcdata->Nz] = esdata->AH;
    // The remainder of the specimen is assumed to have constant residual humidity
    for (int i = i0 + NDZ_INITIAL_DIFFUSION; i < mcdata->Nz; i++)  theta[i] = esdata->theta0;

    B = (double *) malloc((mcdata->Nz + 1) * sizeof(double));
    if (B == NULL){
        fprintf(stderr, "ERROR: main unable to allocate B of size %d", mcdata->Nz + 1);
        exit( ERR_CODE_ALLOC );
    }

    // Water initially present outside the source cells (Gaussian seed, residual and top node) is not absorbed water
    Qoffset = initialWaterOffset(quad_trapz, theta, mcdata->Nz+1, i0, mcdata->dz) * esdata->rhol;
    lprintf("Initial water outside the source, subtracted from Q: %lf [g/cm^2]\n\n", Qoffset);
    Qtot = quad_trapz(theta, mcdata->Nz+1, mcdata->dz) * esdata->rhol - Qoffset;
    dumpQ(0, Qtot);
    if (theArgs->doTheta)  dumpTheta1D(0, theta, mcdata->Nz+1);
    currTs = 0;
    nextSave = es__nextSave(esdata, &currTs, 0, 0);

    lprintf("OK\n\n");
    if ( verbose ) fprintf(stdout, "OK\n");

    /*************************************************** MAIN CYCLE ***************************************************/
    if ( !silent )  fprintf(stdout, "\n");
    for (unsigned long t = 0; t <= mcdata->Nt+1; t++){

        if ( !silent && (t+1)%100==0 )  completionBar(t, mcdata->Nt);

        currTime = (t+1) * mcdata->dt;

        // TODO vectorise and parallelise this loop if performances are gained
        #pragma omp parallel for
        for (int i = i0-1; i <= mcdata->Nz; i++)  B[i] = evalB(theta[i] / esdata->n0, mcdata);

        // TODO vectorise and parallelise this loop if performances are gained
        #pragma omp parallel for
        for (int i = i0; i < mcdata->Nz; i++)  theta[i] += CFL_number * (B[i+1] - 2*B[i] + B[i-1]);
        
        // Enforce Boundary condition
        theta[mcdata->Nz] = mcdata->isDirichlet ?
            esdata->AH :
            // (theta[mcdata->Nz-1] + esdata->AH * mcdata->K * mcdata->dz) / (1 + mcdata->K * mcdata->dz); # <- first order
            (4*theta[mcdata->Nz-1] - theta[mcdata->Nz-2] + 2 * mcdata->dz * mcdata->K * esdata->AH) / (3 + 2 * mcdata->K * mcdata->dz); // # <- second order (G. Bretti)
            // (mcdata->dz * mcdata->dz * mcdata->K * esdata->AH + 2*theta[mcdata->Nz-1] - theta[mcdata->Nz-2]) / (1 + mcdata->K * mcdata->dz * mcdata->dz); # <- second order (Classic)
#if TOP_LOWER_BOUND
        theta[mcdata->Nz] = MAX(theta[mcdata->Nz], esdata->AH);
#endif
        // theta[mcdata->Nz] = esdata->AH;

        if ( nextSave - currTime - mcdata->dt / 2 < 0 ){
            Qtot = quad_trapz(theta, mcdata->Nz+1, mcdata->dz) * esdata->rhol - Qoffset;
            dumpQ(currTime, Qtot);
            if (theArgs->doTheta)  dumpTheta1D(currTime, theta, mcdata->Nz+1);
            
            nextSave = es__nextSave(esdata, &currTs, nextSave, currTime);
        }
    }
    if ( !silent )  completionBar(mcdata->Nt, mcdata->Nt);
    if ( !silent )  fprintf(stdout, "\n\n");

    /************************************************* CLEANUP  PHASE *************************************************/

    free(esdata);
    free(mcdata);
    free(theta);
    free(B);
    free(theArgs);

    return 0;
}

