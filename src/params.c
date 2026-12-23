
#include "params.h"
#include "inireader.h"


es_CRG * loadExperimentalSetup_CRG ( const char *inifile, int dims ){
	if (dims < 1 || dims > 3){
		fprintf(stderr, "ERROR: loadExperimentalSetup_CRG required with dims = %d not in {1, 2, 3}\n", dims);
		exit(ERR_CODE_INVALID_ARGUMENT);
	}

	es_CRG *esData = NULL;
	esData = (es_CRG *) malloc(sizeof(es_CRG));
	if (esData == NULL){
		fprintf(stderr, "ERROR: loadExperimentalSetup_CRG unable to allocate es_CRG\n");
		exit(ERR_CODE_ALLOC);
	}
	
	dictionary *d = ini__load(inifile);

	// Load Material properties
	esData->n0   = ini__getDouble(d, SKEY_MATERIAL, XKEY_POROSITY);
	esData->rhol = ini__getDouble(d, SKEY_MATERIAL, XKEY_LIQUID_DENSITY);
	esData->mul  = ini__getDouble(d, SKEY_MATERIAL, XKEY_LIQUID_VISCOSITY);

	// Load geometrical properties
	esData->Z  = ini__getDouble(d, SKEY_GEOMETRY, XKEY_HEIGHT);
	esData->Zs = ini__getDouble(d, SKEY_GEOMETRY, XKEY_SPONGE_HEIGHT);
	if (dims >= 2)  esData->X  = ini__getDouble(d, SKEY_GEOMETRY, XKEY_WIDTH);
	else            esData->X = 0;
	if (dims == 3)  esData->Y  = ini__getDouble(d, SKEY_GEOMETRY, XKEY_DEPTH);
	else            esData->Y = 0;

	// Load experimental setup
	esData->T      = ini__getDouble(d, SKEY_EXPERIMENT, XKEY_TOTAL_TIME);
	esData->theta0 = ini__getDouble(d, SKEY_EXPERIMENT, XKEY_RESIDUAL_HUMIDITY);
	esData->Temp   = ini__getDouble(d, SKEY_EXPERIMENT, XKEY_TEMPERATURE);
	esData->RH     = ini__getDouble(d, SKEY_EXPERIMENT, XKEY_RELATIVE_HUMIDITY);
	esData->nTs    = ini__getInt(d, SKEY_EXPERIMENT, XKEY_DATA_NTS);
	if (esData->nTs == NO_INT || esData->nTs <= 0){
		esData->dT     = ini__getDouble(d, SKEY_EXPERIMENT, XKEY_DATA_INTERVAL);
		esData->useTs  = false;
	} else {
		esData->Ts = (double *) malloc( esData->nTs * sizeof(double));
		char tmp[32];
		for (int i = 0; i < esData->nTs; i++){
			snprintf(tmp, 32, XKEY_DATA_TS_PREFIX"%d", i);
			esData->Ts[i] = ini__getDouble(d, SKEY_EXPERIMENT, tmp);
		}
		esData->useTs = true;
	}
	
	// Evaluate the Saturated Vapor Density in g/m^3
	double SVD = 5.018;
	SVD += 0.32321    * esData->Temp;
	SVD += 0.0081847  * esData->Temp * esData->Temp;
	SVD += 0.00031243 * esData->Temp * esData->Temp * esData->Temp;
	SVD *= 0.000001; // g/cm^3
	// Evaluate Absolute Humidity (RH is given in percent in the ini files)
	esData->AH = SVD * esData->RH / 100.;
	// Optional override, e.g. a measured equilibrium (residual) moisture content of the material
	double thetaExt = ini__getDouble__opt(d, SKEY_EXPERIMENT, XKEY_THETA_EXT);
	if (thetaExt != NO_DOUBLE)  esData->AH = thetaExt;

	ini__free(d);

	return esData;
}


double es__nextSave ( const es_CRG *esData, int *currTs, double prevSave, double currTime ){
	if ( !esData->useTs ){
		(*currTs)++;
		return prevSave + esData->dT;
	}
	// Skip every timestamp already reached, then return the first future one (if any)
	while ( *currTs < esData->nTs && esData->Ts[*currTs] <= currTime )  (*currTs)++;
	if ( *currTs < esData->nTs )  return esData->Ts[(*currTs)++];
	return INFINITY; // no further saves
}





mc_NN * loadModelConfiguration_NN ( const char *inifile, double X, double Y, double Z, double T ){

	mc_NN *mcData = NULL;
	mcData = (mc_NN *) malloc(sizeof(mc_NN));
	if (mcData == NULL){
		fprintf(stderr, "ERROR: loadModelConfiguration_NN unable to allocate mc_NN\n");
		exit(ERR_CODE_ALLOC);
	}
	
	dictionary *d = ini__load(inifile);

	// Load imbibition model
	mcData->a = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_A);
	mcData->b = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_B);
	mcData->c = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_C);

	// Load discretisation
	// z (height)
	mcData->dz = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DH);
	if (mcData->dz != NO_DOUBLE){
		mcData->Nz = (int) (Z / mcData->dz);
	} else {
		mcData->Nz = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NH);
		mcData->dz = Z / mcData->Nz;
	}
	// x (width)
	if (X > 0){
		mcData->dx = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DX);
		if (mcData->dx != NO_DOUBLE){
			mcData->Nx = (int) (X / mcData->dx);
		} else {
			mcData->Nx = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NX);
			mcData->dx = X / mcData->Nx;
		}
	} else {
		mcData->dx = 0;
		mcData->Nx = 0;
	}
	// y (depth)
	if (Y > 0){
		mcData->dy = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DY);
		if (mcData->dy != NO_DOUBLE){
			mcData->Ny = (int) (Y / mcData->dy);
		} else {
			mcData->Ny = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NY);
			mcData->dy = Y / mcData->Ny;
		}
	} else {
		mcData->dy = 0;
		mcData->Ny = 0;
	}
	// t (time)
	mcData->dt = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DT);
	if (mcData->dt != NO_DOUBLE){
		mcData->Nt = (unsigned long) (T / mcData->dt);
	} else {
		mcData->Nt = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NT);
		mcData->dt = T / mcData->Nt;
	}

	// Load boundary conditions
	mcData->K = ini__getDouble__opt(d, SKEY_BOUNDARY_CONDITION, XKEY_K);
	if (mcData->K != NO_DOUBLE){
		mcData->Klog = log10( mcData->K );
	} else {
		mcData->Klog = ini__getDouble(d, SKEY_BOUNDARY_CONDITION, XKEY_KLOG);
		mcData->K = pow(10, mcData->Klog);
	}
	mcData->isDirichlet = (mcData->K < 0);

	// Eval imbibition constants
	mcData->B1     = 2./3. * (mcData->b - mcData->a) * mcData->c;
    mcData->Bcnst  = -2./3. * mcData->c / (mcData->a - mcData->b) / (mcData->a - mcData->b);
	mcData->Bpcnst = -4. * mcData->c / (mcData->a - mcData->b) / (mcData->a - mcData->b);
    mcData->Ba_3b  = mcData->a - 3. * mcData->b;
    mcData->Bpmax  = mcData->c;

	ini__free(d);

	return mcData;
}



// Shape of B'_kP without the factor d~/mu, i.e. (s-a)^(gamma-alpha-1) (s-b) ((alpha-2) s + 2a - alpha b) / (b-a)^gamma;
// defined for s in (a, b) only.
static double params__bkpShape( double x, const mc_BkP *mc ){
	return pow(x - mc->a, mc->Bpexp) / pow(mc->b - mc->a, mc->gamma) * (x - mc->b) * (x * (mc->alpha - 2) + mc->Bpadd);
}

mc_BkP * loadModelConfiguration_BkP ( const char *inifile, double X, double Y, double Z, double T, double mu ){

	mc_BkP *mcData = NULL;
	mcData = (mc_BkP *) malloc(sizeof(mc_BkP));
	if (mcData == NULL){
		fprintf(stderr, "ERROR: loadModelConfiguration_BkP unable to allocate mc_BkP\n");
		exit(ERR_CODE_ALLOC);
	}
	
	dictionary *d = ini__load(inifile);

	// Load imbibition model
	mcData->a = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_A);
	mcData->b = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_B);
	mcData->c = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_C);
	mcData->gamma = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_GAMMA);
	mcData->alpha = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_ALPHA);

	// Load discretisation
	// z (height)
	mcData->dz = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DH);
	if (mcData->dz != NO_DOUBLE){
		mcData->Nz = (int) (Z / mcData->dz);
	} else {
		mcData->Nz = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NH);
		mcData->dz = Z / mcData->Nz;
	}
	// x (width)
	if (X > 0){
		mcData->dx = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DX);
		if (mcData->dx != NO_DOUBLE){
			mcData->Nx = (int) (X / mcData->dx);
		} else {
			mcData->Nx = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NX);
			mcData->dx = X / mcData->Nx;
		}
	} else {
		mcData->dx = 0;
		mcData->Nx = 0;
	}
	// y (depth)
	if (Y > 0){
		mcData->dy = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DY);
		if (mcData->dy != NO_DOUBLE){
			mcData->Ny = (int) (Y / mcData->dy);
		} else {
			mcData->Ny = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NY);
			mcData->dy = Y / mcData->Ny;
		}
	} else {
		mcData->dy = 0;
		mcData->Ny = 0;
	}
	// t (time)
	mcData->dt = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DT);
	if (mcData->dt != NO_DOUBLE){
		mcData->Nt = (unsigned long) (T / mcData->dt);
	} else {
		mcData->Nt = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NT);
		mcData->dt = T / mcData->Nt;
	}

	// Load boundary conditions
	mcData->K = ini__getDouble__opt(d, SKEY_BOUNDARY_CONDITION, XKEY_K);
	if (mcData->K != NO_DOUBLE){
		mcData->Klog = log10( mcData->K );
	} else {
		mcData->Klog = ini__getDouble(d, SKEY_BOUNDARY_CONDITION, XKEY_KLOG);
		mcData->K = pow(10, mcData->Klog);
	}
	mcData->isDirichlet = (mcData->K < 0);

	// Eval imbibition constants
	mcData->Bpcnst = mcData->c / mu / pow(mcData->b - mcData->a, mcData->gamma);
    mcData->Bpexp  = mcData->gamma - mcData->alpha - 1;
    mcData->Bpadd  = 2*mcData->a - mcData->alpha*mcData->b;
	// Maximum of B'(s) on (a, b), needed by the CFL condition.
	// B' vanishes at both ends and is unimodal in between; we scan interior points of a grid relative to
	// (b - a) -- so that no evaluation point falls at or below a, where pow((s-a), Bpexp) is undefined --
	// and then refine the maximiser by golden-section search on the bracketing interval.
	// (The former search started at a - 0.001 with an absolute step and, through rounding, could
	// evaluate pow at a negative base, returning NaN for small a.)
	{
		const int    nGrid = 1000;
		const double w     = mcData->b - mcData->a;
		const double h     = w / nGrid;
		if (!(w > 0)){
			fprintf(stderr, "ERROR: loadModelConfiguration_BkP requires a < b (a = %lf, b = %lf)\n", mcData->a, mcData->b);
			exit(ERR_CODE_WRONG_SETUP);
		}
		int kmax = 0;
		double fmax = -INFINITY;
		for (int k = 0; k < nGrid; k++){
			double f = params__bkpShape(mcData->a + (k + 0.5) * h, mcData);
			if (f > fmax){ fmax = f; kmax = k; }
		}
		// golden-section refinement on [x_{kmax-1}, x_{kmax+1}] (clipped to the open interval)
		double lo = mcData->a + MAX(kmax - 0.5, 0.5 * 1e-3) * h, hi = mcData->a + MIN(kmax + 1.5, nGrid - 0.5 * 1e-3) * h;
		const double gr = 0.5 * (sqrt(5.) - 1.);
		double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
		double f1 = params__bkpShape(x1, mcData), f2 = params__bkpShape(x2, mcData);
		for (int it = 0; it < 60 && hi - lo > 1e-12 * w; it++){
			if (f1 < f2){ lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = params__bkpShape(x2, mcData); }
			else        { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = params__bkpShape(x1, mcData); }
		}
		double xs = (f1 > f2) ? x1 : x2, fs = MAX(f1, f2);
		if (fs < fmax){ fs = fmax; xs = mcData->a + (kmax + 0.5) * h; }
		mcData->Bpxmax = xs;
		mcData->Bpfact = fs;
		mcData->Bpmax  = mcData->Bpcnst * pow(mcData->b - mcData->a, mcData->gamma) * fs;
		if (!isfinite(mcData->Bpmax) || mcData->Bpmax <= 0){
			fprintf(stderr, "ERROR: loadModelConfiguration_BkP: max B' = %g is not finite and positive (a = %g, b = %g, alpha = %g, gamma = %g)\n",
				mcData->Bpmax, mcData->a, mcData->b, mcData->alpha, mcData->gamma);
			exit(ERR_CODE_WRONG_SETUP);
		}
	}

	ini__free(d);

	return mcData;
}


mc_MvG * loadModelConfiguration_MvG ( const char *inifile, double X, double Y, double Z, double T, double mu ){

	mc_MvG *mcData = NULL;
	mcData = (mc_MvG *) malloc(sizeof(mc_MvG));
	if (mcData == NULL){
		fprintf(stderr, "ERROR: loadModelConfiguration_MvG unable to allocate mc_MvG\n");
		exit(ERR_CODE_ALLOC);
	}
	
	dictionary *d = ini__load(inifile);

	// Load imbibition model
	mcData->a = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_A);
	mcData->b = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_B);
	mcData->n = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_N);
	mcData->alpha = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_ALPHA);

	// Load discretisation
	// z (height)
	mcData->dz = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DH);
	if (mcData->dz != NO_DOUBLE){
		mcData->Nz = (int) (Z / mcData->dz);
	} else {
		mcData->Nz = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NH);
		mcData->dz = Z / mcData->Nz;
	}
	// x (width)
	if (X > 0){
		mcData->dx = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DX);
		if (mcData->dx != NO_DOUBLE){
			mcData->Nx = (int) (X / mcData->dx);
		} else {
			mcData->Nx = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NX);
			mcData->dx = X / mcData->Nx;
		}
	} else {
		mcData->dx = 0;
		mcData->Nx = 0;
	}
	// y (depth)
	if (Y > 0){
		mcData->dy = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DY);
		if (mcData->dy != NO_DOUBLE){
			mcData->Ny = (int) (Y / mcData->dy);
		} else {
			mcData->Ny = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NY);
			mcData->dy = Y / mcData->Ny;
		}
	} else {
		mcData->dy = 0;
		mcData->Ny = 0;
	}
	// t (time)
	mcData->dt = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DT);
	if (mcData->dt != NO_DOUBLE){
		mcData->Nt = (unsigned long) (T / mcData->dt);
	} else {
		mcData->Nt = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NT);
		mcData->dt = T / mcData->Nt;
	}

	// Load boundary conditions
	mcData->K = ini__getDouble__opt(d, SKEY_BOUNDARY_CONDITION, XKEY_K);
	if (mcData->K != NO_DOUBLE){
		mcData->Klog = log10( mcData->K );
	} else {
		mcData->Klog = ini__getDouble(d, SKEY_BOUNDARY_CONDITION, XKEY_KLOG);
		mcData->K = pow(10, mcData->Klog);
	}
	mcData->isDirichlet = (mcData->K < 0);

	// Eval imbibition constants
	mcData->m      = 1 - 1 / mcData->n;
    mcData->b_a    = mcData->b - mcData->a;
	mcData->m_inv  = 1 / mcData->m;
    mcData->Bpcnst = 1 / (mcData->alpha * mcData->m * mcData->n * mu * mcData->b_a);
	mcData->bstar  = .05 * mcData->a + .95 * mcData->b;
	double Xtmp    = .95;
	double tmp     = pow(1 - pow(Xtmp, mcData->m_inv), mcData->m);
	mcData->Bpmax  = mcData->Bpcnst * pow(Xtmp, 0.5 - mcData->m_inv) * (1 - tmp) * (1 - tmp) / tmp;
	mcData->adesc  = mcData->Bpmax / pow(mcData->b - mcData->bstar, 4);

	ini__free(d);

	// Consistency check
	if ( mcData->m >= 1 || mcData->m <= 0){
		fprintf(stderr, "ERROR: loadModelConfiguration_MvG m (=%lf) out of range (0, 1)\n", mcData->m);
		exit(ERR_CODE_WRONG_SETUP);
	}

	return mcData;
}

mc_BC * loadModelConfiguration_BC ( const char *inifile, double X, double Y, double Z, double T, double mu ){

	mc_BC *mcData = NULL;
	mcData = (mc_BC *) malloc(sizeof(mc_BC));
	if (mcData == NULL){
		fprintf(stderr, "ERROR: loadModelConfiguration_BC unable to allocate mc_BC\n");
		exit(ERR_CODE_ALLOC);
	}
	
	dictionary *d = ini__load(inifile);

	// Load imbibition model
	mcData->a = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_A);
	mcData->b = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_B);
	mcData->c = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_C);
	mcData->lambda = ini__getDouble(d, SKEY_IMBIBITION_MODEL, XKEY_LAMBDA);
	int tmp = ini__getInt(d, SKEY_IMBIBITION_MODEL, XKEY_IMBIBITION_FORMULATION);
	mcData->useMualem  = false;
	mcData->useBurdine = false;
	if ( tmp == 0 ){
		mcData->useMualem  = true;
	} else if ( tmp == 1 ){
		mcData->useBurdine = true;
	}

	// Load discretisation
	// z (height)
	mcData->dz = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DH);
	if (mcData->dz != NO_DOUBLE){
		mcData->Nz = (int) (Z / mcData->dz);
	} else {
		mcData->Nz = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NH);
		mcData->dz = Z / mcData->Nz;
	}
	// x (width)
	if (X > 0){
		mcData->dx = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DX);
		if (mcData->dx != NO_DOUBLE){
			mcData->Nx = (int) (X / mcData->dx);
		} else {
			mcData->Nx = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NX);
			mcData->dx = X / mcData->Nx;
		}
	} else {
		mcData->dx = 0;
		mcData->Nx = 0;
	}
	// y (depth)
	if (Y > 0){
		mcData->dy = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DY);
		if (mcData->dy != NO_DOUBLE){
			mcData->Ny = (int) (Y / mcData->dy);
		} else {
			mcData->Ny = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NY);
			mcData->dy = Y / mcData->Ny;
		}
	} else {
		mcData->dy = 0;
		mcData->Ny = 0;
	}
	// t (time)
	mcData->dt = ini__getDouble__opt(d, SKEY_DISCRETISATION, XKEY_DT);
	if (mcData->dt != NO_DOUBLE){
		mcData->Nt = (unsigned long) (T / mcData->dt);
	} else {
		mcData->Nt = ini__getInt(d, SKEY_DISCRETISATION, XKEY_NT);
		mcData->dt = T / mcData->Nt;
	}

	// Load boundary conditions
	mcData->K = ini__getDouble__opt(d, SKEY_BOUNDARY_CONDITION, XKEY_K);
	if (mcData->K != NO_DOUBLE){
		mcData->Klog = log10( mcData->K );
	} else {
		mcData->Klog = ini__getDouble(d, SKEY_BOUNDARY_CONDITION, XKEY_KLOG);
		mcData->K = pow(10, mcData->Klog);
	}
	mcData->isDirichlet = (mcData->K < 0);

	// Eval imbibition constants
    mcData->b_a    = mcData->b - mcData->a;
    mcData->Bpcnst = mcData->c / (mcData->lambda * mu * mcData->b_a);
	if ( mcData->useBurdine ) {
		mcData->Bpexp  = 2 + 1 / mcData->lambda;
	}
	if ( mcData->useMualem ) {
		mcData->Bpexp  = 1.5 + 1 / mcData->lambda;
	}
	mcData->Bpmax  = mcData->Bpcnst;

	ini__free(d);

	// Consistency check
	if ( mcData->lambda <= 0 ){
		fprintf(stderr, "ERROR: loadModelConfiguration_BC lambda (=%lf) out of range (0, infty)\n", mcData->lambda);
		exit(ERR_CODE_WRONG_SETUP);
	}

	return mcData;
}