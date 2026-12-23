
#include <stdarg.h>

#include "utils.h"
#include "params.h"
#include "logger.h"
#include "argparse.h"

char logFn[STRING_MAX];
bool doLog = false;

void initLogFile( const bool _doLog, const char *fn ){
    if ( !_doLog )  return ;
    doLog = true;
    if (logFn[0] != '\0'){
        fprintf(stderr, "ERROR: initLogFile has already a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    strcpy(logFn, fn);
    FILE *logfile = fopen( fn, "w" );
    if ( logfile == NULL ){
        fprintf(stderr, "ERROR: openLogFile cannot open log file `%s`\n\n", fn);
        exit(ERR_CODE_FOPEN);
    }
    fclose( logfile );
    return ;
}

FILE * lopen( void ){
    if ( !doLog )  return NULL;
    if (logFn[0] == '\0'){
        fprintf(stderr, "ERROR: lopen has not a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    FILE *logfile = fopen( logFn, "a" );
    if ( logfile == NULL ){
        fprintf(stderr, "ERROR: lopen cannot open log file `%s`\n\n", logFn);
        exit(ERR_CODE_FOPEN);
    }
    return logfile;
}

void lprintf( const char *fmt, ... ){
    if ( !doLog )  return;

    FILE *logfile = lopen( );
    
    va_list args;
    va_start(args, fmt);
    vfprintf(logfile, fmt, args);
    va_end(args);

    fclose( logfile );
    return ;
}

void logEs_CRG( es_CRG *esData ){
    if ( !doLog )  return;

    FILE *logfile = lopen( );

    fprintf(logfile, "Experimental setup:\n");
    fprintf(logfile, " - Material\n");
	fprintf(logfile, "   - n0     %lf\n", esData->n0);
	fprintf(logfile, "   - rhoL   %lf [g/cm^3]\n", esData->rhol);
	fprintf(logfile, "   - mul    %lf [g/(cm s)]\n", esData->mul);
	fprintf(logfile, " - Experiment\n");
	fprintf(logfile, "   - T      %lf [s]\n", esData->T);
	fprintf(logfile, "   - Temp   %lf [°C]\n", esData->Temp);
	fprintf(logfile, "   - RH     %lf [%%]\n", esData->RH);
	fprintf(logfile, "   - AH     %lf [g/cm^3]\n", esData->AH);
	fprintf(logfile, "   - theta0 %lf [g/cm^3]\n", esData->theta0);
	fprintf(logfile, "   - dT     %lf [s]\n", esData->dT);
	fprintf(logfile, " - Geometrical\n");
	if (esData->X != 0)  fprintf(logfile, "   - X      %lf [cm]\n", esData->X);
	if (esData->Y != 0)  fprintf(logfile, "   - Y      %lf [cm]\n", esData->Y);
	fprintf(logfile, "   - Z      %lf [cm]\n", esData->Z);
	fprintf(logfile, "   - Zs     %lf [cm]\n", esData->Zs);
	fprintf(logfile, "\n");

    fclose( logfile );
    return;
}

void logMc_NN( mc_NN *mcData ){
    if ( !doLog )  return;

    FILE *logfile = lopen( );

    fprintf(logfile, "Model configuration:\n");
	fprintf(logfile, " - Discretisation\n");
	if (mcData->dx != 0)  fprintf(logfile, "   - dx %lf [cm]\n", mcData->dx);
	if (mcData->dy != 0)  fprintf(logfile, "   - dy %lf [cm]\n", mcData->dy);
	fprintf(logfile, "   - dz %lf [cm]\n", mcData->dz);
    if (mcData->dt == 0)  fprintf(logfile, "   - dt [autoset]\n");
	else                  fprintf(logfile, "   - dt %lf [s]\n", mcData->dt);
	if (mcData->dx != 0)  fprintf(logfile, "   - Nx %d\n", mcData->Nx);
	if (mcData->dy != 0)  fprintf(logfile, "   - Ny %d\n", mcData->Ny);
	fprintf(logfile, "   - Nz %d\n", mcData->Nz);
    if (mcData->dt == 0)  fprintf(logfile, "   - Nt [autoset]\n");
	else                  fprintf(logfile, "   - Nt %ld\n", mcData->Nt);
	fprintf(logfile, " - Boundary conditions\n");
	fprintf(logfile, "   - K      %lf\n", mcData->K);
	fprintf(logfile, "   - Klog   %lf\n", mcData->Klog);
	fprintf(logfile, "   - isD?   %d\n", mcData->isDirichlet);
	fprintf(logfile, " - Imbibition model\n");
	fprintf(logfile, "   - a      %lf\n", mcData->a);
	fprintf(logfile, "   - b      %lf\n", mcData->b);
	fprintf(logfile, "   - c      %lf\n", mcData->c);
	fprintf(logfile, "   - B1     %lf\n", mcData->B1);
	fprintf(logfile, "   - Bcnst  %lf\n", mcData->Bcnst);
	fprintf(logfile, "   - Bpcnst %lf\n", mcData->Bpcnst);
	fprintf(logfile, "   - Ba_3b  %lf\n", mcData->Ba_3b);
	fprintf(logfile, "   - Bpmax  %lf\n", mcData->Bpmax);
	fprintf(logfile, "\n");

    fclose( logfile );
    return;
}

void logMc_BkP( mc_BkP *mcData ){
    if ( !doLog )  return;

    FILE *logfile = lopen( );

    fprintf(logfile, "Model configuration:\n");
	fprintf(logfile, " - Discretisation\n");
	if (mcData->dx != 0)  fprintf(logfile, "   - dx %lf [cm]\n", mcData->dx);
	if (mcData->dy != 0)  fprintf(logfile, "   - dy %lf [cm]\n", mcData->dy);
	fprintf(logfile, "   - dz %lf [cm]\n", mcData->dz);
    if (mcData->dt == 0)  fprintf(logfile, "   - dt [autoset]\n");
	else                  fprintf(logfile, "   - dt %lf [s]\n", mcData->dt);
	if (mcData->dx != 0)  fprintf(logfile, "   - Nx %d\n", mcData->Nx);
	if (mcData->dy != 0)  fprintf(logfile, "   - Ny %d\n", mcData->Ny);
	fprintf(logfile, "   - Nz %d\n", mcData->Nz);
    if (mcData->dt == 0)  fprintf(logfile, "   - Nt [autoset]\n");
	else                  fprintf(logfile, "   - Nt %ld\n", mcData->Nt);
	fprintf(logfile, " - Boundary conditions\n");
	fprintf(logfile, "   - K      %lf\n", mcData->K);
	fprintf(logfile, "   - Klog   %lf\n", mcData->Klog);
	fprintf(logfile, "   - isD?   %d\n", mcData->isDirichlet);
	fprintf(logfile, " - Imbibition model\n");
	fprintf(logfile, "   - a      %lf\n", mcData->a);
	fprintf(logfile, "   - b      %lf\n", mcData->b);
	fprintf(logfile, "   - c      %lf\n", mcData->c);
	fprintf(logfile, "   - alpha  %lf\n", mcData->alpha);
	fprintf(logfile, "   - gamma  %lf\n", mcData->gamma);
	fprintf(logfile, "   - Bpcnst %lf\n", mcData->Bpcnst);
	fprintf(logfile, "   - Bpexp  %lf\n", mcData->Bpexp);
	fprintf(logfile, "   - Bpadd  %lf\n", mcData->Bpadd);
	fprintf(logfile, "   - Bpxmax %lf\n", mcData->Bpxmax);
	fprintf(logfile, "   - Bpmax  %lf\n", mcData->Bpmax);
	fprintf(logfile, "   - Bpfact %lf\n", mcData->Bpfact);
	fprintf(logfile, "\n");

    fclose( logfile );
    return;
}

void logMc_MvG ( mc_MvG *mcData ){
    if ( !doLog )  return;

    FILE *logfile = lopen( );

    fprintf(logfile, "Model configuration:\n");
	fprintf(logfile, " - Discretisation\n");
	if (mcData->dx != 0)  fprintf(logfile, "   - dx %lf [cm]\n", mcData->dx);
	if (mcData->dy != 0)  fprintf(logfile, "   - dy %lf [cm]\n", mcData->dy);
	fprintf(logfile, "   - dz %lf [cm]\n", mcData->dz);
    if (mcData->dt == 0)  fprintf(logfile, "   - dt [autoset]\n");
	else                  fprintf(logfile, "   - dt %lf [s]\n", mcData->dt);
	if (mcData->dx != 0)  fprintf(logfile, "   - Nx %d\n", mcData->Nx);
	if (mcData->dy != 0)  fprintf(logfile, "   - Ny %d\n", mcData->Ny);
	fprintf(logfile, "   - Nz %d\n", mcData->Nz);
    if (mcData->dt == 0)  fprintf(logfile, "   - Nt [autoset]\n");
	else                  fprintf(logfile, "   - Nt %ld\n", mcData->Nt);
	fprintf(logfile, " - Boundary conditions\n");
	fprintf(logfile, "   - K      %lf\n", mcData->K);
	fprintf(logfile, "   - Klog   %lf\n", mcData->Klog);
	fprintf(logfile, "   - isD?   %d\n", mcData->isDirichlet);
	fprintf(logfile, " - Imbibition model\n");
	fprintf(logfile, "   - a      %lf\n", mcData->a);
	fprintf(logfile, "   - b      %lf\n", mcData->b);
	fprintf(logfile, "   - n      %lf\n", mcData->n);
	fprintf(logfile, "   - alpha  %lf\n", mcData->alpha);
	fprintf(logfile, " - Imbibition model (derived)\n");
	fprintf(logfile, "   - m      %lf\n", mcData->m);
	fprintf(logfile, "   - m^{-1} %lf\n", mcData->m_inv);
	fprintf(logfile, "   - b - a  %lf\n", mcData->b_a);
	fprintf(logfile, "   - Bpcnst %lf\n", mcData->Bpcnst);
	fprintf(logfile, "   - b*     %lf\n", mcData->bstar);
	fprintf(logfile, "   - Bpmax  %lf\n", mcData->Bpmax);
	fprintf(logfile, "   - adesc  %lf\n", mcData->adesc);
	fprintf(logfile, "\n");

    fclose( logfile );
    return;
}

void logMc_BC ( mc_BC *mcData ){
    if ( !doLog )  return;

    FILE *logfile = lopen( );

    fprintf(logfile, "Model configuration:\n");
	fprintf(logfile, " - Discretisation\n");
	if (mcData->dx != 0)  fprintf(logfile, "   - dx %lf [cm]\n", mcData->dx);
	if (mcData->dy != 0)  fprintf(logfile, "   - dy %lf [cm]\n", mcData->dy);
	fprintf(logfile, "   - dz %lf [cm]\n", mcData->dz);
    if (mcData->dt == 0)  fprintf(logfile, "   - dt [autoset]\n");
	else                  fprintf(logfile, "   - dt %lf [s]\n", mcData->dt);
	if (mcData->dx != 0)  fprintf(logfile, "   - Nx %d\n", mcData->Nx);
	if (mcData->dy != 0)  fprintf(logfile, "   - Ny %d\n", mcData->Ny);
	fprintf(logfile, "   - Nz %d\n", mcData->Nz);
    if (mcData->dt == 0)  fprintf(logfile, "   - Nt [autoset]\n");
	else                  fprintf(logfile, "   - Nt %ld\n", mcData->Nt);
	fprintf(logfile, " - Boundary conditions\n");
	fprintf(logfile, "   - K      %lf\n", mcData->K);
	fprintf(logfile, "   - Klog   %lf\n", mcData->Klog);
	fprintf(logfile, "   - isD?   %d\n", mcData->isDirichlet);
	fprintf(logfile, " - Imbibition model\n");
	fprintf(logfile, "   - a      %lf\n", mcData->a);
	fprintf(logfile, "   - b      %lf\n", mcData->b);
	fprintf(logfile, "   - c      %lf\n", mcData->c);
	fprintf(logfile, "   - lambda %lf\n", mcData->lambda);
	fprintf(logfile, " - Imbibition model (derived)\n");
	fprintf(logfile, "   - b - a  %lf\n", mcData->b_a);
	fprintf(logfile, "   - Bpcnst %lf\n", mcData->Bpcnst);
	fprintf(logfile, "   - Bpexp  %lf\n", mcData->Bpexp);
	fprintf(logfile, "   - Bpmax  %lf\n", mcData->Bpmax);
	fprintf(logfile, "\n");

    fclose( logfile );
    return;
}

void logArgs( args *a ){
    if ( !doLog )  return;

    FILE *logfile = lopen( );

	fprintf(logfile, "Command line arguments:\n");
	fprintf(logfile, " - silent  %s\n", a->silent ? "true" : "false");
	fprintf(logfile, " - verbose %s\n", a->verbose ? "true" : "false");
	fprintf(logfile, " - doLog   %s\n", a->doLog ? "true" : "false");
	fprintf(logfile, " - doTheta %s\n", a->doTheta ? "true" : "false");
	fprintf(logfile, " - esPath  `%s`\n", a->esPath);
	fprintf(logfile, " - esFn    `%s`\n", a->esFn);
	fprintf(logfile, " - mcPath  `%s`\n", a->mcPath);
	fprintf(logfile, " - mcFn    `%s`\n", a->mcFn);
	fprintf(logfile, " - outPath `%s`\n", a->outPath);
	fprintf(logfile, " - QFn     `%s`\n", a->QFn);
	fprintf(logfile, " - thetaFn `%s`\n", a->thetaFn);
	fprintf(logfile, " - logFn   `%s`\n\n", a->logFn);

    fclose( logfile );

	return;
}