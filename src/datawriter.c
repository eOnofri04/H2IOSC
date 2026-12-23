#include "datawriter.h"
#include "inireader.h"
#include "logger.h"


char QFn[STRING_MAX];
char thetaFn[STRING_MAX];

bool doTheta = false;


void initQFile( const char *fn ){
    if (QFn[0] != '\0'){
        fprintf(stderr, "ERROR: initQFile has already a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    strcpy(QFn, fn);
    FILE *datafile = fopen( fn, "w" );
    if ( datafile == NULL ){
        fprintf(stderr, "ERROR: initQFile cannot open data file `%s`\n\n", fn);
        exit(ERR_CODE_FOPEN);
    }
    fprintf(datafile, "t, Qtot\n");
    fclose( datafile );
    lprintf("OK\n\n");
    return ;
}

void dumpQ( double t, double Q ){
    if (QFn[0] == '\0'){
        fprintf(stderr, "ERROR: dumpQ has not a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    FILE *datafile = fopen( QFn, "a" );
    if ( datafile == NULL ){
        fprintf(stderr, "ERROR: dumpQ cannot open data file `%s`\n\n", QFn);
        exit(ERR_CODE_FOPEN);
    }
    fprintf( datafile, "%lf, %lf\n", t, Q );
    fclose( datafile );
    return ;
}

void initTheta1DFile( const char *fn, int Nz, double dz, double z0 ){
    doTheta = true;
    if (thetaFn[0] != '\0'){
        fprintf(stderr, "ERROR: initTheta1DFile has already a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    strcpy(thetaFn, fn);
    FILE *datafile = fopen( fn, "w" );
    if ( datafile == NULL ){
        fprintf(stderr, "ERROR: initTheta1DFile cannot open data file `%s`\n\n", fn);
        exit(ERR_CODE_FOPEN);
    }
    fprintf(datafile, "z");
    double z = z0;
    for (int i = 0; i < Nz; i++){
        fprintf(datafile, ",%lf", z);
        z += dz;
    }
    fprintf(datafile, "\n");
    fclose( datafile );
    lprintf("OK\n\n");
    return ;
}

void initTheta2DFile( const char *fn, int Nx, double dx, double x0, int Nz, double dz, double z0 ){
    doTheta = true;
    if (thetaFn[0] != '\0'){
        fprintf(stderr, "ERROR: initTheta2DFile has already a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    strcpy(thetaFn, fn);
    FILE *datafile = fopen( fn, "w" );
    if ( datafile == NULL ){
        fprintf(stderr, "ERROR: initTheta2DFile cannot open data file `%s`\n\n", fn);
        exit(ERR_CODE_FOPEN);
    }
    fprintf(datafile, "x");
    double x = x0;
    for (int i = 0; i < Nx; i++){
        for (int k = 0; k < Nz; k++)  fprintf(datafile, ",%lf", x);
        x += dx;
    }
    
    fprintf(datafile, "\nz");
    for (int i = 0; i < Nx; i++){
        double z = z0;
        for (int k = 0; k < Nz; k++){
            fprintf(datafile, ",%lf", z);
            z += dz;
        }
    }
    
    fprintf(datafile, "\n");
    fclose( datafile );
    lprintf("OK\n\n");
    return ;
}

void initTheta3DFile( const char *fn, int Nx, double dx, double x0, int Ny, double dy, double y0, int Nz, double dz, double z0 ){
    doTheta = true;
    if (thetaFn[0] != '\0'){
        fprintf(stderr, "ERROR: initTheta3DFile has already a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    strcpy(thetaFn, fn);
    FILE *datafile = fopen( fn, "w" );
    if ( datafile == NULL ){
        fprintf(stderr, "ERROR: initTheta3DFile cannot open data file `%s`\n\n", fn);
        exit(ERR_CODE_FOPEN);
    }
    fprintf(datafile, "x");
    double x = x0;
    for (int i = 0; i < Nx; i++){
        for (int j = 0; j < Ny; j++){
            for (int k = 0; k < Nz; k++)  fprintf(datafile, ",%lf", x);
        }
        x += dx;
    }
    
    fprintf(datafile, "\ny");
    for (int i = 0; i < Nx; i++){
        double y = y0;
        for (int j = 0; j < Ny; j++){
            for (int k = 0; k < Nz; k++)  fprintf(datafile, ",%lf", y);
            y += dy;
        }
    }
    
    fprintf(datafile, "\nz");
    for (int i = 0; i < Nx; i++){
        for (int j = 0; j < Ny; j++){
            double z = z0;
            for (int k = 0; k < Nz; k++){
                fprintf(datafile, ",%lf", z);
                z += dz;
            }
        }
    }
    
    fprintf(datafile, "\n");
    fclose( datafile );
    lprintf("OK\n\n");
    return ;
}

void dumpTheta1D( double t, double *theta, int Nz ){
    if ( !doTheta )  return;
    if ( thetaFn[0] == '\0' ){
        fprintf(stderr, "ERROR: dumpTheta1D has not a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    FILE *datafile = fopen( thetaFn, "a" );
    if ( datafile == NULL ){
        fprintf(stderr, "ERROR: dumpTheta1D cannot open data file `%s`\n\n", thetaFn);
        exit(ERR_CODE_FOPEN);
    }
    fprintf( datafile, "%lf", t);
    for (int k = 0; k < Nz; k++)  fprintf( datafile, ",%lf", theta[k] );
    fprintf( datafile, "\n" );
    fclose( datafile );
    return ;
}

void dumpTheta2D( double t, double **theta, int Nx, int Nz ){
    if ( !doTheta )  return;
    if ( thetaFn[0] == '\0' ){
        fprintf(stderr, "ERROR: dumpTheta2D has not a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    FILE *datafile = fopen( thetaFn, "a" );
    if ( datafile == NULL ){
        fprintf(stderr, "ERROR: dumpTheta2D cannot open data file `%s`\n\n", thetaFn);
        exit(ERR_CODE_FOPEN);
    }
    fprintf( datafile, "%lf", t);
    for (int i = 0; i < Nx; i++)
        for (int k = 0; k < Nz; k++)
            fprintf( datafile, ",%lf", theta[i][k] );
    fprintf( datafile, "\n" );
    fclose( datafile );
    return ;
}

void dumpTheta3D( double t, double ***theta, int Nx, int Ny, int Nz ){
    if ( !doTheta )  return;
    if ( thetaFn[0] == '\0' ){
        fprintf(stderr, "ERROR: dumpTheta2D has not a file set\n\n");
        exit(ERR_CODE_UNEXP_BEHAVIOUR);
    }
    FILE *datafile = fopen( thetaFn, "a" );
    if ( datafile == NULL ){
        fprintf(stderr, "ERROR: dumpTheta2D cannot open data file `%s`\n\n", thetaFn);
        exit(ERR_CODE_FOPEN);
    }
    fprintf( datafile, "%lf", t);
    for (int i = 0; i < Nx; i++)
        for (int j = 0; j < Ny; j++)
            for (int k = 0; k < Nz; k++)
                fprintf( datafile, ",%lf", theta[i][j][k] );
    fprintf( datafile, "\n" );
    fclose( datafile );
    return ;
}