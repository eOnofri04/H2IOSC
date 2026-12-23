
#include "utils.h"

// Globals
bool silent = false;
bool verbose = false;

void completionBar(unsigned long i, unsigned long n){
    unsigned long barsize = 10;
    unsigned long perc = barsize*i/n;
    fprintf(stdout, "\rIn progress: ");
    for (unsigned long i0 = 0; i0 < perc; i0++)        fprintf(stdout, "#");
    for (unsigned long i0 = perc; i0 < barsize; i0++)  fprintf(stdout, "_");
    fprintf(stdout, " [%3lu%%]", 100*i/n);
    fflush(stdout);
    return ;
}

double ***allocate3D(int Nx, int Ny, int Nz) {
    double ***matrix;
    
    matrix = (double ***)malloc(Nx * sizeof(double **));
    if (matrix == NULL) {
        fprintf(stderr, "ERROR: Unable to allocate memory for 3D matrix\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < Nx; i++) {
        matrix[i] = (double **)malloc(Ny * sizeof(double *));
        if (matrix[i] == NULL) {
            fprintf(stderr, "ERROR: Unable to allocate memory for 3D matrix\n");
            exit(EXIT_FAILURE);
        }
        for (int j = 0; j < Ny; j++) {
            matrix[i][j] = (double *)malloc(Nz * sizeof(double));
            if (matrix[i][j] == NULL) {
                fprintf(stderr, "ERROR: Unable to allocate memory for 3D matrix\n");
                exit(EXIT_FAILURE);
            }
        }
    }
    return matrix;
}

void free3D(double ***matrix, int Nx, int Ny) {
    for (int i = 0; i < Nx; i++) {
        for (int j = 0; j < Ny; j++) {
            free(matrix[i][j]);
        }
        free(matrix[i]);
    }
    free(matrix);
}


bool strtobool(const char *str) {
    if (strcasecmp(str, "true")  == 0 || strcmp(str, "1") == 0)  return true;
    if (strcasecmp(str, "false") == 0 || strcmp(str, "0") == 0)  return false;
    fprintf(stderr, "ERROR: strtobool unable to parse `%s` as boolean.", str);
    exit( ERR_CODE_UNEXP_BEHAVIOUR );
}

double quad_trapz(const double *v, int n, double h){
    if (n < 2)  return 0;
    double s = .5 * (v[0] + v[n-1]);
    for (int i = 1; i < n-1; i++)  s += v[i];
    return s * h;
}

double quad_cells(const double *v, int n, double h){
    double s = 0;
    for (int i = 0; i < n; i++)  s += v[i];
    return s * h;
}

double initialWaterOffset(double (*q)(const double *, int, double), const double *v, int n, int i0, double h){
    double *src = (double *) calloc(n, sizeof(double));
    if (src == NULL){
        fprintf(stderr, "ERROR: initialWaterOffset unable to allocate %d doubles\n", n);
        exit( ERR_CODE_ALLOC );
    }
    for (int i = 0; i < MIN(i0, n); i++)  src[i] = v[i];
    double off = q(v, n, h) - q(src, n, h);
    free(src);
    return off;
}
