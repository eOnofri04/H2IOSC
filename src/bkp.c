#include "bkp.h"

double bkp__Bp( double s, const mc_BkP *mcdata, double mu ){
    if (s <= mcdata->a || s >= mcdata->b)  return 0;
    return mcdata->c / mu / pow(mcdata->b - mcdata->a, mcdata->gamma)
        * pow(s - mcdata->a, mcdata->gamma - mcdata->alpha - 1) * (s - mcdata->b)
        * (2*mcdata->a + s * (mcdata->alpha - 2) - mcdata->alpha * mcdata->b);
}

ab_BkP * bkp__initB( const mc_BkP *mcdata, double mu, int nTab ){
    ab_BkP *ab = (ab_BkP *) malloc(sizeof(ab_BkP));
    if (ab == NULL){
        fprintf(stderr, "ERROR: bkp__initB unable to allocate ab_BkP\n");
        exit( ERR_CODE_ALLOC );
    }
    if (mcdata->gamma - mcdata->alpha <= 1){
        fprintf(stderr, "WARNING: bkp__initB gamma - alpha - 1 = %lf <= 0, B' is unbounded at s = a\n",
            mcdata->gamma - mcdata->alpha - 1);
    }

    ab->a     = mcdata->a;
    ab->b     = mcdata->b;
    ab->w     = mcdata->b - mcdata->a;
    ab->alpha = mcdata->alpha;
    ab->G     = mcdata->gamma - mcdata->alpha;
    ab->C     = mcdata->c / mu / pow(ab->w, mcdata->gamma);
    ab->k0    = ab->alpha * ab->w * ab->w / ab->G;
    ab->k1    = -2 * (ab->alpha - 1) * ab->w / (ab->G + 1);
    ab->k2    = (ab->alpha - 2) / (ab->G + 2);
    ab->Bsat  = 2 * mcdata->gamma * mcdata->c * pow(ab->w, 2 - ab->alpha) / (mu * ab->G * (ab->G + 1) * (ab->G + 2));

    ab->nTab = nTab;
    ab->tB   = NULL;
    ab->tBp  = NULL;
    if (nTab <= 0)  return ab;

    ab->h    = ab->w / nTab;
    ab->hinv = nTab / ab->w;
    ab->tB   = (double *) malloc((nTab + 1) * sizeof(double));
    ab->tBp  = (double *) malloc((nTab + 1) * sizeof(double));
    if (ab->tB == NULL || ab->tBp == NULL){
        fprintf(stderr, "ERROR: bkp__initB unable to allocate a table of size %d\n", nTab + 1);
        exit( ERR_CODE_ALLOC );
    }
    // 8-point Gauss-Legendre nodes and weights on [-1, 1]
    static const double xg[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
    static const double wg[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
    ab->tB[0]  = 0;
    ab->tBp[0] = 0;
    for (int k = 0; k < nTab; k++){
        double sl = ab->a + k * ab->h, sm = sl + .5 * ab->h, I = 0;
        for (int q = 0; q < 4; q++){
            I += wg[q] * (bkp__Bp(sm - .5 * ab->h * xg[q], mcdata, mu) + bkp__Bp(sm + .5 * ab->h * xg[q], mcdata, mu));
        }
        ab->tB[k+1]  = ab->tB[k] + .5 * ab->h * I;
        ab->tBp[k+1] = bkp__Bp(ab->a + (k+1) * ab->h, mcdata, mu);
    }
    return ab;
}

void bkp__freeB( ab_BkP *ab ){
    if (ab == NULL)  return;
    free(ab->tB);
    free(ab->tBp);
    free(ab);
}
