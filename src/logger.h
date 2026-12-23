#ifndef LOGGER_H
#define LOGGER_H

typedef struct __arguments__ args;
typedef struct experimentalSetupCartesianRegularGrid es_CRG;
typedef struct modelConfigurationNN  mc_NN;
typedef struct modelConfigurationBkP mc_BkP;
typedef struct modelConfigurationMvG mc_MvG;
typedef struct modelConfigurationBC  mc_BC;

void initLogFile( const bool _doLog, const char *fn );
void lprintf( const char *fmt, ... );

void logEs_CRG( es_CRG *esData );
void logMc_NN ( mc_NN  *mcData );
void logMc_BkP( mc_BkP *mcData );
void logMc_MvG( mc_MvG *mcData );
void logMc_BC ( mc_BC  *mcData );
void logArgs( args *a );



#endif