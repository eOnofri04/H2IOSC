#ifndef ARGPARSE_H
#define ARGPARSE_H

#include <argp.h>

typedef struct __arguments__ {
	bool silent;
	bool verbose;
	bool doLog;
	bool doTheta;
	char rootDir[STRING_MAX];
	char esFn[STRING_MAX_FN];
	char esPath[STRING_MAX_DIR];
	char mcFn[STRING_MAX_FN];
	char mcPath[STRING_MAX_DIR];
	char QFn[STRING_MAX_FN];
	char outPath[STRING_MAX_DIR];
	char thetaFn[STRING_MAX_FN];
	char logFn[STRING_MAX_FN];
} args;

args * parseArgs( int argc, char *argv[] );
void logArgs( args *a );

#endif