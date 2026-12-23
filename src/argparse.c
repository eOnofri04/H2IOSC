

#include "utils.h"
#include "argparse.h"

const char *argp_program_version = "v1.0";
const char *argp_program_bug_address = "<elia.onofri@cnr.it>";
static char HELP_TOOL[] = "\v";
static char REQUIRED_ARGS[] = "-e ES_FN -m MC_FN";

static struct argp_option argsOptions[] = {
	{"rootDir", 'R', "ROOT_DIR",   0, "["ROOT_DIR"] Specify the base dir search path (usually code/ dir)", 0},

	{"esfile", 'e', "ES_FN",   0, "[REQ] Specify the experimental setup ini (with path from ES_PATH)", 0},
	{"espath", 'E', "ES_PATH", 0, "["ES_BASEDIR"] Specify the experimental setup search path",   2},

	{"mcfile", 'm', "MC_FN",   0, "[REQ] Specify the model configuration ini (with path from MC_PATH)", 0},
	{"mcpath", 'M', "MC_PATH", 0, "["MC_BASEDIR"] Specify the model configuration search path",   2},

	{"dolog", 'l', "LOG_FN", OPTION_ARG_OPTIONAL, "["DEF_LOG_FN"] If specified, a log file is produced."\
		"Use LOG_FN to specify a different filename (with path from OUT_PATH)", 3},

	{"doTheta", 't', "THETA_FN", OPTION_ARG_OPTIONAL, "["DEF_THETA_FN"] If specified, full data on the liquid "\
		"density is produced. Use THETA_FN to specify a different filename (with path from OUT_PATH)", 3 },

	{"output",  'o', "Q_FN",     0, "["DEF_Q_FN"] Output filename to store Q over time (with path from OUT_PATH)", 1 },
	{"outpath", 'O', "OUT_PATH", 0, "["OUT_BASEDIR"] Specify the output directory", 2},

	{"verbose", 'v', "VERBOSE", OPTION_ARG_OPTIONAL, "If set, produces verbose output (unless SILENT)", -2},
	{"silent",  's', "SILENT",  OPTION_ARG_OPTIONAL, "If set, does not produce output on stdout (even if VERBOSE)", -2},
	{"quiet",   'q', 0,         OPTION_ALIAS},
	
	{ 0 } 
};

args * createArgs( ){
	args *theArgs;

	theArgs = malloc(sizeof(args));
	if (theArgs == NULL){
		fprintf(stderr, "ERROR: createArgs unable to allocate theArgs\n");
		exit( ERR_CODE_ALLOC );
	}
	theArgs->silent  = false;
	theArgs->verbose = false;
	theArgs->doLog   = false;
	theArgs->doTheta = false;

	theArgs->esFn[0]    = '\0';
	theArgs->mcFn[0]    = '\0';
	theArgs->thetaFn[0] = '\0';
	theArgs->logFn[0]   = '\0';

	snprintf(theArgs->rootDir, STRING_MAX,     "%s",       ROOT_DIR);
	snprintf(theArgs->mcPath,  STRING_MAX_DIR, "%s/%s",    ROOT_DIR, MC_BASEDIR);
	snprintf(theArgs->esPath,  STRING_MAX_DIR, "%s/%s",    ROOT_DIR, ES_BASEDIR);
	snprintf(theArgs->outPath, STRING_MAX_DIR, "%s/%s",    ROOT_DIR, OUT_BASEDIR);
	snprintf(theArgs->QFn,     STRING_MAX_FN,  "%s/%s/%s", ROOT_DIR, OUT_BASEDIR, DEF_Q_FN);

	return theArgs;
}

static error_t argParse0(int key, char *arg, struct argp_state *state) {
	args *arguments = state->input;

	switch (key) {
		case 'R':
			snprintf(arguments->rootDir, STRING_MAX,     "%s",       arg);
			snprintf(arguments->mcPath,  STRING_MAX_DIR, "%s/%s",    arg, MC_BASEDIR);
			snprintf(arguments->esPath,  STRING_MAX_DIR, "%s/%s",    arg, ES_BASEDIR);
			snprintf(arguments->outPath, STRING_MAX_DIR, "%s/%s",    arg, OUT_BASEDIR);
			snprintf(arguments->QFn,     STRING_MAX_FN,  "%s/%s/%s", arg, OUT_BASEDIR, DEF_Q_FN);
			break;
		case 'v':
			arguments->verbose = arg ? strtobool(arg) : true;
			verbose = arguments->verbose;
			break;
		case 'E':
		case 'M':
		case 'O':
		case 'e':
		case 'm':
		case 'l':
		case 't':
		case 'o':
		case 's':
		case 'q':  break;
		case ARGP_KEY_ARG: fprintf(stdout, "WARNING: Unknown argument parsed: %s", arg); break;
		case ARGP_KEY_END: break;
		default: return ARGP_ERR_UNKNOWN;
	}

	return 0;
}

static error_t argParse1(int key, char *arg, struct argp_state *state) {
	args *arguments = state->input;

	switch (key) {
		case 'E':
			snprintf(arguments->esPath, STRING_MAX_DIR, "%s/%s", arguments->rootDir, arg);
			break;
		case 'M':
			snprintf(arguments->mcPath, STRING_MAX_DIR, "%s/%s", arguments->rootDir, arg);
			break;
		case 'O':
			snprintf(arguments->outPath, STRING_MAX_DIR, "%s/%s", arguments->rootDir, arg);
			snprintf(arguments->QFn,     STRING_MAX_FN, "%s/%s/%s", arguments->rootDir, arg, DEF_Q_FN);
			break;
		case 'R':
		case 'v':
		case 'e':
		case 'm':
		case 'l':
		case 't':
		case 'o':
		case 's':
		case 'q':  break;
		case ARGP_KEY_ARG: fprintf(stdout, "WARNING: Unknown argument parsed: %s", arg); break;
		case ARGP_KEY_END: break;
		default: return ARGP_ERR_UNKNOWN;
	}

	return 0;
}

static error_t argParse2(int key, char *arg, struct argp_state *state) {
	args *arguments = state->input;

	switch (key) {
		case 'e':
			snprintf(arguments->esFn, STRING_MAX_FN, "%s/%s", arguments->esPath, arg);
			break;
		case 'm':
			snprintf(arguments->mcFn, STRING_MAX_FN, "%s/%s", arguments->mcPath, arg);
			break;
		case 'l':
			arguments->doLog = true;
			snprintf(arguments->logFn, STRING_MAX_FN, "%s/%s", arguments->outPath, arg ? arg : DEF_LOG_FN);
			break;
		case 't':
			arguments->doTheta = true;
			snprintf(arguments->thetaFn, STRING_MAX_FN, "%s/%s", arguments->outPath, arg ? arg : DEF_THETA_FN);
			break;
		case 'o':
			snprintf(arguments->QFn, STRING_MAX_FN, "%s/%s", arguments->outPath, arg );
			break;
		case 's':
			arguments->silent = arg ? strtobool(arg) : true;
			silent = arguments->silent;
			verbose &= !silent;
			arguments->verbose = verbose;
			break;
		case 'R':
		case 'E':
		case 'M':
		case 'O':
		case 'v': break;
		case ARGP_KEY_ARG: fprintf(stdout, "WARNING: Unknown argument parsed: %s", arg); break;
		case ARGP_KEY_END:
			if ( arguments->esFn[0] == '\0' )  argp_error(state, "The --esfile (-e) option is mandatory");
			if ( arguments->mcFn[0] == '\0' )  argp_error(state, "The --mcfile (-m) option is mandatory");
			break;
		default: return ARGP_ERR_UNKNOWN;
	}

	return 0;
}

struct argp argp0 = { argsOptions, argParse0, REQUIRED_ARGS, HELP_TOOL, 0, 0, 0 };
struct argp argp1 = { argsOptions, argParse1, REQUIRED_ARGS, HELP_TOOL, 0, 0, 0 };
struct argp argp2 = { argsOptions, argParse2, REQUIRED_ARGS, HELP_TOOL, 0, 0, 0 };

args * parseArgs( int argc, char *argv[] ){
	args *theArgs = createArgs( );
	argp_parse(&argp0, argc, argv, 0, 0, theArgs);
	argp_parse(&argp1, argc, argv, 0, 0, theArgs);
	argp_parse(&argp2, argc, argv, 0, 0, theArgs);
	if ( !silent ){
		if ( theArgs->doLog )  fprintf(stdout, "Log is ON\n");
		else                   fprintf(stdout, "Log is OFF\n");
		if ( theArgs->verbose )  fprintf(stdout, "Verbose is ON\n\n");
		else                     fprintf(stdout, "Verbose is OFF\n\n");
	}
	return theArgs;
}