
#include "utils.h"
#include "inireader.h"

#include "../iniparser/src/iniparser.h"

dictionary * ini__load(const char *iniName){
	dictionary *ini = NULL;
	// if (ini!=NULL){
	// 	fprintf(stderr, "ERROR: ini__load already loaded a file");
	// 	return NULL;
	// }
	ini = iniparser_load(iniName);
	if (ini==NULL){
		fprintf(stderr, "ERROR: ini__load cannot parse file: %s\n", iniName);
		exit( ERR_CODE_ALLOC );
	}

	if ( verbose ){
		fprintf(stdout, "Data parsed from: %s\n", iniName);
		iniparser_dump(ini, stdout);
		fprintf(stdout, "\n\n");
	}

	return ini;
}

int ini__free( dictionary *ini ){
	iniparser_freedict(ini);
	return 0;
}

int ini__getBool( const dictionary *ini, const char * section, const char * key ){
	char fullkey[STRING_MAX];
	int ans;
	sprintf(fullkey, "%s:%s", section, key);
	ans = iniparser_getboolean(ini, fullkey, -1);
	if (ans == -1){
		fprintf(stderr, "WARNING: ini__getBool cannot find key %s in ini", fullkey);
		fprintf(stderr, "         using False for key %s instead", fullkey);
		ans = 0;
	}
	return ans;
}

int ini__getInt( const dictionary *ini, const char * section, const char * key ){
	char fullkey[STRING_MAX];
	int ans;
	sprintf(fullkey, "%s:%s", section, key);
	ans = iniparser_getint(ini, fullkey, NO_INT);
	if (ans == NO_INT){
		fprintf(stderr, "WARNING: ini__getInt cannot find key %s in ini", fullkey);
		fprintf(stderr, "         using 0 for key %s instead", fullkey);
		ans = 0;
	}
	return ans;
}

double ini__getDouble( const dictionary *ini, const char * section, const char * key ){
	char fullkey[STRING_MAX];
	double ans;
	sprintf(fullkey, "%s:%s", section, key);
	ans = iniparser_getdouble(ini, fullkey, NO_DOUBLE);
	if (ans == NO_DOUBLE){
		fprintf(stderr, "WARNING: ini__getDouble cannot find key %s in ini", fullkey);
		fprintf(stderr, "         using 0 for key %s instead", fullkey);
		ans = 0;
	}
	return ans;
}

double ini__getDouble__opt( const dictionary *ini, const char * section, const char * key ){
	char fullkey[STRING_MAX];
	sprintf(fullkey, "%s:%s", section, key);
	return iniparser_getdouble(ini, fullkey, NO_DOUBLE);
}

const char * ini__getString( const dictionary *ini, const char * section, const char * key ){
	char fullkey[STRING_MAX];
	const char *ans;
	sprintf(fullkey, "%s:%s", section, key);
	ans = iniparser_getstring(ini, fullkey, NULL);
	if (ans == NULL){
		fprintf(stderr, "WARNING: ini__getString cannot find key %s in ini", fullkey);
		fprintf(stderr, "         using NULL for key %s instead", fullkey);
	}
	return ans;
}