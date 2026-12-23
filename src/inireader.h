#ifndef INIREADER_H
#define INIREADER_H

typedef struct _dictionary_ dictionary;

dictionary * ini__load(const char *iniName);
int ini__free( dictionary *ini );
int ini__getBool( const dictionary *ini, const char * section, const char * key );
int ini__getInt( const dictionary *ini, const char * section, const char * key );
double ini__getDouble( const dictionary *ini, const char * section, const char * key );
double ini__getDouble__opt( const dictionary *ini, const char * section, const char * key );
const char * ini__getString( const dictionary *ini, const char * section, const char * key );

#endif