

#########################
#### ENV DEFINITIONS ####
#########################

uname_S := $(shell uname -s)

##
## COMPILER & FLAG DEFINITION
##

# Debug mode can be set here
# dynamic change with `make DEBUG=false`
DEBUG := false

CC := gcc

# Default architecture for prod mode can be set here
ARCH := native

LIBS := -L./iniparser/build -liniparser 
INCL :=
ifeq ($(uname_S), Darwin)
	LIBS += -L/opt/homebrew/opt/libomp/lib -lomp
	LIBS += -L/opt/homebrew/Cellar/argp-standalone/1.5.0/lib
	INCL += -I/opt/homebrew/Cellar/argp-standalone/1.5.0/include
else
#	LIBS += -fopenmp
	LIBS += -lm
endif

ARITHMETICS := -m64 
# ARITHMETICS += -mfpmath=sse

CFLAGS_PROD := -march=$(ARCH) -O3 -Wall
CFLAGS_DEBUG := -g -Og -Wall

ifeq ($(uname_S), Darwin)
	CFLAGS_PROD += 
else
#	CFLAGS_PROD += -mavx -ftree-vectorizer-verbose=2
endif


ifeq ($(DEBUG), true)
    CFLAGS := $(CFLAGS_DEBUG)
else
    CFLAGS := $(CFLAGS_PROD)
endif

CFLAGS += -Wno-unknown-pragmas
# Optional compile-time switches, e.g. make DEFS=-DTOP_LOWER_BOUND=0 (empty in production builds).
CFLAGS += $(DEFS)

TGSFLAGS := $(CFLAGS)
TGSFLAGS += $(ARITHMETICS)
TGSFLAGS += $(LIBS)
TGSFLAGS += $(INCL)

OBJFLAGS := -c
OBJFLAGS += $(CFLAGS)
OBJFLAGS += $(ARITHMETICS)
OBJFLAGS += $(INCL)

OUTPUT := output

SRC_DIR         := src/
TARGETS_DIR     := target/
OBJECTS_DIR     := bin/
EXECUTABLES_DIR := app/


##
## OBJECTS DEFINITION
##

_DEPS = \
	argparse.h \
	datawriter.h \
	inireader.h \
	logger.h \
	params.h \
	utils.h \
	imbibition1D.h \
	bkp.h

DEPS := $(patsubst %,$(SRC_DIR)%,$(_DEPS))

_OBJECTS := \
	argparse.o \
	datawriter.o \
	inireader.o \
	logger.o \
	params.o \
	utils.o \
	imbibition1D.o \
	bkp.o

OBJECTS := $(patsubst %,$(OBJECTS_DIR)%,$(_OBJECTS))



##
## EXECUTABLES DEFINITIONS
##

TESTS := 

EXECUTABLES := \
	water_1D_NNo_noseed_incl.s \
	water_1D_BkPB_noseed.s

############################
#### TARGET DEFINITIONS ####
############################

##
## EXECUTABLES
##

default: help

all: tests simulations

tests: $(TESTS) ## Compiles the tests (a single test can be compiled with extension `.t`)

%.t: test/%.c $(LIBRARY_OBJECTS)
	$(COMPILE_COMMAND) -o $(EXECUTABLES_DIR)/$@est $< $(LIBRARY_OBJECTS)

simulations: $(EXECUTABLES) ## Compiles the simulations (a single simulation can be compiled with extension `.s`)

# Variant without seed and with the source nodes z_j <= h0 (SOURCE_INCLUSIVE, water_1D_NNo only), e.g.
# water_1D_NNo_noseed_incl.s; it must precede the _noseed and generic rules.
%_noseed_incl.s: $(TARGETS_DIR)%.c $(_OBJECTS)
	$(CC) -DNDZ_INITIAL_DIFFUSION=0 -DSOURCE_INCLUSIVE=1 -o $(EXECUTABLES_DIR)$@im $< $(OBJECTS)  $(TGSFLAGS)

# Variant without the initial Gaussian seed, compiled from the same source (e.g. water_1D_NNo_noseed.s).
# This rule must precede the generic one below (GNU make 3.81 picks the first matching pattern rule).
%_noseed.s: $(TARGETS_DIR)%.c $(_OBJECTS)
	$(CC) -DNDZ_INITIAL_DIFFUSION=0 -o $(EXECUTABLES_DIR)$@im $< $(OBJECTS)  $(TGSFLAGS)

%.s: $(TARGETS_DIR)%.c $(_OBJECTS)
	$(CC) -o $(EXECUTABLES_DIR)$@im $< $(OBJECTS)  $(TGSFLAGS)

##
## OBJECTS
##

objects: $(_OBJECTS) ## Compiles library dependency objects

%.o: $(SRC_DIR)%.c $(DEPS)
	$(CC) $(OBJFLAGS) -c -o $(OBJECTS_DIR)$@ $<



##
## CLEANUP
##

clean: clean-simulations ## 

clean-simulations: ## Cleans the simulations
	rm -f $(EXECUTABLES_DIR)/*.sim
	rm -f $(OBJECTS)
	
data-cleanup: ## Removes simulation's outputs
	rm -rf ./$(OUTPUT)
	mkdir ./$(OUTPUT)
	touch ./$(OUTPUT)/.gitkeep

##
## DOCUMENTATION
##

help:												## Shows this help
	@echo ' '
	@echo 'Usage: make -j {compiling_threads} <command> {argv[1]} {argv[2]} ...'
	@echo ' '
	@echo 'Command List:'
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'
	@echo ' '
	@echo 'Compiler options:'
	@echo ' - Debug:             $(DEBUG)'
	@echo ' - Compiler:          $(CC)'
	@echo ' - Architecture:      $(ARCH)'
	@echo ' - Library flags:     $(LIBS)'
	@echo ' - Arithmetics flags: $(ARITHMETICS)'
	@echo ' - Application flags: $(CFLAGS)'
	@echo ' '
	@echo 'Directory options:'
	@echo ' - Source Directory:     $(SRC_DIR)'
	@echo ' - Targets Directory:    $(TARGETS_DIR)'
	@echo ' - Object Directory:     $(OBJECTS_DIR)'
	@echo ' - Executable Directory: $(EXECUTABLES_DIR)'
	@echo ' '
	@echo 'File lists:'
	@echo ' - Object Files:      $(_OBJECTS)'
	@echo ' - Tests List:        $(TESTS)'
	@echo ' - Target List:       $(EXECUTABLES)'
	@echo ' '
	@echo 'Other options:'
	@echo ' '
	@echo ' '
	@echo 'Library by Elia Onofri'
	@echo 'elia.onofri@cnr.it'
	@echo 'Version 0.0.1 -- 15/10/2024'
	@echo ' '
	@echo ' '

