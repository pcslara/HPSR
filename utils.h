#ifndef __UTIS_H__
#define __UTIS_H__
#include <sys/time.h>

class Random {
public:  
    static double Uniform() {
        return rand() / (double) RAND_MAX;
    }
    static int Binary() {
        return rand() & 1;
    }

    static int Int( int i, int f ) {
        return (rand() % (f - i)) + i;
    }
};

class Clock {
public:
    static long T() {
        struct timeval tv;
        gettimeofday(&tv, NULL);
        return tv.tv_sec * 1000*1000 + tv.tv_usec;
    }
};

#endif
