#ifndef NNET_HEPT_CLONE_STREAM_H_
#define NNET_HEPT_CLONE_STREAM_H_

#include "hls_stream.h"
#include "nnet_common.h"

namespace nnet {

// Clone stream overloads for 2D array-of-streams (used by HEPT pipeline)
template <class data_T, class res_T, int N, int STREAM_SIZE, int OUTER_STREAM_SIZE>
void clone_stream(hls::stream<data_T> data[OUTER_STREAM_SIZE][STREAM_SIZE], hls::stream<res_T> res1[OUTER_STREAM_SIZE][STREAM_SIZE], hls::stream<res_T> res2[OUTER_STREAM_SIZE][STREAM_SIZE]) {
CloneLoop:
    for(int outer = 0; outer < OUTER_STREAM_SIZE; outer++) {
        #pragma HLS UNROLL
        for (int i = 0; i < N / STREAM_SIZE; i++) {
            #pragma HLS PIPELINE
            ClonePack:
            for (int j = 0; j < STREAM_SIZE; j++) {
                #pragma HLS UNROLL
                res_T out_data1;
                res_T out_data2;
                data_T in_data;
                in_data = data[outer][j].read();
                out_data1 = in_data;
                out_data2 = in_data;
                res1[outer][j].write(out_data1);
                res2[outer][j].write(out_data2);
            }
        }
    }
}

// Clone stream overload for 1D array-of-streams (used by HEPT pipeline)
template <class data_T, class res_T, int N, int STREAM_SIZE>
void clone_stream(hls::stream<data_T> data[STREAM_SIZE], hls::stream<res_T> res1[STREAM_SIZE], hls::stream<res_T> res2[STREAM_SIZE]) {
CloneLoop:
    for (int i = 0; i < N / STREAM_SIZE; i++) {
        #pragma HLS PIPELINE
        ClonePack:
        for (int j = 0; j < STREAM_SIZE; j++) {
            #pragma HLS UNROLL
            res_T out_data1;
            res_T out_data2;
            data_T in_data;
            in_data = data[j].read();
            out_data1 = in_data;
            out_data2 = in_data;
            res1[j].write(out_data1);
            res2[j].write(out_data2);
        }
    }
}

} // namespace nnet

#endif
