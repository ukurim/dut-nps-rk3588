#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>
#include "../g0r0_single_ab_N2Y7iJnn/single.hpp"
#include "single_rknn.hpp"

namespace {
using Box=Refiner::Box;
constexpr size_t patch_size=Refiner::patch_size;
struct Candidate {
    std::array<float,patch_size> pixels;
    Box roi,geo,original;
    std::array<float,2> bounds;
};
static_assert(sizeof(Candidate)==sizeof(float)*(patch_size+14));

struct Inputs {
    std::vector<float> pixels,roi,geo;
    size_t rows=0;
};

Inputs load(const char* path) {
    std::ifstream raw(path,std::ios::binary);
    if(!raw) throw std::runtime_error("open candidate capture");
    Inputs inputs;
    Candidate row{};
    while(raw.read(reinterpret_cast<char*>(&row),sizeof(row))) {
        inputs.pixels.insert(inputs.pixels.end(),row.pixels.begin(),row.pixels.end());
        inputs.roi.insert(inputs.roi.end(),row.roi.begin(),row.roi.end());
        inputs.geo.insert(inputs.geo.end(),row.geo.begin(),row.geo.end());
        ++inputs.rows;
    }
    if(!raw.eof()||raw.gcount()||inputs.rows<10) throw std::runtime_error("invalid candidate capture");
    return inputs;
}

template<class Backend>
void measure(Backend& backend,Inputs& inputs,const char* name,int count,int pass,std::ostream& out) {
    std::vector<Box> result(count);
    auto run=[&](size_t start) {
        Refiner::Timing timing{};
        backend.run(inputs.pixels.data()+start*patch_size,inputs.roi.data()+start*4,
                    inputs.geo.data()+start*4,count,result,timing);
        for(const auto& box:result)
            for(auto x:box)
                if(!std::isfinite(x)) throw std::runtime_error("nonfinite R0 output");
        return timing;
    };
    for(size_t i=0;i<12;++i) run((i*count)%(inputs.rows-count+1));
    for(size_t start=0;start+count<=inputs.rows;start+=count) {
        auto now_ns=[] {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const auto begin=now_ns();
        const auto timing=run(start);
        const auto end=now_ns();
        out<<name<<','<<pass<<','<<count<<','<<start<<','<<timing.input_ms<<','<<timing.run_ms<<','<<timing.output_ms
           <<','<<begin<<','<<end<<'\n';
    }
}

void profile(const char* model,Inputs& inputs,const std::string& output) {
    SingleRknn backend(model,1,true);
    std::vector<Box> result(1);
    for(size_t i=0;i<30;++i) {
        const auto start=inputs.rows-1;
        Refiner::Timing timing{};
        backend.run(inputs.pixels.data()+start*patch_size,inputs.roi.data()+start*4,
                    inputs.geo.data()+start*4,1,result,timing);
    }
    std::ofstream out(output);
    backend.write_profile(out);
    if(!out) throw std::runtime_error("write profile");
}
}

int main(int argc,char** argv) {
    try {
        if(argc!=7) throw std::runtime_error("usage: replay_latency CPU_ONNX INT8_B1 FP16_B1 INT8_B4 CANDIDATES PREFIX");
        auto inputs=load(argv[5]);
        const std::string prefix=argv[6];
        std::ofstream out(prefix+".csv");
        out<<"backend,pass,rows,start,input_ms,run_ms,output_ms,begin_ns,end_ns\n"<<std::setprecision(9);
        {
            SingleOrt cpu(argv[1],4);
            for(int pass=0;pass<2;++pass)
                for(int count:{1,5}) measure(cpu,inputs,"cpu_fp32",count,pass,out);
        }
        {
            SingleRknn int8(argv[2],1),fp16(argv[3],1),int8_b4(argv[4],1);
            for(int pass=0;pass<2;++pass) {
                for(int count:{1,5}) {
                    if(pass==0) {
                        measure(fp16,inputs,"rknn_fp16_b1",count,pass,out);
                        measure(int8,inputs,"rknn_int8_b1",count,pass,out);
                    } else {
                        measure(int8,inputs,"rknn_int8_b1",count,pass,out);
                        measure(fp16,inputs,"rknn_fp16_b1",count,pass,out);
                    }
                }
                for(int count:{4,5}) measure(int8_b4,inputs,"rknn_int8_b4",count,pass,out);
            }
        }
        if(!out) throw std::runtime_error("write timings");
        profile(argv[2],inputs,prefix+"_int8.log");
        profile(argv[3],inputs,prefix+"_fp16.log");
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
