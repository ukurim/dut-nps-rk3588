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
constexpr size_t size=Refiner::patch_size;
struct Candidate {
    std::array<float,size> pixels;
    Box roi,geo,original;
    std::array<float,2> bounds;
};
static_assert(sizeof(Candidate)==sizeof(float)*(size+14));
}

int main(int argc,char** argv) {
    try {
        if(argc!=6 && argc!=7) throw std::runtime_error("usage: replay ORT_ONNX RKNN CANDIDATES MASK CSV [PERF_LOG]");
        std::ifstream raw(argv[3],std::ios::binary);
        if(!raw) throw std::runtime_error("open candidate capture");
        std::vector<Candidate> candidates;
        Candidate row{};
        while(raw.read(reinterpret_cast<char*>(&row),sizeof(row))) candidates.push_back(row);
        if(!raw.eof()||raw.gcount()||candidates.empty()) throw std::runtime_error("invalid candidate capture");
        SingleOrt cpu(argv[1],4);
        SingleRknn npu(argv[2],std::stoi(argv[4]),argc==7);
        std::ofstream trace(argv[5]);
        if(!trace) throw std::runtime_error("open output");
        trace << "candidate,cpu_dx,cpu_dy,cpu_dw,cpu_dh,npu_dx,npu_dy,npu_dw,npu_dh,"
                 "cpu_x1,cpu_y1,cpu_x2,cpu_y2,npu_x1,npu_y1,npu_x2,npu_y2\n";
        trace << std::setprecision(9);
        std::vector<Box> baseline(1),actual(1);
        for(size_t i=0;i<candidates.size();++i) {
            auto& candidate=candidates[i];
            Refiner::Timing f32{},rk{};
            cpu.run(candidate.pixels.data(),candidate.roi.data(),candidate.geo.data(),1,baseline,f32);
            npu.run(candidate.pixels.data(),candidate.roi.data(),candidate.geo.data(),1,actual,rk);
            const int w=int(candidate.bounds[0]), h=int(candidate.bounds[1]);
            const auto expected=R0Geometry::decode(candidate.original,baseline[0],w,h);
            const auto result=R0Geometry::decode(candidate.original,actual[0],w,h);
            trace<<i;
            for(const auto& box:{baseline[0],actual[0],expected,result})
                for(const auto value:box) {
                    if(!std::isfinite(value)) throw std::runtime_error("nonfinite R0 output");
                    trace<<','<<value;
                }
            trace<<'\n';
        }
        if(!trace) throw std::runtime_error("write output");
        if(argc==7) {
            std::ofstream perf(argv[6]);
            npu.write_profile(perf);
            if(!perf) throw std::runtime_error("write profile");
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
