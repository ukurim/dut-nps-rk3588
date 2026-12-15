#include "r0_geometry.hpp"
#include <fstream>
#include <opencv2/imgcodecs.hpp>

int main(int argc,char** argv) {
    if (argc!=7) return 1;
    const auto bgr=cv::imread(argv[1],cv::IMREAD_COLOR);
    if (bgr.empty()) return 2;
    cv::Mat rgb;
    cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
    const Refiner::Box box{std::stof(argv[2]),std::stof(argv[3]),std::stof(argv[4]),std::stof(argv[5])};
    R0Geometry geometry;
    Refiner::Inputs input{};
    geometry.prepare(rgb,box,input);
    std::ofstream stream(argv[6],std::ios::binary);
    stream.write(reinterpret_cast<const char*>(input.data()),sizeof(input));
    return stream?0:3;
}
