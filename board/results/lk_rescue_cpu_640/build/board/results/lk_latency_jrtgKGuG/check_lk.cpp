#include "lk.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>

int main(int argc,char** argv) {
    if(argc!=6) return 1;
    const int rows=std::stoi(argv[1]),cols=std::stoi(argv[2]),frames=std::stoi(argv[3]);
    const bool cadence=std::stoi(argv[4]);
    std::ifstream input(argv[5],std::ios::binary);
    if(!input || rows<=0 || cols<=0 || frames<=0) return 2;
    cv::setNumThreads(2);
    LkMotion motion(cadence);
    std::array<cv::Mat,2> host{cv::Mat(rows,cols,CV_8U),cv::Mat(rows,cols,CV_8U)};
    std::cout << std::setprecision(16);
    for(int i=0;i<frames;++i) {
        auto& work=host[i%2];
        if(!input.read(reinterpret_cast<char*>(work.data),rows*cols)) return 3;
        LkResult r;
        motion.step(work,r);
        std::cout << r.tracked << ',' << r.inliers << ',' << r.reused;
        for(double v:r.affine) std::cout << ',' << v;
        std::cout << '\n';
    }
}
