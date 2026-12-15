#pragma once

#include "refiner.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

class R0Geometry {
public:
    R0Geometry() : xmap_(96,96), ymap_(96,96) {
        for (int i=0;i<96;++i) steps_[i]=(i+.5f)/96.f-.5f;
    }

    void prepare(const cv::Mat& rgb, const Refiner::Box& box, Refiner::Inputs& output) {
        const float width=box[2]-box[0], height=box[3]-box[1];
        const float x=(box[0]+box[2])*.5f, y=(box[1]+box[3])*.5f;
        const float longest=std::max(width,height);
        const std::array<float,2> ranges{std::max(48.f,2*longest),std::max(96.f,4*longest)};
        constexpr int area=96*96;
        for (int view=0;view<2;++view) {
            const float field=ranges[view];
            for(int iy=0;iy<96;++iy) {
                const float gy=y+steps_[iy]*field;
                for(int ix=0;ix<96;++ix) {
                    const float gx=x+steps_[ix]*field;
                    xmap_(iy,ix)=gx-.5f;
                    ymap_(iy,ix)=gy-.5f;
                    valid_[iy*96+ix]=gx>=0 && gx<=rgb.cols && gy>=0 && gy<=rgb.rows;
                }
            }
            cv::remap(rgb,patch_,xmap_,ymap_,cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar(114,114,114));
            auto* dest=output.data()+view*Refiner::patch_size;
            for(int iy=0;iy<96;++iy) {
                const auto* row=patch_.ptr<cv::Vec3b>(iy);
                for(int ix=0;ix<96;++ix) {
                    const int i=iy*96+ix;
                    for (int channel=0;channel<3;++channel) dest[channel*area+i]=row[ix][channel]/255.f;
                    dest[3*area+i]=valid_[i];
                }
            }
            auto* roi=output.data()+2*Refiner::patch_size+5*view;
            const float ratio=96.f/field;
            roi[0]=0;
            roi[1]=48.f-width*ratio*.5f;
            roi[2]=48.f-height*ratio*.5f;
            roi[3]=48.f+width*ratio*.5f;
            roi[4]=48.f+height*ratio*.5f;
        }
        auto* features=output.data()+2*Refiner::patch_size+10;
        features[0]=std::log(width/ranges[0]);
        features[1]=std::log(height/ranges[0]);
        features[2]=1;
        features[3]=1;
    }

    static Refiner::Box decode(const Refiner::Box& box,const Refiner::Box& offsets,int width,int height) {
        const float w=std::max(1e-4f,box[2]-box[0]), h=std::max(1e-4f,box[3]-box[1]);
        const float x=w*std::tanh(offsets[0]), y=h*std::tanh(offsets[1]);
        const float dw=w*std::expm1(std::log(3.f)*std::tanh(offsets[2]))*.5f;
        const float dh=h*std::expm1(std::log(3.f)*std::tanh(offsets[3]))*.5f;
        return {std::clamp(box[0]+x-dw,0.f,float(width)),std::clamp(box[1]+y-dh,0.f,float(height)),
                std::clamp(box[2]+x+dw,0.f,float(width)),std::clamp(box[3]+y+dh,0.f,float(height))};
    }

private:
    std::array<float,96> steps_{};
    std::array<std::uint8_t,96*96> valid_{};
    cv::Mat1f xmap_, ymap_;
    cv::Mat patch_;
};
