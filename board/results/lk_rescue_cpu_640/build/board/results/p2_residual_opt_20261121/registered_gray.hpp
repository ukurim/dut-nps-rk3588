#pragma once
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <vector>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace registered_gray {
// OpenCV INTER_AREA uses a rounded mean. For 4x4 uint8 blocks, exact half-integers round to even.
inline void area4(const cv::Mat& src,cv::Mat& dst) {
    CV_Assert(src.type()==CV_8UC1 && src.cols%4==0 && src.rows%4==0);
    dst.create(src.rows/4,src.cols/4,CV_8UC1);
    for(int y=0;y<dst.rows;++y) {
        auto* out=dst.ptr<uchar>(y);
        const uchar* rows[4]={src.ptr<uchar>(4*y),src.ptr<uchar>(4*y+1),
                              src.ptr<uchar>(4*y+2),src.ptr<uchar>(4*y+3)};
        int x=0;
#ifdef __aarch64__
        for(;x+8<=dst.cols;x+=8) {
            uint16x8_t lo=vdupq_n_u16(0),hi=vdupq_n_u16(0);
            for(const auto* row:rows) {
                lo=vpadalq_u8(lo,vld1q_u8(row+4*x));
                hi=vpadalq_u8(hi,vld1q_u8(row+4*x+16));
            }
            auto sum=vpaddq_u16(lo,hi);
            auto odd=vandq_u16(vshrq_n_u16(sum,4),vdupq_n_u16(1));
            vst1_u8(out+x,vshrn_n_u16(vaddq_u16(sum,vaddq_u16(odd,vdupq_n_u16(7))),4));
        }
#endif
        for(;x<dst.cols;++x) {
            unsigned sum=0;
            for(const auto* row:rows)
                for(int i=0;i<4;++i) sum+=row[4*x+i];
            out[x]=(sum+7+((sum>>4)&1))>>4;
        }
    }
}

class AffineDifference {
public:
    // Handle the near-identity transforms of consecutive frames. All other matrices use OpenCV.
    bool compute(const cv::Mat& prev,const cv::Mat& cur,const cv::Matx23d& matrix,cv::Mat& dst) {
#ifndef __aarch64__
        return false;
#else
        cv::Matx23d inv;
        cv::invertAffineTransform(matrix,inv);
        if(prev.size()!=cur.size() || cur.cols>8192 || cur.rows>8192 ||
           !cv::checkRange(cv::Mat(inv)) || std::abs(inv(0,0)-1)>.08 || std::abs(inv(1,1)-1)>.08 ||
           std::abs(inv(0,1))>.08 || std::abs(inv(1,0))>.08 ||
           std::abs(inv(0,2))>cur.cols || std::abs(inv(1,2))>cur.rows) return false;
        dst.create(cur.size(),CV_8UC1);
        dx_.resize(cur.cols);
        dy_.resize(cur.cols);
        // Split the x and row terms before rounding, as in OpenCV's affine sampler.
        for(int x=0;x<cur.cols;++x) {
            dx_[x]=cvRound(inv(0,0)*x*1024)-x*1024;
            dy_[x]=cvRound(inv(1,0)*x*1024);
        }
        cv::parallel_for_(cv::Range(0,cur.rows),[&](const cv::Range& rows) {
            for(int y=rows.start;y<rows.end;++y) {
                const int xb=cvRound((inv(0,1)*y+inv(0,2))*1024);
                const int yb=cvRound((inv(1,1)*y+inv(1,2))*1024);
                const auto* current=cur.ptr<uchar>(y);
                auto* output=dst.ptr<uchar>(y);
                for(int x=0;x<cur.cols;) {
                    const int offset=(xb+dx_[x]+16)>>10;
                    const int sy=(yb+dy_[x]+16)>>10;
                    const int sx=x+offset;
                    // Between the endpoints both offsets are monotone. Load contiguous pixels only
                    // when all eight lanes select the same two rows and the same integer x shift.
                    if(x+8<=cur.cols && sx>=0 && sx+8<cur.cols && sy>=0 && sy+1<cur.rows &&
                       ((xb+dx_[x+7]+16)>>10)==offset && ((yb+dy_[x+7]+16)>>10)==sy) {
                        auto fx=fractions(dx_.data()+x,xb+16);
                        auto fy=fractions(dy_.data()+x,yb+16);
                        auto a=horizontal(prev.ptr<uchar>(sy)+sx,fx);
                        auto b=horizontal(prev.ptr<uchar>(sy+1)+sx,fx);
                        auto iy=vsubq_u16(vdupq_n_u16(32),fy);
                        auto low=vmlal_u16(vmull_u16(vget_low_u16(a),vget_low_u16(iy)),
                                           vget_low_u16(b),vget_low_u16(fy));
                        auto high=vmlal_high_u16(vmull_high_u16(a,iy),b,fy);
                        auto pixel=vmovn_u16(vcombine_u16(vrshrn_n_u32(low,10),vrshrn_n_u32(high,10)));
                        vst1_u8(output+x,vabd_u8(vld1_u8(current+x),pixel));
                        x+=8;
                    } else {
                        const int u=xb+dx_[x]+x*1024, v=yb+dy_[x];
                        output[x]=pixel_difference(prev,current[x],u,v);
                        ++x;
                    }
                }
            }
        });
        return true;
#endif
    }
private:
#ifdef __aarch64__
    static uint16x8_t fractions(const int* delta,int base) {
        auto row=vdupq_n_s32(base);
        auto a=vshrn_n_s32(vaddq_s32(row,vld1q_s32(delta)),5);
        auto b=vshrn_n_s32(vaddq_s32(row,vld1q_s32(delta+4)),5);
        return vandq_u16(vreinterpretq_u16_s16(vcombine_s16(a,b)),vdupq_n_u16(31));
    }
    static uint16x8_t horizontal(const uchar* pixel,uint16x8_t fx) {
        auto left=vmovl_u8(vld1_u8(pixel)),right=vmovl_u8(vld1_u8(pixel+1));
        return vmlaq_u16(vshlq_n_u16(left,5),vsubq_u16(right,left),fx);
    }
    static uchar pixel_difference(const cv::Mat& src,int current,int u,int v) {
        const auto inside=[&](int x,int y){return unsigned(x)<unsigned(src.cols) && unsigned(y)<unsigned(src.rows);};
        if(!inside((u+512)>>10,(v+512)>>10)) return 0;  // Nearest-neighbor validity mask
        const int ix=(u+16)>>5,iy=(v+16)>>5,x=ix>>5,y=iy>>5,fx=ix&31,fy=iy&31;
        const auto read=[&](int a,int b){return inside(a,b)?src.ptr<uchar>(b)[a]:0;};
        const int top=read(x,y)*(32-fx)+read(x+1,y)*fx;
        const int bottom=read(x,y+1)*(32-fx)+read(x+1,y+1)*fx;
        return std::abs(current-((top*(32-fy)+bottom*fy+512)>>10));
    }
#endif
    std::vector<int> dx_,dy_;
};
}
