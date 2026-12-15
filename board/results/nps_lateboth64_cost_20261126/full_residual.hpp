#pragma once
#include "motion_resize.hpp"
#ifdef NPS_FAST_FULL_AFFINE
#include "p2_residual_opt_20261121/registered_gray.hpp"
#endif
#ifdef NPS_FIXED_GMC_SCOPE
extern "C" void nps_set_fixed_affine_scope(bool enabled) noexcept;
struct NpsAffineScope {
    NpsAffineScope() { nps_set_fixed_affine_scope(true); }
    ~NpsAffineScope() { nps_set_fixed_affine_scope(false); }
};
#endif

// Same native-pixel warpPerspective, validity mask, blur and letterbox as NPS motion.py.
// Keep native cv::Mat scratch between frames and write the letterbox into the caller's plane.
class FullResidual {
#ifdef NPS_FAST_FULL_AFFINE
    registered_gray::AffineDifference affine_;
#endif
    cv::Mat ones_, warped_, valid_, diff_;
public:
    void write(const cv::Mat& current, const cv::Mat& previous, const Shape& shape,
               const LkResult& fit, unsigned char* pixels, std::array<Point,8>& marks) {
        cv::Mat plane(side,side,CV_8UC1,pixels);
        plane.setTo(0);
        marks.fill(Clock::now());
        if(previous.empty()) return;
        if(ones_.size()!=current.size()) ones_=cv::Mat(current.size(), CV_8UC1, cv::Scalar(1));
        const auto& a=fit.affine;
        const cv::Matx33d transform(a[0],a[1],a[2],a[3],a[4],a[5],0.,0.,1.);
        marks[0]=Clock::now();
#ifdef NPS_FAST_FULL_AFFINE
        const cv::Matx23d affine(a[0],a[1],a[2],a[3],a[4],a[5]);
        const bool used_affine=[&] {
#ifdef NPS_FIXED_GMC_SCOPE
            const NpsAffineScope scope;
#endif
            return affine_.compute(previous,current,affine,diff_);
        }();
        if(used_affine) {
            marks[1]=marks[2]=marks[3]=marks[4]=Clock::now();
        } else
#endif
        {
            cv::warpPerspective(previous,warped_,transform,current.size(),cv::INTER_LINEAR);
            marks[1]=Clock::now();
            cv::warpPerspective(ones_,valid_,transform,current.size(),cv::INTER_NEAREST);
            marks[2]=Clock::now();
            cv::absdiff(current,warped_,diff_);
            marks[3]=Clock::now();
            cv::multiply(diff_,valid_,diff_);
            marks[4]=Clock::now();
        }
        cv::GaussianBlur(diff_,diff_,{5,5},1.5,1.5);
        marks[5]=Clock::now();
        auto content=plane(cv::Rect(shape.left,shape.top,shape.resized_w,shape.resized_h));
        resize_motion(diff_,content,content.size(),MotionResize::Residual);
        marks[6]=marks[7]=Clock::now();
    }
};
