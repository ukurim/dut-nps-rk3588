#pragma once

enum class MotionResize { Gray = 1, Residual = 2 };

#ifdef NPS_FIXED_GMC_SCOPE
extern "C" int nps_motion_resize_scope(int kind) noexcept;

class MotionResizeScope {
public:
    explicit MotionResizeScope(MotionResize kind)
        : previous_(nps_motion_resize_scope(static_cast<int>(kind))) {}
    ~MotionResizeScope() { nps_motion_resize_scope(previous_); }
private:
    const int previous_;
};
#endif

inline void resize_motion(const cv::Mat& input, cv::Mat& output, cv::Size size, MotionResize kind) {
#ifdef NPS_FIXED_GMC_SCOPE
    const MotionResizeScope scope(kind);
#else
    (void)kind;
#endif
    cv::resize(input,output,size,0,0,cv::INTER_LINEAR);
}
