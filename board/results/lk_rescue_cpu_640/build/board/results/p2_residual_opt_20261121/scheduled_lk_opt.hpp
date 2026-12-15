#pragma once
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include "../g0_dual_r0_640/stripe_corners.hpp"

struct LkMilestones {
    std::chrono::steady_clock::time_point pyramid_end, flow_end, selection_end;
};

class ScheduledLk {
public:
    explicit ScheduledLk(bool cadence,bool cache_pyramid=false)
         :cadence_(cadence),cache_pyramid_(cache_pyramid) {
        if(const char* path=std::getenv("LK87_CORNER_AUDIT")) {
            audit_.exceptions(std::ios::failbit|std::ios::badbit);
            audit_.open(path);
        }
    }

    template<class OnAffine>
    void step(const cv::Mat& image,double pixels_to_original,LkResult& r,bool defer_corners,OnAffine on_affine,LkMilestones* marks=nullptr) {
        using Clock=std::chrono::steady_clock;
        auto elapsed=[](Clock::time_point start) {
            return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        };
        ++frame_;
        const bool may_reuse=cadence_ && reuse_due_ && !prev_.empty();
        const auto refresh=[&] {
            const auto start=Clock::now();
            if((stripe_half_ || (stripe_first_ && frame_==1)) && min_distance_==0. && pixels_to_original==2.)
                stripe_corners_.detect(image,next_);
            else
                find_corners(image,next_);
            r.corners+=elapsed(start);
        };
        if(!may_reuse && !defer_corners) refresh();
        if(cache_pyramid_) {
            const auto start=Clock::now();
            cv::buildOpticalFlowPyramid(image,current_pyramid_,{21,21},3,true,
                                       cv::BORDER_REFLECT_101,cv::BORDER_CONSTANT,false);
            r.lk+=elapsed(start);
        }
        if(marks) marks->pyramid_end=marks->flow_end=marks->selection_end=Clock::now();
        r.previous_corners=int(prev_.size());
        if(!prev_.empty() && !previous_.empty()) {
            auto start=Clock::now();
            if(cache_pyramid_)
                cv::calcOpticalFlowPyrLK(previous_pyramid_,current_pyramid_,prev_,forward_,status_,errors_);
            else
                cv::calcOpticalFlowPyrLK(previous_,image,prev_,forward_,status_,errors_);
            r.lk+=elapsed(start);
            if(marks) marks->flow_end=Clock::now();
            start=Clock::now();
            matched_prev_.clear();
            matched_current_.clear();
            for(size_t i=0;i<status_.size();++i) {
                if(status_[i]) {
                    matched_prev_.push_back(prev_[i]);
                    matched_current_.push_back(forward_[i]);
                }
            }
            r.tracked=int(matched_prev_.size());
            r.select=elapsed(start);
            if(marks) marks->selection_end=Clock::now();
            if(r.tracked>4) {
                start=Clock::now();
                cv::Mat inliers;
                const auto transform=cv::estimateAffinePartial2D(matched_prev_,matched_current_,inliers,cv::RANSAC);
                if(transform.empty()) throw std::runtime_error("original LK affine fit failed");
                for(int row=0;row<2;++row)
                    for(int col=0;col<3;++col)
                        r.affine[row*3+col]=transform.at<double>(row,col)*(col==2?pixels_to_original:1.);
                r.inliers=cv::countNonZero(inliers);
                r.estimated=true;
                r.fit=elapsed(start);
            }
        }
        on_affine(r);
        if(!may_reuse && defer_corners) refresh();
        if(may_reuse) {
            const auto start=Clock::now();
            next_.clear();
            for(size_t i=0;i<status_.size();++i) {
                const auto& point=forward_[i];
                if(status_[i] && std::isfinite(point.x) && std::isfinite(point.y) &&
                   point.x>=0 && point.y>=0 && point.x<image.cols && point.y<image.rows)
                    next_.push_back(point);
            }
            const size_t needed=std::max<size_t>(12,(prev_.size()+1)/2);
            if(next_.size()>=needed) {
                const auto a=coverage(prev_,image.size()),b=coverage(next_,image.size());
                r.reused=b.cells>=.75*a.cells && b.span_x>=.75*a.span_x && b.span_y>=.75*a.span_y;
            }
            r.reuse_gate=elapsed(start);
            if(!r.reused) refresh();
        }
        reuse_due_=cadence_ && !r.reused && !next_.empty();
        r.current_corners=int(next_.size());
        if(audit_.is_open() && !r.reused) {
            audit_<<frame_<<' '<<next_.size();
            for(const auto& p : next_) audit_<<' '<<std::setprecision(9)<<p.x<<' '<<p.y;
            audit_<<'\n';
        }
        prev_.swap(next_);
        previous_=image;
        if(cache_pyramid_) previous_pyramid_.swap(current_pyramid_);
    }

private:
    const double min_distance_=std::getenv("LK87_SKIP_GRID") ? 0. : 1.;
    const bool stripe_half_=std::getenv("LK_STRIPE_HALF")!=nullptr;
    const bool stripe_first_=std::getenv("LK_STRIPE_FIRST_REFRESH")!=nullptr;
    StripeCorners stripe_corners_{32};
    std::ofstream audit_;
    int frame_=0;
    void find_corners(const cv::Mat& image,std::vector<cv::Point2f>& output) const {
        cv::goodFeaturesToTrack(image,output,1000,.01,min_distance_,cv::noArray(),3);
    }
    struct Coverage {int cells;double span_x,span_y;};
    static Coverage coverage(const std::vector<cv::Point2f>& points,cv::Size size) {
        std::array<bool,16> seen{};
        float x0=size.width,y0=size.height,x1=0,y1=0;
        for(const auto& point:points) {
            const int ix=std::clamp(int(double(point.x)*4/size.width),0,3);
            const int iy=std::clamp(int(double(point.y)*4/size.height),0,3);
            seen[iy*4+ix]=true;
            x0=std::min(x0,point.x); x1=std::max(x1,point.x);
            y0=std::min(y0,point.y); y1=std::max(y1,point.y);
        }
        return {int(std::count(seen.begin(),seen.end(),true)),
                (x1-x0)/double(size.width),(y1-y0)/double(size.height)};
    }
    const bool cadence_,cache_pyramid_;
    std::vector<cv::Mat> previous_pyramid_,current_pyramid_;
    bool reuse_due_=false;
    cv::Mat previous_;
    std::vector<cv::Point2f> prev_,next_,forward_,matched_prev_,matched_current_;
    std::vector<unsigned char> status_;
    std::vector<float> errors_;
};
