#pragma once

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>

struct LkResult {
    double source_rga=0, gray=0, resize=0, corners=0, lk=0, select=0, fit=0, reuse_gate=0, total=0;
    int previous_corners=0, current_corners=0, tracked=0, inliers=0;
    bool reused=false, estimated=false;
    std::array<double,6> affine{1,0,0,0,1,0};
};

class LkMotion {
public:
    explicit LkMotion(bool cadence):cadence_(cadence) {}

    void step(const cv::Mat& image,LkResult& r) {
        using Clock=std::chrono::steady_clock;
        auto elapsed=[](Clock::time_point start) {
            return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        };
        const bool may_reuse=cadence_ && reuse_due_ && !prev_.empty();
        if(!may_reuse) {
            const auto start=Clock::now();
            find_corners(image,next_);
            r.corners=elapsed(start);
        }
        r.previous_corners=int(prev_.size());
        if(!prev_.empty() && !previous_.empty()) {
            auto start=Clock::now();
            cv::calcOpticalFlowPyrLK(previous_,image,prev_,forward_,status_,errors_);
            r.lk=elapsed(start);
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
            if(r.tracked>4) {
                start=Clock::now();
                cv::Mat inliers;
                const auto transform=cv::estimateAffinePartial2D(matched_prev_,matched_current_,inliers,cv::RANSAC);
                if(transform.empty()) throw std::runtime_error("original LK affine fit failed");
                for(int row=0;row<2;++row)
                    for(int col=0;col<3;++col)
                        r.affine[row*3+col]=transform.at<double>(row,col)*(col==2?2:1);
                r.inliers=cv::countNonZero(inliers);
                r.estimated=true;
                r.fit=elapsed(start);
            }
        }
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
            if(!r.reused) {
                const auto detection_start=Clock::now();
                find_corners(image,next_);
                r.corners+=elapsed(detection_start);
            }
        }
        reuse_due_=cadence_ && !r.reused && !next_.empty();
        r.current_corners=int(next_.size());
        prev_.swap(next_);
        previous_=image;
    }

private:
    static void find_corners(const cv::Mat& image,std::vector<cv::Point2f>& output) {
        cv::goodFeaturesToTrack(image,output,1000,.01,1,cv::noArray(),3);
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
    const bool cadence_;
    bool reuse_due_=false;
    cv::Mat previous_;
    std::vector<cv::Point2f> prev_,next_,forward_,matched_prev_,matched_current_;
    std::vector<unsigned char> status_;
    std::vector<float> errors_;
};
