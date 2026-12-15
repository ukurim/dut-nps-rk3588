#pragma once
#include <algorithm>
#include <array>
#include <future>
#include <opencv2/imgproc.hpp>
#include <vector>

// Matches the rescue path's Shi-Tomasi settings: block=3, Sobel=3, quality=.01,
// minDistance=0, maxCorners=1000. One instance belongs to the ordered motion worker.
class StripeCorners {
    struct Candidate { float value; int index; };
    struct Lane {
        cv::Mat scratch;
        double maximum = 0;
        std::vector<Candidate> peaks;
    };
    const int height_;
    cv::Mat response_;
    std::vector<Lane> lanes_;
    std::vector<Candidate> merged_;
public:
    explicit StripeCorners(int height=64) : height_(height) { CV_Assert(height>0); }

    void detect(const cv::Mat& gray, std::vector<cv::Point2f>& out, bool independent=false) {
        CV_Assert(gray.type()==CV_8UC1);
        out.clear();
        if(gray.rows<3 || gray.cols<3) return;
        response_.create(gray.size(),CV_32F);
        const int bands=(gray.rows+height_-1)/height_;
        const int workers=std::min({4,bands,std::max(1,cv::getNumThreads())});
        lanes_.resize(workers);
        auto parallel = [&](const auto& work) {
            if(!independent) {
                cv::parallel_for_(cv::Range(0,workers),work);
                return;
            }
            std::array<std::future<void>,3> jobs;
            for(int i=1;i<workers;++i)
                jobs[i-1]=std::async(std::launch::async,[&,i]{work(cv::Range(i,i+1));});
            work(cv::Range(0,1));
            for(int i=1;i<workers;++i) jobs[i-1].get();
        };
        parallel([&](const cv::Range& tasks) {
            for(int w=tasks.start;w<tasks.end;++w) {
                auto& lane=lanes_[w];
                lane.maximum=0.;
                lane.scratch.create(std::min(gray.rows,height_+4),gray.cols,CV_32F);
                for(int band=w;band<bands;band+=workers) {
                    const int top=band*height_, bottom=std::min(gray.rows,top+height_);
                    // One row for the Sobel derivative and one for the 3x3 covariance sum.
                    const int lo=std::max(0,top-2), hi=std::min(gray.rows,bottom+2);
                    cv::Mat padded=lane.scratch.rowRange(0,hi-lo);
                    cv::cornerMinEigenVal(gray.rowRange(lo,hi),padded,3,3,cv::BORDER_REFLECT_101|cv::BORDER_ISOLATED);
                    cv::Mat core=padded.rowRange(top-lo,bottom-lo);
                    double maximum;
                    cv::minMaxLoc(core,nullptr,&maximum);
                    lane.maximum=std::max(lane.maximum,maximum);
                    core.copyTo(response_.rowRange(top,bottom));
                }
            }
        });
        double global_max=0.;
        for(const auto& lane:lanes_) global_max=std::max(global_max,lane.maximum);
        const float cutoff=static_cast<float>(global_max*.01);
        parallel([&](const cv::Range& tasks) {
            for(int w=tasks.start;w<tasks.end;++w) {
                auto& peaks=lanes_[w].peaks;
                peaks.clear();
                const int y0=std::max(1,gray.rows*w/workers);
                const int y1=std::min(gray.rows-1,gray.rows*(w+1)/workers);
                for(int y=y0;y<y1;++y) {
                    const float* up=response_.ptr<float>(y-1);
                    const float* r=response_.ptr<float>(y);
                    const float* down=response_.ptr<float>(y+1);
                    for(int x=1;x<gray.cols-1;++x) {
                        const float v=r[x];
                        if(v>cutoff && v>=r[x-1] && v>=r[x+1] &&
                           v>=up[x-1] && v>=up[x] && v>=up[x+1] &&
                           v>=down[x-1] && v>=down[x] && v>=down[x+1])
                            peaks.push_back({v,y*gray.cols+x});
                    }
                }
            }
        });
        merged_.clear();
        for(const auto& lane:lanes_) merged_.insert(merged_.end(),lane.peaks.begin(),lane.peaks.end());
        const size_t count=std::min<size_t>(1000,merged_.size());
        std::partial_sort(merged_.begin(),merged_.begin()+count,merged_.end(),[](const Candidate& a,const Candidate& b) {
            return a.value>b.value || (a.value==b.value && a.index>b.index);
        });
        out.reserve(count);
        for(size_t i=0;i<count;++i) {
            const int index=merged_[i].index;
            out.emplace_back(static_cast<float>(index%gray.cols),static_cast<float>(index/gray.cols));
        }
    }
};
