#include <algorithm>
#include <opencv2/dnn.hpp>
#include <vector>

// Share the board OpenCV NMS and coordinate recovery in the language A/B.
extern "C" int dut_nms(double* rows,int count,float threshold,int left,int top,
                       int resized_w,int resized_h,int original_w,int original_h) {
    try {
        std::vector<cv::Rect2d> boxes;
        std::vector<float> scores;
        boxes.reserve(count);
        scores.reserve(count);
        for (int i=0;i<count;++i) {
            const double* b=rows+i*5;
            boxes.emplace_back(b[0],b[1],b[2],b[3]);
            scores.push_back(b[4]);
        }
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes,scores,threshold,.7f,indices);
        if (indices.size()>300) indices.resize(300);
        const double sx=double(resized_w)/original_w,sy=double(resized_h)/original_h;
        int written=0;
        for (int i:indices) {
            const auto& b=boxes[i];
            const auto x=[&](double v) {return std::clamp((v-left)/sx,0.,double(original_w));};
            const auto y=[&](double v) {return std::clamp((v-top)/sy,0.,double(original_h));};
            const double x1=x(b.x),y1=y(b.y),x2=x(b.x+b.width),y2=y(b.y+b.height);
            if (x2<=x1 || y2<=y1) continue;
            double* out=rows+5*written++;
            out[0]=x1;out[1]=y1;out[2]=x2;out[3]=y2;out[4]=scores[i];
        }
        return written;
    } catch (...) {
        return -1;
    }
}
