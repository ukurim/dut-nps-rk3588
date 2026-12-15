#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
void sample_axis(float center, float fov, int length, int index, int& low,
                 float& fraction, bool& valid) {
    const float step = (static_cast<float>(index) + .5f) * (fov / 96.f);
    const float position = (center - fov * .5f) + step;
    valid = position >= 0.f && position <= static_cast<float>(length);
    const float coord = center + (position-center);
    const float normalized = 2.f * coord / static_cast<float>(length) - 1.f;
    const float source = (normalized + 1.f) * (static_cast<float>(length) * .5f) - .5f;
    low = static_cast<int>(std::floor(source));
    fraction = source - static_cast<float>(low);
}
}

// NPS detail-only crop, written to the B1 FP16 NHWC DMA input. Box is in original pixels.
extern "C" void nps_crop(const uint8_t* rgb, int h, int w, const float* box,
                         float scale_x, float scale_y, __fp16* out, float* roi, float* geo) {
    const float bw = std::max(box[2]-box[0],1.e-4f);
    const float bh = std::max(box[3]-box[1],1.e-4f);
    const float cx = (box[2]+box[0])*.5f, cy=(box[3]+box[1])*.5f;
    const float fov=std::max(96.f,4.f*std::max(bw,bh));
    const float hw=std::max(8.f,2.f*bw)*(48.f/fov), hh=std::max(8.f,2.f*bh)*(48.f/fov);
    roi[0]=48.f-hw; roi[1]=48.f-hh; roi[2]=48.f+hw; roi[3]=48.f+hh;
    geo[0]=std::log(bw/fov); geo[1]=std::log(bh/fov); geo[2]=scale_x; geo[3]=scale_y;
    int xs[96]; float dxs[96]; bool x_valid[96];
    for(int i=0;i<96;++i) sample_axis(cx,fov,w,i,xs[i],dxs[i],x_valid[i]);
    for(int j=0;j<96;++j) {
        int y; float dy; bool y_ok;
        sample_axis(cy,fov,h,j,y,dy,y_ok);
        for(int i=0;i<96;++i,out+=4) {
            if(!x_valid[i] || !y_ok) {
                out[0]=out[1]=out[2]=static_cast<__fp16>(114.f/255.f);
                out[3]=0;
                continue;
            }
            const int x=xs[i]; const float dx=dxs[i];
            const float weights[4]={(1.f-dx)*(1.f-dy), dx*(1.f-dy), (1.f-dx)*dy, dx*dy};
            float pixel[3]={0.f,0.f,0.f};
            for(int k=0;k<4;++k) {
                const int ix=x+(k&1),iy=y+(k>>1);
                if(ix<0 || ix>=w || iy<0 || iy>=h) continue;
                const auto* p = rgb+(static_cast<size_t>(iy)*w+ix)*3;
                for(int c=0;c<3;++c) pixel[c]+=(static_cast<float>(p[c])/255.f)*weights[k];
            }
            for(int c=0;c<3;++c) out[c]=static_cast<__fp16>(pixel[c]);
            out[3]=1;
        }
    }
}
