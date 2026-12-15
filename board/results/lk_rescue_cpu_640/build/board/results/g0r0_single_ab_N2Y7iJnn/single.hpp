#pragma once

#include <Python.h>
#include "../g0r0_ab_ROaBr2Bf/r0_geometry.hpp"
#include <cstring>
#include <memory>
#include <vector>

class SingleGeometry {
public:
    SingleGeometry(): xmap_(96,96),ymap_(96,96) {
        for (int i=0;i<96;++i) steps_[i]=(i+.5f)/96.f-.5f;
    }
    static float field(const Refiner::Box& b) {
        return std::max(48.f,2.f*std::max(b[2]-b[0],b[3]-b[1]));
    }
    void prepare(const cv::Mat& rgb,const Refiner::Box& box,float* dest,float* roi,float* geo) {
        prepare_impl<false>(rgb,box,dest,roi,geo);
    }

    void prepare_fp16(const cv::Mat& rgb,const Refiner::Box& box,std::uint16_t* dest,float* roi,float* geo) {
        prepare_impl<true>(rgb,box,dest,roi,geo);
    }
private:
    static const std::array<std::uint16_t,256>& fp16_table() {
        static const auto normalized=[] {
            std::array<std::uint16_t,256> table{};
            for(size_t i=0;i<table.size();++i)
                table[i]=cv::float16_t(static_cast<float>(i)/255.f).bits();
            return table;
        }();
        return normalized;
    }

    template<bool native,class T>
    void prepare_impl(const cv::Mat& rgb,const Refiner::Box& box,T* dest,float* roi,float* geo) {
        const float width=box[2]-box[0], height=box[3]-box[1];
        const float x=(box[0]+box[2])*.5f,y=(box[1]+box[3])*.5f;
        const float range=field(box);
        constexpr int area=96*96;
        for(int iy=0;iy<96;++iy) {
            const float gy=y+steps_[iy]*range;
            for(int ix=0;ix<96;++ix) {
                const float gx=x+steps_[ix]*range;
                xmap_(iy,ix)=gx-.5f;
                ymap_(iy,ix)=gy-.5f;
                const bool valid=gx>=0 && gx<=rgb.cols && gy>=0 && gy<=rgb.rows;
                if constexpr (native) valid_[iy*96+ix]=valid;
                else dest[3*area+iy*96+ix]=valid;
            }
        }
        cv::remap(rgb,patch_,xmap_,ymap_,cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar(114,114,114));
        const auto* normalized=native ? fp16_table().data() : nullptr;
        for(int iy=0;iy<96;++iy) {
            const auto* row=patch_.ptr<cv::Vec3b>(iy);
            for(int ix=0;ix<96;++ix) {
                const int i=iy*96+ix;
                if constexpr (native) {
                    for(int j=0;j<3;++j) *dest++=normalized[row[ix][j]];
                    *dest++=valid_[i] ? normalized[255] : normalized[0];
                } else {
                    for(int j=0;j<3;++j) dest[j*area+i]=row[ix][j]/255.f;
                }
            }
        }
        const float ratio=96.f/range;
        roi[0]=48.f-width*ratio*.5f;  roi[1]=48.f-height*ratio*.5f;
        roi[2]=48.f+width*ratio*.5f;  roi[3]=48.f+height*ratio*.5f;
        geo[0]=std::log(width/range); geo[1]=std::log(height/range);
        geo[2]=1.f;                   geo[3]=1.f;
    }
    std::array<bool,96*96> valid_{};
    std::array<float,96> steps_{};
    cv::Mat1f xmap_,ymap_;
    cv::Mat patch_;
};

class SingleOrt {
public:
    explicit SingleOrt(const char* model,int threads) {
        Py_Initialize();
        try {
            PyPtr module(PyImport_ImportModule("single_ort_bridge"));
            if(!module) python_error("import single-view R0 bridge");
            PyPtr create(PyObject_GetAttrString(module.get(),"open_refiner"));
            if(!create) python_error("load R0 factory");
            infer_=PyObject_CallFunction(create.get(),"si",model,threads);
            if(!infer_) python_error("load single-view ONNX");
        } catch (...) {
            Py_Finalize();
            throw;
        }
    }
    ~SingleOrt() {
        Py_XDECREF(infer_);
        Py_Finalize();
    }
    SingleOrt(const SingleOrt&)=delete;
    SingleOrt& operator=(const SingleOrt&)=delete;
    void run(float* pixels,float* rois,float* geo,int n,std::vector<Refiner::Box>& out,
             Refiner::Timing& timing) const {
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        auto view=[](float* data,size_t count) {
            return PyPtr(PyMemoryView_FromMemory(reinterpret_cast<char*>(data),count*sizeof(float),PyBUF_READ));
        };
        auto p=view(pixels,n*Refiner::patch_size),r=view(rois,n*4),g=view(geo,n*4);
        execute(p,r,g,n,out,timing,start);
    }
    void run_rgb(const cv::Mat& rgb,const std::vector<Refiner::Box>& boxes,
                 std::vector<Refiner::Box>& out,Refiner::Timing& timing) const {
        const auto start=std::chrono::steady_clock::now();
        CV_Assert(rgb.type()==CV_8UC3 && rgb.isContinuous());
        PyPtr image(PyMemoryView_FromMemory(reinterpret_cast<char*>(rgb.data),rgb.total()*3,PyBUF_READ));
        PyPtr shape(Py_BuildValue("(ii)",rgb.rows,rgb.cols));
        PyPtr regions(PyMemoryView_FromMemory(reinterpret_cast<char*>(const_cast<Refiner::Box*>(boxes.data())),
                                              boxes.size()*sizeof(Refiner::Box),PyBUF_READ));
        execute(image,shape,regions,boxes.size(),out,timing,start);
    }
private:
    struct Decref {void operator()(PyObject* p) const {Py_XDECREF(p);}};
    using PyPtr=std::unique_ptr<PyObject,Decref>;
    void execute(const PyPtr& p,const PyPtr& r,const PyPtr& g,size_t n,std::vector<Refiner::Box>& out,
                 Refiner::Timing& timing,std::chrono::steady_clock::time_point start) const {
        using Clock=std::chrono::steady_clock;
        if(!p || !r || !g) python_error("bind single-view R0 inputs");
        const auto ready=Clock::now();
        PyPtr result(PyObject_CallFunctionObjArgs(infer_,p.get(),r.get(),g.get(),nullptr));
        if(!result) python_error("execute batched single-view R0");
        const auto ran=Clock::now();
        const auto bytes=n*sizeof(Refiner::Box);
        if(!PyBytes_Check(result.get()) || size_t(PyBytes_Size(result.get()))!=bytes)
            throw std::runtime_error("invalid batch offsets size");
        std::memcpy(out.data(),PyBytes_AsString(result.get()),bytes);
        timing.input_ms+=std::chrono::duration<double,std::milli>(ready-start).count();
        timing.run_ms+=std::chrono::duration<double,std::milli>(ran-ready).count();
        timing.output_ms+=std::chrono::duration<double,std::milli>(Clock::now()-ran).count();
    }
    [[noreturn]] static void python_error(const char* what) {
        if(PyErr_Occurred()) PyErr_Print();
        throw std::runtime_error(what);
    }
    PyObject* infer_=nullptr;
};
