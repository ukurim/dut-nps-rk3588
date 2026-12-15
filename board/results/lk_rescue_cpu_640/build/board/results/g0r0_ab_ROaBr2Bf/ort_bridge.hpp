#pragma once

#include <Python.h>
#include "refiner.hpp"
#include <cstring>
#include <memory>

class CpuRefiner {
public:
    explicit CpuRefiner(const char* model,int threads) {
        Py_Initialize();
        try {
            std::unique_ptr<PyObject,Decref> module(PyImport_ImportModule("r0_ort_bridge"));
            if(!module) python_error("import R0 ONNX wrapper");
            std::unique_ptr<PyObject,Decref> open(PyObject_GetAttrString(module.get(),"open_refiner"));
            if(!open) python_error("find R0 ONNX constructor");
            infer_=PyObject_CallFunction(open.get(),"si",model,threads);
            if (!infer_) python_error("create R0 ONNX session");
        } catch (...) {
            Py_Finalize();
            throw;
        }
    }
    ~CpuRefiner() {
        Py_XDECREF(infer_);
        Py_Finalize();
    }
    CpuRefiner(const CpuRefiner&) = delete;
    CpuRefiner& operator=(const CpuRefiner&) = delete;

    Refiner::Box run(Refiner::Inputs& input,Refiner::Timing& timing) {
        using Clock=std::chrono::steady_clock;
        const auto begin=Clock::now();
        std::unique_ptr<PyObject,Decref> view(PyMemoryView_FromMemory(
            reinterpret_cast<char*>(input.data()),sizeof(input),PyBUF_READ));
        if(!view) python_error("view R0 input");
        const auto submitted=Clock::now();
        std::unique_ptr<PyObject,Decref> result(PyObject_CallFunctionObjArgs(infer_,view.get(),nullptr));
        if(!result) python_error("CPU R0 run");
        const auto ran=Clock::now();
        Refiner::Box offsets{};
        if(!PyBytes_Check(result.get()) || PyBytes_Size(result.get())!=sizeof(offsets))
            throw std::runtime_error("CPU R0 unexpected output");
        std::memcpy(offsets.data(),PyBytes_AsString(result.get()),sizeof(offsets));
        timing.input_ms+=std::chrono::duration<double,std::milli>(submitted-begin).count();
        timing.run_ms+=std::chrono::duration<double,std::milli>(ran-submitted).count();
        timing.output_ms+=std::chrono::duration<double,std::milli>(Clock::now()-ran).count();
        return offsets;
    }

private:
    struct Decref {void operator()(PyObject* p)const{Py_XDECREF(p);}};
    [[noreturn]] static void python_error(const char* text) {
        if(PyErr_Occurred()) PyErr_Print();
        throw std::runtime_error(text);
    }
    PyObject* infer_=nullptr;
};
