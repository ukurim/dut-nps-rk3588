"""Prepared-input FP32 CPU and native RKNN GN/BN comparison on ARM64 Linux."""
import argparse
import csv
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np


ABI_SOURCE = "https://github.com/airockchip/rknn-toolkit2/blob/master/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h"
NAMES = ("pixels", "roi", "geo")
CONTEXT = ct.c_uint64


class TensorAttr(ct.Structure):
    _fields_ = [("index", ct.c_uint32), ("n_dims", ct.c_uint32), ("dims", ct.c_uint32 * 16),
                ("name", ct.c_char * 256), ("n_elems", ct.c_uint32), ("size", ct.c_uint32),
                ("fmt", ct.c_int), ("type", ct.c_int), ("qnt_type", ct.c_int), ("fl", ct.c_int8),
                ("zp", ct.c_int32), ("scale", ct.c_float), ("w_stride", ct.c_uint32),
                ("size_with_stride", ct.c_uint32), ("pass_through", ct.c_uint8), ("h_stride", ct.c_uint32)]


class Input(ct.Structure):
    _fields_ = [("index", ct.c_uint32), ("buf", ct.c_void_p), ("size", ct.c_uint32),
                ("pass_through", ct.c_uint8), ("type", ct.c_int), ("fmt", ct.c_int)]


class Output(ct.Structure):
    _fields_ = [("want_float", ct.c_uint8), ("is_prealloc", ct.c_uint8), ("index", ct.c_uint32),
                ("buf", ct.c_void_p), ("size", ct.c_uint32)]


class IOCount(ct.Structure):
    _fields_ = [("n_input", ct.c_uint32), ("n_output", ct.c_uint32)]


class Version(ct.Structure):
    _fields_ = [("api_version", ct.c_char * 256), ("drv_version", ct.c_char * 256)]


class Perf(ct.Structure):
    _fields_ = [("perf_data", ct.c_void_p), ("data_len", ct.c_uint64)]


def check(code, action):
    if code != 0:
        raise RuntimeError(f"{action} returned {code}")


def attr_dict(attr):
    return dict(index=attr.index, name=attr.name.decode(), dims=list(attr.dims[:attr.n_dims]),
                n_elems=attr.n_elems, size=attr.size, fmt=attr.fmt, dtype=attr.type,
                quantization=attr.qnt_type, zero_point=attr.zp, scale=attr.scale,
                size_with_stride=attr.size_with_stride)


class Native:
    def __init__(self, model, batch, library, mask, profile=False):
        if ct.sizeof(ct.c_void_p) != 8 or ct.sizeof(TensorAttr) != 376:
            raise RuntimeError("Native wrapper requires 64-bit rknn_api.h ABI")
        self.lib = ct.CDLL(library)
        self.ctx = CONTEXT()
        self.batch = batch
        declarations = {
            "rknn_init": [ct.POINTER(CONTEXT), ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_void_p],
            "rknn_destroy": [CONTEXT], "rknn_set_core_mask": [CONTEXT, ct.c_int],
            "rknn_query": [CONTEXT, ct.c_int, ct.c_void_p, ct.c_uint32],
            "rknn_inputs_set": [CONTEXT, ct.c_uint32, ct.POINTER(Input)],
            "rknn_run": [CONTEXT, ct.c_void_p],
            "rknn_outputs_get": [CONTEXT, ct.c_uint32, ct.POINTER(Output), ct.c_void_p],
            "rknn_outputs_release": [CONTEXT, ct.c_uint32, ct.POINTER(Output)]}
        for name, types in declarations.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = types, ct.c_int
        blob = ct.create_string_buffer(model.read_bytes())
        check(self.lib.rknn_init(ct.byref(self.ctx), blob, len(blob)-1, 8 if profile else 0, None), "rknn_init")
        self.mask_code = self.lib.rknn_set_core_mask(self.ctx, mask)
        self.info = dict(requested_core_mask=mask, set_core_mask_return=self.mask_code,
                         collect_perf=profile, abi_source=ABI_SOURCE)
        if self.mask_code != 0:
            return
        counts = self.query(0, IOCount())
        if (counts.n_input, counts.n_output) != (3, 1):
            raise ValueError("Expected three inputs and one output")
        attrs = [self.query(1, TensorAttr(index=i)) for i in range(3)]
        if [x.name.decode() for x in attrs] != list(NAMES):
            raise ValueError(f"Unexpected model input names: {[x.name for x in attrs]}")
        if [x.n_elems for x in attrs] != [batch*4*96*96, batch*4, batch*4]:
            raise ValueError("Model inputs do not match the static R0 batch")
        output_attr = self.query(2, TensorAttr(index=0))
        if output_attr.n_elems != batch*4:
            raise ValueError("Expected batch x four output offsets")
        version = self.query(5, Version())
        self.info.update(inputs=[attr_dict(x) for x in attrs], output=attr_dict(output_attr),
                         runtime_version=version.api_version.decode(), driver_version=version.drv_version.decode())
        self.output = np.empty((batch, 4), dtype=np.float32)
        self.out_descriptor = (Output * 1)(Output(want_float=1, is_prealloc=1, index=0,
                                                 buf=self.output.ctypes.data, size=self.output.nbytes))

    def query(self, command, value):
        check(self.lib.rknn_query(self.ctx, command, ct.byref(value), ct.sizeof(value)), f"rknn_query({command})")
        return value

    def prepare(self, feed):
        return (Input * 3)(*[Input(index=i, buf=feed[k].ctypes.data, size=feed[k].nbytes,
                                  pass_through=0, type=0, fmt=0) for i, k in enumerate(NAMES)])

    def run(self, descriptors):
        start = time.perf_counter_ns()
        check(self.lib.rknn_inputs_set(self.ctx, 3, descriptors), "rknn_inputs_set")
        submitted = time.perf_counter_ns()
        check(self.lib.rknn_run(self.ctx, None), "rknn_run")
        check(self.lib.rknn_outputs_get(self.ctx, 1, self.out_descriptor, None), "rknn_outputs_get")
        available = time.perf_counter_ns()
        check(self.lib.rknn_outputs_release(self.ctx, 1, self.out_descriptor), "rknn_outputs_release")
        end = time.perf_counter_ns()
        return self.output, dict(total_ms=(end-start)/1e6, input_ms=(submitted-start)/1e6,
                                 run_get_ms=(available-submitted)/1e6, release_ms=(end-available)/1e6)

    def detail(self):
        info = self.query(3, Perf())
        if not info.perf_data or not info.data_len:
            raise ValueError("RKNN returned empty profiling data")
        return ct.string_at(info.perf_data, info.data_len).decode("utf-8", errors="replace").rstrip("\0")

    def close(self):
        check(self.lib.rknn_destroy(self.ctx), "rknn_destroy")


def distribution(values):
    x = np.asarray(values, dtype=float)
    return dict(samples=len(x), mean_ms=float(x.mean()), p50_ms=float(np.percentile(x, 50)),
                p95_ms=float(np.percentile(x, 95)), max_ms=float(x.max()))


def load(path):
    with np.load(path, allow_pickle=False) as saved:
        data = {k: saved[k] for k in saved.files}
    n = len(data["pixels"])
    if n == 0 or n % 5:
        raise ValueError("Input count must be positive and divisible by five")
    for key, shape in (("pixels", (n,4,96,96)), ("roi", (n,4)), ("geo", (n,4))):
        a = data[key]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key}: expected finite FP32 {shape}")
    if data["pixels"].min() < 0 or data["pixels"].max() > 1:
        raise ValueError("pixels must already be normalized to [0,1]")
    return data


def feeds(data, batch):
    return [{k: np.ascontiguousarray(data[k][i:i+batch]) for k in NAMES}
            for i in range(0, len(data["pixels"]), batch)]


def cpu_session(path, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def environment():
    paths = [Path("/proc/device-tree/model"), *sorted(Path("/sys/class/devfreq").glob("*/cur_freq"))]
    readable = {str(p): p.read_text().rstrip("\0\n") for p in paths if p.is_file() and os.access(p, os.R_OK)}
    return dict(platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                frequency_and_board=readable)


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    data = load(args.inputs)
    n = len(data["pixels"])
    all_feeds = {b: feeds(data,b) for b in (1,5)}
    requests = [("cpu_gn",b,0) for b in (1,5)]
    if not args.cpu_only:
        requests += [(arm,b,mask) for arm in ("gn","bn") for b in (1,5) for mask in args.masks]
    for arm,batch,_ in requests:
        reference_name=f"expected_fp32_gn_b{batch}" if arm=="cpu_gn" else f"expected_{arm}_b{batch}"
        if data[reference_name].shape != (n,4) or not np.isfinite(data[reference_name]).all():
            raise ValueError(f"Invalid packaged reference {reference_name}")
    rows, outputs, metadata, unsupported, numerical_errors = [], {}, {}, [], []
    for repeat in range(1,args.repeats+1):
        for arm,batch,mask in requests if repeat % 2 else list(reversed(requests)):
            label = f"{arm}_b{batch}_m{mask}"
            prepared = all_feeds[batch]
            if arm == "cpu_gn":
                runtime = cpu_session(args.models/f"gn_b{batch}.onnx",args.threads)
                import onnxruntime as ort
                metadata[label]=dict(runtime_version=ort.__version__,providers=runtime.get_providers(),threads=args.threads)
                for i in range(args.warmup):
                    runtime.run(["offsets"],prepared[i % len(prepared)])
            else:
                runtime = Native(args.models/f"{arm}_b{batch}.rknn",batch,args.library,mask)
                metadata[label] = runtime.info
                if runtime.mask_code:
                    unsupported.append(dict(repeat=repeat,arm=label,code=runtime.mask_code))
                    runtime.close()
                    continue
                descriptors = [runtime.prepare(feed) for feed in prepared]
                for i in range(args.warmup):
                    runtime.run(descriptors[i % len(descriptors)])
            result = []
            for index,feed in enumerate(prepared):
                if arm == "cpu_gn":
                    start = time.perf_counter_ns()
                    value = runtime.run(["offsets"],feed)[0]
                    times = dict(total_ms=(time.perf_counter_ns()-start)/1e6,input_ms=None,run_get_ms=None,release_ms=None)
                else:
                    value,times = runtime.run(descriptors[index])
                rows.append(dict(repeat=repeat,arm=label,first_row=index*batch,batch=batch,**times))
                result.append(value.copy())
            actual = np.concatenate(result)
            if not np.isfinite(actual).all() or actual.shape != (n,4):
                raise ValueError(f"Invalid output from {label}")
            if label in outputs:
                if not np.allclose(actual,outputs[label],rtol=1e-4,atol=1e-5):
                    numerical_errors.append(dict(arm=label,repeat=repeat,comparison="previous repeat",
                        max_abs=float(np.abs(actual-outputs[label]).max()),atol=1e-5,rtol=1e-4))
            outputs[label] = actual
            np.save(args.out/f"{label}_r{repeat}.npy",actual,allow_pickle=False)
            if arm == "cpu_gn":
                expected=data[f"expected_fp32_gn_b{batch}"]
                diff=np.abs(actual-expected)
                passed=bool(np.allclose(actual,expected,rtol=1e-4,atol=1e-5))
                metadata[label]["fp32_reference_error"]=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                                                            passed=passed,atol=1e-5,rtol=1e-4)
                if not passed:
                    numerical_errors.append(dict(arm=label,repeat=repeat,comparison="packaged CPU FP32",
                                                  max_abs=float(diff.max()),atol=1e-5,rtol=1e-4))
            if arm != "cpu_gn":
                reference = data[f"expected_{arm}_b{batch}"]
                difference = np.abs(actual-reference)
                metadata[label]["simulator_error"] = dict(max_abs=float(difference.max()),mean_abs=float(difference.mean()),
                                                           passed=bool(difference.max()<=args.reference_atol),
                                                           atol=args.reference_atol,rtol=0)
                if float(difference.max()) > args.reference_atol:
                    numerical_errors.append(dict(arm=label,repeat=repeat,comparison="packaged RKNN simulator",
                        max_abs=float(difference.max()),atol=args.reference_atol,rtol=0))
                runtime.close()
            print(repeat,label,distribution([r["total_ms"] for r in rows if r["repeat"]==repeat and r["arm"]==label]),flush=True)
    with (args.out/"calls.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out/"outputs.npz",**outputs)
    summary={}
    for label in outputs:
        selected=[r for r in rows if r["arm"]==label]
        frame_groups={}
        for r in selected:
            frame_groups.setdefault((r["repeat"],r["first_row"]//5),[]).append(r["total_ms"])
        summary[label]=dict(per_call=distribution([r["total_ms"] for r in selected]),
                           five_box_group=distribution([sum(v) for v in frame_groups.values()]))
    report=dict(completed=not args.profile,environment=environment(),command=sys.argv,inputs=str(args.inputs.resolve()),boxes=n,
                masks=args.masks,repeats=args.repeats,cpu_threads=args.threads,warmup=args.warmup,
                measurements=summary,native=metadata,unsupported_core_masks=unsupported,
                timing="Prepared contiguous FP32 CPU crops through inputs_set, synchronous run, CPU float output get and release; CPU uses session.run. File I/O, model initialization, descriptor setup and warmup excluded.",
                batch_one="five_box_group sums five consecutive B1 calls for the same five boxes sent together to B5.",
                core_mask_semantics="Mask setting success records allowed cores. Actual per-layer assignment is in the separate native profiling tables.",
                reference_atol=args.reference_atol,profile_in_timing=False,cpu_only=args.cpu_only,
                profile_requested=args.profile,numerical_validation_passed=not numerical_errors,
                numerical_errors=numerical_errors)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    if args.profile:
        profile_folder=args.out/"profile"
        profile_folder.mkdir()
        for arm,batch,mask in requests:
            if arm=="cpu_gn":
                continue
            label=f"{arm}_b{batch}_m{mask}"
            runtime=Native(args.models/f"{arm}_b{batch}.rknn",batch,args.library,mask,profile=True)
            if runtime.mask_code:
                runtime.close()
                continue
            desc=runtime.prepare(all_feeds[batch][0])
            for _ in range(args.warmup):
                runtime.run(desc)
            runtime.run(desc)
            (profile_folder/f"{label}.log").write_text(runtime.detail())
            (profile_folder/f"{label}.json").write_text(json.dumps(runtime.info,indent=2)+"\n")
            runtime.close()
        report["completed"]=True
        (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    if numerical_errors:
        raise SystemExit(f"Numerical validation failed for {len(numerical_errors)} comparisons; complete timings, outputs and profiling saved in {args.out}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",type=Path,default=Path(__file__).resolve().parent/"models")
    parser.add_argument("--inputs",type=Path,default=Path(__file__).resolve().parent/"inputs.npz")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--library",default="librknnrt.so")
    parser.add_argument("--masks",type=int,nargs="+",default=[1,7],choices=[1,7])
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--warmup",type=int,default=5)
    parser.add_argument("--reference-atol",type=float,default=.005)
    parser.add_argument("--profile",action="store_true")
    parser.add_argument("--cpu-only",action="store_true",help="Validate the CPU reference and timing branch without loading librknnrt")
    args=parser.parse_args()
    if args.repeats<1 or args.warmup<1 or args.threads<1 or args.reference_atol<=0:
        parser.error("repeats, warmup, threads and reference tolerance must be positive")
    main(args)
