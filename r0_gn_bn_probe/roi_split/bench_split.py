"""Benchmark a native RKNN backbone with ROIAlign and regression in ORT."""
import argparse
import csv
import ctypes as ct
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
sys.path.insert(0,str(PROBE))
from bench import CONTEXT, IOCount, Input, Output, Perf, TensorAttr, Version, attr_dict, check, cpu_session, distribution, environment, feeds, load

FEATURE = 'features'
FEATURE_SHAPE = (5,64,24,24)


class Backbone:
    def __init__(self, path, library, mask, profile=False):
        self.lib=ct.CDLL(library)
        functions={
            'rknn_init':[ct.POINTER(CONTEXT),ct.c_void_p,ct.c_uint32,ct.c_uint32,ct.c_void_p],
            'rknn_destroy':[CONTEXT], 'rknn_set_core_mask':[CONTEXT,ct.c_int],
            'rknn_query':[CONTEXT,ct.c_int,ct.c_void_p,ct.c_uint32],
            'rknn_inputs_set':[CONTEXT,ct.c_uint32,ct.POINTER(Input)],
            'rknn_run':[CONTEXT,ct.c_void_p],
            'rknn_outputs_get':[CONTEXT,ct.c_uint32,ct.POINTER(Output),ct.c_void_p],
            'rknn_outputs_release':[CONTEXT,ct.c_uint32,ct.POINTER(Output)],
        }
        for name,args in functions.items():
            f=getattr(self.lib,name)
            f.argtypes,f.restype=args,ct.c_int
        self.ctx=CONTEXT()
        encoded=ct.create_string_buffer(str(path).encode())
        check(self.lib.rknn_init(ct.byref(self.ctx),encoded,0,8 if profile else 0,None),'init backbone')
        try:
            check(self.lib.rknn_set_core_mask(self.ctx,mask),'set backbone core mask')
            count=self.query(0,IOCount())
            if (count.n_input,count.n_output)!=(1,1):
                raise ValueError('Backbone must have one input and one output')
            attr=self.query(1,TensorAttr(index=0))
            batch=attr.n_elems//(4*96*96)
            if attr.name!=b'pixels' or batch not in (2,3,5) or attr.n_elems!=batch*4*96*96:
                raise ValueError(f'Unexpected backbone input: {attr_dict(attr)}')
            attr_out=self.query(2,TensorAttr(index=0))
            shape=tuple(attr_out.dims[:attr_out.n_dims])
            if attr_out.name!=FEATURE.encode() or shape!=(batch,64,24,24) or attr_out.fmt!=0:
                raise ValueError(f'Expected NCHW feature output: {attr_dict(attr_out)}')
            version=self.query(5,Version())
            self.info={'input':attr_dict(attr),'output':attr_dict(attr_out),'requested_mask':mask,
                       'runtime':version.api_version.decode(),'driver':version.drv_version.decode()}
            self.batch=batch
            self.feature=np.empty(shape,dtype=np.float32)
            self.output=Output(want_float=1,is_prealloc=1,index=0,
                               buf=self.feature.ctypes.data,size=self.feature.nbytes)
        except BaseException:
            self.close()
            raise

    def query(self, command, value):
        check(self.lib.rknn_query(self.ctx,command,ct.byref(value),ct.sizeof(value)),f'backbone query {command}')
        return value

    def prepare(self,pixels):
        if not pixels.flags.c_contiguous or pixels.shape!=(self.batch,4,96,96) or pixels.dtype!=np.float32:
            raise ValueError('Expected a full batch of contiguous FP32 crops')
        return Input(index=0,buf=pixels.ctypes.data,size=pixels.nbytes,pass_through=0,type=0,fmt=0)

    def run(self, descriptor):
        start=perf_counter_ns()
        check(self.lib.rknn_inputs_set(self.ctx,1,ct.byref(descriptor)),'submit backbone input')
        submitted=perf_counter_ns()
        check(self.lib.rknn_run(self.ctx,None),'run backbone')
        ran=perf_counter_ns()
        check(self.lib.rknn_outputs_get(self.ctx,1,ct.byref(self.output),None),'read backbone features')
        check(self.lib.rknn_outputs_release(self.ctx,1,ct.byref(self.output)),'release backbone output')
        end=perf_counter_ns()
        return ((submitted-start)/1e6,(ran-submitted)/1e6,(end-ran)/1e6)

    def profile(self):
        info=self.query(3,Perf())
        if not info.data_len or not info.perf_data:
            raise RuntimeError('Empty RKNN profile')
        return ct.string_at(info.perf_data,info.data_len).decode(errors='replace').rstrip('\0')

    def close(self):
        check(self.lib.rknn_destroy(self.ctx),'destroy backbone')

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()


def errors(actual, reference):
    delta=np.abs(actual-reference)
    return {'mean_abs':float(delta.mean()),'p95_abs':float(np.percentile(delta,95)), 'max_abs':float(delta.max())}


def groups_stats(rows):
    return {key:distribution([r[key] for r in rows]) for key in
            ('total_ms','input_ms','backbone_ms','feature_get_ms','head_ms')}


def check_independence(infer, group, replacement):
    original=infer(group)
    changed={key:value.copy() for key,value in group.items()}
    changed['pixels'][0]=replacement
    modified=infer(changed)
    permutation=np.array([2,0,4,1,3])
    reordered=infer({k:np.ascontiguousarray(v[permutation]) for k,v in group.items()})
    return {'other_slot_max_abs':float(np.max(np.abs(original[1:]-modified[1:]))),
            'changed_slot_max_abs':float(np.max(np.abs(original[0]-modified[0]))),
            'permutation_max_abs':float(np.max(np.abs(original-reordered[np.argsort(permutation)])))}


def benchmark_cpu(arm, groups, repeats, rows):
    session=cpu_session(PROBE/f'models/{arm}_b5.onnx',4)
    for group in groups[:5]:
        session.run(None,group)
    outputs=[]
    for repeat in range(1,repeats+1):
        result=[]
        for i,group in enumerate(groups):
            start=perf_counter_ns()
            offsets,=session.run(None,group)
            total=(perf_counter_ns()-start)/1e6
            rows.append(dict(arm='cpu_'+arm,repeat=repeat,group=i,total_ms=total,input_ms=0,
                             backbone_ms=0,feature_get_ms=0,head_ms=total))
            result.append(offsets)
        outputs.append(np.concatenate(result))
    return outputs


def benchmark_split(precision,mask,args,groups,cpu_reference,rows):
    label=f'{precision}_b5_m{mask}'
    path=HERE/f'backbone_b5_{precision}.rknn'
    session=cpu_session(HERE/'cpu_head_b5.onnx',args.head_threads)
    with Backbone(path,args.library,mask) as backbone:
        prepared=[backbone.prepare(r['pixels']) for r in groups]
        head_feed=[{FEATURE:backbone.feature,'roi':r['roi'],'geo':r['geo']} for r in groups]
        for i in range(5):
            backbone.run(prepared[i]); session.run(None,head_feed[i])
        outputs=[]
        for repeat in range(1,args.repeats+1):
            result=[]
            for i,(inputs,post) in enumerate(zip(prepared,head_feed)):
                begin=perf_counter_ns()
                sent,npu,read=backbone.run(inputs)
                inferred=perf_counter_ns()
                out,=session.run(None,post)
                end=perf_counter_ns()
                if out.shape!=(5,4) or not np.isfinite(out).all():
                    raise ValueError(f'Invalid {label} CPU head output')
                rows.append(dict(arm=label,repeat=repeat,group=i,total_ms=(end-begin)/1e6,input_ms=sent,
                                 backbone_ms=npu,feature_get_ms=read,head_ms=(end-inferred)/1e6))
                result.append(out)
            outputs.append(np.concatenate(result))
        def infer(group):
            backbone.run(backbone.prepare(group['pixels']))
            return session.run(None,{FEATURE:backbone.feature,'roi':group['roi'],'geo':group['geo']})[0]
        controls=[check_independence(infer,groups[i],groups[(i+5)%len(groups)]['pixels'][1]) for i in (0,5,14)]
        numeric=errors(np.stack(outputs),cpu_reference)
        result={'runtime':backbone.info,'offset_error_vs_full_bn_fp32':numeric,'independence':controls,
                'offset_gate_passed':numeric['max_abs']<=args.reference_atol,
                'independence_passed':all(c['other_slot_max_abs']<=1e-5 and c['permutation_max_abs']<=1e-5 and
                                          c['changed_slot_max_abs']>args.reference_atol for c in controls)}
    return label,outputs,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--library',default=str(PROBE.parent/'board/vendor_runtime/librknnrt.so'))
    parser.add_argument('--masks',type=int,nargs='+',choices=(1,7),default=(1,7))
    parser.add_argument('--precisions',nargs='+',choices=('fp16','int8'),default=('fp16','int8'))
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--head-threads',type=int,default=4)
    parser.add_argument('--reference-atol',type=float,default=.005)
    args=parser.parse_args()
    if args.repeats<1 or args.head_threads<1 or args.reference_atol<=0:
        parser.error('repeats, threads and tolerance must be positive')
    data=load(PROBE/'inputs.npz')
    groups=feeds(data,5)
    if len(groups)!=16:
        raise ValueError('Expected sixteen archived R0 groups')
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    outputs={arm:benchmark_cpu(arm,groups,args.repeats,rows) for arm in ('gn','bn')}
    bn_reference=outputs['bn'][0]
    gn_reference=outputs['gn'][0]
    np.testing.assert_allclose(gn_reference,data['expected_fp32_gn_b5'],atol=1e-5,rtol=1e-4)
    report={'completed':False,'prepared_crops':len(data['pixels']),'groups':len(groups),
            'source_model':'models/bn_b5.onnx', 'scope':'Prepared five-crop inputs through NPU backbone and CPU ONNX head. CPU baselines use four threads.',
            'reference_atol':args.reference_atol,'reference':'Archived folded BN FP32 ONNX (same inputs)',
            'bn_vs_gn_fp32_offsets':errors(bn_reference,gn_reference),'head_threads':args.head_threads,
            'environment':environment(),'variants':{}}
    for precision in args.precisions:
        for mask in args.masks:
            label, results, numeric=benchmark_split(precision,mask,args,groups,bn_reference,rows)
            outputs[label]=results
            report['variants'][label]=numeric
            print(label,numeric['offset_error_vs_full_bn_fp32'],numeric['independence'],flush=True)
    report['measurements']={label:groups_stats([r for r in rows if r['arm']==label])
                            for label in dict.fromkeys(row['arm'] for row in rows)}
    with (args.out/'calls.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(args.out/'outputs.npz',**{k:np.stack(v) for k,v in outputs.items()})
    profile=args.out/'profile'; profile.mkdir()
    for precision in args.precisions:
        for mask in args.masks:
            label=f'{precision}_b5_m{mask}'
            with Backbone(HERE/f'backbone_b5_{precision}.rknn',args.library,mask,True) as backbone:
                prepared=backbone.prepare(groups[0]['pixels'])
                for _ in range(6):
                    backbone.run(prepared)
                (profile/f'{label}.log').write_text(backbone.profile())
    report['completed']=True
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for label,result in report['measurements'].items():
        print(label,'total',result['total_ms'],flush=True)
    if not any(v['offset_gate_passed'] and v['independence_passed'] for v in report['variants'].values()):
        raise SystemExit('No split variant passed both numerical gates')


if __name__=='__main__':
    main()
