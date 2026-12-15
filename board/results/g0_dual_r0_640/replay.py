import argparse
import ctypes as C
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import monotonic_ns as now

from early_tracks import EarlyTracks, store_tracks
from models import G0, Refiner, HERE, ROOT, WEIGHTS, cv2, np, verify_pair

ptr = C.c_void_p
integer = C.c_int
Ready = C.CFUNCTYPE(None)

class MotionTrace(C.Structure):
    _fields_ = ([(name,C.c_int64) for name in (
        'pyramid_end','flow_end','selection_end','affine_ready','residual_start','residual_done','tracker_done')]
        + [('residual_marks',C.c_int64*8),('corner_ms',C.c_double),('reuse_gate_ms',C.c_double)]
        + [(name,C.c_int32) for name in ('previous_points','tracked_points','inliers','refreshed')])

    def record(self):
        return {key:(list(self.residual_marks) if key=='residual_marks' else getattr(self,key))
                for key,_ in self._fields_}


class Board:
    capture_library = HERE/'capture_track_early.so'
    motion_policy = None
    def __init__(self,cv_threads=2,overlap_corners=False,lk_input="rgb",profile_motion=False,residual_kernel="opencv"):
        if lk_input not in ("rgb","y","rga"):
            raise ValueError("Unknown LK input")
        if residual_kernel not in ("opencv","affine","area4","both"):
            raise ValueError("Unknown residual kernel")
        self.g0_prepare = 'original'
        self.lk_input = lk_input
        self.lib = C.CDLL(str(self.capture_library))
        self.lib.mot_error.restype = C.c_char_p
        for name,args in {
            'mot_open':[C.POINTER(ptr),C.c_char_p], 'mot_start_window':[ptr,C.c_char_p,integer,integer],
            'mot_next_at':[ptr,integer,ptr,ptr,C.POINTER(ptr)], 'mot_window_times':[ptr,integer,ptr],
            'motion_run_timed':[ptr,ptr,integer,integer,ptr,ptr,ptr,C.POINTER(C.c_int64),Ready],
            'motion_sample_ref':[ptr], 'motion_sample_unref':[ptr],
            'track_run':[ptr,ptr,integer,C.c_double,ptr,ptr],
            'nms_decoded':[ptr,integer,integer,ptr,C.POINTER(integer)],
        }.items():
            getattr(self.lib,name).argtypes = args
        self.motion_traces = [] if profile_motion else None
        if profile_motion:
            self.lib.motion_run_profiled.argtypes = self.lib.motion_run_timed.argtypes + [C.POINTER(MotionTrace)]
        self.lib.motion_sample_unref.restype = None
        for name in ('motion_open','track_open','motion_sample_ref'):
            getattr(self.lib,name).restype = ptr
        for name in ('mot_close','track_close','motion_close'):
            getattr(self.lib,name).argtypes = [ptr]
            getattr(self.lib,name).restype = None
        self.lib.decode_level.argtypes = [ptr,ptr,integer,integer,ptr,ptr,ptr,integer]
        self.lib.decode_level.restype = None
        self.capture = ptr()
        self.call('mot_open',C.byref(self.capture),None)
        self.lib.opencv_threads(cv_threads)
        self.motion = self.lib.motion_open()
        self.lib.motion_kernels.argtypes = [ptr,integer,integer]
        self.lib.motion_kernels.restype = None
        self.lib.motion_kernels(self.motion,int(residual_kernel in ("affine","both")),
                                int(residual_kernel in ("area4","both")))
        if lk_input=="rga":
            self.lib.motion_use_rga.argtypes = [ptr]
            self.lib.motion_use_rga.restype = None
            self.lib.motion_use_rga(self.motion)
        self.lib.motion_overlap_corners.argtypes = [ptr,integer]
        self.lib.motion_overlap_corners.restype = None
        self.lib.motion_overlap_corners(self.motion,int(overlap_corners))
        self.motion_jobs = []
        self.tracker = self.lib.track_open()

    def call(self,name,*args):
        if getattr(self.lib,name)(*args):
            raise RuntimeError(self.lib.mot_error().decode())

    def configure_input(self,g0,path):
        if path not in ('original','cpu-roi','rga'):
            raise ValueError('Unknown G0 preparation')
        if path!='original' and g0.rgb_input!='dma':
            raise ValueError('The selected G0 preparation requires DMA input')
        self.g0_prepare = path
        g0._padding_geometry = None
        if path=='rga':
            mem = g0.front.memory.contents
            if mem.offset!=0:
                raise ValueError('Expected a G0 DMA buffer at offset zero')
            self.rga_input = ptr()
            self.lib.g0_bind_rga.argtypes = [integer,integer,C.POINTER(ptr)]
            self.lib.g0_unbind_rga.argtypes = [ptr]
            self.lib.g0_unbind_rga.restype = None
            self.lib.g0_prepare_rga.argtypes = [ptr,ptr,integer,ptr]
            self.call('g0_bind_rga',mem.fd,g0.input_pixels.nbytes,C.byref(self.rga_input))

    def pull(self,slot):
        dims,stamps,address = (integer*2)(), (C.c_longlong*4)(), ptr()
        self.call('mot_next_at',self.capture,slot,dims,stamps,C.byref(address))
        rgb = np.ctypeslib.as_array(C.cast(address,C.POINTER(C.c_uint8)),shape=(*dims,3))
        return rgb,tuple(stamps)

    def residual(self,rgb,early,sample=None):
        start = now()
        affine = np.empty((2,3),np.float64)
        plane = np.empty((160,160),np.uint8)
        gray_ready = C.c_int64()
        @Ready
        def ready():
            early.gray_ready = gray_ready.value
            early.set_result((affine,plane,start,now()))
        try:
            args = (self.motion,rgb.ctypes.data,*rgb.shape[:2],sample,affine.ctypes.data,
                    plane.ctypes.data,C.byref(gray_ready),ready)
            if self.motion_traces is None:
                self.call('motion_run_timed',*args)
            else:
                trace = MotionTrace()
                self.call('motion_run_profiled',*args,C.byref(trace))
                # The corner refresh and the residual task are both complete at this point.
                self.motion_traces.append(trace)
        except BaseException as exc:
            if not early.done():
                early.set_exception(exc)
            raise
        finally:
            if sample:
                self.lib.motion_sample_unref(sample)
        return now()

    def detect(self,g0,motion,slot,observe=None):
        rgb,(pts,ingress,decoded,pulled) = self.pull(slot)
        frame = round(pts*30/1e9)+1
        ready = now()
        early = Future()
        sample = self.lib.motion_sample_ref(self.capture) if self.lk_input in ("y","rga") else None
        try:
            job = motion.submit(self.residual,rgb,early,sample)
        except BaseException:
            if sample:
                self.lib.motion_sample_unref(sample)
            raise
        self.motion_jobs.append(job)
        start = now()
        path = self.g0_prepare
        if path=='rga':
            self.call('g0_prepare_rga',self.capture,self.rga_input,g0.front.memory.contents.fd,g0.input_pixels.ctypes.data)
        else:
            g0.prepare_rgb(rgb,direct=path=='cpu-roi')
        input_ready = now()
        prefix = g0.front.run({'image':g0.input_pixels})
        front_end = now()
        affine,plane,lk_start,lk_end = early.result()
        joined = now()
        feed = g0.suffix(prefix,plane)
        tail_end = now()
        boxes,error = self.decode(g0,feed,rgb.shape[:2])
        coarse = now()
        row = dict(frame=frame,pts_ns=pts,ingress=ingress,decoded=decoded,pulled=pulled,ready=ready,
                   prefix_start=start,g0_input_ready=input_ready,prefix_end=front_end,lk_start=lk_start,lk_end=lk_end,joined=joined,
                   gray_ready=early.gray_ready,suffix_end=tail_end,coarse=coarse,detections=len(boxes),decoder_validation=error)
        if observe is not None:
            observe(frame,affine,plane,boxes)
        return rgb,affine,boxes,row

    def decode(self,g0,feed,shape):
        def nms(decoded_heads):
            assert decoded_heads.flags.c_contiguous and decoded_heads.shape==(1,5,33600)
            proposals = np.empty((300,5),np.float32)
            n = integer()
            self.call('nms_decoded',decoded_heads.ctypes.data,*shape,proposals.ctypes.data,C.byref(n))
            return proposals[:n.value]
        error = None
        if g0.decoder_mode=='onnx':
            boxes = nms(g0.decoder.run(None,feed)[0])
        else:
            offset = 0
            for level,sigmoid,exponential in g0.levels:
                stride = 2**level
                grid = 640//stride
                self.lib.decode_level(feed[f'reg_p{level}'].ctypes.data,feed[f'cls_p{level}'].ctypes.data,
                                      grid,stride,sigmoid.ctypes.data,exponential.ctypes.data,g0.scratch.ctypes.data,offset)
                offset += grid*grid
            boxes = nms(g0.scratch)
            if g0.decoder_mode=='verify':
                real = {k:(v.astype(np.float32)-g0.attrs[k].zp)*g0.attrs[k].scale for k,v in feed.items()}
                reference = nms(g0.decoder.run(None,real)[0])
                assert boxes.shape==reference.shape,(boxes.shape,reference.shape)
                # Stable ordering is also required for a downstream source-row ID.
                error = np.max(np.abs(boxes-reference),axis=0).tolist() if len(boxes) else [0.]*5
                assert max(error[:4])<.005 and error[4]<1e-5,error
        return boxes,error

    def close(self):
        if getattr(self,'rga_input',None):
            self.lib.g0_unbind_rga(self.rga_input)
        self.lib.track_close(self.tracker)
        self.lib.motion_close(self.motion)
        self.lib.mot_close(self.capture)

class R0Budget:
    """Admission runs in the single ordered association thread. A batch holds up to five boxes."""
    def __init__(self,batches,priority="oldest"):
        if priority not in ("oldest","score"):
            raise ValueError("Unknown R0 refresh priority")
        self.priority = priority
        if batches not in (2,4):
            raise ValueError('R0 budget must be 2 or 4 batches')
        self.batches = batches
        self.pending = []
        self.last_refresh = {}

    def select(self,eligible,ids,scores,row):
        self.pending = [job for job in self.pending if not job.done()]
        slots = 5*max(0,self.batches-len(self.pending))
        frame = row['frame']
        # Reacquired IDs whose history expired receive the same treatment as a new ID.
        self.last_refresh = {tid:f for tid,f in self.last_refresh.items() if frame-f<=120}
        first = [idx for idx in eligible if ids[idx] not in self.last_refresh]
        limit = max(slots,len(first))
        if len(eligible)>limit:
            known = [idx for idx in eligible if ids[idx] in self.last_refresh]
            known.sort(key=lambda idx:(self.last_refresh[ids[idx]],-scores[idx],ids[idx]))
            remaining = limit-len(first)
            if self.priority=="score" and remaining>2:
                # Reserve two of the available slots for older tracks, then refresh high-score boxes.
                known[2:] = sorted(known[2:],key=lambda idx:(-scores[idx],self.last_refresh[ids[idx]],ids[idx]))
            selected = np.sort(np.asarray(first+known[:remaining],dtype=np.intp))
        else:
            selected = eligible
        for idx in selected:
            self.last_refresh[ids[idx]] = frame
        row.update(pending_batches=len(self.pending),budget_boxes=slots,first_required=len(first),
                   mandatory_overflow=max(0,len(first)-slots))
        return selected

class Publish:
    def __init__(self,board,refiners,mode,budget=None,early_tracks=False,track_queue=None):
        self.board = board
        self.refiners = refiners
        self.split_counts = ()
        self.mode = mode
        self.anchors = {}
        self.budget = budget
        self.track_queue = track_queue
        self.early = EarlyTracks(track_queue) if early_tracks else None
        self.first_refresh = True
        self.frames = []
        self.tracks = []

    def match(self,shape,affine,boxes,row):
        ids = np.zeros(len(boxes),np.int64)
        self.board.call('track_run',self.board.tracker,boxes.ctypes.data,len(boxes),row['pts_ns']/1e9,
                        affine.ctypes.data,ids.ctypes.data)
        matched = np.flatnonzero(ids>0)
        assert len(np.unique(ids[matched]))==len(matched)
        eligible = matched[boxes[matched,4]>=.05][:64]
        return ids,matched,eligible

    def associate(self,rgb,affine,boxes,row):
        frame = row['frame']
        ids,matched,eligible = self.match(rgb.shape[:2],affine,boxes,row)
        associated = now()
        if self.early:
            self.early.publish(rgb.shape[:2],boxes,ids,matched,row)
        selected = self.budget.select(eligible,ids,boxes[:,4],row) if self.budget else eligible
        refresh = bool(len(selected) and (self.mode=='full' or self.first_refresh or frame%2==1))
        start = now()
        jobs = []
        if refresh:
            self.first_refresh = False
            size = len(selected)//2 if len(selected) in self.split_counts else 5
            for batch,offset in enumerate(range(0,len(selected),size)):
                idx = selected[offset:offset+size]
                lane = batch%2
                r = self.refiners[lane]
                multi_batch_lane = len(selected)>10+lane*5
                jobs.append((idx,r.submit_chunk(rgb,np.ascontiguousarray(boxes[idx,:4]),multi_batch_lane)))
        if self.early:
            self.early.remember(frame,jobs,ids,boxes)
        if self.budget:
            self.budget.pending.extend(job for _,job in jobs)
        row.update(associated=associated,submitted=start if refresh else None,eligible=len(eligible))
        skipped = set(eligible)-set(selected) if self.budget else set()
        return rgb.shape[:2],boxes,ids,matched,jobs,row,skipped

    def finish(self,association_job):
        shape,boxes,ids,matched,jobs,row,skipped = association_job.result()
        frame = row['frame']
        chunks = []
        published = boxes[matched,:4].copy()
        ranks = {idx:j for j,idx in enumerate(matched)}
        fresh = set()
        for indices,job in jobs:
            fine,chunk = job.result()
            chunks.append(dict(chunk,track_ids=ids[indices].tolist()) if self.early else chunk)
            for idx,box in zip(indices,fine):
                tid = int(ids[idx])
                self.anchors[tid] = (boxes[idx,:4].copy(),box.copy(),frame)
                published[ranks[idx]] = box
                fresh.add(idx)
        carried = 0
        ages = []
        for j,idx in enumerate(matched):
            if idx in fresh:
                continue
            anchor = self.anchors.get(int(ids[idx]))
            if anchor and ((self.mode=='odd' and not jobs) or
                           (idx in skipped and 0<frame-anchor[2]<=3)):
                coarse,fine,_ = anchor
                delta = (boxes[idx,:2]+boxes[idx,2:4]-coarse[:2]-coarse[2:])/2
                h,w = shape
                transported = np.clip(fine+np.tile(delta,2),0,[w,h,w,h])
                if idx in skipped and np.any(transported[2:]<=transported[:2]):
                    continue
                published[j] = transported
                carried += 1
                if idx in skipped:
                    ages.append(frame-anchor[2])
        store_tracks(self.tracks,self.track_queue,"final",frame,ids[matched],published,boxes[matched,4].copy())
        end = now()
        row.update(end=end,refined=len(fresh),carried=carried,tracks=len(matched),chunks=chunks)
        if self.budget:
            row.update(carry_ages=ages,skipped_coarse=len(skipped)-carried)
        self.frames.append(row)

class BatchedPublish(Publish):
    def initial_boxes(self,boxes,matched,row):
        return boxes[matched,:4].copy()

    def write_final(self,shape,boxes,ids,matched,jobs,published,row):
        store_tracks(self.tracks,self.track_queue,'final',row['frame'],ids[matched],published,boxes[matched,4].copy())

    def finish(self,association_job):
        shape,boxes,ids,matched,jobs,row,skipped=association_job.result()
        frame=row['frame']
        published=self.initial_boxes(boxes,matched,row)
        chunks=[]
        refined=0
        for indices,job in jobs:
            fine,chunk=job.result()
            tids=ids[indices]
            chunks.append(dict(chunk,track_ids=tids.tolist()) if self.early else chunk)
            published[np.searchsorted(matched,indices)]=fine
            if self.budget or self.mode=='odd':
                self.anchors.update((tid,(raw,box,frame)) for tid,raw,box in zip(tids,boxes[indices,:4],fine))
            refined+=len(indices)
        candidates=matched if self.mode=='odd' and not jobs else sorted(skipped)
        indices=[]; anchors=[]
        for idx in candidates:
            anchor=self.anchors.get(ids[idx])
            if anchor is not None and (self.mode=='odd' or 0<frame-anchor[2]<=3):
                indices.append(idx)
                anchors.append(anchor)
        ages=[]
        carried=0
        if indices:
            raw,fine,previous=zip(*anchors)
            current=boxes[indices,:4]
            raw=np.asarray(raw)
            delta=(current[:,:2]+current[:,2:]-raw[:,:2]-raw[:,2:])*.5
            h,w=shape
            moved=np.clip(np.asarray(fine)+np.tile(delta,(1,2)),0,[w,h,w,h])
            keep=np.all(moved[:,2:]>moved[:,:2],axis=1) if self.budget else np.ones(len(moved),bool)
            published[np.searchsorted(matched,np.asarray(indices)[keep])]=moved[keep]
            carried=int(np.count_nonzero(keep))
            if self.budget:
                ages=(frame-np.asarray(previous)[keep]).tolist()
        self.write_final(shape,boxes,ids,matched,jobs,published,row)
        row.update(end=now(),refined=refined,carried=carried,tracks=len(matched),chunks=chunks)
        if self.budget:
            row.update(carry_ages=ages,skipped_coarse=len(skipped)-carried)
        self.frames.append(row)


def run(g0,refiners,short,mode,out,count,*,source=None,detector_cpu='auto',cv_threads=2,overlap_corners=False,lk_input="rgb",keep_all=False,observe=None,budget_batches=None,budget_priority="oldest",early_tracks=False,track_queue=None,publisher_class=None,profile_motion=False,residual_kernel="opencv",skip_corner_grid=False,g0_prepare="original",r0_split_at=None):
    """Optional track_queue receives (stage, frame, ids, xyxy, scores) in memory."""
    if budget_batches is not None and mode!="full":
        raise ValueError("The load budget applies to full-frequency R0")
    if budget_batches is None and budget_priority!="oldest":
        raise ValueError("R0 refresh priority requires a batch budget")
    split_counts = (r0_split_at,) if isinstance(r0_split_at, int) else tuple(r0_split_at or ())
    if split_counts:
        if any(n not in (4,6) for n in split_counts) or budget_batches is not None:
            raise ValueError("Equal split supports 4 or 6 boxes with unrestricted batch admission")
        models = ['small' if n==4 else 'three' for n in split_counts]
        if len(refiners)!=2 or any(getattr(ref,model,None) is None for model in models for ref in refiners):
            raise ValueError("Both R0 workers need the requested small-batch model")
    budget = R0Budget(budget_batches,budget_priority) if budget_batches is not None else None
    if publisher_class is None:
        publisher_class = BatchedPublish if budget is not None else Publish
    board = Board(cv_threads,overlap_corners,lk_input,profile_motion,residual_kernel)
    publish = publisher_class(board,refiners,mode,budget,early_tracks,track_queue)
    publish.split_counts = split_counts
    if source is None:
        source = HERE.parent/'p2_residual_quality_20261121'/('UAVSwarm-'+short+'.mp4')
    clean = lambda p: int(p.read_text().strip())
    frequency = Path('/sys/class/devfreq/fdab0000.npu/cur_freq')
    freq_at_start = clean(frequency)
    allowed = os.sched_getaffinity(0)
    if detector_cpu not in ('auto','big'):
        raise ValueError('Unknown detection-thread CPU group')
    try:
        board.configure_input(g0,g0_prepare)
        if skip_corner_grid:
            board.lib.motion_skip_corner_grid.argtypes = [ptr]
            board.lib.motion_skip_corner_grid.restype = None
            board.lib.motion_skip_corner_grid(board.motion)
        with ThreadPoolExecutor(1) as motion, ThreadPoolExecutor(1) as tracking, ThreadPoolExecutor(1) as ordered:
            if detector_cpu=='big':
                for pool in (motion,tracking,ordered):
                    pool.submit(lambda: None).result()
            board.call('mot_start_window',board.capture,bytes(source),count,int(g0.decoder_mode!='verify' and not keep_all))
            if detector_cpu=='big':
                # RK3588 CPUs 4..7 are Cortex-A76. Only set the calling detection thread.
                big = allowed.intersection(range(4,8))
                if not big:
                    raise RuntimeError('No RK3588 performance core available in the current CPU set')
                os.sched_setaffinity(0,big)
            held = deque()
            last = 0
            ordinal = 0
            while last < count:
                slot_wait_start = now()
                slot_pending = False
                if len(held)==3:
                    previous = held.popleft()
                    slot_pending = not previous.done()
                    previous.result()
                slot_wait_end = now()
                data = board.detect(g0,motion,ordinal%3,observe)
                data[-1].update(slot_wait_start=slot_wait_start,slot_wait_end=slot_wait_end,slot_pending=slot_pending)
                frame = data[-1]['frame']
                assert last < frame <= count
                last = frame
                association = tracking.submit(publish.associate,*data)
                held.append(ordered.submit(publish.finish,association))
                ordinal += 1
            for job in held:
                job.result()
        source_times = np.empty((count,4),np.int64)
        board.call('mot_window_times',board.capture,count,source_times.ctypes.data)
        frames = publish.frames
        assert len(frames)==len(board.motion_jobs)
        if keep_all:
            assert [r['frame'] for r in frames]==list(range(1,count+1))
        for row,job in zip(frames,board.motion_jobs):
            row['motion_worker_done'] = job.result()
            assert row['motion_worker_done'] >= row['lk_end']
        if profile_motion:
            assert len(board.motion_traces)==len(frames)
            for row,trace in zip(frames,board.motion_traces):
                row['motion_profile'] = trace.record()
        np.testing.assert_allclose(source_times[:,0]*30/1e9,np.arange(count),atol=.01,rtol=0)
        assert all(int(source_times[row['frame']-1,1])==row['ingress'] for row in frames)
        assert all(r['tracks']>=r['refined'] for r in frames)
        record = dict(motion_profiled=profile_motion,weights=str(WEIGHTS),source=str(source),source_frames=count,
                      freq_hz=[freq_at_start,clean(frequency)],g0_mask=1,r0_masks=[2,4],mode=mode,decoder=g0.decoder_mode,g0_rgb_input=g0.rgb_input,
                      lk_input=lk_input,residual_kernel=residual_kernel,ingress_policy='all' if keep_all or g0.decoder_mode=='verify' else 'latest',
                      early_tracks=early_tracks,final_publisher=type(publish).__name__,r0_budget_batches=budget_batches,r0_budget_priority=budget_priority,r0_three_batch=bool(refiners[0].three),r0_small_batch=bool(refiners[0].small),r0_head_threads=[r.head_threads for r in refiners],cv_threads=cv_threads,overlap_corners=overlap_corners,detector_cpu=detector_cpu,independent_tracking=True,early_residual=True,source_times_ns=source_times.tolist(),frames=frames)
        record['g0_prepare'] = g0_prepare
        record['skip_corner_grid'] = skip_corner_grid
        if board.motion_policy is not None:
            record['lk_policy'] = board.motion_policy
            record['skip_corner_grid'] = skip_corner_grid or board.motion_policy['skip_corner_grid']
        record['r0_backend'] = getattr(refiners[0],'backend','custom')
        record['r0_crop'] = getattr(refiners[0],'crop_kernel','custom')
        record['r0_split_at'] = r0_split_at
        record.update(getattr(publish,'configuration',{}))
        out.with_suffix('.json').write_text(json.dumps(record)+'\n')
        streams = [('.mot',publish.tracks)]
        if publish.early:
            streams.extend([('.coarse.mot',publish.early.coarse),('.first.mot',publish.early.first)])
        for suffix,tracks in streams:
            with out.with_suffix(suffix).open('w') as f:
                for frame,ids,boxes,scores in tracks:
                    for tid,(x1,y1,x2,y2),s in zip(ids,boxes,scores):
                        print(f'{frame},{tid},{x1:.3f},{y1:.3f},{x2-x1:.3f},{y2-y1:.3f},{s:.5f},-1,-1,-1',file=f)
        print(short,mode,len(frames),sum(r['refined'] for r in frames),flush=True)
    finally:
        if detector_cpu=='big':
            os.sched_setaffinity(0,allowed)
        # A failed batch can leave its sibling holding an RGB DMA slot.
        # Each single-worker executor reaches this fence after all submitted crops.
        for refiner in refiners:
            refiner.pool.submit(lambda: None).result()
        board.close()

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--frames',type=int,default=120,choices=range(1,121),metavar='1..120')
    parser.add_argument('--seq',nargs='+',default=['39','07','87'],choices=['39','07','87'])
    parser.add_argument('--modes',nargs='+',default=['full','odd'],choices=['full','odd'])
    parser.add_argument('--decoder',choices=['onnx','sparse','verify'],default='onnx')
    parser.add_argument('--g0-input',choices=['api','dma','passthrough'],default='api')
    parser.add_argument('--g0-prepare',choices=['original','cpu-roi','rga'],default='original',
                        help='Prepare RGB with the original canvas, a CPU canvas ROI, or RGA directly from NV12. The latter two require DMA.')
    parser.add_argument('--detector-cpu',choices=['auto','big'],default='auto')
    parser.add_argument('--cv-threads',type=int,choices=[2,4],default=2)
    parser.add_argument('--overlap-corners',action='store_true')
    parser.add_argument('--skip-corner-grid',action='store_true',help='Skip the redundant one-pixel distance check for integer LK corner candidates')
    parser.add_argument('--lk-input',choices=['rgb','y','rga'],default='rgb')
    parser.add_argument('--r0-head-threads',choices=[1,2],type=int,default=2)
    parser.add_argument('--r0-backend',choices=['python','cpp'],default='python',help='Execution backend for each R0 crop batch')
    parser.add_argument('--r0-crop',choices=['original','neon'],default='original',help='R0 sampling maps and FP16 input packing kernel')
    parser.add_argument('--r0-small-batch',action='store_true')
    parser.add_argument('--r0-three-batch',action='store_true',help='Use B2 for 1-2 and B3 for exactly 3 crops')
    parser.add_argument('--r0-split-at',type=int,choices=(4,6),help='Split exactly this many candidates evenly over both workers')
    parser.add_argument('--r0-batch-budget',choices=(2,4),type=int,help='Full-frequency load budget across both R0 workers')
    parser.add_argument('--r0-budget-priority',choices=('oldest','score'),default='oldest')
    parser.add_argument("--early-tracks",action="store_true",help="Publish provisional ID boxes immediately after association")
    publication = parser.add_mutually_exclusive_group()
    publication.add_argument("--batch-publish",dest="publisher_class",action="store_const",const=BatchedPublish,
                             help="Batch fresh and carried final boxes (automatic with an R0 batch budget)")
    publication.add_argument("--scalar-publish",dest="publisher_class",action="store_const",const=Publish,
                             help="Use the original per-box publisher for comparisons")
    parser.add_argument("--profile-motion",action="store_true",help="Record per-frame LK and registered residual milestones")
    parser.add_argument("--residual-kernel",choices=["opencv","affine","area4","both"],default="both",
                        help="640 residual implementation; use opencv to reproduce the original baseline")
    args = parser.parse_args()
    if args.g0_prepare!='original' and args.g0_input!='dma':
        parser.error('--g0-prepare cpu-roi and rga require --g0-input dma')
    if args.r0_batch_budget and args.modes!=['full']:
        parser.error('--r0-batch-budget requires --modes full')
    if args.r0_budget_priority!='oldest' and args.r0_batch_budget is None:
        parser.error('--r0-budget-priority score requires --r0-batch-budget')
    args.out.mkdir(exist_ok=False)
    cv2.setNumThreads(args.cv_threads)
    g0 = G0(args.decoder,args.g0_input)
    refiners = [Refiner(mask,args.r0_head_threads,args.r0_small_batch,args.r0_three_batch,args.r0_backend,args.r0_crop) for mask in (2,4)]
    try:
        (args.out/'verification.json').write_text(json.dumps(verify_pair(refiners))+'\n')
        warm = np.full((640,640,3),114,np.uint8)
        heads = g0.suffix(g0.prefix(warm),np.zeros((160,160),np.uint8))
        g0.decoder.run(None,{k:(v.astype(np.float32)-g0.attrs[k].zp)*g0.attrs[k].scale
                             if v.dtype==np.int8 else v for k,v in heads.items()})
        for mode in args.modes:
            for seq in args.seq:
                run(g0,refiners,seq,mode,args.out/(seq+'_'+mode),args.frames,detector_cpu=args.detector_cpu,
                    cv_threads=args.cv_threads,overlap_corners=args.overlap_corners,lk_input=args.lk_input,budget_batches=args.r0_batch_budget,budget_priority=args.r0_budget_priority,early_tracks=args.early_tracks,
                    publisher_class=args.publisher_class,profile_motion=args.profile_motion,residual_kernel=args.residual_kernel,
                    skip_corner_grid=args.skip_corner_grid,g0_prepare=args.g0_prepare,r0_split_at=args.r0_split_at)
    finally:
        for r in refiners: r.close()
        g0.close()
