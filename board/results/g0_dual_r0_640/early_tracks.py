"""Provisional tracked boxes. Only the ordered association thread accesses this history."""
from time import monotonic_ns as now
import numpy as np


def store_tracks(records, queue, stage, frame, ids, boxes, scores):
    item = (frame,ids,boxes,scores)
    if queue is not None:
        for array in item[1:]:
            array.setflags(write=False)
    records.append(item)
    if queue is not None:
        queue.put_nowait((stage,*item))


class EarlyTracks:
    def __init__(self,queue=None):
        self.queue = queue
        self.pending = []
        self.history = {}
        self.coarse = []
        self.first = []

    def remember(self, frame, jobs, ids, boxes):
        for indices, future in jobs:
            self.pending.append((frame, ids[indices], boxes[indices,:4], future))

    def collect(self, frame, cutoff):
        oldest = frame - 3
        self.history = {tid:anchor for tid,anchor in self.history.items() if anchor[0]>=oldest}
        pending = []
        for previous, ids, coarse, future in self.pending:
            if previous < oldest:
                continue
            if not future.done():
                pending.append((previous,ids,coarse,future))
                continue
            fine, chunk = future.result()
            if chunk['end'] > cutoff:
                pending.append((previous,ids,coarse,future))
                continue
            for tid, raw, refined in zip(ids,coarse,fine):
                anchor = self.history.get(tid)
                if anchor is None or previous > anchor[0]:
                    self.history[tid] = (previous,raw,refined)
        self.pending = pending

    def publish(self, shape, boxes, ids, matched, row):
        frame = row['frame']
        track_ids = ids[matched]
        raw = boxes[matched,:4]
        scores = boxes[matched,4]
        store_tracks(self.coarse,self.queue,"coarse",frame,track_ids,raw,scores)
        cutoff = now()
        self.collect(frame,cutoff)
        positions = [i for i,tid in enumerate(track_ids) if tid in self.history]
        output = raw.copy()
        sources = []
        if positions:
            source_frames, coarse, fine = zip(*(self.history[track_ids[i]] for i in positions))
            previous = np.asarray(coarse)
            current = raw[positions]
            shift = ((current[:,:2]+current[:,2:])-(previous[:,:2]+previous[:,2:]))*.5
            h,w = shape
            moved = np.clip(np.asarray(fine)+np.tile(shift,(1,2)),0,[w,h,w,h])
            valid = np.all(moved[:,2:]>moved[:,:2],axis=1)
            keep = np.asarray(positions)[valid]
            output[keep] = moved[valid]
            sources = list(zip(track_ids[keep].tolist(),np.asarray(source_frames)[valid].tolist()))
        store_tracks(self.first,self.queue,"first",frame,track_ids,output,scores)
        published = now()
        row.update(coarse_published=cutoff,first_published=published,first_anchors=sources)
