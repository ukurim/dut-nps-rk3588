"""DUT rear partition. Reuse the validated FP16 buffers and six-head decode."""
from replay_dut import Detector, HERE, check, elapsed, now


class PartitionedDetector(Detector):
    def __init__(self, stack, score, opts, path, head_worker, early_encode):
        if 'output' not in opts:
            raise ValueError('The partitioned rear requires bound native output')
        self.init_buffers(opts,score)
        self.early_encode = early_encode
        self.head_worker = head_worker
        self.front = self.open_part(stack,HERE/'front.rknn',1)
        self.encoder = self.open_part(stack,path/'encode.rknn',2)
        self.heads = (self.open_part(stack,path/'head1.rknn',2),self.open_part(stack,path/'head2.rknn',4))
        self.graph = self.heads[0]
        self.output_owner = {}
        for h in self.heads:
            names = [a.name.decode() for a in h.inputs]
            self.share_features(stack,self.front,h,[name for name in names if name.startswith('rgb_')])
            self.share_features(stack,self.encoder,h,[name for name in names if name.startswith('motion_')])
            self.output_owner.update((a.name.decode(),h) for a in h.outputs)
        for part in (self.front,self.encoder,*self.heads):
            self.bind_host_inputs(stack,part)
        self.init_outputs(stack,self.heads)

    def encode(self):
        graph = self.encoder
        a = now()
        check(graph.lib.rknn_mem_sync(graph.ctx,self.buffers['residual'],1),'sync encoder residual')
        b = now()
        check(graph.lib.rknn_run(graph.ctx,None),'run motion encoder on core 1')
        return a,b,now()

    def run_head(self,head):
        a = now()
        check(head.lib.rknn_mem_sync(head.ctx,self.host_inputs[head,'active'],1),'sync head active')
        b = now()
        check(head.lib.rknn_run(head.ctx,None),'run partitioned head')
        return a,b,now()

    def execute(self,front=None,*,encoding=None):
        front_sync,front_npu,*front_span = self.prefix() if front is None else front
        a,b,c = self.encode() if encoding is None else encoding
        heads_started = now()
        other = self.head_worker.submit(self.run_head,self.heads[1])
        t,h1,h1_end = self.run_head(self.heads[0])
        u,h2,h2_end = other.result()
        d = now()
        for name,(memory,*_) in self.bound_outputs.items():
            head = self.output_owner[name]
            check(head.lib.rknn_mem_sync(head.ctx,memory,2),'sync partitioned head output')
        end = now()
        head_elapsed = elapsed(heads_started,d)
        return dict(input_sync_ms=front_sync+elapsed(a,b)+elapsed(t,h1)+elapsed(u,h2),
                    npu_ms=front_npu+elapsed(b,c)+head_elapsed, front_npu_ms=front_npu,
                    rear_npu_ms=elapsed(b,c)+head_elapsed, output_read_ms=elapsed(d,end),
                    g0_submit_to_heads_ms=elapsed(front_span[0],end)+front_sync,front_run_ns=front_span,
                    rear_run_ns=[h1,h1_end], encoder_run_ns=[b,c], other_head_run_ns=[h2,h2_end],
                    encode_ms=elapsed(b,c), head1_ms=elapsed(h1,h1_end), head2_ms=elapsed(h2,h2_end),
                    head_overlap_ms=max(0.,elapsed(max(h1,h2),min(h1_end,h2_end))),
                    encode_with_front_ms=max(0.,elapsed(max(b,front_span[0]),min(c,front_span[1]))))
