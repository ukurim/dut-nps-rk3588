"""Measure one compressed DUT stream at controlled packet intervals, with a drain-only sink."""
import argparse
import json
from pathlib import Path
from time import monotonic_ns, sleep

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst


def profile(video, parser, fps):
    Gst.init(None)
    pipeline = Gst.parse_launch(
        f'filesrc name=source ! qtdemux ! {parser} ! mppvideodec name=decoder arm-afbc=false format=NV12 '
        '! video/x-raw(memory:DMABuf),format=NV12 ! fakesink sync=false async=false')
    pipeline.get_by_name('source').set_property('location', str(video))
    decoder = pipeline.get_by_name('decoder')
    ingest, delivered = [], []
    def record_in(pad, info):
        buffer = info.get_buffer()
        if buffer is None or buffer.pts == Gst.CLOCK_TIME_NONE:
            return Gst.PadProbeReturn.OK
        if ingest and fps:
            target = ingest[0][1] + round(len(ingest) * 1e9 / fps)
            delta = (target-monotonic_ns()) / 1e9
            if delta > 0:
                sleep(delta)
        ingest.append([buffer.pts, monotonic_ns()])
        return Gst.PadProbeReturn.OK

    def record_out(pad, info):
        buffer = info.get_buffer()
        delivered.append([buffer.pts, monotonic_ns()])
        return Gst.PadProbeReturn.OK

    decoder.get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER, record_in)
    decoder.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER, record_out)
    try:
        assert pipeline.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE
        msg = pipeline.get_bus().timed_pop_filtered(25*Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        if msg is None:
            raise RuntimeError('Timed out while draining decoder')
        if msg.type == Gst.MessageType.ERROR:
            raise RuntimeError(str(msg.parse_error()))
    finally:
        pipeline.set_state(Gst.State.NULL)
    assert len(ingest)==len(delivered)==100
    assert [p for p,t in ingest] == [p for p,t in delivered]
    return dict(source=str(video), input_fps=fps, ingest=ingest, delivered=delivered)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video', type=Path)
    cli.add_argument('parser', choices=('mpeg4videoparse','h264parse'))
    cli.add_argument('fps', type=float)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    data = profile(args.video.resolve(), args.parser, args.fps)
    args.out.write_text(json.dumps(data,indent=2)+'\n')
