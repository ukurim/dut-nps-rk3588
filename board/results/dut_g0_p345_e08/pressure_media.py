"""Retimestamp the same single-track MP4 by changing timescales, preserving H.264 packets."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import struct
import subprocess


def boxes(data, start, end):
    while start < end:
        size, key = struct.unpack_from('>I4s', data, start)
        if size < 8 or start + size > end:
            raise ValueError(f'Unsupported MP4 box {key!r}, size {size}')
        yield key, start + 8, start + size
        start += size


def retime(data, ratio):
    def scale(start):
        version = data[start]
        if version not in (0, 1):
            raise ValueError('Unsupported MP4 time header')
        offset = start + (20 if version else 12)
        hz, = struct.unpack_from('>I', data, offset)
        hz *= ratio
        if hz.denominator != 1:
            raise ValueError('Timescale does not divide exactly')
        struct.pack_into('>I', data, offset, hz.numerator)
    for kind, start, end in boxes(data, 0, len(data)):
        if kind != b'moov':
            continue
        tracks = 0
        for kind, start, end in boxes(data, start, end):
            if kind == b'mvhd':
                scale(start)
            if kind != b'trak':
                continue
            tracks += 1
            for kind, start, end in boxes(data, start, end):
                if kind == b'mdia':
                    for key, begin, _ in boxes(data, start, end):
                        if key == b'mdhd':
                            scale(begin)
        if tracks != 1:
            raise ValueError('Expected one video track')
    return data


def packets(path):
    return json.loads(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_streams',
        '-show_data_hash','sha256','-show_entries','packet=pts,data_hash:stream=time_base,r_frame_rate',
        '-of','json',str(path),
    ]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('target', type=Path)
    p.add_argument('hz', type=int)
    a = p.parse_args()
    original = packets(a.source)
    input_hz = Fraction(original['streams'][0]['r_frame_rate'])
    a.target.write_bytes(retime(bytearray(a.source.read_bytes()), a.hz / input_hz))
    changed = packets(a.target)
    assert Fraction(changed['streams'][0]['r_frame_rate']) == a.hz
    assert changed['packets'] == original['packets']
