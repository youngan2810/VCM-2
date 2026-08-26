#!/usr/bin/env python3
"""Preflight the bundled DCVC-RT architecture and optional official checkpoints."""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vcm_training.upstream import configure_dcvc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image-ckpt')
    ap.add_argument('--video-ckpt')
    args = ap.parse_args()

    DMCI, DMC, get_state_dict, _, _ = configure_dcvc(ROOT / 'dcvc_rt')
    image = DMCI()
    video = DMC()

    print('Bundled DCVC-RT import: PASS')
    print('DMCI params:', sum(p.numel() for p in image.parameters()))
    print('DMC params :', sum(p.numel() for p in video.parameters()))
    print('QP count   :', image.get_qp_num())
    print('DMC q rows :', video.q_encoder.shape[0])
    assert image.get_qp_num() == 64
    assert video.q_encoder.shape[0] >= 72

    if bool(args.image_ckpt) != bool(args.video_ckpt):
        raise SystemExit('Provide both --image-ckpt and --video-ckpt, or neither.')
    if args.image_ckpt:
        i_state = get_state_dict(args.image_ckpt)
        p_state = get_state_dict(args.video_ckpt)
        image.load_state_dict(i_state, strict=True)
        video.load_state_dict(p_state, strict=True)
        print('Official DMCI checkpoint strict load: PASS')
        print('Official DMC checkpoint strict load : PASS')
        print('Image state keys:', len(i_state))
        print('Video state keys:', len(p_state))

    print('FULL SOURCE MODEL PREFLIGHT: PASS')


if __name__ == '__main__':
    main()
