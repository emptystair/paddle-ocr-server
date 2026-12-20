#!/usr/bin/env python3
"""Append GPU ArgMax + ReduceMax (or TopK) to a PaddleOCR recognition ONNX model.

Instead of copying the full (B, T, V) softmax probability tensor (e.g. V=18385,
3.4–28 MB per crop) over PCIe and scanning it twice on CPU, the model outputs
only (pred_idxs: [B, T], pred_probs: [B, T]) (~1–5 KB per crop).
"""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def add_gpu_argmax(src_path: Path, dst_path: Path, mode: str = "argmax") -> None:
    model = onnx.load(str(src_path))
    graph = model.graph

    if len(graph.output) != 1:
        raise ValueError(f"Expected 1 graph output, found {len(graph.output)}")

    orig_out = graph.output[0]
    orig_name = orig_out.name
    dims = orig_out.type.tensor_type.shape.dim
    if len(dims) != 3:
        raise ValueError(f"Expected 3D output (B, T, V), got {len(dims)}D")

    batch_dim = dims[0].dim_param or dims[0].dim_value
    time_dim = dims[1].dim_param or dims[1].dim_value

    if mode == "argmax":
        argmax_node = helper.make_node(
            "ArgMax",
            inputs=[orig_name],
            outputs=["pred_idxs"],
            name="gpu_ctc_argmax",
            axis=2,
            keepdims=0,
            select_last_index=0,
        )
        reducemax_node = helper.make_node(
            "ReduceMax",
            inputs=[orig_name],
            outputs=["pred_probs"],
            name="gpu_ctc_reducemax",
            axes=[2],
            keepdims=0,
        )
        graph.node.extend([argmax_node, reducemax_node])
        idx_out = helper.make_tensor_value_info("pred_idxs", TensorProto.INT64, [batch_dim, time_dim])
        prob_out = helper.make_tensor_value_info("pred_probs", TensorProto.FLOAT, [batch_dim, time_dim])
    elif mode == "topk":
        k_init = helper.make_tensor("gpu_ctc_topk_k", TensorProto.INT64, [1], [1])
        graph.initializer.append(k_init)
        topk_node = helper.make_node(
            "TopK",
            inputs=[orig_name, "gpu_ctc_topk_k"],
            outputs=["topk_probs", "topk_idxs"],
            name="gpu_ctc_topk",
            axis=2,
            largest=1,
            sorted=1,
        )
        sq_axes = helper.make_tensor("gpu_ctc_squeeze_axes", TensorProto.INT64, [1], [2])
        graph.initializer.append(sq_axes)
        sq_idx = helper.make_node(
            "Squeeze",
            inputs=["topk_idxs", "gpu_ctc_squeeze_axes"],
            outputs=["pred_idxs"],
            name="gpu_ctc_squeeze_idx",
        )
        sq_prob = helper.make_node(
            "Squeeze",
            inputs=["topk_probs", "gpu_ctc_squeeze_axes"],
            outputs=["pred_probs"],
            name="gpu_ctc_squeeze_prob",
        )
        graph.node.extend([topk_node, sq_idx, sq_prob])
        idx_out = helper.make_tensor_value_info("pred_idxs", TensorProto.INT64, [batch_dim, time_dim])
        prob_out = helper.make_tensor_value_info("pred_probs", TensorProto.FLOAT, [batch_dim, time_dim])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    del graph.output[:]
    graph.output.extend([idx_out, prob_out])

    onnx.checker.check_model(model)
    onnx.save(model, str(dst_path))
    print(f"Wrote {dst_path} (mode={mode})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--mode", choices=["argmax", "topk"], default="argmax")
    args = ap.parse_args()
    add_gpu_argmax(args.src, args.dst, mode=args.mode)


if __name__ == "__main__":
    main()
