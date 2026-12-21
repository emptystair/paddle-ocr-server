#!/usr/bin/env python3
"""
PP-OCRv4/v5 + TensorRT via ONNX Runtime Server

Direct ONNX Runtime sessions with TensorRT Execution Provider — no RapidOCR wrapper.
Reimplements the detection → recognition pipeline from scratch.

Architecture: N worker threads share NUM_ENGINES OCREngine instances (ONNX Runtime
sessions are thread-safe and release the GIL during GPU inference). Each thread owns
a private PDFRenderer (pypdfium2 is not thread-safe). Explicit TensorRT dynamic
shape profiles eliminate shape snapping and multi-hour warmup rebuilds, and a fused
GPU TopK(k=1) recognition head avoids copying (B, T, 18385) logits over PCIe.
"""

from contextlib import asynccontextmanager
import os
import asyncio
import math
import time
import uuid
import numpy as np
import cv2
import pypdfium2 as pdfium
import onnxruntime as ort
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import OrderedDict
import subprocess
import threading
import queue
from loguru import logger
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import psutil
from pyclipper import PyclipperOffset, JT_ROUND, ET_CLOSEDPOLYGON

# Configure logger (enqueue=True for thread/process-safe rotation)
logger.add("page_ocr_v4_trt.log", rotation="100 MB", retention="7 days", level="INFO", enqueue=True)

# Server configuration
CONFIG = {
    "NUM_WORKERS": int(os.getenv("NUM_WORKERS", "8")),
    "NUM_ENGINES": int(os.getenv("NUM_ENGINES", "2")),
    "DPI": int(os.getenv("DPI", "100")),
    "PAGE_QUEUE_SIZE": int(os.getenv("PAGE_QUEUE_SIZE", "100")),
    "MAX_PAGE_WIDTH": int(os.getenv("MAX_PAGE_WIDTH", "2200")),
    "MAX_PAGE_HEIGHT": int(os.getenv("MAX_PAGE_HEIGHT", "2800")),
    "SERVER_PORT": int(os.getenv("SERVER_PORT", "8000")),
    "INSTANCE_ID": os.getenv("INSTANCE_ID", "v5_tensorrt"),
    "DET_DB_THRESH": float(os.getenv("DET_DB_THRESH", "0.3")),
    "DET_DB_BOX_THRESH": float(os.getenv("DET_DB_BOX_THRESH", "0.5")),
    "DET_DB_UNCLIP_RATIO": float(os.getenv("DET_DB_UNCLIP_RATIO", "1.6")),
    "DET_LIMIT_SIDE_LEN": int(os.getenv("DET_LIMIT_SIDE_LEN", "1920")),
    "DET_MIN_SIDE_LEN": int(os.getenv("DET_MIN_SIDE_LEN", "64")),
    "PDF_CACHE_SIZE": int(os.getenv("PDF_CACHE_SIZE", "50")),
    "TEXT_SCORE": float(os.getenv("TEXT_SCORE", "0.3")),
    "REC_BATCH_SIZE": int(os.getenv("REC_BATCH_SIZE", "8")),
    "REC_WIDTH_STEP": int(os.getenv("REC_WIDTH_STEP", "128")),
    "REC_MIN_WIDTH": int(os.getenv("REC_MIN_WIDTH", "320")),
    "REC_MAX_WIDTH": int(os.getenv("REC_MAX_WIDTH", "3200")),
    "DET_MODEL_PATH": os.getenv("DET_MODEL_PATH", "/app/models/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx"),
    "REC_MODEL_PATH": os.getenv("REC_MODEL_PATH", "/app/models/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"),
    "REC_KEYS_PATH": os.getenv("REC_KEYS_PATH", "/app/models/PP-OCRv4/ppocr_keys_v1.txt"),
    "DET_TRT_MIN_SHAPE": os.getenv("DET_TRT_MIN_SHAPE", "x:1x3x64x64"),
    "DET_TRT_OPT_SHAPE": os.getenv("DET_TRT_OPT_SHAPE", "x:1x3x1408x832"),
    "DET_TRT_MAX_SHAPE": os.getenv("DET_TRT_MAX_SHAPE", "x:1x3x1920x1920"),
    "REC_TRT_MIN_SHAPE": os.getenv("REC_TRT_MIN_SHAPE", "x:1x3x48x64"),
    "REC_TRT_OPT_SHAPE": os.getenv("REC_TRT_OPT_SHAPE", "x:4x3x48x512"),
    "REC_TRT_MAX_SHAPE": os.getenv("REC_TRT_MAX_SHAPE", "x:16x3x48x3200"),
}

# Precomputed ImageNet normalization constants for detection: (img/255 - mean) / std
_DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_DET_SCALE = (1.0 / (255.0 * _DET_STD)).reshape(1, 1, 3)
_DET_SHIFT = (-_DET_MEAN / _DET_STD).reshape(1, 1, 3)
_REC_SCALE = np.float32(1.0 / 127.5)

# Global state
page_queue = None
result_queue = None
job_manager = None
stop_event = threading.Event()
# libpdfium has global non-thread-safe C++ state; serialize all pdfium calls.
_PDFIUM_LOCK = threading.Lock()


class OCRRequest(BaseModel):
    pdf_paths: List[str]
    priority: int = 5
    dpi: Optional[int] = None
    callback_url: Optional[str] = None


class OCRResponse(BaseModel):
    job_id: str
    status: str
    message: str


@dataclass
class PageTask:
    job_id: str
    pdf_path: str
    page_num: int
    total_pages: int
    priority: int
    submit_time: float
    dpi: Optional[int] = None


@dataclass
class EnqueueRequest:
    job_id: str
    pdf_paths: List[str]
    priority: int
    dpi: Optional[int] = None


dispatch_queue = queue.Queue()
dispatcher_thread = None
dispatcher_stop = threading.Event()


# ---------------------------------------------------------------------------
# OCR Pipeline — direct ONNX Runtime with TensorRT EP
# ---------------------------------------------------------------------------

def create_ort_session(
    model_path: str,
    use_trt: bool = True,
    trt_profile: Optional[Tuple[str, str, str]] = None,
) -> ort.InferenceSession:
    """Create an ONNX Runtime session with TensorRT → CUDA → CPU fallback."""
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3  # Warning level
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    providers = []
    available = ort.get_available_providers()

    if use_trt and "TensorrtExecutionProvider" in available:
        trt_opts = {
            "device_id": 0,
            "trt_max_workspace_size": str(4 * 1024 * 1024 * 1024),  # 4 GB
            "trt_fp16_enable": "True",
            "trt_engine_cache_enable": "True",
            "trt_engine_cache_path": os.getenv("TRT_ENGINE_CACHE_PATH", "/app/trt_cache"),
        }
        if trt_profile is not None:
            min_s, opt_s, max_s = trt_profile
            trt_opts["trt_profile_min_shapes"] = min_s
            trt_opts["trt_profile_opt_shapes"] = opt_s
            trt_opts["trt_profile_max_shapes"] = max_s
        providers.append(("TensorrtExecutionProvider", trt_opts))

    if "CUDAExecutionProvider" in available:
        cuda_opts = {
            "device_id": 0,
            "arena_extend_strategy": "kNextPowerOfTwo",
            "cudnn_conv_algo_search": "DEFAULT",
            "do_copy_in_default_stream": True,
        }
        providers.append(("CUDAExecutionProvider", cuda_opts))

    providers.append(("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}))

    session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
    active = session.get_providers()
    logger.info(f"Session for {Path(model_path).name}: active providers = {active}")
    return session


def load_character_list(keys_path: str) -> List[str]:
    """Load character dictionary for CTC decoding."""
    with open(keys_path, "r", encoding="utf-8") as f:
        chars = [line.strip("\n") for line in f]
    # Index 0 = CTC blank, then characters, then space at end
    chars = ["blank"] + chars + [" "]
    return chars


# -- Detection pre/post-processing --

def det_preprocess(img: np.ndarray, config: dict) -> Tuple[np.ndarray, float, float]:
    """Resize, normalize, transpose for detection model.

    Always produces multiples of 32 within [DET_MIN_SIDE_LEN, DET_LIMIT_SIDE_LEN],
    guaranteed to lie within the explicit TensorRT dynamic profile without snapping.
    """
    h, w = img.shape[:2]
    limit = config["DET_LIMIT_SIDE_LEN"]
    min_side = config["DET_MIN_SIDE_LEN"]
    max_side = max(h, w)

    ratio = limit / max_side if max_side > limit else 1.0
    resize_h = min(max(int(round(h * ratio / 32) * 32), min_side), limit)
    resize_w = min(max(int(round(w * ratio / 32) * 32), min_side), limit)

    resized = cv2.resize(img, (resize_w, resize_h))
    # Fused ImageNet normalization in-place (1 float32 allocation instead of 3)
    normed = resized.astype(np.float32)
    normed *= _DET_SCALE
    normed += _DET_SHIFT
    tensor = np.ascontiguousarray(normed.transpose((2, 0, 1)))[np.newaxis, ...]
    return tensor, h / resize_h, w / resize_w


def _get_mini_boxes(contour):
    """Get minimum bounding rectangle as 4 sorted points + shortest side."""
    bounding_box = cv2.minAreaRect(contour)
    points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])
    if points[1][1] > points[0][1]:
        index_1, index_4 = 0, 1
    else:
        index_1, index_4 = 1, 0
    if points[3][1] > points[2][1]:
        index_2, index_3 = 2, 3
    else:
        index_2, index_3 = 3, 2
    box = np.array([points[index_1], points[index_2], points[index_3], points[index_4]])
    return box, min(bounding_box[1])


def _box_score_fast(pred: np.ndarray, box: np.ndarray) -> float:
    """Calculate average score inside box region."""
    h, w = pred.shape[:2]
    box_ = box.copy()
    xmin = int(np.clip(np.floor(box_[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(box_[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box_[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(box_[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box_[:, 0] -= xmin
    box_[:, 1] -= ymin
    cv2.fillPoly(mask, box_.reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(pred[ymin:ymax + 1, xmin:xmax + 1], mask)[0]


def _unclip(box: np.ndarray, unclip_ratio: float) -> np.ndarray:
    """Expand polygon using Clipper library (OpenCV area/perimeter instead of Shapely)."""
    box_f = box.astype(np.float32)
    area = cv2.contourArea(box_f)
    if area <= 0:
        return box
    perimeter = cv2.arcLength(box_f, True)
    if perimeter <= 0:
        return box
    distance = area * unclip_ratio / perimeter
    offset = PyclipperOffset()
    offset.AddPath(box.astype(int).tolist(), JT_ROUND, ET_CLOSEDPOLYGON)
    expanded = offset.Execute(distance)
    if not expanded:
        return box
    return np.array(expanded[0])


def det_postprocess(pred: np.ndarray, src_h: int, src_w: int, config: dict) -> List[np.ndarray]:
    """DB post-processing: binarize → contours → unclip → scale to original."""
    thresh = config["DET_DB_THRESH"]
    box_thresh = config["DET_DB_BOX_THRESH"]
    unclip_ratio = config["DET_DB_UNCLIP_RATIO"]

    pred_map = pred[0, 0]  # (H, W)
    bitmap = (pred_map > thresh).astype(np.uint8)

    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    det_h, det_w = pred_map.shape

    for contour in contours[:1000]:
        points, sside = _get_mini_boxes(contour)
        if sside < 3:
            continue
        score = _box_score_fast(pred_map, points.reshape(-1, 2))
        if score < box_thresh:
            continue

        expanded = _unclip(points, unclip_ratio)
        expanded_contour = expanded.reshape(-1, 1, 2).astype(np.int32)
        box, sside = _get_mini_boxes(expanded_contour)
        if sside < 5:
            continue

        box[:, 0] = np.clip(np.round(box[:, 0] / det_w * src_w), 0, src_w)
        box[:, 1] = np.clip(np.round(box[:, 1] / det_h * src_h), 0, src_h)
        boxes.append(box.astype(np.int32))

    return boxes


# -- Crop text regions --

def get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> Optional[np.ndarray]:
    """Perspective-transform a 4-point box into a horizontal strip."""
    crop_w = int(max(np.linalg.norm(points[0] - points[1]),
                     np.linalg.norm(points[2] - points[3])))
    crop_h = int(max(np.linalg.norm(points[0] - points[3]),
                     np.linalg.norm(points[1] - points[2])))
    if crop_w == 0 or crop_h == 0:
        return None
    pts_std = np.array([[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(points.astype(np.float32), pts_std)
    dst = cv2.warpPerspective(img, M, (crop_w, crop_h),
                              borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if dst.shape[0] * 1.0 / dst.shape[1] >= 1.5:
        dst = np.rot90(dst)
    return dst


# -- Recognition pre/post-processing --

def rec_preprocess_batch(crops: List[np.ndarray], quant_w: int) -> np.ndarray:
    """Resize, normalize, and pack a batch of crops directly into (B, 3, 48, quant_w)."""
    img_h = 48
    batch_tensor = np.zeros((len(crops), 3, img_h, quant_w), dtype=np.float32)
    for j, img in enumerate(crops):
        h, w = img.shape[:2]
        resized_w = min(int(math.ceil(img_h * (w / float(h)))), quant_w)
        resized = cv2.resize(img, (resized_w, img_h)).astype(np.float32)
        resized *= _REC_SCALE
        resized -= 1.0
        batch_tensor[j, :, :, :resized_w] = resized.transpose((2, 0, 1))
    return batch_tensor


def ctc_decode_indices(
    pred_idxs: np.ndarray,
    pred_probs: np.ndarray,
    char_list: List[str],
) -> List[Tuple[str, float]]:
    """CTC greedy decode from pre-computed (B, T) argmax indices and probabilities."""
    results = []
    for b in range(pred_idxs.shape[0]):
        idxs = pred_idxs[b]
        probs = pred_probs[b]
        selection = np.ones(len(idxs), dtype=bool)
        selection[1:] = idxs[1:] != idxs[:-1]
        selection &= idxs != 0
        sel_idxs = idxs[selection]
        if len(sel_idxs) == 0:
            results.append(("", 0.0))
            continue
        text = "".join(char_list[i] for i in sel_idxs)
        conf = float(probs[selection].mean())
        results.append((text, conf))
    return results


def ctc_decode(preds: np.ndarray, char_list: List[str]) -> List[Tuple[str, float]]:
    """CTC greedy decode for legacy 3D (B, T, V) softmax probability output."""
    pred_idxs = preds.argmax(axis=2)
    pred_probs = np.take_along_axis(preds, pred_idxs[..., None], axis=2)[..., 0]
    return ctc_decode_indices(pred_idxs, pred_probs, char_list)


def _parse_max_batch(shape_spec: str) -> int:
    """Extract max batch size from TRT shape spec like 'x:16x3x48x3200'."""
    try:
        dims = shape_spec.split(":", 1)[1].split("x")
        return max(int(dims[0]), 1)
    except Exception:
        return 16


class OCREngine:
    """Direct ONNX Runtime OCR pipeline with TensorRT EP (det + rec, no cls)."""

    def __init__(self, config: dict):
        self.config = config
        det_profile = (
            config["DET_TRT_MIN_SHAPE"],
            config["DET_TRT_OPT_SHAPE"],
            config["DET_TRT_MAX_SHAPE"],
        )
        rec_profile = (
            config["REC_TRT_MIN_SHAPE"],
            config["REC_TRT_OPT_SHAPE"],
            config["REC_TRT_MAX_SHAPE"],
        )
        logger.info("Creating sessions: det=TRT+CUDA, rec=TRT+CUDA (cls disabled)...")
        self.det_session = create_ort_session(
            config["DET_MODEL_PATH"], use_trt=True, trt_profile=det_profile
        )
        self.rec_session = create_ort_session(
            config["REC_MODEL_PATH"], use_trt=True, trt_profile=rec_profile
        )

        self.det_input_name = self.det_session.get_inputs()[0].name
        self.rec_input_name = self.rec_session.get_inputs()[0].name
        # TensorRT execution contexts are not safe for concurrent dynamic-shape
        # session.run() calls from multiple threads sharing one OCREngine.
        self._det_lock = threading.Lock()
        self._rec_lock = threading.Lock()

        rec_outputs = self.rec_session.get_outputs()
        self.rec_has_gpu_argmax = len(rec_outputs) == 2
        if self.rec_has_gpu_argmax:
            # Determine which output is indices (int) vs probs (float)
            t0 = rec_outputs[0].type
            self._idx_out_pos = 0 if "int" in t0 else 1
            self._prob_out_pos = 1 - self._idx_out_pos
            logger.info(
                f"REC model uses fused GPU argmax/topk outputs: "
                f"{[(o.name, o.type) for o in rec_outputs]}"
            )
        else:
            logger.info("REC model outputs raw logits (CPU argmax fallback)")

        self.max_rec_batch = min(
            config["REC_BATCH_SIZE"],
            _parse_max_batch(config["REC_TRT_MAX_SHAPE"]),
        )
        self.char_list = load_character_list(config["REC_KEYS_PATH"])
        logger.info(f"Loaded {len(self.char_list)} characters for CTC decoding")

    def warmup(self):
        """Run one dummy inference per model to compile/load TRT engines + cuDNN kernels."""
        t0 = time.time()
        dummy_det = np.zeros((1, 3, 1408, 832), dtype=np.float32)
        self.det_session.run(None, {self.det_input_name: dummy_det})
        dummy_rec = np.zeros((1, 3, 48, 512), dtype=np.float32)
        self.rec_session.run(None, {self.rec_input_name: dummy_rec})
        logger.info(f"Engine warmup complete in {time.time() - t0:.1f}s")

    def __call__(self, img: np.ndarray):
        """Run full OCR pipeline. Returns list of [bbox, text, confidence]."""
        t0 = time.time()
        src_h, src_w = img.shape[:2]

        # 1. Detection (native aspect ratio within explicit TRT dynamic profile)
        det_input, _, _ = det_preprocess(img, self.config)
        with self._det_lock:
            det_output = self.det_session.run(None, {self.det_input_name: det_input})[0]
        boxes = det_postprocess(det_output, src_h, src_w, self.config)

        if not boxes:
            return [], time.time() - t0

        # Sort boxes top-to-bottom, left-to-right
        boxes.sort(key=lambda b: (b[0][1], b[0][0]))

        # 2. Crop text regions
        crop_imgs = []
        valid_boxes = []
        for box in boxes:
            crop = get_rotate_crop_image(img, box)
            if crop is not None and crop.size > 0:
                crop_imgs.append(crop)
                valid_boxes.append(box)

        if not crop_imgs:
            return [], time.time() - t0

        # 3. Classification (orientation check) — DISABLED
        # Matches paddle_v3's use_textline_orientation=False (99.0% vs gold).

        # 4. Recognition (width-grouped batching — identical padding to batch=1)
        batch_size = self.max_rec_batch
        step = self.config["REC_WIDTH_STEP"]
        min_w = self.config["REC_MIN_WIDTH"]
        max_w = self.config["REC_MAX_WIDTH"]
        min_ratio = min_w / 48.0
        img_h = 48

        rec_results = [None] * len(crop_imgs)
        width_groups: Dict[int, List[int]] = {}
        for i, crop in enumerate(crop_imgs):
            h, w = crop.shape[:2]
            wh_ratio = max(w / max(h, 1), min_ratio)
            target_w = int(img_h * wh_ratio)
            quant_w = min(max(((target_w + step - 1) // step) * step, 64), max_w)
            group = width_groups.get(quant_w)
            if group is None:
                width_groups[quant_w] = [i]
            else:
                group.append(i)

        for quant_w, group_indices in width_groups.items():
            for beg in range(0, len(group_indices), batch_size):
                batch_indices = group_indices[beg:beg + batch_size]
                batch_crops = [crop_imgs[idx] for idx in batch_indices]
                batch_tensor = rec_preprocess_batch(batch_crops, quant_w)

                with self._rec_lock:
                    outputs = self.rec_session.run(None, {self.rec_input_name: batch_tensor})
                if self.rec_has_gpu_argmax:
                    decoded = ctc_decode_indices(
                        outputs[self._idx_out_pos],
                        outputs[self._prob_out_pos],
                        self.char_list,
                    )
                else:
                    decoded = ctc_decode(outputs[0], self.char_list)

                for j, idx in enumerate(batch_indices):
                    rec_results[idx] = decoded[j]

        # 5. Assemble results
        text_score = self.config["TEXT_SCORE"]
        results = []
        for i, (text, conf) in enumerate(rec_results):
            if text and conf >= text_score:
                results.append([valid_boxes[i], text, conf])
        return results, time.time() - t0


# ---------------------------------------------------------------------------
# PDF Renderer — per-thread instance (pypdfium2 is not thread-safe)
# ---------------------------------------------------------------------------

class PDFRenderer:
    def __init__(self, dpi: int, pdf_cache_size: int = 10):
        self.dpi = dpi
        self.pdf_cache_size = pdf_cache_size
        self.pdf_cache = OrderedDict()

    def _get_pdf(self, pdf_path: str):
        if pdf_path in self.pdf_cache:
            self.pdf_cache.move_to_end(pdf_path)
            return self.pdf_cache[pdf_path]
        pdf = pdfium.PdfDocument(pdf_path)
        self.pdf_cache[pdf_path] = pdf
        if len(self.pdf_cache) > self.pdf_cache_size:
            oldest_path = next(iter(self.pdf_cache))
            try:
                self.pdf_cache[oldest_path].close()
            except Exception:
                pass
            del self.pdf_cache[oldest_path]
        return pdf

    def cleanup(self):
        with _PDFIUM_LOCK:
            for _, pdf in list(self.pdf_cache.items()):
                try:
                    pdf.close()
                except Exception:
                    pass
            self.pdf_cache.clear()

    def get_page_count(self, pdf_path: str) -> int:
        with _PDFIUM_LOCK:
            pdf = self._get_pdf(pdf_path)
            return len(pdf)

    def render_page(self, pdf_path: str, page_num: int, dpi: int = None) -> Optional[np.ndarray]:
        """Render a PDF page to a numpy array (RGB, uint8)."""
        try:
            render_dpi = dpi or self.dpi
            with _PDFIUM_LOCK:
                pdf = self._get_pdf(pdf_path)
                if page_num >= len(pdf):
                    return None
                page = pdf[page_num]
                bitmap = None
                try:
                    scale = render_dpi / 72
                    width = int(page.get_width() * scale)
                    height = int(page.get_height() * scale)
                    max_pixels = CONFIG["MAX_PAGE_WIDTH"] * CONFIG["MAX_PAGE_HEIGHT"] * 3
                    required = height * width * 3
                    if required > max_pixels:
                        fit = min(CONFIG["MAX_PAGE_WIDTH"] / width, CONFIG["MAX_PAGE_HEIGHT"] / height, 1.0)
                        scale *= fit
                    bitmap = page.render(scale=scale, rotation=0)
                    img = bitmap.to_numpy()[:, :, :3].copy()
                finally:
                    if bitmap is not None:
                        bitmap.close()
                    page.close()
                    bitmap = None
                    page = None
            return img
        except Exception as e:
            logger.error(f"Render failed page {page_num} of {pdf_path}: {e}")
            return None


# ---------------------------------------------------------------------------
# Worker thread
# ---------------------------------------------------------------------------

def page_ocr_worker(worker_id: int, engine: OCREngine, renderer: PDFRenderer,
                    task_queue: queue.Queue, res_queue: queue.Queue,
                    stop_evt: threading.Event, config: dict):
    """Worker thread: pulls PageTasks, renders PDF pages, runs OCR, posts results."""
    logger.info(f"Worker {worker_id} ready")

    try:
        while not stop_evt.is_set():
            try:
                task = task_queue.get(timeout=1)
                if task is None:
                    break
                result = _process_page(worker_id, task, engine, renderer)
                res_queue.put(result)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")
    finally:
        logger.info(f"Worker {worker_id} stopped")


def _process_page(worker_id: int, task: PageTask, engine: OCREngine,
                  renderer: PDFRenderer) -> dict:
    """Render one page and run OCR. Returns a JSON-ready result dict."""
    t0 = time.time()
    try:
        img = renderer.render_page(task.pdf_path, task.page_num, task.dpi)
        t_render = time.time() - t0
        if img is None:
            return {"job_id": task.job_id, "page_num": task.page_num,
                    "pdf_path": task.pdf_path, "status": "error", "error": "Render failed"}

        t_ocr_start = time.time()
        ocr_result, _ = engine(img)
        text_lines = [
            {
                "text": text,
                "confidence": float(conf),
                "bbox": bbox.tolist() if hasattr(bbox, "tolist") else bbox,
            }
            for bbox, text, conf in ocr_result
        ]

        t_ocr = time.time() - t_ocr_start
        logger.debug(
            f"W{worker_id} pg{task.page_num}: render={t_render:.3f}s "
            f"ocr={t_ocr:.3f}s lines={len(text_lines)}"
        )
        return {
            "job_id": task.job_id,
            "page_num": task.page_num,
            "pdf_path": task.pdf_path,
            "status": "success",
            "text_lines": text_lines,
            "process_time": time.time() - t0,
            "render_time": t_render,
            "ocr_time": t_ocr,
        }
    except Exception as e:
        logger.error(f"Process page {task.page_num} failed: {e}")
        return {"job_id": task.job_id, "page_num": task.page_num,
                "pdf_path": task.pdf_path, "status": "error", "error": str(e)}


# ---------------------------------------------------------------------------
# Job Manager
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JobsSnapshot:
    jobs: Dict[str, dict]
    totals: dict
    ts: float


class JobManager:
    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._expected_pages = {}
        self._lock = threading.Lock()
        self._total_jobs = 0
        self._completed_jobs = 0
        self._total_pages_completed = 0
        self._processing_time_sum = 0.0
        self._snapshot = JobsSnapshot(jobs={}, totals={
            "total_jobs": 0, "completed_jobs": 0, "total_pages_completed": 0,
            "avg_throughput_pages_per_sec": 0.0}, ts=time.time())

    def create_job(self, pdf_paths, priority=5):
        job_id = str(uuid.uuid4())
        with self._lock:
            self._jobs[job_id] = {
                "id": job_id, "pdf_paths": pdf_paths, "priority": priority,
                "status": "queued", "total_pages": 0, "processed_pages": 0,
                "failed_pages": 0, "dropped_pages": 0,
                "submit_time": time.time(), "start_time": None, "end_time": None}
            self._results[job_id] = {}
            self._expected_pages[job_id] = {}
            self._total_jobs += 1
            self._rebuild_snapshot()
        return job_id

    def add_expected_pages_batch(self, job_id, pdf_path, page_nums):
        with self._lock:
            self._expected_pages.setdefault(job_id, {}).setdefault(pdf_path, set()).update(page_nums)

    def get_missing_pages(self, job_id):
        with self._lock:
            return {p: sorted(s) for p, s in self._expected_pages.get(job_id, {}).items() if s}

    def update_job(self, job_id, **kw):
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kw)
                self._rebuild_snapshot()

    def _apply_one_result(self, r):
        jid, pnum, ppath = r.get("job_id"), r.get("page_num"), r.get("pdf_path")
        if not jid or ppath is None or jid not in self._results:
            return
        self._results[jid].setdefault(ppath, {})[pnum] = r
        if jid in self._expected_pages and ppath in self._expected_pages[jid]:
            self._expected_pages[jid][ppath].discard(pnum)
        if jid in self._jobs:
            j = self._jobs[jid]
            j["processed_pages"] += 1
            if r.get("status") == "error":
                j["failed_pages"] += 1
            elif r.get("status") == "success":
                self._total_pages_completed += 1
            if self._check_complete(jid):
                missing = sum(len(s) for s in self._expected_pages.get(jid, {}).values())
                if missing > 0:
                    j["status"] = "partial"
                elif j["dropped_pages"] > 0 or j["failed_pages"] > 0:
                    j["status"] = "completed_with_errors"
                else:
                    j["status"] = "completed"
                j["end_time"] = time.time()
                self._completed_jobs += 1
                if j["start_time"]:
                    self._processing_time_sum += j["end_time"] - j["start_time"]

    def apply_results_batch(self, results):
        if not results:
            return
        with self._lock:
            for r in results:
                try:
                    self._apply_one_result(r)
                except Exception as e:
                    logger.error(f"Result apply error: {e}")
            self._rebuild_snapshot()

    def _check_complete(self, jid):
        if jid not in self._expected_pages:
            return self._jobs[jid]["processed_pages"] >= self._jobs[jid]["total_pages"]
        return all(not s for s in self._expected_pages[jid].values())

    def _rebuild_snapshot(self):
        sj = {}
        for jid, j in self._jobs.items():
            sj[jid] = {k: j[k] for k in ("id", "status", "total_pages", "processed_pages",
                        "failed_pages", "dropped_pages", "priority", "submit_time", "start_time", "end_time")}
        tp = self._total_pages_completed / self._processing_time_sum if self._processing_time_sum > 0 else 0.0
        self._snapshot = JobsSnapshot(jobs=sj, totals={
            "total_jobs": self._total_jobs, "completed_jobs": self._completed_jobs,
            "total_pages_completed": self._total_pages_completed,
            "processing_time_sum": self._processing_time_sum,
            "avg_throughput_pages_per_sec": tp}, ts=time.time())

    def get_snapshot(self):
        return self._snapshot

    def get_job_status(self, jid):
        with self._lock:
            return self._jobs.get(jid, {})

    def get_job_results(self, jid):
        with self._lock:
            return self._results.get(jid, {})

    def cleanup_old_jobs(self, max_jobs=100, max_age=1800):
        with self._lock:
            now = time.time()
            done = [(jid, j["end_time"] or j["submit_time"])
                    for jid, j in self._jobs.items()
                    if j["status"] in ("completed", "completed_with_errors", "partial", "failed")]
            done.sort(key=lambda x: x[1])
            to_rm = [jid for i, (jid, t) in enumerate(done)
                     if i < len(done) - max_jobs or now - t > max_age]
            for jid in to_rm:
                self._jobs.pop(jid, None)
                self._results.pop(jid, None)
                self._expected_pages.pop(jid, None)
            if to_rm:
                self._rebuild_snapshot()
            return len(to_rm)


# ---------------------------------------------------------------------------
# Server lifecycle & endpoints
# ---------------------------------------------------------------------------

def process_results():
    global result_queue, job_manager
    cleanup_ctr = 0
    while True:
        batch = []
        try:
            r = result_queue.get(timeout=0.1)
            if r is None:
                break
            batch.append(r)
            t0 = time.time()
            while len(batch) < 500 and time.time() - t0 < 0.05:
                try:
                    r = result_queue.get_nowait()
                    if r is None:
                        break
                    batch.append(r)
                except queue.Empty:
                    break
        except queue.Empty:
            continue
        if batch:
            job_manager.apply_results_batch(batch)
            cleanup_ctr += 1
            if cleanup_ctr >= 100:
                cleanup_ctr = 0
                job_manager.cleanup_old_jobs()


@asynccontextmanager
async def lifespan(application: FastAPI):
    global page_queue, result_queue, job_manager, dispatcher_thread

    logger.info(f"Starting PP-OCR TensorRT server: {CONFIG['INSTANCE_ID']}")
    logger.info(f"ONNX Runtime {ort.__version__}, available providers: {ort.get_available_providers()}")

    cache_path = os.getenv("TRT_ENGINE_CACHE_PATH", "/app/trt_cache")
    os.makedirs(cache_path, exist_ok=True)
    existing_engines = sum(1 for f in os.listdir(cache_path) if f.endswith(".engine"))
    logger.info(f"TRT cache ({cache_path}) currently has {existing_engines} engine(s)")

    job_manager = JobManager()

    # Build/warm up engine 0 FIRST so TRT engines are compiled once and cached
    # before remaining engines load them instantly from disk.
    num_engines = max(CONFIG["NUM_ENGINES"], 1)
    logger.info(f"Initializing {num_engines} shared OCREngine(s)...")
    first_engine = OCREngine(CONFIG)
    first_engine.warmup()

    engines = [first_engine]
    for _ in range(1, num_engines):
        eng = OCREngine(CONFIG)
        eng.warmup()
        engines.append(eng)

    page_queue = queue.Queue(maxsize=CONFIG["PAGE_QUEUE_SIZE"])
    result_queue = queue.Queue()
    shared_renderer = PDFRenderer(CONFIG["DPI"], max(CONFIG["PDF_CACHE_SIZE"], 100))
    application.state.renderer = shared_renderer

    workers = []
    for i in range(CONFIG["NUM_WORKERS"]):
        engine = engines[i % num_engines]
        t = threading.Thread(
            target=page_ocr_worker,
            args=(i, engine, shared_renderer, page_queue, result_queue, stop_event, CONFIG),
            daemon=True,
            name=f"OCRWorker-{i}",
        )
        t.start()
        workers.append(t)
    application.state.workers = workers
    application.state.engines = engines

    threading.Thread(target=process_results, daemon=True, name="ResultProcessor").start()
    dispatcher_thread = threading.Thread(
        target=dispatcher_loop, args=(shared_renderer,), daemon=True, name="Dispatcher"
    )
    dispatcher_thread.start()
    logger.info(
        f"Server started with {CONFIG['NUM_WORKERS']} worker threads, "
        f"{num_engines} OCREngine(s), rec_batch={first_engine.max_rec_batch}, "
        f"gpu_argmax={first_engine.rec_has_gpu_argmax}"
    )

    try:
        yield
    finally:
        dispatcher_stop.set()
        stop_event.set()
        if dispatcher_thread:
            dispatcher_thread.join(timeout=5)
        for _ in application.state.workers:
            page_queue.put(None)
        for w in application.state.workers:
            w.join(timeout=5)
        shared_renderer.cleanup()


app = FastAPI(
    title=f"PP-OCR TensorRT Server - {CONFIG['INSTANCE_ID']}",
    version="3.0.0",
    lifespan=lifespan,
)


@app.post("/process", response_model=OCRResponse)
async def process_pdfs(request: OCRRequest):
    try:
        job_id = await asyncio.to_thread(job_manager.create_job, request.pdf_paths, request.priority)
        dispatch_queue.put(EnqueueRequest(job_id, request.pdf_paths, request.priority, request.dpi))
        return OCRResponse(job_id=job_id, status="queued", message=f"Processing {len(request.pdf_paths)} PDFs")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def queue_pdf_pages(job_id, pdf_paths, priority, dpi=None, renderer: Optional[PDFRenderer] = None):
    total_expected = queued = dropped = 0
    for pdf_path in pdf_paths:
        try:
            if not os.path.exists(pdf_path):
                continue
            if renderer is not None:
                n = renderer.get_page_count(pdf_path)
            else:
                with _PDFIUM_LOCK:
                    pdf = pdfium.PdfDocument(pdf_path)
                    n = len(pdf)
                    pdf.close()
            total_expected += n
            if n > 30:
                pages = list(range(25)) + list(range(n - 5, n))
            else:
                pages = list(range(n))
            job_manager.add_expected_pages_batch(job_id, pdf_path, pages)
            for pg in pages:
                page_queue.put(PageTask(job_id, pdf_path, pg, n, priority, time.time(), dpi))
                queued += 1
        except Exception as e:
            logger.error(f"Queue PDF {pdf_path}: {e}")
    if queued == 0:
        job_manager.update_job(job_id, status="completed", total_pages=0, processed_pages=0,
                               dropped_pages=dropped, start_time=time.time(), end_time=time.time())
    else:
        job_manager.update_job(job_id, status="processing", total_pages=queued,
                               dropped_pages=dropped, start_time=time.time())
    logger.info(f"Queued {queued}/{total_expected} pages for job {job_id}")


def dispatcher_loop(renderer: Optional[PDFRenderer] = None):
    while not dispatcher_stop.is_set():
        try:
            req = dispatch_queue.get(timeout=1.0)
        except queue.Empty:
            continue
        except Exception as e:
            logger.error(f"Dispatcher queue error: {e}", exc_info=True)
            continue
        try:
            queue_pdf_pages(req.job_id, req.pdf_paths, req.priority, req.dpi, renderer=renderer)
        except Exception as e:
            logger.error(f"Dispatcher error job {req.job_id}: {e}", exc_info=True)
            try:
                job_manager.update_job(req.job_id, status="failed",
                                       start_time=time.time(), end_time=time.time())
            except Exception:
                pass


@app.get("/status/{job_id}")
async def get_job_status(job_id: str):
    snap = job_manager.get_snapshot()
    job = snap.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    resp = dict(job)
    missing = await asyncio.to_thread(job_manager.get_missing_pages, job_id)
    if missing:
        resp["missing_pages"] = missing
        resp["missing_count"] = sum(len(v) for v in missing.values())
    return JSONResponse(content=resp)


@app.get("/results/{job_id}")
async def get_job_results(job_id: str):
    job = await asyncio.to_thread(job_manager.get_job_status, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] not in ("completed", "partial", "completed_with_errors"):
        return JSONResponse(content={"status": job["status"], "message": f"Job is {job['status']}"})
    results = await asyncio.to_thread(job_manager.get_job_results, job_id)
    return JSONResponse(content={
        "job_id": job_id,
        "status": "completed",
        "total_pages": job["total_pages"],
        "process_time": job["end_time"] - job["start_time"],
        "results": results,
    })


def _query_gpu_stats() -> List[dict]:
    """Query GPU stats via nvidia-smi (Python 3.12+ safe, no GPUtil/distutils)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        stats = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                stats.append({
                    "name": parts[0],
                    "load": f"{float(parts[1]):.1f}%",
                    "memory": f"{float(parts[2]):.1f}/{float(parts[3]):.1f}MB",
                    "temperature": f"{float(parts[4]):.1f}°C",
                })
        return stats or [{"error": "No GPU reported"}]
    except Exception:
        return [{"error": "NVML unavailable"}]


@app.get("/health")
async def health_check():
    gpu_stats = await asyncio.to_thread(_query_gpu_stats)
    return JSONResponse(content={
        "status": "healthy", "instance_id": CONFIG["INSTANCE_ID"],
        "engine": "PP-OCRv5 + TensorRT (direct ONNX Runtime, threaded)",
        "ort_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "memory_percent": psutil.virtual_memory().percent,
        "gpu_stats": gpu_stats,
        "workers": CONFIG["NUM_WORKERS"],
        "engines": CONFIG["NUM_ENGINES"],
    })


@app.get("/stats")
async def get_stats():
    snap = job_manager.get_snapshot()
    return JSONResponse(content={
        "instance_id": CONFIG["INSTANCE_ID"],
        "total_jobs": snap.totals.get("total_jobs", 0),
        "completed_jobs": snap.totals.get("completed_jobs", 0),
        "total_pages_completed": snap.totals.get("total_pages_completed", 0),
        "average_throughput": f"{snap.totals.get('avg_throughput_pages_per_sec', 0.0):.2f} pages/sec",
        "configuration": CONFIG})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=CONFIG["SERVER_PORT"], log_level="info")
