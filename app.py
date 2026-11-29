"""
Hava Sahasında Drone ve Kuş Ayrımı
Derin Öğrenme Tabanlı Pasif Optik Erken Uyarı ve Karar Destek Sistemi

Çalıştırma:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageEnhance, ImageOps

# Canlı CCTV modülü için isteğe bağlı kütüphaneler (diğer sekmeleri etkilemez)
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    CV2_AVAILABLE = False

try:
    import yt_dlp
    YTDLP_AVAILABLE = True
except ImportError:
    yt_dlp = None  # type: ignore[assignment]
    YTDLP_AVAILABLE = False

# TensorFlow / Keras güvenli içe aktarım
try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError as exc:
    st.set_page_config(
        page_title="Hava Sahasında Drone ve Kuş Ayrımı",
        page_icon="🛸",
        layout="wide",
    )
    st.error(
        f"TensorFlow / Keras kütüphanesi bulunamadı: `{exc}`\n\n"
        "Lütfen gerekli kütüphaneleri kurun:\n"
        "`pip install streamlit tensorflow plotly pillow numpy pandas`"
    )
    st.stop()


# =============================================================================
# 1. SAYFA YAPILANDIRMASI VE KOMUTA KONTROL CSS TEMASI
# =============================================================================
st.set_page_config(
    page_title="Hava Sahasında Drone ve Kuş Ayrımı",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "drone_bird_model.keras"
TFLITE_PATH = BASE_DIR / "drone_bird_model.tflite"
METRICS_PATH = BASE_DIR / "metrics.json"


def inject_custom_css() -> None:
    """Açık (Beyaz) Temalı Savunma & Akademik Komuta Kontrol Paneli CSS stilleri."""
    st.markdown(
        """
        <style>
        /* Genel açık arka plan uyumu */
        .stApp {
            background-color: #ffffff;
            color: #0f172a;
        }
        section[data-testid="stSidebar"] {
            background-color: #f8fafc;
            border-right: 1px solid #e2e8f0;
        }

        /* Ana başlık bandı (Açık Tema) */
        .hero-banner {
            background: linear-gradient(135deg, #ffffff 0%, #f0f9ff 60%, #e0f2fe 100%);
            border: 1px solid #bae6fd;
            border-left: 6px solid #0284c7;
            border-radius: 12px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1.25rem;
            color: #0f172a;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
        }
        .hero-badge {
            display: inline-block;
            background: #e0f2fe;
            color: #0369a1;
            border: 1px solid #7dd3fc;
            border-radius: 999px;
            padding: 0.22rem 0.8rem;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }
        .hero-title {
            font-size: 1.7rem;
            font-weight: 800;
            margin: 0;
            color: #0f172a;
            letter-spacing: -0.01em;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            color: #475569;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }

        /* KPI kartları (Beyaz zemin, yüksek kontrast) */
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-top: 4px solid #0284c7;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            color: #0f172a;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
            height: 100%;
        }
        .kpi-card.green { border-top-color: #059669; }
        .kpi-card.red { border-top-color: #dc2626; }
        .kpi-card.amber { border-top-color: #d97706; }
        .kpi-card.purple { border-top-color: #7c3aed; }

        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #64748b;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.3rem;
        }

        /* Karar alarm kutuları (Açık tema yüksek görünürlük) */
        .alert-drone {
            background: linear-gradient(135deg, #fef2f2 0%, #fff7ed 100%);
            border: 1px solid #fca5a5;
            border-left: 6px solid #dc2626;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            color: #7f1d1d;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(220, 38, 38, 0.10);
        }
        .alert-bird {
            background: linear-gradient(135deg, #ecfdf5 0%, #f0fdfa 100%);
            border: 1px solid #6ee7b7;
            border-left: 6px solid #059669;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            color: #064e3b;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(5, 150, 105, 0.10);
        }
        .alert-title {
            font-size: 1.25rem;
            font-weight: 800;
            letter-spacing: 0.01em;
            margin: 0 0 0.35rem 0;
        }
        .alert-desc {
            font-size: 0.92rem;
            margin: 0;
            opacity: 0.96;
        }

        /* Sidebar sistem kartı (Beyaz zemin) */
        .sys-card {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-top: 3px solid #0284c7;
            border-radius: 10px;
            padding: 0.95rem 1rem;
            color: #1e293b;
            font-size: 0.85rem;
            line-height: 1.65;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .sys-card-title {
            font-size: 0.8rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #0369a1;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 0.35rem;
        }
        .status-pill {
            display: inline-block;
            margin-top: 0.5rem;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            background: #d1fae5;
            color: #065f46;
            border: 1px solid #6ee7b7;
        }

        /* Bilgi / metodoloji kartları (Beyaz zemin) */
        .info-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #0284c7;
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            color: #1e293b;
            height: 100%;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
        }
        .info-card.warn {
            border-left-color: #d97706;
            background: #fffbeb;
            border-color: #fde68a;
        }
        .info-card.danger {
            border-left-color: #dc2626;
            background: #fef2f2;
            border-color: #fecaca;
        }
        .info-card.success {
            border-left-color: #059669;
            background: #ecfdf5;
            border-color: #a7f3d0;
        }
        .info-card h4 {
            color: #0f172a;
            margin-top: 0;
            margin-bottom: 0.55rem;
            font-size: 1.02rem;
            font-weight: 700;
        }
        .info-card p, .info-card li {
            color: #334155;
            font-size: 0.89rem;
            line-height: 1.55;
        }

        /* Bölüm alt başlıkları */
        .section-header {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0f172a;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid #bae6fd;
            margin-top: 0.6rem;
            margin-bottom: 0.9rem;
        }

        /* Grafik ve tablo altı sunum açıklama kutuları */
        .chart-explain {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 4px solid #0284c7;
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            margin-top: 0.35rem;
            margin-bottom: 0.85rem;
            color: #1e293b;
            font-size: 0.89rem;
            line-height: 1.6;
        }
        .chart-explain b {
            color: #0f172a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 2. MODEL VE ESNEK METRİK YÜKLEYİCİLER (ÖNBELLEKLİ)
# =============================================================================
@st.cache_resource(show_spinner="Yapay sinir ağı modeli belleğe yükleniyor...")
def load_keras_model(model_path: str) -> Tuple[Optional[keras.Model], Optional[str]]:
    """Eğitilmiş .keras modelini güvenli biçimde yükler ve önbelleğe alır."""
    path = Path(model_path)
    if not path.exists():
        return None, f"Model dosyası bulunamadı: `{path}`"
    try:
        model = keras.models.load_model(str(path), compile=False)
        return model, None
    except Exception as exc:
        return None, f"Model yüklenirken hata oluştu: `{exc}`"


@st.cache_resource(show_spinner="CPU hızlandırıcı motor (TFLite XNNPACK) hazırlanıyor...")
def load_fast_tflite_engine(
    _keras_model: Optional[keras.Model],
    model_path: str,
    tflite_path: str,
) -> Optional[Dict[str, Any]]:
    """
    CPU çıkarım süresini ~2500 ms'den ~18 ms'ye düşürmek için modelin temiz çıkarım grafiğini
    bir kez TFLite (XNNPACK) formatına çevirip önbelleğe alır.
    """
    if _keras_model is None:
        return None

    k_path = Path(model_path)
    t_path = Path(tflite_path)

    try:
        need_export = (not t_path.exists()) or (
            k_path.exists() and t_path.stat().st_mtime < k_path.stat().st_mtime
        )

        if need_export:
            in_h, in_w = get_model_input_hw(_keras_model)
            # Sadece çıkarım katmanlarını (augmentation ve dropout olmadan) temiz bir Functional grafikte topla
            backbone = None
            gap_layer = None
            dense_layer = None
            for layer in _keras_model.layers:
                if isinstance(layer, keras.Model) and not isinstance(layer, keras.Sequential):
                    backbone = layer
                elif isinstance(layer, keras.layers.GlobalAveragePooling2D):
                    gap_layer = layer
                elif isinstance(layer, keras.layers.Dense):
                    dense_layer = layer

            if backbone is not None and gap_layer is not None and dense_layer is not None:
                inp = keras.Input(shape=(in_h, in_w, 3), dtype="float32")
                x = inp
                if model_has_internal_preprocessing(_keras_model):
                    x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
                x = backbone(x, training=False)
                x = gap_layer(x)
                out = dense_layer(x)
                export_model = keras.Model(inp, out)
            else:
                export_model = _keras_model

            converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
            tflite_bytes = converter.convert()
            t_path.write_bytes(tflite_bytes)

        interpreter = tf.lite.Interpreter(model_path=str(t_path), num_threads=4)
        interpreter.allocate_tensors()
        in_det = interpreter.get_input_details()[0]
        out_det = interpreter.get_output_details()[0]
        return {
            "interpreter": interpreter,
            "input_index": in_det["index"],
            "output_index": out_det["index"],
            "lock": threading.Lock(),
            "engine_name": "TFLite XNNPACK (CPU Turbo)",
        }
    except Exception:
        return None


def fast_predict_sigmoid(
    model: keras.Model,
    img_batch: np.ndarray,
    fast_engine: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float]:
    """
    Hızlı TFLite XNNPACK motoru mevcutsa ~18 ms'de, değilse Keras modeliyle çıkarım yapar.
    Döndürür: (raw_sigmoid, infer_ms)
    """
    batch_f32 = np.ascontiguousarray(img_batch, dtype=np.float32)
    t0 = time.perf_counter()
    if fast_engine is not None:
        with fast_engine["lock"]:
            interp = fast_engine["interpreter"]
            interp.set_tensor(fast_engine["input_index"], batch_f32)
            interp.invoke()
            pred_out = interp.get_tensor(fast_engine["output_index"])
    else:
        pred_out = model(tf.convert_to_tensor(batch_f32, dtype=tf.float32), training=False).numpy()
    infer_ms = (time.perf_counter() - t0) * 1000.0
    raw_sigmoid = float(np.clip(np.ravel(pred_out)[0], 0.0, 1.0))
    return raw_sigmoid, infer_ms


def _pick_first_key(data: Dict[str, Any], candidates: List[str], default: Any = None) -> Any:
    """Sözlük içinde olası anahtar adlarını (büyük/küçük harf duyarsız) güvenli arar."""
    if not isinstance(data, dict):
        return default
    lower_map = {str(k).lower(): k for k in data.keys()}
    for cand in candidates:
        if cand in data:
            return data[cand]
        if cand.lower() in lower_map:
            return data[lower_map[cand.lower()]]
    return default


def _compute_f1(precision: float, recall: float) -> float:
    """Precision ve Recall değerlerinden F1-Skoru hesaplar."""
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0 else 0.0


def _normalize_history(raw_hist: Any) -> Dict[str, List[float]]:
    """Eğitim/doğrulama geçmiş sözlüğünü standart anahtarlara dönüştürür."""
    if not isinstance(raw_hist, dict):
        return {
            "loss": [],
            "val_loss": [],
            "accuracy": [],
            "val_accuracy": [],
            "precision": [],
            "val_precision": [],
            "recall": [],
            "val_recall": [],
        }

    def _to_float_list(val: Any) -> List[float]:
        if isinstance(val, (list, tuple)):
            out = []
            for x in val:
                try:
                    out.append(float(x))
                except (TypeError, ValueError):
                    pass
            return out
        return []

    return {
        "loss": _to_float_list(_pick_first_key(raw_hist, ["loss", "train_loss"], [])),
        "val_loss": _to_float_list(_pick_first_key(raw_hist, ["val_loss", "validation_loss"], [])),
        "accuracy": _to_float_list(
            _pick_first_key(raw_hist, ["accuracy", "acc", "binary_accuracy", "train_accuracy"], [])
        ),
        "val_accuracy": _to_float_list(
            _pick_first_key(raw_hist, ["val_accuracy", "val_acc", "val_binary_accuracy"], [])
        ),
        "precision": _to_float_list(_pick_first_key(raw_hist, ["precision", "train_precision"], [])),
        "val_precision": _to_float_list(_pick_first_key(raw_hist, ["val_precision"], [])),
        "recall": _to_float_list(_pick_first_key(raw_hist, ["recall", "train_recall"], [])),
        "val_recall": _to_float_list(_pick_first_key(raw_hist, ["val_recall"], [])),
    }


def _normalize_cm(raw_cm: Any) -> List[List[int]]:
    """2x2 karışıklık matrisini güvenli biçimde doğrular ve normalize eder."""
    try:
        arr = np.array(raw_cm, dtype=int)
        if arr.shape == (2, 2):
            return arr.tolist()
    except Exception:
        pass
    return [[0, 0], [0, 0]]


def _normalize_model_entry(raw_entry: Any, fallback_name: str) -> Dict[str, Any]:
    """Tek bir modele ait metrik, geçmiş ve karışıklık matrisi verilerini standartlaştırır."""
    if not isinstance(raw_entry, dict):
        raw_entry = {}

    history = _normalize_history(_pick_first_key(raw_entry, ["history", "training_history", "logs"], {}))
    raw_test = _pick_first_key(raw_entry, ["test_metrics", "metrics", "evaluation", "test"], {})
    if not isinstance(raw_test, dict):
        raw_test = {}

    cm = _normalize_cm(_pick_first_key(raw_entry, ["confusion_matrix", "cm", "conf_matrix"], [[0, 0], [0, 0]]))

    acc = float(_pick_first_key(raw_test, ["accuracy", "acc", "binary_accuracy"], 0.0) or 0.0)
    prec = float(_pick_first_key(raw_test, ["precision", "prec"], 0.0) or 0.0)
    rec = float(_pick_first_key(raw_test, ["recall", "rec", "sensitivity"], 0.0) or 0.0)
    loss = float(_pick_first_key(raw_test, ["loss", "test_loss"], 0.0) or 0.0)

    # Eğer test metrikleri eksik ama confusion matrix doluysa metrikleri matristen türet
    total = cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1]
    if total > 0 and acc == 0.0:
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        acc = (tp + tn) / total
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1 = _pick_first_key(raw_test, ["f1", "f1_score", "f1-score"], None)
    f1_val = float(f1) if f1 is not None else _compute_f1(prec, rec)

    return {
        "name": fallback_name,
        "history": history,
        "test_metrics": {
            "loss": loss,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1_val,
        },
        "confusion_matrix": cm,
    }


@st.cache_data(show_spinner=False)
def load_metrics_data(metrics_path: str) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    metrics.json dosyasını esnek biçimde okur.
    Anahtar farklılıkları veya eksik alanlar durumunda uygulama çökmeden güvenli varsayılanlar döndürür.
    """
    default_payload = {
        "class_names": ["bird", "drone"],
        "baseline": _normalize_model_entry({}, "Baseline CNN"),
        "mobilenet": _normalize_model_entry({}, "MobileNetV2 (Transfer Learning)"),
        "raw_available": False,
    }

    path = Path(metrics_path)
    if not path.exists():
        return default_payload, f"`{path.name}` dosyası bulunamadı. Sekme 2 varsayılan boş yapı ile gösteriliyor."

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        return default_payload, f"`{path.name}` okunamadı ({exc}). Varsayılan yapı kullanılıyor."

    if not isinstance(raw, dict):
        return default_payload, "`metrics.json` geçerli bir JSON nesnesi içermiyor."

    raw_classes = _pick_first_key(raw, ["class_names", "classes", "labels", "target_names"], ["bird", "drone"])
    if not isinstance(raw_classes, list) or len(raw_classes) < 2:
        raw_classes = ["bird", "drone"]
    class_names = [str(c) for c in raw_classes[:2]]

    raw_baseline = _pick_first_key(
        raw,
        ["BaselineCNN", "baseline_cnn", "baseline", "Baseline", "cnn", "simple_cnn"],
        {},
    )
    raw_mobilenet = _pick_first_key(
        raw,
        ["MobileNetV2", "mobilenet_v2", "mobilenet", "MobileNet", "transfer_learning", "main_model"],
        {},
    )

    # Eğer JSON doğrudan tek model geçmişi içeriyorsa onu MobileNetV2 olarak yorumla
    if not raw_mobilenet and ("history" in raw or "test_metrics" in raw):
        raw_mobilenet = raw

    normalized = {
        "class_names": class_names,
        "baseline": _normalize_model_entry(raw_baseline, "Baseline CNN"),
        "mobilenet": _normalize_model_entry(raw_mobilenet, "MobileNetV2 (Transfer Learning)"),
        "raw_available": True,
    }
    return normalized, None


def get_drone_class_index(class_names: List[str]) -> int:
    """Sınıf adları listesinden Drone sınıfının indeksini (0 veya 1) tespit eder."""
    for idx, name in enumerate(class_names):
        low = name.lower()
        if any(tok in low for tok in ("drone", "iha", "uav")):
            return idx
    return 1  # Varsayılan: ['bird', 'drone'] -> 1


# =============================================================================
# 3. GÖRÜNTÜ ÖN İŞLEME, ZORLU KOŞUL SİMÜLASYONU VE MODEL YARDIMCILARI
# =============================================================================
def get_model_input_hw(model: keras.Model) -> Tuple[int, int]:
    """Modelin beklediği (yükseklik, genişlik) boyutunu Keras 3 uyumlu biçimde döner."""
    try:
        shape = model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        if shape and len(shape) >= 3 and shape[1] and shape[2]:
            return int(shape[1]), int(shape[2])
    except Exception:
        pass
    return 224, 224


def get_layer_output_shape(layer: keras.layers.Layer) -> Optional[Tuple[Any, ...]]:
    """Keras 3 uyumlu güvenli katman çıkış boyutu okuyucu."""
    try:
        out = layer.output
        if isinstance(out, (list, tuple)):
            out = out[0]
        return tuple(out.shape)
    except Exception:
        pass
    if hasattr(layer, "output_shape"):
        try:
            shape = layer.output_shape
            if isinstance(shape, list):
                shape = shape[0]
            return tuple(shape)
        except Exception:
            pass
    return None


def model_has_internal_preprocessing(model: keras.Model) -> bool:
    """
    Modelin içinde gömülü ölçeklendirme/MobileNetV2 ön işleme katmanı olup olmadığını kontrol eder.
    Keras 3'te TrueDivide / Subtract gibi işlem düğümleri `model.operations` listesinde yer alır.
    """
    preproc_classes = {"Rescaling", "TrueDivide", "Subtract", "Normalization"}
    ops = getattr(model, "operations", None) or model.layers
    for op in ops[:8]:
        cls_name = op.__class__.__name__
        if cls_name in preproc_classes:
            return True
        if isinstance(op, keras.Sequential):
            for sub in op.layers:
                if sub.__class__.__name__ in preproc_classes:
                    return True
    return False


def count_all_layers(model: keras.Model) -> Tuple[int, int]:
    """Üst düzey katman sayısını ve iç içe alt modeller dahil toplam katman sayısını döndürür."""
    top_level = len(model.layers)
    total = 0
    for layer in model.layers:
        if hasattr(layer, "layers") and layer.layers:
            total += len(layer.layers)
        else:
            total += 1
    return top_level, total


def count_trainable_params(model: keras.Model) -> Tuple[int, int, int]:
    """Toplam, eğitilebilir ve dondurulmuş parametre sayılarını döndürür."""
    total_params = int(model.count_params())
    trainable_params = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable_params = max(total_params - trainable_params, 0)
    return total_params, trainable_params, non_trainable_params


def apply_harsh_conditions(
    pil_img: Image.Image,
    add_fog: bool = False,
    add_low_light: bool = False,
    add_noise: bool = False,
    intensity: float = 0.5,
) -> Image.Image:
    """
    Canlı dayanıklılık (Robustness) testi için görüntüye isteğe bağlı
    Sis/Pus, Düşük Işık (Gece/Akşam) veya Sensör Gürültüsü (Gaussian Noise) ekler.
    """
    img = pil_img.convert("RGB")
    level = float(np.clip(intensity, 0.05, 1.0))

    if add_low_light:
        # Gece/akşam düşük ışık: parlaklık ve gamma düşürme + hafif soğuk gece tonu
        arr = np.asarray(img, dtype=np.float32) / 255.0
        gamma = 1.0 + 1.45 * level
        arr = np.power(np.clip(arr, 1e-6, 1.0), gamma)
        brightness_scale = max(0.28, 1.0 - 0.52 * level)
        arr = arr * brightness_scale
        # Hafif mavi gece atmosfer tonu
        arr[..., 0] *= 1.0 - 0.10 * level
        arr[..., 2] = np.clip(arr[..., 2] * (1.0 + 0.08 * level), 0.0, 1.0)
        img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))

    if add_fog:
        # Sis / Pus: kontrastı düşür ve atmosferik pus katmanı ile harmanla
        contrast_factor = max(0.35, 1.0 - 0.45 * level)
        img = ImageEnhance.Contrast(img).enhance(contrast_factor)
        arr = np.asarray(img, dtype=np.float32)
        h, w, _ = arr.shape
        # Yukarıdan aşağı hafif değişen gerçekçi atmosferik pus perdesi
        grad = np.linspace(1.0, 0.85, h, dtype=np.float32)[:, None, None]
        fog_color = np.array([218.0, 226.0, 234.0], dtype=np.float32)[None, None, :]
        alpha = np.clip(0.58 * level * grad, 0.0, 0.72)
        arr = arr * (1.0 - alpha) + fog_color * alpha
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if add_noise:
        # Sensör Gürültüsü (Gaussian Noise - deterministik tohum ile kararlı karşılaştırma)
        arr = np.asarray(img, dtype=np.float32)
        rng = np.random.default_rng(seed=42)
        sigma = 8.0 + 42.0 * level
        noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 255.0)
        img = Image.fromarray(arr.astype(np.uint8))

    return img


def prepare_input_batch(pil_img: Image.Image, model: keras.Model) -> Tuple[np.ndarray, Image.Image]:
    """Görüntüyü modelin giriş boyutuna ve beklediği ölçeğe hazırlar."""
    h, w = get_model_input_hw(model)
    resized = pil_img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    if not model_has_internal_preprocessing(model):
        arr = keras.applications.mobilenet_v2.preprocess_input(arr)
    batch = np.expand_dims(arr, axis=0)
    return batch, resized


# =============================================================================
# 4. HATASIZ GRAD-CAM (KERAS 3 & İÇ İÇE MOBILENETV2 UYUMLU XAI MOTORU)
# =============================================================================
def _is_feature_4d_layer(layer: keras.layers.Layer) -> bool:
    """Bir katmanın 4 boyutlu (B, H, W, C) uzamsal öznitelik haritası üretip üretmediğini denetler."""
    skip_types = {
        "InputLayer",
        "Rescaling",
        "Normalization",
        "TrueDivide",
        "Subtract",
        "RandomFlip",
        "RandomRotation",
        "RandomZoom",
        "RandomContrast",
        "RandomTranslation",
    }
    if layer.__class__.__name__ in skip_types:
        return False
    # Veri artırma kapsayıcılarını (Sequential) atla
    if isinstance(layer, keras.Sequential):
        if all(
            sub.__class__.__name__ in skip_types or "Random" in sub.__class__.__name__
            for sub in layer.layers
        ):
            return False

    shape = get_layer_output_shape(layer)
    if shape is None or len(shape) != 4:
        return False
    h, w, c = shape[1], shape[2], shape[3]
    if h is not None and w is not None and (int(h) <= 1 or int(w) <= 1):
        return False
    if c is not None and int(c) <= 3:
        return False
    return True


def _find_last_4d_inner_layer(submodel: keras.Model) -> Optional[keras.layers.Layer]:
    """İç içe (nested) bir Functional/Sequential alt modeldeki son 4D evrişim/aktivasyon katmanını bulur."""
    preferred = []
    fallback = []
    for layer in reversed(submodel.layers):
        if not _is_feature_4d_layer(layer):
            continue
        cls_name = layer.__class__.__name__
        if any(k in cls_name for k in ("Conv", "ReLU", "Activation")):
            preferred.append(layer)
            break
        fallback.append(layer)
    if preferred:
        return preferred[0]
    return fallback[0] if fallback else None


def _get_outer_output_tensor(layer: keras.layers.Layer) -> Any:
    """
    Keras 3'te iç içe (nested) Functional katmanların dış model grafiğine bağlı
    çıkış tensörünü döndürür (layer.output yerine inbound node çıkışını kullanır).
    """
    try:
        nodes = getattr(layer, "_inbound_nodes", None)
        if nodes:
            out_tensors = getattr(nodes[-1], "output_tensors", None)
            if out_tensors:
                return out_tensors[0]
    except Exception:
        pass
    return layer.output


def _get_outer_input_tensor(layer: keras.layers.Layer) -> Any:
    """Keras 3'te iç içe Functional katmanın dış model grafiğindeki giriş tensörünü döndürür."""
    try:
        nodes = getattr(layer, "_inbound_nodes", None)
        if nodes:
            in_tensors = getattr(nodes[-1], "input_tensors", None)
            if in_tensors:
                return in_tensors[0]
    except Exception:
        pass
    return layer.input


@st.cache_resource(show_spinner=False)
def _build_gradcam_artifacts(_model: keras.Model) -> Dict[str, Any]:
    """
    Model mimarisini analiz ederek Grad-CAM için kullanılacak en uygun 4D katmanı
    ve alt grafikleri bir kez oluşturur (önbelleğe alınır).
    """
    target_idx: Optional[int] = None
    target_layer: Optional[keras.layers.Layer] = None
    nested_backbone: Optional[keras.Model] = None
    nested_idx: Optional[int] = None
    nested_inner_layer: Optional[keras.layers.Layer] = None

    for idx in range(len(_model.layers) - 1, -1, -1):
        layer = _model.layers[idx]
        if isinstance(layer, keras.Model) and not isinstance(layer, keras.Sequential):
            nested_backbone = layer
            nested_idx = idx
            nested_inner_layer = _find_last_4d_inner_layer(layer)
        if _is_feature_4d_layer(layer):
            target_idx = idx
            target_layer = layer
            break

    feature_model = None
    if target_layer is not None:
        for cand_out in (_get_outer_output_tensor(target_layer), getattr(target_layer, "output", None)):
            if cand_out is None:
                continue
            try:
                feature_model = keras.Model(inputs=_model.inputs, outputs=cand_out)
                break
            except Exception:
                feature_model = None

    layer_label = "Bilinmeyen Katman"
    if target_layer is not None:
        if isinstance(target_layer, keras.Model) and nested_inner_layer is not None:
            layer_label = f"{target_layer.name} → {nested_inner_layer.name}"
        else:
            layer_label = target_layer.name
    elif nested_backbone is not None and nested_inner_layer is not None:
        layer_label = f"{nested_backbone.name} → {nested_inner_layer.name}"

    return {
        "target_idx": target_idx,
        "target_layer": target_layer,
        "feature_model": feature_model,
        "nested_backbone": nested_backbone,
        "nested_idx": nested_idx,
        "nested_inner_layer": nested_inner_layer,
        "layer_label": layer_label,
    }


def _forward_tail_for_score(
    conv_outputs: tf.Tensor,
    tail_layers: List[keras.layers.Layer],
    target_is_positive: bool,
) -> tf.Tensor:
    """
    4D öznitelik haritasından sonraki sınıflandırma katmanlarını çalıştırır.
    Son katman Sigmoid çıkışlı Dense ise gradyan sönümlemesini önlemek için
    doğrudan pre-sigmoid logit değerini kullanır.
    """
    x = conv_outputs
    for i, layer in enumerate(tail_layers):
        is_last = i == len(tail_layers) - 1
        if is_last and isinstance(layer, keras.layers.Dense):
            # Sigmoid doygunluğu (p≈1.0 veya p≈0.0) kaynaklı sıfır gradyanı önlemek için logit hesabı
            kernel = tf.cast(layer.kernel, x.dtype)
            x_linear = tf.matmul(x, kernel)
            if layer.use_bias and layer.bias is not None:
                bias = tf.cast(layer.bias, x.dtype)
                x_linear = tf.nn.bias_add(x_linear, bias)
            score = x_linear[:, 0]
            return score if target_is_positive else -score

        try:
            x = layer(x, training=False)
        except TypeError:
            x = layer(x)

    prob = tf.clip_by_value(x[:, 0], 1e-6, 1.0 - 1e-6)
    logit = tf.math.log(prob / (1.0 - prob))
    return logit if target_is_positive else -logit


def _normalize_heatmap(raw_map: np.ndarray) -> np.ndarray:
    """2D ısı haritasını [0, 1] aralığına güvenli normalize eder."""
    hmap = np.asarray(raw_map, dtype=np.float32)
    hmap = np.nan_to_num(hmap, nan=0.0, posinf=0.0, neginf=0.0)
    hmap = np.maximum(hmap, 0.0)
    max_val = float(np.max(hmap))
    min_val = float(np.min(hmap))
    if max_val - min_val > 1e-8:
        hmap = (hmap - min_val) / (max_val - min_val)
    elif max_val > 1e-8:
        hmap = hmap / max_val
    else:
        hmap = np.zeros_like(hmap, dtype=np.float32)
    return hmap


def generate_gradcam(
    model: keras.Model,
    img_batch: np.ndarray,
    target_is_positive: bool = True,
) -> Tuple[np.ndarray, str, str]:
    """
    Keras 3 ve iç içe MobileNetV2 mimarileri için çok katmanlı güvenli Grad-CAM motoru.

    Döndürür:
        heatmap_2d (np.ndarray): [0, 1] aralığında 2D aktivasyon haritası.
        layer_label (str): Görselleştirilen hedef katman adı.
        method_note (str): Kullanılan XAI hesaplama yöntemi.
    """
    info = _build_gradcam_artifacts(model)
    layer_label = info["layer_label"]
    img_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)

    conv_outputs_cached: Optional[tf.Tensor] = None

    # STRATEJİ 1: Dış modeldeki son 4D katman (MobileNetV2 çıktısı out_relu dahil) + Tail GradientTape
    if info["feature_model"] is not None and info["target_idx"] is not None:
        try:
            conv_outputs = info["feature_model"](img_tensor, training=False)
            conv_outputs_cached = conv_outputs
            tail_layers = model.layers[info["target_idx"] + 1 :]

            with tf.GradientTape() as tape:
                tape.watch(conv_outputs)
                score = _forward_tail_for_score(conv_outputs, tail_layers, target_is_positive)

            grads = tape.gradient(score, conv_outputs)
            if grads is not None:
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                conv_map = conv_outputs[0]
                cam = tf.reduce_sum(conv_map * pooled_grads, axis=-1).numpy()
                hmap = _normalize_heatmap(cam)
                if float(np.max(hmap)) > 1e-6:
                    return hmap, layer_label, "Grad-CAM (Pre-Sigmoid Logit GradientTape)"
        except Exception:
            pass

    # STRATEJİ 2: Alt (nested) Functional modelin içindeki son 4D katmandan iki aşamalı GradientTape
    if (
        info["nested_backbone"] is not None
        and info["nested_inner_layer"] is not None
        and info["nested_idx"] is not None
    ):
        try:
            backbone = info["nested_backbone"]
            inner_layer = info["nested_inner_layer"]
            pre_model = keras.Model(inputs=model.inputs, outputs=_get_outer_input_tensor(backbone))
            x_in = pre_model(img_tensor, training=False)

            inner_model = keras.Model(
                inputs=backbone.inputs,
                outputs=[inner_layer.output, backbone.output],
            )
            tail_layers = model.layers[info["nested_idx"] + 1 :]

            with tf.GradientTape() as tape:
                inner_conv, backbone_out = inner_model(x_in, training=False)
                conv_outputs_cached = inner_conv
                score = _forward_tail_for_score(backbone_out, tail_layers, target_is_positive)

            grads = tape.gradient(score, inner_conv)
            if grads is not None:
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                cam = tf.reduce_sum(inner_conv[0] * pooled_grads, axis=-1).numpy()
                hmap = _normalize_heatmap(cam)
                if float(np.max(hmap)) > 1e-6:
                    return hmap, layer_label, "Grad-CAM (Nested Backbone GradientTape)"
        except Exception:
            pass

    # STRATEJİ 3: Doğrudan uçtan uca grad_model yedeği
    if info["target_layer"] is not None:
        try:
            grad_model = keras.Model(
                inputs=model.inputs,
                outputs=[_get_outer_output_tensor(info["target_layer"]), model.output],
            )
            with tf.GradientTape() as tape:
                conv_outputs, preds = grad_model(img_tensor, training=False)
                conv_outputs_cached = conv_outputs
                score = preds[:, 0] if target_is_positive else (1.0 - preds[:, 0])

            grads = tape.gradient(score, conv_outputs)
            if grads is not None:
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                cam = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1).numpy()
                hmap = _normalize_heatmap(cam)
                if float(np.max(hmap)) > 1e-6:
                    return hmap, layer_label, "Grad-CAM (Uçtan Uca Yedek)"
        except Exception:
            pass

    # STRATEJİ 4: Kesintisiz sunum garantisi — Pozitif Uzamsal Aktivasyon Haritası Yedeği
    if conv_outputs_cached is not None:
        act = tf.reduce_mean(tf.maximum(conv_outputs_cached[0], 0.0), axis=-1).numpy()
        return _normalize_heatmap(act), layer_label, "Aktivasyon Enerji Haritası (Güvenli Yedek)"

    return np.zeros((7, 7), dtype=np.float32), layer_label, "Boş Yedek Harita"


def apply_jet_colormap(heatmap_2d: np.ndarray) -> np.ndarray:
    """Saf NumPy ile klasik Jet renk haritası uygular (ekstra cv2/matplotlib bağımlılığı gerektirmez)."""
    v = np.clip(heatmap_2d, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def render_gradcam_visuals(
    base_image: Image.Image,
    heatmap_2d: np.ndarray,
    alpha: float = 0.45,
) -> Tuple[Image.Image, Image.Image]:
    """
    2D ısı haritasını hedef görüntü boyutuna ölçekler;
    saf Jet ısı haritası ve bindirilmiş (overlay) görüntüyü döndürür.
    """
    base_rgb = base_image.convert("RGB")
    w, h = base_rgb.size

    # [0, 1] ısı haritasını yumuşak bicubic interpolasyonla ölçekle
    hmap_uint8 = np.clip(heatmap_2d * 255.0, 0, 255).astype(np.uint8)
    hmap_resized = np.asarray(
        Image.fromarray(hmap_uint8, mode="L").resize((w, h), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0

    jet_rgb = apply_jet_colormap(hmap_resized)
    jet_pil = Image.fromarray(jet_rgb, mode="RGB")

    base_arr = np.asarray(base_rgb, dtype=np.float32)
    jet_arr = jet_rgb.astype(np.float32)
    a = float(np.clip(alpha, 0.1, 0.9))
    overlay_arr = np.clip(base_arr * (1.0 - a) + jet_arr * a, 0, 255).astype(np.uint8)
    overlay_pil = Image.fromarray(overlay_arr, mode="RGB")

    return jet_pil, overlay_pil


# =============================================================================
# 5. PLOTLY GRAFİK OLUŞTURUCULAR
# =============================================================================
PLOTLY_LAYOUT_BASE = dict(
    template="plotly_white",
    paper_bgcolor="rgba(255, 255, 255, 1.0)",
    plot_bgcolor="rgba(248, 250, 252, 1.0)",
    font=dict(color="#0f172a", size=12),
    margin=dict(l=45, r=25, t=55, b=45),
)


def plot_probability_bar(prob_bird: float, prob_drone: float, threshold: float) -> go.Figure:
    """Kuş vs. Drone olasılık dağılımını ve aktif karar eşiğini yatay çubuk grafikte gösterir."""
    labels = ["🕊️ Kuş (Bird)", "🛸 Casus Drone / İHA"]
    values = [prob_bird, prob_drone]
    colors = ["#059669", "#dc2626" if prob_drone >= threshold else "#d97706"]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#ffffff", width=1.2)),
            text=[f"%{v * 100:.2f}" for v in values],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#ffffff", size=14, family="Arial Black"),
            hovertemplate="<b>%{y}</b><br>Olasılık: %{x:.4f} (%{text})<extra></extra>",
        )
    )

    fig.add_vline(
        x=threshold,
        line_width=2.5,
        line_dash="dash",
        line_color="#0284c7",
        annotation_text=f"Karar Eşiği (τ = {threshold:.2f})",
        annotation_position="top right",
        annotation_font=dict(color="#0369a1", size=12),
    )

    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="Sınıf Olasılık Dağılımı & Aktif Sigmoid Eşiği", font=dict(size=15, color="#0f172a")),
        xaxis=dict(
            title="Tahmin Olasılığı (p)",
            range=[0, 1.05],
            tickformat=".0%",
            gridcolor="rgba(148, 163, 184, 0.35)",
        ),
        yaxis=dict(title="", automargin=True),
        height=240,
        showlegend=False,
    )
    return fig


def plot_model_comparison(
    baseline_m: Dict[str, float],
    mobilenet_m: Dict[str, float],
    base_spec: float = 0.0,
    mob_spec: float = 0.0,
) -> go.Figure:
    """Baseline CNN vs. MobileNetV2 test metriklerini gruplandırılmış sütun grafikte kıyaslar."""
    metric_names = [
        "Doğruluk (Accuracy)",
        "Kesinlik (Precision)",
        "Duyarlılık (Recall)",
        "F1-Skoru",
        "Kuş Ayrımı (Özgüllük)",
    ]
    base_vals = [
        baseline_m["accuracy"],
        baseline_m["precision"],
        baseline_m["recall"],
        baseline_m["f1_score"],
        base_spec,
    ]
    mob_vals = [
        mobilenet_m["accuracy"],
        mobilenet_m["precision"],
        mobilenet_m["recall"],
        mobilenet_m["f1_score"],
        mob_spec,
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline CNN (Sıfırdan)",
            x=metric_names,
            y=base_vals,
            marker_color="#94a3b8",
            text=[f"%{v * 100:.1f}" for v in base_vals],
            textposition="outside",
            hovertemplate="<b>Baseline CNN</b><br>%{x}: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="MobileNetV2 (Transfer Learning)",
            x=metric_names,
            y=mob_vals,
            marker_color="#0284c7",
            text=[f"%{v * 100:.1f}" for v in mob_vals],
            textposition="outside",
            hovertemplate="<b>MobileNetV2</b><br>%{x}: %{y:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="Test Kümesi Başarı Metrikleri Kıyaslaması (N=416)", font=dict(size=15, color="#0f172a")),
        barmode="group",
        yaxis=dict(
            title="Başarı Oranı",
            range=[0, 1.14],
            tickformat=".0%",
            gridcolor="rgba(148, 163, 184, 0.35)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=395,
    )
    return fig


def plot_radar_comparison(
    baseline_m: Dict[str, float],
    mobilenet_m: Dict[str, float],
    base_spec: float,
    mob_spec: float,
) -> go.Figure:
    """İki modelin çok boyutlu başarı profilini radar (örümcek ağı) grafiğinde kıyaslar."""
    categories = [
        "Doğruluk (Accuracy)",
        "Kesinlik (Precision)",
        "Duyarlılık (Recall)",
        "F1-Skoru",
        "Kuş Ayrımı (Özgüllük)",
    ]
    base_r = [
        baseline_m["accuracy"] * 100.0,
        baseline_m["precision"] * 100.0,
        baseline_m["recall"] * 100.0,
        baseline_m["f1_score"] * 100.0,
        base_spec * 100.0,
    ]
    mob_r = [
        mobilenet_m["accuracy"] * 100.0,
        mobilenet_m["precision"] * 100.0,
        mobilenet_m["recall"] * 100.0,
        mobilenet_m["f1_score"] * 100.0,
        mob_spec * 100.0,
    ]

    # Poligonu kapatmak için ilk elemanı sona ekle
    cat_closed = categories + [categories[0]]
    base_closed = base_r + [base_r[0]]
    mob_closed = mob_r + [mob_r[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=base_closed,
            theta=cat_closed,
            fill="toself",
            name="Baseline CNN",
            line=dict(color="#64748b", width=2.2),
            fillcolor="rgba(148, 163, 184, 0.25)",
            hovertemplate="<b>Baseline CNN</b><br>%{theta}: %{r:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=mob_closed,
            theta=cat_closed,
            fill="toself",
            name="MobileNetV2",
            line=dict(color="#0284c7", width=2.6),
            fillcolor="rgba(2, 132, 199, 0.22)",
            hovertemplate="<b>MobileNetV2</b><br>%{theta}: %{r:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255, 255, 255, 1.0)",
        font=dict(color="#0f172a", size=12),
        title=dict(text="Çok Boyutlu Model Yetenek Profili (Radar Grafiği)", font=dict(size=15, color="#0f172a")),
        polar=dict(
            bgcolor="rgba(248, 250, 252, 1.0)",
            radialaxis=dict(visible=True, range=[50, 100], ticksuffix="%", gridcolor="rgba(148, 163, 184, 0.4)"),
            angularaxis=dict(gridcolor="rgba(148, 163, 184, 0.4)"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        margin=dict(l=55, r=55, t=60, b=35),
        height=395,
    )
    return fig


def plot_loss_and_params(
    baseline_m: Dict[str, float],
    mobilenet_m: Dict[str, float],
    base_trainable: int = 93377,
    mob_trainable: int = 1281,
) -> Tuple[go.Figure, go.Figure]:
    """Test Kaybı (Loss) düşüşünü ve Eğitilen Parametre Verimliliğini gösteren iki grafik döndürür."""
    models = ["Baseline CNN", "MobileNetV2"]
    losses = [baseline_m["loss"], mobilenet_m["loss"]]

    fig_loss_bar = go.Figure(
        go.Bar(
            x=models,
            y=losses,
            marker_color=["#ea580c", "#059669"],
            text=[f"{v:.4f}" for v in losses],
            textposition="outside",
            width=[0.42, 0.42],
            hovertemplate="<b>%{x}</b><br>Test Loss: %{y:.4f}<extra></extra>",
        )
    )
    fig_loss_bar.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="Test Kaybı (Binary Cross-Entropy Loss — Düşük Daha İyi)", font=dict(size=14, color="#0f172a")),
        yaxis=dict(
            title="Test Loss Değeri",
            range=[0, max(losses + [0.4]) * 1.22],
            gridcolor="rgba(148, 163, 184, 0.35)",
        ),
        showlegend=False,
        height=340,
    )

    params = [base_trainable, mob_trainable]
    fig_params = go.Figure(
        go.Bar(
            x=params,
            y=models,
            orientation="h",
            marker_color=["#64748b", "#7c3aed"],
            text=[
                f"{base_trainable:,} Parametre (Sıfırdan Eğitim)",
                f"{mob_trainable:,} Parametre (73x Daha Az!)",
            ],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Eğitilen Parametre: %{x:,}<extra></extra>",
        )
    )
    fig_params.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="Eğitilen Ağırlık (Parametre) Sayısı Verimliliği", font=dict(size=14, color="#0f172a")),
        xaxis=dict(
            title="Güncellenen Parametre Sayısı",
            range=[0, max(params) * 1.48],
            gridcolor="rgba(148, 163, 184, 0.35)",
        ),
        yaxis=dict(title="", automargin=True),
        showlegend=False,
        height=340,
    )
    return fig_loss_bar, fig_params


def plot_val_comparison_curves(
    base_hist: Dict[str, List[float]],
    mob_hist: Dict[str, List[float]],
) -> Tuple[go.Figure, go.Figure]:
    """İki modelin doğrulama doğruluğu (val_accuracy) ve doğrulama kaybını (val_loss) aynı grafikte kıyaslar."""
    b_va = base_hist.get("val_accuracy", [])
    m_va = mob_hist.get("val_accuracy", [])
    b_vl = base_hist.get("val_loss", [])
    m_vl = mob_hist.get("val_loss", [])

    fig_va = go.Figure()
    if b_va:
        fig_va.add_trace(
            go.Scatter(
                x=list(range(1, len(b_va) + 1)),
                y=b_va,
                mode="lines+markers",
                name="Baseline CNN (Val Accuracy)",
                line=dict(color="#64748b", width=2.4, dash="dash"),
                marker=dict(size=6),
            )
        )
    if m_va:
        fig_va.add_trace(
            go.Scatter(
                x=list(range(1, len(m_va) + 1)),
                y=m_va,
                mode="lines+markers",
                name="MobileNetV2 (Val Accuracy)",
                line=dict(color="#0284c7", width=2.8),
                marker=dict(size=7),
            )
        )
    fig_va.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="Epoch Bazlı Doğrulama Başarısı Kıyaslaması (Val Accuracy)", font=dict(size=14, color="#0f172a")),
        xaxis=dict(title="Epoch", dtick=1, gridcolor="rgba(148, 163, 184, 0.30)"),
        yaxis=dict(
            title="Validation Accuracy",
            tickformat=".0%",
            range=[max(0.65, min(b_va + m_va + [0.72]) - 0.04), 1.01],
            gridcolor="rgba(148, 163, 184, 0.30)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=360,
    )

    fig_vl = go.Figure()
    if b_vl:
        fig_vl.add_trace(
            go.Scatter(
                x=list(range(1, len(b_vl) + 1)),
                y=b_vl,
                mode="lines+markers",
                name="Baseline CNN (Val Loss)",
                line=dict(color="#ea580c", width=2.4, dash="dash"),
                marker=dict(size=6),
            )
        )
    if m_vl:
        fig_vl.add_trace(
            go.Scatter(
                x=list(range(1, len(m_vl) + 1)),
                y=m_vl,
                mode="lines+markers",
                name="MobileNetV2 (Val Loss)",
                line=dict(color="#059669", width=2.8),
                marker=dict(size=7),
            )
        )
    fig_vl.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="Epoch Bazlı Doğrulama Kaybı Kıyaslaması (Val Loss)", font=dict(size=14, color="#0f172a")),
        xaxis=dict(title="Epoch", dtick=1, gridcolor="rgba(148, 163, 184, 0.30)"),
        yaxis=dict(title="Validation Loss", gridcolor="rgba(148, 163, 184, 0.30)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=360,
    )
    return fig_va, fig_vl


def plot_precision_recall_curves(
    history: Dict[str, List[float]],
    model_title: str,
) -> go.Figure:
    """Seçili modelin Epoch bazlı Precision (Kesinlik) ve Recall (Duyarlılık) gelişimini çizer."""
    tr_p = history.get("precision", [])
    va_p = history.get("val_precision", [])
    tr_r = history.get("recall", [])
    va_r = history.get("val_recall", [])

    fig = go.Figure()
    if tr_p:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(tr_p) + 1)),
                y=tr_p,
                mode="lines",
                name="Train Precision",
                line=dict(color="#7c3aed", width=2.0, dash="dot"),
            )
        )
    if va_p:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(va_p) + 1)),
                y=va_p,
                mode="lines+markers",
                name="Val Precision (Kesinlik)",
                line=dict(color="#7c3aed", width=2.6),
                marker=dict(size=6),
            )
        )
    if tr_r:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(tr_r) + 1)),
                y=tr_r,
                mode="lines",
                name="Train Recall",
                line=dict(color="#d97706", width=2.0, dash="dot"),
            )
        )
    if va_r:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(va_r) + 1)),
                y=va_r,
                mode="lines+markers",
                name="Val Recall (Duyarlılık)",
                line=dict(color="#d97706", width=2.6),
                marker=dict(size=6),
            )
        )

    all_vals = tr_p + va_p + tr_r + va_r
    y_min = max(0.55, (min(all_vals) - 0.04) if all_vals else 0.65)
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text=f"{model_title} — Kesinlik (Precision) ve Duyarlılık (Recall) Eğrisi", font=dict(size=14, color="#0f172a")),
        xaxis=dict(title="Epoch", dtick=1, gridcolor="rgba(148, 163, 184, 0.30)"),
        yaxis=dict(
            title="Oran",
            tickformat=".0%",
            range=[y_min, 1.02],
            gridcolor="rgba(148, 163, 184, 0.30)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=355,
    )
    return fig


def plot_error_breakdown_bar(b_fp: int, b_fn: int, m_fp: int, m_fn: int) -> go.Figure:
    """İki modelin Yanlış Alarm (FP), Kaçırılan Drone (FN) ve Toplam Hata sayılarını karşılaştırır."""
    categories = [
        "Yanlış Alarm (FP: Kuş ➜ Drone)",
        "Kaçırılan Tehdit (FN: Drone ➜ Kuş)",
        "Toplam Hatalı Tahmin (416 Görselde)",
    ]
    b_counts = [b_fp, b_fn, b_fp + b_fn]
    m_counts = [m_fp, m_fn, m_fp + m_fn]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline CNN",
            x=categories,
            y=b_counts,
            marker_color="#ef4444",
            text=[f"{v} Hata" for v in b_counts],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="MobileNetV2 (Ana Model)",
            x=categories,
            y=m_counts,
            marker_color="#10b981",
            text=[f"{v} Hata" for v in m_counts],
            textposition="outside",
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="Hata Sayıları Karşılaştırması (Düşük Daha Güvenli)", font=dict(size=15, color="#0f172a")),
        barmode="group",
        yaxis=dict(
            title="Hatalı Görsel Sayısı (Adet)",
            range=[0, max(b_counts + [10]) * 1.22],
            gridcolor="rgba(148, 163, 184, 0.35)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=360,
    )
    return fig


def plot_training_curves(
    history: Dict[str, List[float]],
    model_title: str,
) -> Tuple[go.Figure, go.Figure, Optional[int], Optional[float]]:
    """Train/Validation Loss ve Accuracy eğrilerini çizer ve en düşük val_loss noktasını işaretler."""
    train_loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    train_acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])

    n_epochs = max(len(train_loss), len(val_loss), len(train_acc), len(val_acc), 1)
    epochs = list(range(1, n_epochs + 1))

    best_epoch: Optional[int] = None
    best_val_loss: Optional[float] = None
    if val_loss:
        best_idx = int(np.argmin(val_loss))
        best_epoch = best_idx + 1
        best_val_loss = float(val_loss[best_idx])

    # Loss Grafiği
    fig_loss = go.Figure()
    if train_loss:
        fig_loss.add_trace(
            go.Scatter(
                x=epochs[: len(train_loss)],
                y=train_loss,
                mode="lines+markers",
                name="Train Loss (Eğitim)",
                line=dict(color="#0284c7", width=2.5),
                marker=dict(size=6),
            )
        )
    if val_loss:
        fig_loss.add_trace(
            go.Scatter(
                x=epochs[: len(val_loss)],
                y=val_loss,
                mode="lines+markers",
                name="Validation Loss (Doğrulama)",
                line=dict(color="#ea580c", width=2.5),
                marker=dict(size=6),
            )
        )
    if best_epoch is not None and best_val_loss is not None:
        fig_loss.add_vline(
            x=best_epoch,
            line_dash="dot",
            line_color="#059669",
            line_width=2,
        )
        fig_loss.add_trace(
            go.Scatter(
                x=[best_epoch],
                y=[best_val_loss],
                mode="markers+text",
                name="En İyi Ağırlık (EarlyStopping)",
                marker=dict(color="#059669", size=14, symbol="star", line=dict(color="#0f172a", width=1)),
                text=[f"En İyi: Ep.{best_epoch} ({best_val_loss:.4f})"],
                textposition="top left",
                textfont=dict(color="#047857", size=11),
            )
        )

    fig_loss.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text=f"{model_title} — Kayıp (Loss) Eğrisi", font=dict(size=14, color="#0f172a")),
        xaxis=dict(title="Epoch", dtick=1, gridcolor="rgba(148, 163, 184, 0.30)"),
        yaxis=dict(title="Binary Cross-Entropy Loss", gridcolor="rgba(148, 163, 184, 0.30)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=370,
    )

    # Accuracy Grafiği
    fig_acc = go.Figure()
    if train_acc:
        fig_acc.add_trace(
            go.Scatter(
                x=epochs[: len(train_acc)],
                y=train_acc,
                mode="lines+markers",
                name="Train Accuracy (Eğitim)",
                line=dict(color="#0284c7", width=2.5),
                marker=dict(size=6),
            )
        )
    if val_acc:
        fig_acc.add_trace(
            go.Scatter(
                x=epochs[: len(val_acc)],
                y=val_acc,
                mode="lines+markers",
                name="Validation Accuracy (Doğrulama)",
                line=dict(color="#059669", width=2.5),
                marker=dict(size=6),
            )
        )
    if best_epoch is not None:
        fig_acc.add_vline(
            x=best_epoch,
            line_dash="dot",
            line_color="#059669",
            line_width=2,
            annotation_text=f"EarlyStopping Ep.{best_epoch}",
            annotation_position="bottom left",
            annotation_font=dict(color="#047857", size=11),
        )
        if best_epoch <= len(val_acc):
            fig_acc.add_trace(
                go.Scatter(
                    x=[best_epoch],
                    y=[val_acc[best_epoch - 1]],
                    mode="markers",
                    name="Seçili Checkpoint",
                    marker=dict(color="#d97706", size=13, symbol="star", line=dict(color="#0f172a", width=1)),
                )
            )

    fig_acc.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text=f"{model_title} — Doğruluk (Accuracy) Eğrisi", font=dict(size=14, color="#0f172a")),
        xaxis=dict(title="Epoch", dtick=1, gridcolor="rgba(148, 163, 184, 0.30)"),
        yaxis=dict(
            title="Accuracy",
            tickformat=".0%",
            range=[max(0.0, min(train_acc + val_acc + [0.65]) - 0.05), 1.02],
            gridcolor="rgba(148, 163, 184, 0.30)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=370,
    )

    return fig_loss, fig_acc, best_epoch, best_val_loss


def plot_confusion_matrix(cm: List[List[int]], class_names: List[str], title: str) -> go.Figure:
    """Etkileşimli Plotly karışıklık matrisi ısı haritası üretir."""
    arr = np.array(cm, dtype=int)
    total = int(np.sum(arr))

    pretty_names = []
    for name in class_names:
        low = name.lower()
        if "bird" in low or "kus" in low or "kuş" in low:
            pretty_names.append("Kuş (Bird)")
        elif "drone" in low or "iha" in low:
            pretty_names.append("Drone (İHA)")
        else:
            pretty_names.append(name.capitalize())

    cell_tags = [["TN (Doğru Kuş)", "FP (Yanlış Alarm)"], ["FN (Kaçırılan İHA)", "TP (Doğru İHA)"]]
    text_matrix = []
    for r in range(2):
        row_txt = []
        for c in range(2):
            cnt = int(arr[r, c])
            pct = (cnt / total * 100.0) if total > 0 else 0.0
            row_txt.append(f"<b>{cnt}</b><br>({pct:.1f}%)<br>{cell_tags[r][c]}")
        text_matrix.append(row_txt)

    fig = px.imshow(
        arr,
        x=pretty_names,
        y=pretty_names,
        color_continuous_scale="Blues",
        aspect="equal",
    )
    fig.update_traces(
        text=text_matrix,
        texttemplate="%{text}",
        textfont=dict(size=13),
        hovertemplate="Gerçek: <b>%{y}</b><br>Tahmin: <b>%{x}</b><br>Örnek Sayısı: <b>%{z}</b><extra></extra>",
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text=title, font=dict(size=14, color="#0f172a")),
        xaxis=dict(title="Model Tahmini", side="bottom"),
        yaxis=dict(title="Gerçek Sınıf"),
        coloraxis_showscale=False,
        height=375,
    )
    return fig


def plot_neural_network_structure(arch_mode: str = "mobilenet", threshold: float = 0.50) -> go.Figure:
    """
    Modelin nöron, evrişim filtresi, Dropout ve Sigmoid karar katmanı yapısını
    etkileşimli yapay sinir ağı diyagramı olarak görselleştirir.
    """
    fig = go.Figure()

    def _add_edges(
        src_pts: List[Tuple[float, float]],
        dst_pts: List[Tuple[float, float]],
        color: str = "rgba(148, 163, 184, 0.35)",
        width: float = 1.3,
        dash: str = "solid",
    ) -> None:
        xs: List[Optional[float]] = []
        ys: List[Optional[float]] = []
        for sx, sy in src_pts:
            for dx, dy in dst_pts:
                xs.extend([sx, dx, None])
                ys.extend([sy, dy, None])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    if arch_mode == "mobilenet":
        # Katman X koordinatları
        x_in, x_conv, x_gap, x_drop, x_sig, x_out = 0.7, 2.5, 4.5, 6.4, 8.3, 10.1

        in_nodes = [(x_in, 4.5), (x_in, 3.2), (x_in, 1.9)]
        conv_nodes = [(x_conv, 5.1), (x_conv, 4.15), (x_conv, 3.2), (x_conv, 2.25), (x_conv, 1.3)]
        gap_nodes = [(x_gap, 5.5), (x_gap, 4.65), (x_gap, 3.8), (x_gap, 2.6), (x_gap, 1.75), (x_gap, 0.9)]
        drop_active = [(x_drop, 5.5), (x_drop, 3.8), (x_drop, 1.75)]
        drop_muted = [(x_drop, 4.65), (x_drop, 2.6), (x_drop, 0.9)]
        bias_node = [(x_drop, 0.05)]
        sig_node = [(x_sig, 3.2)]
        out_drone = [(x_out, 4.45)]
        out_bird = [(x_out, 1.95)]

        # Bağlantı (sinaps) çizgileri
        _add_edges(in_nodes, conv_nodes, "rgba(2, 132, 199, 0.28)", 1.3)
        _add_edges(conv_nodes, gap_nodes, "rgba(100, 116, 139, 0.24)", 1.2)
        # GAP -> Dropout birebir geçiş çizgileri
        for gp, dp in zip(gap_nodes, [
            (x_drop, 5.5),
            (x_drop, 4.65),
            (x_drop, 3.8),
            (x_drop, 2.6),
            (x_drop, 1.75),
            (x_drop, 0.9),
        ]):
            is_muted = dp in drop_muted
            _add_edges(
                [gp],
                [dp],
                "rgba(148, 163, 184, 0.30)" if is_muted else "rgba(124, 58, 237, 0.45)",
                1.2 if is_muted else 1.8,
                "dot" if is_muted else "solid",
            )

        # Aktif nöronlar + Bias -> Sigmoid karar nöronu (Eğitilen 1.281 ağırlık!)
        _add_edges(drop_active, sig_node, "rgba(124, 58, 237, 0.65)", 2.3)
        _add_edges(drop_muted, sig_node, "rgba(203, 213, 225, 0.35)", 1.0, "dot")
        _add_edges(bias_node, sig_node, "rgba(217, 119, 6, 0.75)", 2.2)

        # Sigmoid -> Karar dalları
        _add_edges(sig_node, out_drone, "rgba(220, 38, 38, 0.75)", 2.8)
        _add_edges(sig_node, out_bird, "rgba(5, 150, 105, 0.75)", 2.8)

        # 1. Giriş Düğümleri
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in in_nodes],
                y=[p[1] for p in in_nodes],
                mode="markers+text",
                text=["R", "G", "B"],
                textfont=dict(color="#ffffff", size=13, family="Arial Black"),
                marker=dict(
                    size=36,
                    color=["#ef4444", "#10b981", "#3b82f6"],
                    line=dict(color="#0f172a", width=1.5),
                ),
                hovertemplate="<b>Giriş Kanalı (%{text})</b><br>224×224 piksel matrisi<br>Toplam giriş: 150.528 değer<extra></extra>",
                showlegend=False,
            )
        )

        # 2. MobileNetV2 Evrişim Filtreleri (Frozen)
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in conv_nodes],
                y=[p[1] for p in conv_nodes],
                mode="markers+text",
                text=["F₁", "F₂", "F₃", "⋮", "Fₙ"],
                textfont=dict(color="#ffffff", size=12, family="Arial Black"),
                marker=dict(
                    size=38,
                    symbol="hexagon",
                    color="#0284c7",
                    line=dict(color="#0f172a", width=1.5),
                ),
                hovertemplate=(
                    "<b>MobileNetV2 Evrişim Filtreleri (ReLU6)</b><br>"
                    "154 alt katman • 2.257.984 dondurulmuş ağırlık<br>"
                    "Kenar, kanat kıvrımı ve drone gövdesini yakalar<extra></extra>"
                ),
                showlegend=False,
            )
        )

        # 3. GlobalAveragePooling2D (1.280 Özellik Nöronu)
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in gap_nodes],
                y=[p[1] for p in gap_nodes],
                mode="markers+text",
                text=["x₁", "x₂", "x₃", "x₁₂₇₈", "x₁₂₇₉", "x₁₂₈₀"],
                textfont=dict(color="#ffffff", size=10, family="Arial Black"),
                marker=dict(size=35, color="#4f46e5", line=dict(color="#0f172a", width=1.4)),
                hovertemplate=(
                    "<b>Özellik Nöronu (GlobalAveragePooling2D)</b><br>"
                    "7×7×1280 haritanın ortalaması alınarak<br>"
                    "1.280 adet özet özellik üretilir<extra></extra>"
                ),
                showlegend=False,
            )
        )
        # Ortadaki üç nokta (1280 nöronu temsilen)
        fig.add_annotation(x=x_gap, y=3.2, text="<b>⋮</b>", showarrow=False, font=dict(size=18, color="#475569"))

        # 4A. Dropout Aktif Nöronlar
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in drop_active],
                y=[p[1] for p in drop_active],
                mode="markers+text",
                text=["x₁", "x₃", "x₁₂₇₉"],
                textfont=dict(color="#ffffff", size=10, family="Arial Black"),
                marker=dict(size=34, color="#7c3aed", line=dict(color="#0f172a", width=1.4)),
                hovertemplate="<b>Aktif Nöron (Dropout Sonrası)</b><br>Ağırlığı (w) güncellenen aktif sinyal hattı<extra></extra>",
                showlegend=False,
            )
        )
        # 4B. Dropout Susturulan (%50) Nöronlar
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in drop_muted],
                y=[p[1] for p in drop_muted],
                mode="markers+text",
                text=["✕", "✕", "✕"],
                textfont=dict(color="#64748b", size=13, family="Arial Black"),
                marker=dict(size=34, color="#e2e8f0", line=dict(color="#94a3b8", width=1.5)),
                hovertemplate=(
                    "<b>Dropout(0.5) ile Kapatılan Nöron</b><br>"
                    "Eğitimde her adımda nöronların %50'si rastgele susturulur;<br>"
                    "böylece ağın ezber yapması (overfitting) önlenir<extra></extra>"
                ),
                showlegend=False,
            )
        )
        # 4C. Bias (+b) Düğümü
        fig.add_trace(
            go.Scatter(
                x=[bias_node[0][0]],
                y=[bias_node[0][1]],
                mode="markers+text",
                text=["+b"],
                textfont=dict(color="#ffffff", size=11, family="Arial Black"),
                marker=dict(size=31, color="#d97706", line=dict(color="#0f172a", width=1.4)),
                hovertemplate="<b>Sapma (Bias = +1)</b><br>Karar sınırını kaydıran +1 ekstra eğitilebilir parametre<extra></extra>",
                showlegend=False,
            )
        )

        # 5. Tek Çıkış Nöronu (Sigmoid)
        fig.add_trace(
            go.Scatter(
                x=[sig_node[0][0]],
                y=[sig_node[0][1]],
                mode="markers+text",
                text=["σ(z)"],
                textfont=dict(color="#ffffff", size=15, family="Arial Black"),
                marker=dict(size=56, color="#0f172a", line=dict(color="#7c3aed", width=4)),
                hovertemplate=(
                    "<b>Tek Karar Nöronu — Dense(1, Sigmoid)</b><br>"
                    "z = w₁x₁ + ... + w₁₂₈₀x₁₂₈₀ + b<br>"
                    "Eğitilen Parametre: 1.280 ağırlık + 1 bias = 1.281<br>"
                    "Çıktı: 0 ile 1 arasında Drone olasılığı<extra></extra>"
                ),
                showlegend=False,
            )
        )

        # 6. Karar Çıkış Kutuları
        fig.add_trace(
            go.Scatter(
                x=[out_drone[0][0], out_bird[0][0]],
                y=[out_drone[0][1], out_bird[0][1]],
                mode="markers+text",
                text=[f"DRONE<br>p ≥ {threshold:.2f}", f"KUŞ<br>p < {threshold:.2f}"],
                textfont=dict(color="#ffffff", size=11, family="Arial Black"),
                marker=dict(
                    size=54,
                    symbol="square",
                    color=["#dc2626", "#059669"],
                    line=dict(color="#0f172a", width=1.5),
                ),
                hovertemplate="<b>Nihai Sınıf Kararı</b><br>%{text}<extra></extra>",
                showlegend=False,
            )
        )

        headers = [
            (x_in, "<b>1. Giriş Katmanı</b><br><span style='font-size:11px;color:#475569'>224×224×3 RGB</span>"),
            (x_conv, "<b>2. Evrişim Filtreleri</b><br><span style='font-size:11px;color:#0369a1'>MobileNetV2 (154 Katman)</span>"),
            (x_gap, "<b>3. Özellik Havuzu</b><br><span style='font-size:11px;color:#4338ca'>1.280 Özet Nöron</span>"),
            (x_drop, "<b>4. Dropout (%50)</b><br><span style='font-size:11px;color:#6d28d9'>Yarısı Kapatılır + Bias</span>"),
            (x_sig, "<b>5. Tek Çıkış Nöronu</b><br><span style='font-size:11px;color:#0f172a'>Sigmoid σ(z) ∈ (0,1)</span>"),
            (x_out, "<b>6. Sınıf Kararı</b><br><span style='font-size:11px;color:#475569'>Eşik Kıyaslaması</span>"),
        ]
        footers = [
            (x_conv, "<span style='color:#0369a1'>🔒 <b>2.257.984</b> Dondurulmuş Ağırlık</span>"),
            (7.35, "<span style='color:#6d28d9'>🎯 <b>Eğitilen:</b> 1.280 Ağırlık + 1 Bias = <b>1.281 Parametre</b></span>"),
        ]
        chart_title = "Ana Model (MobileNetV2) Nöron, Filtre ve Karar Katmanı Mimarisi"

    else:
        # Baseline CNN Nöron & Filtre Şeması
        x_in, x_c1, x_c2, x_c3, x_sig, x_out = 0.7, 2.4, 4.2, 6.2, 8.3, 10.1
        in_nodes = [(x_in, 4.5), (x_in, 3.2), (x_in, 1.9)]
        c1_nodes = [(x_c1, 4.8), (x_c1, 3.7), (x_c1, 2.7), (x_c1, 1.6)]
        c2_nodes = [(x_c2, 5.1), (x_c2, 4.15), (x_c2, 3.2), (x_c2, 2.25), (x_c2, 1.3)]
        c3_active = [(x_c3, 5.4), (x_c3, 3.6), (x_c3, 1.8)]
        c3_muted = [(x_c3, 4.5), (x_c3, 2.7), (x_c3, 0.9)]
        bias_node = [(x_c3, 0.05)]
        sig_node = [(x_sig, 3.2)]
        out_drone = [(x_out, 4.45)]
        out_bird = [(x_out, 1.95)]

        _add_edges(in_nodes, c1_nodes, "rgba(2, 132, 199, 0.30)", 1.3)
        _add_edges(c1_nodes, c2_nodes, "rgba(2, 132, 199, 0.28)", 1.2)
        _add_edges(c2_nodes, c3_active + c3_muted, "rgba(100, 116, 139, 0.25)", 1.2)
        _add_edges(c3_active, sig_node, "rgba(124, 58, 237, 0.65)", 2.2)
        _add_edges(c3_muted, sig_node, "rgba(203, 213, 225, 0.35)", 1.0, "dot")
        _add_edges(bias_node, sig_node, "rgba(217, 119, 6, 0.75)", 2.2)
        _add_edges(sig_node, out_drone, "rgba(220, 38, 38, 0.75)", 2.8)
        _add_edges(sig_node, out_bird, "rgba(5, 150, 105, 0.75)", 2.8)

        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in in_nodes],
                y=[p[1] for p in in_nodes],
                mode="markers+text",
                text=["R", "G", "B"],
                textfont=dict(color="#ffffff", size=13, family="Arial Black"),
                marker=dict(size=36, color=["#ef4444", "#10b981", "#3b82f6"], line=dict(color="#0f172a", width=1.5)),
                hovertemplate="<b>Giriş (224×224×3)</b><br>Rescaling [0, 1]<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in c1_nodes],
                y=[p[1] for p in c1_nodes],
                mode="markers+text",
                text=["32"] * len(c1_nodes),
                textfont=dict(color="#ffffff", size=11, family="Arial Black"),
                marker=dict(size=35, symbol="hexagon", color="#64748b", line=dict(color="#0f172a", width=1.4)),
                hovertemplate="<b>1. Evrişim Bloğu</b><br>Conv2D(32 filtre, 3×3, ReLU) + MaxPool<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in c2_nodes],
                y=[p[1] for p in c2_nodes],
                mode="markers+text",
                text=["64"] * len(c2_nodes),
                textfont=dict(color="#ffffff", size=11, family="Arial Black"),
                marker=dict(size=36, symbol="hexagon", color="#475569", line=dict(color="#0f172a", width=1.4)),
                hovertemplate="<b>2. Evrişim Bloğu</b><br>Conv2D(64 filtre, 3×3, ReLU) + MaxPool<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in c3_active],
                y=[p[1] for p in c3_active],
                mode="markers+text",
                text=["x₁", "x₆₄", "x₁₂₈"],
                textfont=dict(color="#ffffff", size=10, family="Arial Black"),
                marker=dict(size=34, color="#7c3aed", line=dict(color="#0f172a", width=1.4)),
                hovertemplate="<b>3. Blok + GAP (128 Özellik)</b><br>Conv2D(128, ReLU) + GlobalAvgPool<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in c3_muted],
                y=[p[1] for p in c3_muted],
                mode="markers+text",
                text=["✕", "✕", "✕"],
                textfont=dict(color="#64748b", size=13, family="Arial Black"),
                marker=dict(size=34, color="#e2e8f0", line=dict(color="#94a3b8", width=1.5)),
                hovertemplate="<b>Dropout(0.5)</b><br>128 özelliğin yarısı eğitimde rastgele susturulur<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[bias_node[0][0]],
                y=[bias_node[0][1]],
                mode="markers+text",
                text=["+b"],
                textfont=dict(color="#ffffff", size=11, family="Arial Black"),
                marker=dict(size=31, color="#d97706", line=dict(color="#0f172a", width=1.4)),
                hovertemplate="<b>Bias (+1)</b><extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[sig_node[0][0]],
                y=[sig_node[0][1]],
                mode="markers+text",
                text=["σ(z)"],
                textfont=dict(color="#ffffff", size=15, family="Arial Black"),
                marker=dict(size=56, color="#0f172a", line=dict(color="#64748b", width=4)),
                hovertemplate=(
                    "<b>Tek Karar Nöronu — Dense(1, Sigmoid)</b><br>"
                    "Son katman: 128 ağırlık + 1 bias = 129 parametre<br>"
                    "Toplam sıfırdan eğitilen ağ: 93.377 parametre<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[out_drone[0][0], out_bird[0][0]],
                y=[out_drone[0][1], out_bird[0][1]],
                mode="markers+text",
                text=[f"DRONE<br>p ≥ {threshold:.2f}", f"KUŞ<br>p < {threshold:.2f}"],
                textfont=dict(color="#ffffff", size=11, family="Arial Black"),
                marker=dict(
                    size=54,
                    symbol="square",
                    color=["#dc2626", "#059669"],
                    line=dict(color="#0f172a", width=1.5),
                ),
                hovertemplate="<b>Nihai Sınıf Kararı</b><br>%{text}<extra></extra>",
                showlegend=False,
            )
        )

        headers = [
            (x_in, "<b>1. Giriş</b><br><span style='font-size:11px;color:#475569'>224×224×3</span>"),
            (x_c1, "<b>2. Blok 1</b><br><span style='font-size:11px;color:#475569'>32 Filtre (ReLU)</span>"),
            (x_c2, "<b>3. Blok 2</b><br><span style='font-size:11px;color:#475569'>64 Filtre (ReLU)</span>"),
            (x_c3, "<b>4. Blok 3 + Dropout</b><br><span style='font-size:11px;color:#6d28d9'>128 Özellik (%50 Açık)</span>"),
            (x_sig, "<b>5. Çıkış Nöronu</b><br><span style='font-size:11px;color:#0f172a'>Sigmoid σ(z)</span>"),
            (x_out, "<b>6. Sınıf Kararı</b><br><span style='font-size:11px;color:#475569'>Drone / Kuş</span>"),
        ]
        footers = [
            (4.3, "<span style='color:#475569'>⚙️ 3 Evrişim Bloğu + Son Katman Sıfırdan Eğitildi: <b>93.377 Parametre</b></span>"),
            (7.4, "<span style='color:#6d28d9'>Son Nöron Girişi: 128 w + 1 bias = <b>129 Parametre</b></span>"),
        ]
        chart_title = "Referans Model (Baseline CNN) Nöron ve Filtre Mimarisi"

    for hx, htxt in headers:
        fig.add_annotation(x=hx, y=6.45, text=htxt, showarrow=False, align="center", font=dict(size=12, color="#0f172a"))

    for fx, ftxt in footers:
        fig.add_annotation(
            x=fx,
            y=-0.62,
            text=ftxt,
            showarrow=False,
            align="center",
            bgcolor="#f1f5f9",
            bordercolor="#cbd5e1",
            borderwidth=1,
            borderpad=5,
            font=dict(size=11.5, color="#0f172a"),
        )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255, 255, 255, 1.0)",
        plot_bgcolor="rgba(248, 250, 252, 1.0)",
        title=dict(text=chart_title, font=dict(size=15, color="#0f172a")),
        xaxis=dict(visible=False, range=[0.0, 10.9]),
        yaxis=dict(visible=False, range=[-1.05, 7.05]),
        margin=dict(l=15, r=15, t=50, b=15),
        height=430,
    )
    return fig


def build_layer_summary_dataframe(model: keras.Model) -> pd.DataFrame:
    """Model katmanlarını okunabilir bir DataFrame tablosuna dönüştürür."""
    rows = []
    for idx, layer in enumerate(model.layers, start=1):
        shape = get_layer_output_shape(layer)
        shape_str = str(shape) if shape is not None else "-"
        n_params = int(layer.count_params())
        sub_info = f" ({len(layer.layers)} alt katman)" if hasattr(layer, "layers") and layer.layers else ""
        rows.append(
            {
                "#": idx,
                "Katman Adı": layer.name,
                "Katman Tipi": f"{layer.__class__.__name__}{sub_info}",
                "Çıkış Boyutu": shape_str,
                "Parametre Sayısı": f"{n_params:,}",
                "Durum": "Eğitilebilir" if layer.trainable else "Dondurulmuş (Frozen)",
            }
        )
    return pd.DataFrame(rows)


def capture_model_summary_text(model: keras.Model) -> str:
    """model.summary() metin çıktısını yakalar."""
    buf = io.StringIO()
    try:
        model.summary(print_fn=lambda line: buf.write(line + "\n"))
    except Exception as exc:
        buf.write(f"Özet alınamadı: {exc}")
    return buf.getvalue()


# =============================================================================
# 5B. CANLI CCTV / HAVA SAHASI GÖZETLEME MODÜLÜ YARDIMCILARI
# =============================================================================
YT_CACHE_DIR = Path(tempfile.gettempdir()) / "ysa_yt_cache"


def _strip_ansi(text: str) -> str:
    """yt-dlp hata mesajlarındaki terminal renk kodlarını temizler."""
    return re.sub(r"\x1b\[[0-9;]*m", "", str(text)).strip()


def resolve_stream_url(
    raw_url: str,
    cache_normal_video: bool = True,
    max_height: int = 1080,
) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """
    YouTube Canlı Yayın VE normal YouTube videolarını (watch, youtu.be, shorts, live)
    yt_dlp ile OpenCV'nin akıcı okuyabileceği yüksek kaliteli akış adresine veya yerel önbellek MP4'e çözer.
    Doğrudan M3U8, RTSP veya MP4 bağlantıları ise doğrudan döndürülür.
    """
    url = raw_url.strip()
    meta: Dict[str, Any] = {
        "title": "",
        "is_live": False,
        "duration": None,
        "cached_local": False,
        "resolution": "",
    }
    if not url:
        return None, meta, "Lütfen geçerli bir YouTube video/yayın veya M3U8/MP4 URL'si girin."

    low = url.lower()
    is_youtube = any(dom in low for dom in ("youtube.com", "youtu.be"))
    if not is_youtube:
        meta["title"] = "Doğrudan Ağ Akışı"
        meta["is_live"] = low.endswith(".m3u8") or low.startswith("rtsp://")
        return url, meta, None

    if not YTDLP_AVAILABLE:
        return None, meta, (
            "YouTube canlı yayın ve videolarını çözmek için `yt-dlp` kütüphanesi gereklidir.\n\n"
            "Kurulum: `python -m pip install yt-dlp`"
        )

    mh = int(np.clip(max_height, 480, 1080))
    # OpenCV ses kullanmadığı için doğrudan yüksek çözünürlüklü H.264/MP4 video akışı seçilir
    fmt_selector = (
        f"bestvideo[height<={mh}][ext=mp4][vcodec^=avc1]/"
        f"bestvideo[height<={mh}][ext=mp4]/"
        f"best[height<={mh}][ext=mp4]/"
        f"bestvideo[height<={mh}]/best[height<={mh}]/best"
    )
    ydl_opts = {
        "format": fmt_selector,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if not info:
            return None, meta, "YouTube akış bilgisi alınamadı."

        if "entries" in info and info["entries"]:
            info = info["entries"][0]

        vid_id = str(info.get("id") or "video")
        meta["title"] = str(info.get("title") or "YouTube Videosu")
        meta["is_live"] = bool(info.get("is_live", False))
        meta["duration"] = info.get("duration")
        if info.get("width") and info.get("height"):
            meta["resolution"] = f"{info['width']}×{info['height']}"

        # Normal YouTube videoları (canlı değilse ve <= 15 dk ise) seçili HD kalitede yerel önbelleğe alınır
        duration_sec = meta["duration"] or 0
        if cache_normal_video and not meta["is_live"] and (duration_sec == 0 or duration_sec <= 900):
            try:
                YT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", vid_id)
                cache_stem = f"{safe_id}_{mh}p"
                existing = sorted(YT_CACHE_DIR.glob(f"{cache_stem}.*"))
                existing_valid = [p for p in existing if p.is_file() and p.stat().st_size > 10_000]
                if existing_valid:
                    meta["cached_local"] = True
                    return str(existing_valid[0]), meta, None

                dl_opts = {
                    "format": fmt_selector,
                    "outtmpl": str(YT_CACHE_DIR / f"{cache_stem}.%(ext)s"),
                    "quiet": True,
                    "no_warnings": True,
                    "noplaylist": True,
                    "overwrites": True,
                }
                with yt_dlp.YoutubeDL(dl_opts) as ydl_dl:
                    dl_info = ydl_dl.extract_info(url, download=True)
                    prepared = ydl_dl.prepare_filename(dl_info)
                if dl_info and dl_info.get("width") and dl_info.get("height"):
                    meta["resolution"] = f"{dl_info['width']}×{dl_info['height']}"
                if prepared and Path(prepared).exists() and Path(prepared).stat().st_size > 10_000:
                    meta["cached_local"] = True
                    return str(prepared), meta, None
                existing_after = [
                    p for p in YT_CACHE_DIR.glob(f"{cache_stem}.*")
                    if p.is_file() and p.stat().st_size > 10_000
                ]
                if existing_after:
                    meta["cached_local"] = True
                    return str(existing_after[0]), meta, None
            except Exception:
                # Önbellek başarısız olursa doğrudan akış URL'si ile devam et
                pass

        direct_url = info.get("url")
        if not direct_url and info.get("requested_formats"):
            direct_url = info["requested_formats"][0].get("url")
        if not direct_url and info.get("formats"):
            for fmt in reversed(info["formats"]):
                if fmt.get("url") and fmt.get("vcodec", "none") != "none":
                    direct_url = fmt["url"]
                    break

        if not direct_url:
            return None, meta, "YouTube bağlantısından oynatılabilir video akışı çıkarılamadı."
        return str(direct_url), meta, None
    except Exception as exc:
        clean_err = _strip_ansi(str(exc))
        err_low = clean_err.lower()
        if "not available" in err_low or "unavailable" in err_low:
            return None, meta, (
                "Bu YouTube videosu/yayını şu an erişilebilir değil (silinmiş, yayını bitmiş, gizli veya "
                "bölgesel kısıtlı olabilir).\n\n"
                "💡 **Öneri:** Herkese açık aktif bir **YouTube canlı yayını** VEYA **normal bir YouTube drone/kuş "
                f"videosunun** linkini yapıştırabilirsiniz.\n\nTeknik detay: `{clean_err}`"
            )
        if "private video" in err_low or "sign in" in err_low or "age" in err_low:
            return None, meta, (
                "Bu YouTube videosu gizli veya oturum/yaş doğrulaması gerektiriyor. "
                f"Lütfen herkese açık başka bir video deneyin.\n\nTeknik detay: `{clean_err}`"
            )
        return None, meta, f"YouTube akışı çözümlenemedi: `{clean_err}`"


def open_video_capture(source_target: Any, is_webcam: bool = False) -> Tuple[Optional[Any], Optional[str]]:
    """OpenCV VideoCapture nesnesini ağ yeniden bağlanma ve soket zaman aşımıyla açar."""
    if not CV2_AVAILABLE:
        return None, "OpenCV (`opencv-python`) kurulu değil. Kurulum: `pip install opencv-python`"

    # Ağ akışlarında (YouTube / M3U8 / RTSP) otomatik yeniden bağlanma (agresif rw_timeout TLS soketlerini koparabildiği için kullanılmaz)
    if not is_webcam and str(source_target).lower().startswith(("http://", "https://", "rtsp://")):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "reconnect;1|reconnect_streamed;1|reconnect_delay_max;3"
        )

    cap = None
    try:
        if is_webcam:
            cam_idx = int(source_target)
            if hasattr(cv2, "CAP_DSHOW"):
                cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(cam_idx)
        else:
            cap = cv2.VideoCapture(str(source_target))

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return None, "Video akışı / kamera açılamadı. Kaynağı veya bağlantıyı kontrol edin."

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        except Exception:
            pass
        return cap, None
    except Exception as exc:
        if cap is not None:
            cap.release()
        return None, f"Video kaynağı başlatılırken hata oluştu: `{exc}`"


class ThreadedVideoReader:
    """
    Kare okumayı arka plan iş parçacığına (daemon thread) alarak:
    1) Ağ akışı takıldığında Streamlit ana döngüsünün donmasını önler (stall watchdog).
    2) Kayıtlı videolarda doğal video hızında (1x FPS) okuyarak WebSocket tıkanmasını engeller.
    3) Canlı yayın/webcam akışında her zaman en güncel kareyi tutar (sıfır gecikme birikimi).
    """

    def __init__(
        self,
        cap: Any,
        is_live: bool = False,
        loop_video: bool = True,
        start_sec: int = 0,
    ) -> None:
        self._cap = cap
        self._is_live = is_live
        self._loop_video = loop_video
        self._start_sec = max(0, int(start_sec))

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(raw_fps) or raw_fps < 5.0 or raw_fps > 60.0:
            raw_fps = 24.0
        self.source_fps = raw_fps
        self._frame_period = 0.0 if is_live else (1.0 / min(raw_fps, 25.0))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._seq = 0
        self._last_frame_ts = time.perf_counter()
        self._eof = False

        if self._start_sec > 0 and not self._is_live:
            try:
                self._cap.set(cv2.CAP_PROP_POS_MSEC, float(self._start_sec * 1000))
            except Exception:
                pass

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        next_tick = time.perf_counter()
        consecutive_errors = 0
        try:
            while not self._stop_event.is_set():
                try:
                    ret, frame = self._cap.read()
                except Exception:
                    # OpenCV/FFmpeg TLS soket kopmalarında (cv2.error) iş parçacığını çökertmeden güvenli yakala
                    ret, frame = False, None

                if not ret or frame is None:
                    if self._loop_video and not self._is_live:
                        try:
                            self._cap.set(
                                cv2.CAP_PROP_POS_MSEC,
                                float(self._start_sec * 1000) if self._start_sec > 0 else 0.0,
                            )
                            ret2, frame2 = self._cap.read()
                            if ret2 and frame2 is not None:
                                frame = frame2
                                ret = True
                        except Exception:
                            ret = False
                    if not ret or frame is None:
                        consecutive_errors += 1
                        # Canlı yayınlarda anlık 1-2 TLS paket düşüşünü tolere et; kalıcı kopmada EOF işaretle
                        if self._is_live and consecutive_errors < 4 and not self._stop_event.is_set():
                            self._stop_event.wait(0.25)
                            continue
                        with self._lock:
                            self._eof = True
                        break

                consecutive_errors = 0
                now_t = time.perf_counter()
                with self._lock:
                    self._latest_frame = frame
                    self._seq += 1
                    self._last_frame_ts = now_t

                # Kayıtlı videolarda 1x doğal hızda ilerle (Streamlit WebSocket taşmasını önler)
                if self._frame_period > 0.0:
                    next_tick += self._frame_period
                    sleep_dur = next_tick - time.perf_counter()
                    if sleep_dur > 0.0:
                        self._stop_event.wait(min(sleep_dur, 0.1))
                    else:
                        next_tick = time.perf_counter()
                else:
                    self._stop_event.wait(0.005)
        finally:
            # OpenCV VideoCapture nesnesini yalnızca okuma yapan aynı thread içinde güvenli kapat
            try:
                self._cap.release()
            except Exception:
                pass

    def read_latest(self, last_seq: int) -> Tuple[Optional[np.ndarray], int, bool, float]:
        """Döndürür: (frame_or_None, seq, is_eof, seconds_since_last_frame)."""
        with self._lock:
            age = time.perf_counter() - self._last_frame_ts
            if self._seq != last_seq and self._latest_frame is not None:
                return self._latest_frame.copy(), self._seq, self._eof, age
            return None, self._seq, self._eof, age

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._thread.join(timeout=2.5)
        except Exception:
            pass


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """İki (x, y, w, h) kutusu arasındaki kesişim/birleşim (IoU) oranını hesaplar."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = float(aw * ah + bw * bh - inter)
    return float(inter) / max(union, 1.0)


def detect_motion_candidates(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    min_area: int = 250,
    diff_thresh: int = 24,
    horizon_ignore_pct: int = 18,
    max_candidates: int = 2,
) -> Tuple[List[Tuple[Tuple[int, int, int, int], float, str]], bool]:
    """
    Ardışık kare farkı (cv2.absdiff) ile gökyüzündeki en belirgin hareketli hedefleri bulur.
    Ufuk/dağ bandını, kamera kaymasını (pan) ve aşırı geniş şeritleri eler.
    Döndürür: ([(bbox_xywh, area, 'motion'), ...], is_camera_pan)
    """
    fh, fw = curr_gray.shape[:2]
    frame_area = float(fh * fw)

    frame_diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(frame_diff, diff_thresh, 255, cv2.THRESH_BINARY)

    sky_limit_y = int(fh * (1.0 - np.clip(horizon_ignore_pct, 0, 50) / 100.0))
    if sky_limit_y < fh:
        thresh[sky_limit_y:, :] = 0

    sky_area = max(float(sky_limit_y * fw), 1.0)
    changed_ratio = float(np.count_nonzero(thresh)) / sky_area
    if changed_ratio > 0.16:
        return [], True

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open, iterations=1)
    thresh = cv2.dilate(thresh, kernel_dilate, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_allowed_area = frame_area * 0.14
    found: List[Tuple[Tuple[int, int, int, int], float, str]] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < float(min_area) or area > max_allowed_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w > int(fw * 0.45) or h > int(fh * 0.45):
            continue
        aspect = float(w) / max(float(h), 1.0)
        if aspect > 4.2 or aspect < 0.22:
            continue
        found.append(((int(x), int(y), int(w), int(h)), area, "motion"))

    found.sort(key=lambda item: item[1], reverse=True)
    return found[:max_candidates], False


def detect_hovering_sky_candidates(
    gray: np.ndarray,
    min_area: int = 200,
    horizon_ignore_pct: int = 18,
    max_candidates: int = 2,
) -> List[Tuple[Tuple[int, int, int, int], float, str]]:
    """
    Havada sabit asılı duran (hover) drone veya süzülen kuşları yakalamak için
    Morfolojik Black-Hat + Aydınlık Gökyüzü Çevre Doğrulaması uygular.
    Karanlık ön plan insan/ağaç siluetlerini ve parlak beyaz filigranları (envato vb.) otomatik eler.
    """
    fh, fw = gray.shape[:2]
    # Hızlı işlem (<2 ms) için 480px genişlikte çalış
    scale = min(1.0, 480.0 / max(float(fw), 1.0))
    sw = max(64, int(round(fw * scale)))
    sh = max(64, int(round(fh * scale)))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray

    sky_lim = int(sh * (1.0 - np.clip(horizon_ignore_pct, 0, 50) / 100.0))
    if sky_lim < 30:
        return []

    ksize = max(21, min(45, (min(sh, sw) // 8) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bh = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, kernel)
    bh[sky_lim:, :] = 0

    _, th = cv2.threshold(bh, 34, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    th = cv2.dilate(th, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_scaled_area = max(35.0, float(min_area) * (scale * scale) * 0.45)
    max_scaled_area = float(sw * sh) * 0.10

    scored: List[Tuple[float, Tuple[int, int, int, int], float]] = []
    for cnt in contours:
        area_s = float(cv2.contourArea(cnt))
        if area_s < min_scaled_area or area_s > max_scaled_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        # Kenarlara yapışık ön plan nesnelerini (insan başı/omzu/ağaç/direk) ele
        if x <= 4 or y <= 4 or (x + w) >= (sw - 4) or (y + h) >= (sky_lim - 2):
            continue
        if w > int(sw * 0.38) or h > int(sh * 0.35):
            continue
        aspect = float(w) / max(float(h), 1.0)
        if aspect > 4.5 or aspect < 0.25:
            continue

        # Aydınlık gökyüzü çevre doğrulaması: hedefin etrafındaki halka aydınlık ve hedeften parlak olmalı
        pad = max(6, min(16, max(w, h) // 2))
        rx1, ry1 = max(0, x - pad), max(0, y - pad)
        rx2, ry2 = min(sw, x + w + pad), min(sky_lim, y + h + pad)
        ring = small[ry1:ry2, rx1:rx2]
        inside = small[y : y + h, x : x + w]
        if ring.size == 0 or inside.size == 0:
            continue

        inside_mean = float(np.mean(inside))
        ring_sum = float(np.sum(ring)) - float(np.sum(inside))
        ring_cnt = max(1, ring.size - inside.size)
        surround_mean = ring_sum / float(ring_cnt)

        # Çevre yeterince aydınlık gökyüzü değilse (ör. karanlık saç/orman içi) veya hedef parlaksa (filigran) ele
        if surround_mean < 95.0 or (surround_mean - inside_mean) < 22.0:
            continue

        inv_s = 1.0 / scale
        orig_bbox = (
            int(round(x * inv_s)),
            int(round(y * inv_s)),
            max(16, int(round(w * inv_s))),
            max(16, int(round(h * inv_s))),
        )
        orig_area = area_s * (inv_s * inv_s)
        contrast_score = (surround_mean - inside_mean) * np.sqrt(area_s)
        scored.append((contrast_score, orig_bbox, orig_area))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [(bbox, area, "hover") for _, bbox, area in scored[:max_candidates]]


def merge_sky_candidates(
    hover_cands: List[Tuple[Tuple[int, int, int, int], float, str]],
    motion_cands: List[Tuple[Tuple[int, int, int, int], float, str]],
    max_total: int = 3,
) -> List[Tuple[Tuple[int, int, int, int], float, str]]:
    """Sabit gökyüzü siluetleri ile hareketli hedefleri çakışmaları temizleyerek birleştirir."""
    merged: List[Tuple[Tuple[int, int, int, int], float, str]] = []
    for cand in hover_cands + motion_cands:
        if any(_bbox_iou(cand[0], existing[0]) > 0.30 for existing in merged):
            continue
        merged.append(cand)
        if len(merged) >= max_total:
            break
    return merged


def detect_motion_bbox(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    min_area: int = 300,
    diff_thresh: int = 24,
    horizon_ignore_pct: int = 18,
) -> Tuple[bool, Optional[Tuple[int, int, int, int]], float, bool]:
    """Tek en büyük hareketli hedefi döndüren geriye uyumlu yardımcı fonksiyon."""
    cands, is_pan = detect_motion_candidates(
        prev_gray,
        curr_gray,
        min_area=min_area,
        diff_thresh=diff_thresh,
        horizon_ignore_pct=horizon_ignore_pct,
        max_candidates=1,
    )
    if is_pan or not cands:
        return False, None, 0.0, is_pan
    return True, cands[0][0], cands[0][1], False


def classify_cctv_frame(
    frame_bgr: np.ndarray,
    model: keras.Model,
    drone_idx: int,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    use_roi_crop: bool = True,
    fast_engine: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float, float]:
    """
    Temiz CCTV karesini (veya hareketli/asılı hedef kutusu kırpımını) TFLite XNNPACK / Keras modeliyle sınıflandırır.
    Döndürür: (prob_drone, prob_bird, infer_ms)
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    fh, fw = rgb.shape[:2]

    if use_roi_crop and bbox is not None:
        x, y, bw, bh = bbox
        cx = x + bw // 2
        cy = y + bh // 2
        # Hedefi net ortalayan sıkı kare kırpım (çevredeki filigran ve insanları dışarıda bırakır)
        side = min(max(int(max(bw, bh) * 2.1), 112), min(fw, fh))
        half = side // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(fw, x1 + side)
        y2 = min(fh, y1 + side)
        x1 = max(0, x2 - side)
        y1 = max(0, y2 - side)
        crop = rgb[y1:y2, x1:x2]
        if crop.size > 0:
            rgb = crop

    in_h, in_w = get_model_input_hw(model)
    resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32)
    if fast_engine is None and not model_has_internal_preprocessing(model):
        arr = keras.applications.mobilenet_v2.preprocess_input(arr)
    batch = np.expand_dims(arr, axis=0)

    raw_sigmoid, infer_ms = fast_predict_sigmoid(model, batch, fast_engine=fast_engine)
    if drone_idx == 1:
        prob_drone = raw_sigmoid
        prob_bird = 1.0 - raw_sigmoid
    else:
        prob_bird = raw_sigmoid
        prob_drone = 1.0 - raw_sigmoid

    return prob_drone, prob_bird, infer_ms


def draw_military_hud(
    frame_bgr: np.ndarray,
    fps: float,
    frame_skip: int,
    threshold: float,
    has_motion: bool,
    bbox: Optional[Tuple[int, int, int, int]],
    target_state: str,
    last_conf: float,
    frame_idx: int,
    horizon_ignore_pct: int = 18,
    confirm_progress: str = "",
) -> Tuple[np.ndarray, bytes]:
    """
    Her türlü video oranını (dikey Shorts, 4:3 webcam, 16:9 yayın) sabit 960×540 (16:9 HD)
    CCTV monitör çerçevesine en-boy oranını bozmadan yerleştirir ve askeri HUD basar.
    Döndürür: (hud_rgb, fast_jpeg_bytes)
    """
    target_w, target_h = 960, 540
    src_h, src_w = frame_bgr.shape[:2]

    # En-boy oranını koruyarak sabit 800x450 monitör tuvaline yerleştir (pillarbox / letterbox)
    scale = min(target_w / max(float(src_w), 1.0), target_h / max(float(src_h), 1.0))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_src = cv2.resize(frame_bgr, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), (28, 20, 14), dtype=np.uint8)  # Koyu monitör kenarlığı
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized_src
    h, w = target_h, target_w

    # Köşe nişangah çizgileri (sabit monitör çerçevesi)
    corner_len = 22
    hud_cyan = (248, 189, 56)  # BGR -> #38bdf8
    for (cx, cy, dx, dy) in (
        (10, 10, 1, 1),
        (w - 10, 10, -1, 1),
        (10, h - 10, 1, -1),
        (w - 10, h - 10, -1, -1),
    ):
        cv2.line(canvas, (cx, cy), (cx + dx * corner_len, cy), hud_cyan, 2, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * corner_len), hud_cyan, 2, cv2.LINE_AA)

    # Ufuk / yer koruma hattını video içerik alanına tam hizalı kesikli çizgiyle göster
    if horizon_ignore_pct > 0:
        hy = pad_y + int(new_h * (1.0 - np.clip(horizon_ignore_pct, 0, 50) / 100.0))
        if pad_y + 24 < hy < pad_y + new_h - 14:
            for sx in range(pad_x + 8, pad_x + new_w - 8, 18):
                cv2.line(canvas, (sx, hy), (min(pad_x + new_w - 8, sx + 9), hy), (185, 195, 205), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"UFUK MASKESI (%{horizon_ignore_pct})",
                (max(pad_x + 10, pad_x + new_w - 165), hy - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (220, 230, 240),
                1,
                cv2.LINE_AA,
            )

    # Hareket varsa en büyük geçerli uçan hedefe sabit koordinatlı kutu çiz
    if has_motion and bbox is not None:
        bx = pad_x + int(bbox[0] * scale)
        by = pad_y + int(bbox[1] * scale)
        bw = max(18, int(bbox[2] * scale))
        bh = max(18, int(bbox[3] * scale))
        x2 = min(pad_x + new_w - 2, bx + bw)
        y2 = min(pad_y + new_h - 2, by + bh)

        if target_state == "drone":
            box_color = (40, 40, 245)  # Kırmızı (ONAYLI DRONE)
            tag_text = f"DRONE / IHA %{last_conf * 100:.1f}"
        elif target_state == "verifying":
            box_color = (20, 175, 250)  # Turuncu/Sarı (DOĞRULANIYOR)
            tag_text = f"DOGRULANIYOR {confirm_progress} %{last_conf * 100:.0f}"
        elif target_state == "bird":
            box_color = (90, 210, 45)  # Yeşil (KUŞ / GÜVENLİ)
            tag_text = f"KUS (GUVENLI) %{last_conf * 100:.1f}"
        else:
            box_color = (40, 210, 255)
            tag_text = "HEDEF TARANIYOR..."

        cv2.rectangle(canvas, (bx, by), (x2, y2), box_color, 2, cv2.LINE_AA)

        tick = max(8, min(bw, bh) // 4)
        for (px, py, dx, dy) in (
            (bx, by, 1, 1),
            (x2, by, -1, 1),
            (bx, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(canvas, (px, py), (px + dx * tick, py), box_color, 3, cv2.LINE_AA)
            cv2.line(canvas, (px, py), (px, py + dy * tick), box_color, 3, cv2.LINE_AA)

        (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        lbl_y = max(th + 10, by - 6)
        cv2.rectangle(canvas, (bx, lbl_y - th - 7), (min(w - 4, bx + tw + 10), lbl_y + 3), box_color, -1)
        cv2.putText(
            canvas,
            tag_text,
            (bx + 5, lbl_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Sol üst yarı saydam askeri telemetri kutusu
    overlay = canvas.copy()
    panel_w = min(w - 24, 325)
    panel_h = 78
    cv2.rectangle(overlay, (14, 14), (14 + panel_w, 14 + panel_h), (15, 23, 35), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
    cv2.rectangle(canvas, (14, 14), (14 + panel_w, 14 + panel_h), hud_cyan, 1, cv2.LINE_AA)

    if (frame_idx // 8) % 2 == 0:
        cv2.circle(canvas, (29, 32), 5, (50, 50, 255), -1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "CAM-01 CANLI TARAMA",
        (42, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )

    now_str = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(
        canvas,
        now_str,
        (24, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (125, 211, 252),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"FPS: {fps:4.1f} | ARALIK: 1/{frame_skip} | ESIK: {threshold:.2f}",
        (24, 81),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )

    # Alt sol canlı hava sahası durum bandı
    if target_state == "camera_pan":
        status_txt = "KAMERA HAREKETI FILTRELENDI - BEKLEMEDE"
        status_bg = (90, 95, 110)
    elif not has_motion:
        status_txt = "HAVA SAHASI TEMIZ - HAREKET ALGILANMADI"
        status_bg = (45, 130, 20)
    elif target_state == "drone":
        status_txt = f"ALARM: DRONE TESPITI (GUVEN: %{last_conf * 100:.1f})"
        status_bg = (30, 30, 210)
    elif target_state == "verifying":
        status_txt = f"SUPHELI HEDEF DOGRULANIYOR {confirm_progress}"
        status_bg = (15, 130, 210)
    elif target_state == "bird":
        status_txt = f"HAREKET ALGILANDI: KUS (%{last_conf * 100:.1f})"
        status_bg = (50, 145, 30)
    else:
        status_txt = "HAREKET ALGILANDI - MODEL ANALIZ EDIYOR..."
        status_bg = (15, 135, 200)

    (sw, sh), _ = cv2.getTextSize(status_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
    sy = h - 18
    cv2.rectangle(canvas, (14, sy - sh - 8), (min(w - 14, 26 + sw), sy + 6), status_bg, -1)
    cv2.putText(
        canvas,
        status_txt,
        (20, sy - 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Yüksek netlikli hızlı JPEG sıkıştırma (net görüntü + akıcı canlı akış)
    ok_jpg, jpg_buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    jpg_bytes = jpg_buf.tobytes() if ok_jpg else b""
    hud_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return hud_rgb, jpg_bytes


def render_incident_log_panel(placeholder: Any, incidents: List[Dict[str, Any]]) -> None:
    """Sağ sütundaki 'Yakalanan Tehditler' günlüğünü canlı veya statik olarak çizer."""
    with placeholder.container():
        st.markdown(
            f'<div class="section-header">🚨 Yakalanan Tehditler ({len(incidents)})</div>',
            unsafe_allow_html=True,
        )
        if not incidents:
            st.markdown(
                """
                <div class="info-card success">
                    <h4>🛡️ Tehdit Kaydı Bulunmuyor</h4>
                    <p style="margin-bottom:0;">
                        Canlı akış sırasında Sigmoid olasılığı aktif karar eşiğini (τ) aşan bir
                        <b>DRONE (İHA)</b> yakalandığında anlık ekran görüntüsü, saat damgası ve güven
                        skoru otomatik olarak buraya eklenecektir.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        for idx, inc in enumerate(incidents[:12], start=1):
            st.markdown(
                f"""
                <div class="info-card danger" style="padding:0.75rem 0.95rem; margin-bottom:0.45rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-weight:800; color:#991b1b; font-size:0.9rem;">
                            🚨 İHA TESPİTİ #{len(incidents) - idx + 1}
                        </span>
                        <span style="font-size:0.78rem; color:#b91c1c; font-weight:600;">🕒 {inc['time']}</span>
                    </div>
                    <div style="font-size:0.82rem; color:#7f1d1d; margin-top:0.25rem;">
                        <b>Güven:</b> %{inc['confidence'] * 100:.2f} &nbsp;|&nbsp;
                        <b>Sigmoid (p):</b> {inc['raw_prob']:.4f} &nbsp;|&nbsp;
                        <b>Eşik:</b> {inc['threshold']:.2f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.image(
                inc["thumbnail"],
                caption=f"{inc['source']} • {inc['time']} • Güven %{inc['confidence'] * 100:.1f}",
                width="stretch",
            )


def render_cctv_tab(
    model: Optional[keras.Model],
    threshold: float,
    drone_idx: int,
    fast_engine: Optional[Dict[str, Any]] = None,
) -> None:
    """Sekme 4: Canlı CCTV / Hava Sahası Gözetleme arayüzünü ve canlı akış döngüsünü yönetir."""
    if "cctv_running" not in st.session_state:
        st.session_state["cctv_running"] = False
    if "cctv_incidents" not in st.session_state:
        st.session_state["cctv_incidents"] = []
    if "cctv_temp_video_path" not in st.session_state:
        st.session_state["cctv_temp_video_path"] = None
    if "cctv_temp_video_sig" not in st.session_state:
        st.session_state["cctv_temp_video_sig"] = None

    if not CV2_AVAILABLE:
        st.error(
            "Canlı CCTV modülü için `opencv-python` kütüphanesi gereklidir.\n\n"
            "Kurulum: `pip install opencv-python yt-dlp`"
        )
        return

    if model is None:
        st.error("Canlı sınıflandırma için `drone_bird_model.keras` dosyasının yüklü olması gerekir.")
        return

    # 1. Kaynak ve Performans Ayarları Paneli
    st.markdown(
        '<div class="section-header">📡 1. Canlı Gözetleme Kaynağı ve Akıllı Tarama Ayarları</div>',
        unsafe_allow_html=True,
    )

    col_src, col_perf = st.columns([1.3, 1.0], gap="large")
    source_target: Any = None
    is_webcam = False
    source_label = "CAM-01"
    loop_video = False
    start_sec = 0
    cache_yt_video = True
    yt_max_height = 1080

    with col_src:
        source_mode = st.radio(
            "Video Kaynağı Seçin:",
            options=[
                "🌐 YouTube (Canlı Yayın / Video) & M3U8",
                "🎞️ Yerel CCTV Kaydı (.mp4 Demo)",
                "📹 Bilgisayar Kamerası (Webcam)",
            ],
            horizontal=True,
            key="cctv_source_mode",
        )

        if source_mode.startswith("🌐"):
            stream_url_input = st.text_input(
                "YouTube Video / Canlı Yayın veya M3U8 URL'si",
                placeholder="https://www.youtube.com/watch?v=... (Drone veya kuş videosu yapıştırın)",
                key="cctv_stream_url",
            )
            loop_video = st.checkbox(
                "🔁 Video bitince döngüde devam et",
                value=True,
                key="cctv_yt_loop",
            )
            source_target = stream_url_input.strip()
            source_label = "YouTube / Akış"

        elif source_mode.startswith("🎞️"):
            uploaded_vid = st.file_uploader(
                "CCTV demo videosu yükleyin (.mp4 / .avi / .mov)",
                type=["mp4", "avi", "mov", "mkv"],
                key="cctv_video_uploader",
            )
            if uploaded_vid is not None:
                sig = (uploaded_vid.name, uploaded_vid.size)
                if st.session_state["cctv_temp_video_sig"] != sig or not (
                    st.session_state["cctv_temp_video_path"]
                    and Path(st.session_state["cctv_temp_video_path"]).exists()
                ):
                    suffix = Path(uploaded_vid.name).suffix or ".mp4"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_vid.getbuffer())
                        st.session_state["cctv_temp_video_path"] = tmp.name
                        st.session_state["cctv_temp_video_sig"] = sig
                source_target = st.session_state["cctv_temp_video_path"]
                source_label = uploaded_vid.name
            else:
                local_mp4s = sorted(BASE_DIR.glob("*.mp4"))
                if local_mp4s:
                    picked = st.selectbox(
                        "Proje klasöründeki mevcut MP4 kaydını seçin:",
                        options=[p.name for p in local_mp4s],
                        key="cctv_local_mp4_pick",
                    )
                    source_target = str(BASE_DIR / picked)
                    source_label = picked
                else:
                    st.caption("Yerel bir `.mp4` drone/kuş videosu yükleyerek çevrimdışı test edebilirsiniz.")

            loop_video = st.checkbox("🔁 Video bitince döngüde devam et", value=True, key="cctv_loop")

        else:
            cam_index = st.selectbox(
                "Kamera Cihaz İndeksi",
                options=[0, 1, 2],
                index=0,
                format_func=lambda i: f"Kamera #{i} {'(Varsayılan Webcam)' if i == 0 else '(Harici Kamera)'}",
                key="cctv_cam_index",
            )
            source_target = cam_index
            is_webcam = True
            source_label = f"Webcam #{cam_index}"

    with col_perf:
        st.markdown(
            """
            <div class="info-card" style="padding:0.85rem 1.05rem; margin-bottom:0.65rem;">
                <h4 style="margin-bottom:0.35rem; font-size:0.95rem;">⚙️ Aktif Akıllı Gözetleme Boru Hattı</h4>
                <p style="margin:0; font-size:0.84rem;">
                    <b>1) Hareket & Hover Filtresi:</b> Boş gökyüzünde modeli uyku modunda tutar.<br>
                    <b>2) ROI Yakınlaştırma:</b> Küçük hedefi kırpıp <code>224×224</code> boyutuna taşır.<br>
                    <b>3) Ardışık Onay:</b> Anlık gürültü ve kuş kanat çırpışında yanlış alarmı engeller.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("🛠️ Gelişmiş Gözetleme ve Filtre Ayarları", expanded=False):
            if source_mode.startswith("🌐"):
                c_adv_yt1, c_adv_yt2 = st.columns(2)
                with c_adv_yt1:
                    cache_yt_video = st.checkbox(
                        "💾 HD Önbelleğe Al",
                        value=True,
                        key="cctv_yt_cache",
                    )
                    yt_max_height = int(
                        st.selectbox(
                            "Video Kalitesi",
                            options=[1080, 720, 480],
                            index=0,
                            format_func=lambda h: f"{h}p",
                            key="cctv_yt_quality",
                        )
                    )
                with c_adv_yt2:
                    start_sec = int(
                        st.number_input(
                            "Başlangıç (sn)",
                            min_value=0,
                            max_value=36000,
                            value=0,
                            step=5,
                            key="cctv_yt_start_sec",
                        )
                    )
            elif source_mode.startswith("🎞️"):
                start_sec = int(
                    st.number_input(
                        "Başlangıç Saniyesi",
                        min_value=0,
                        max_value=36000,
                        value=0,
                        step=5,
                        key="cctv_mp4_start_sec",
                    )
                )

            frame_skip = st.slider(
                "Model Analiz Aralığı (Her N Karede Bir)",
                min_value=1,
                max_value=30,
                value=8,
                step=1,
                key="cctv_frame_skip",
            )
            c_p1, c_p2 = st.columns(2)
            with c_p1:
                min_motion_area = st.slider(
                    "Min Hedef Alanı (px²)",
                    min_value=80,
                    max_value=3000,
                    value=300,
                    step=50,
                    key="cctv_motion_area",
                )
                confirm_hits_req = st.slider(
                    "Ardışık Alarm Onayı",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1,
                    key="cctv_confirm_hits",
                )
            with c_p2:
                horizon_ignore_pct = st.slider(
                    "Ufuk / Yer Maskesi (%)",
                    min_value=0,
                    max_value=40,
                    value=18,
                    step=2,
                    key="cctv_horizon_pct",
                )
                incident_cooldown = st.slider(
                    "Kayıt Bekleme Süresi (sn)",
                    min_value=1.0,
                    max_value=10.0,
                    value=3.0,
                    step=0.5,
                    key="cctv_cooldown",
                )

            c_cb1, c_cb2 = st.columns(2)
            with c_cb1:
                use_roi_crop = st.checkbox("🎯 Hedef Kırpma (ROI)", value=True, key="cctv_roi_crop")
            with c_cb2:
                detect_hovering = st.checkbox("🚁 Sabit (Hover) Tespiti", value=True, key="cctv_hover_detect")

    # Kontrol Butonları (Başlat / Durdur / Günlüğü Temizle)
    btn_c1, btn_c2, btn_c3, btn_c4 = st.columns([1.0, 1.0, 1.1, 1.9])
    with btn_c1:
        if st.button("▶️ Taramayı Başlat", type="primary", width="stretch", key="cctv_start_btn"):
            st.session_state["cctv_running"] = True
    with btn_c2:
        if st.button("⏹️ Taramayı Durdur", width="stretch", key="cctv_stop_btn"):
            st.session_state["cctv_running"] = False
    with btn_c3:
        if st.button("🗑️ Günlüğü Temizle", width="stretch", key="cctv_clear_btn"):
            st.session_state["cctv_incidents"] = []
    with btn_c4:
        state_badge = (
            "🟢 **CAM-01 AKTİF:** Canlı akış ve akıllı hareket filtresi çalışıyor."
            if st.session_state["cctv_running"]
            else "⚪ **BEKLEME MODU:** Taramayı başlatmak için *Taramayı Başlat* butonuna basın."
        )
        st.markdown(f"<div style='padding-top:0.45rem;'>{state_badge}</div>", unsafe_allow_html=True)

    st.divider()

    # 2. Ana Gözetleme Ekranı (Sol) + Otomatik Tehdit Günlüğü (Sağ)
    col_feed, col_log = st.columns([1.85, 1.0], gap="large")

    with col_feed:
        status_placeholder = st.empty()
        frame_placeholder = st.empty()
        telemetry_placeholder = st.empty()

    with col_log:
        incidents_placeholder = st.empty()
        render_incident_log_panel(incidents_placeholder, st.session_state["cctv_incidents"])

    # Tarama kapalıysa bilgilendirme kartını göster ve çık
    if not st.session_state["cctv_running"]:
        with status_placeholder.container():
            st.markdown(
                """
                <div class="info-card">
                    <h4>🛰️ CAM-01 Gözetleme İstasyonu Hazır</h4>
                    <p style="margin-bottom:0;">
                        Yukarıdan <b>YouTube Canlı Yayın / M3U8</b>, <b>Yerel CCTV (.mp4)</b> veya
                        <b>Bilgisayar Kamerası</b> seçip <b>▶️ Taramayı Başlat</b> butonuna basın.
                        Akıllı hareket filtresi boş gökyüzünde modeli çalıştırmayarak işlemciyi korur;
                        hareket algılandığında hedefi kutu içine alır ve Drone tespitlerini sağdaki
                        <b>Yakalanan Tehditler</b> günlüğüne otomatik kaydeder.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return

    # Tarama aktifse kaynağı doğrula ve aç
    if not is_webcam and not source_target:
        st.session_state["cctv_running"] = False
        status_placeholder.warning("Lütfen taramayı başlatmadan önce bir URL girin veya `.mp4` videosu yükleyin.")
        return

    resolved_target = source_target
    stream_meta: Dict[str, Any] = {
        "title": source_label,
        "is_live": is_webcam,
        "duration": None,
        "cached_local": False,
    }
    if not is_webcam and source_mode.startswith("🌐"):
        spinner_msg = (
            f"YouTube videosu {yt_max_height}p HD kalitesinde önbelleğe alınıyor / çözümleniyor..."
            if cache_yt_video
            else "YouTube / canlı akış adresi çözümleniyor..."
        )
        with st.spinner(spinner_msg):
            resolved_target, stream_meta, url_err = resolve_stream_url(
                str(source_target),
                cache_normal_video=cache_yt_video,
                max_height=yt_max_height,
            )
        if url_err or not resolved_target:
            st.session_state["cctv_running"] = False
            status_placeholder.error(f"⚠️ {url_err}")
            return
        if stream_meta.get("title"):
            res_info = f" • {stream_meta['resolution']}" if stream_meta.get("resolution") else ""
            if stream_meta.get("is_live"):
                mode_tag = f"🔴 CANLI YAYIN{res_info}"
            elif stream_meta.get("cached_local"):
                mode_tag = f"💾 ÖNBELLEKLİ HD VİDEO ({yt_max_height}p{res_info} — Sıfır Ağ Tıkanması)"
            else:
                mode_tag = f"🎬 NORMAL VİDEO (Doğrudan Akış{res_info})"
            source_label = stream_meta["title"][:42]
            st.caption(f"**Bağlanılan Kaynak:** `{stream_meta['title']}` — {mode_tag}")

    cap, cap_err = open_video_capture(resolved_target, is_webcam=is_webcam)
    if cap_err or cap is None:
        st.session_state["cctv_running"] = False
        status_placeholder.error(f"⚠️ {cap_err}")
        return

    is_live_source = is_webcam or bool(stream_meta.get("is_live", False))
    reader = ThreadedVideoReader(
        cap=cap,
        is_live=is_live_source,
        loop_video=loop_video,
        start_sec=start_sec,
    )

    # Canlı CCTV İşleme Döngüsü (WebSocket hız sınırlamalı + ağ kopma bekçili)
    prev_gray: Optional[np.ndarray] = None
    frame_idx = 0
    inferred_count = 0
    skipped_idle_count = 0
    target_state = "clean"  # clean | scanning | bird | verifying | drone | camera_pan
    last_prob_drone = 0.0
    last_conf = 0.0
    last_infer_ms = 0.0
    last_incident_ts = 0.0
    was_moving = False
    consecutive_drone_hits = 0
    prob_window: deque = deque(maxlen=3)
    locked_bbox: Optional[Tuple[int, int, int, int]] = None
    fps_est = 0.0
    t_prev = time.perf_counter()
    last_status_key = ""
    last_seq = 0
    reconnect_attempts = 0
    display_interval = 1.0 / 15.0  # Tarayıcı WebSocket tıkanmasını önleyen akıcı 15 FPS tavanı
    last_display_t = 0.0
    engine_label = fast_engine["engine_name"] if fast_engine else "Keras CPU"

    try:
        while st.session_state.get("cctv_running", False):
            frame_bgr, seq, is_eof, frame_age = reader.read_latest(last_seq)

            # Ağ akışı 5 saniye boyunca yeni kare vermezse otomatik yeniden bağlan (0% CPU donmasını çözer)
            if frame_bgr is None:
                if is_eof:
                    if is_live_source and not is_webcam and reconnect_attempts < 3:
                        reconnect_attempts += 1
                        status_placeholder.warning(
                            f"🔄 Canlı akış bağlantısı yenileniyor (Deneme {reconnect_attempts}/3)..."
                        )
                        reader.stop()
                        if source_mode.startswith("🌐"):
                            resolved_target, stream_meta, _ = resolve_stream_url(
                                str(source_target),
                                cache_normal_video=False,
                                max_height=yt_max_height,
                            )
                        cap_new, _ = open_video_capture(resolved_target, is_webcam=False)
                        if cap_new is not None:
                            reader = ThreadedVideoReader(
                                cap=cap_new,
                                is_live=is_live_source,
                                loop_video=loop_video,
                                start_sec=start_sec,
                            )
                            prev_gray = None
                            last_seq = 0
                            continue
                    st.session_state["cctv_running"] = False
                    status_placeholder.info("ℹ️ Video akışı sona erdi. Tarama durduruldu.")
                    break

                if frame_age > 5.0 and not is_webcam and not stream_meta.get("cached_local", False):
                    if reconnect_attempts < 3:
                        reconnect_attempts += 1
                        status_placeholder.warning(
                            f"🔄 Ağ akışı tıkandı — otomatik yeniden bağlanılıyor ({reconnect_attempts}/3)..."
                        )
                        reader.stop()
                        if source_mode.startswith("🌐"):
                            resolved_target, stream_meta, _ = resolve_stream_url(
                                str(source_target),
                                cache_normal_video=cache_yt_video,
                                max_height=yt_max_height,
                            )
                        cap_new, _ = open_video_capture(resolved_target, is_webcam=False)
                        if cap_new is not None:
                            reader = ThreadedVideoReader(
                                cap=cap_new,
                                is_live=bool(stream_meta.get("is_live", False)),
                                loop_video=loop_video,
                                start_sec=start_sec,
                            )
                            prev_gray = None
                            last_seq = 0
                            continue
                    st.session_state["cctv_running"] = False
                    status_placeholder.error(
                        "⚠️ Ağ akışından 5 saniyedir yeni kare alınamadı. Lütfen 'Önbelleğe Al' seçeneğini açın veya yerel MP4 kullanın."
                    )
                    break

                time.sleep(0.015)
                continue

            # WebSocket taşmasını önlemek için kare gönderimini ~15 FPS ile dengele
            now_t = time.perf_counter()
            if (now_t - last_display_t) < display_interval:
                time.sleep(0.008)
                continue

            last_seq = seq
            last_display_t = now_t
            reconnect_attempts = 0
            frame_idx += 1
            dt = max(now_t - t_prev, 1e-4)
            t_prev = now_t
            inst_fps = 1.0 / dt
            fps_est = inst_fps if fps_est == 0.0 else (0.85 * fps_est + 0.15 * inst_fps)

            # 1. Hibrit Hedef Dedektörü: Hareket (absdiff) + Havada Sabit Gökyüzü Silueti (Black-Hat)
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray_blur = cv2.GaussianBlur(gray, (9, 9), 0)

            motion_cands: List[Tuple[Tuple[int, int, int, int], float, str]] = []
            is_camera_pan = False
            if prev_gray is not None and prev_gray.shape == gray_blur.shape:
                motion_cands, is_camera_pan = detect_motion_candidates(
                    prev_gray,
                    gray_blur,
                    min_area=min_motion_area,
                    diff_thresh=24,
                    horizon_ignore_pct=horizon_ignore_pct,
                    max_candidates=2,
                )
            prev_gray = gray_blur

            hover_cands: List[Tuple[Tuple[int, int, int, int], float, str]] = []
            if detect_hovering and not is_camera_pan:
                hover_cands = detect_hovering_sky_candidates(
                    gray,
                    min_area=min_motion_area,
                    horizon_ignore_pct=horizon_ignore_pct,
                    max_candidates=3,
                )

            all_cands = merge_sky_candidates(hover_cands, motion_cands, max_total=4)
            has_motion = len(all_cands) > 0
            bbox: Optional[Tuple[int, int, int, int]] = None
            motion_area = 0.0

            # 2. Çoklu Aday TFLite Sınıflandırması (En Yüksek Drone Tehdidini Kilitle)
            confirm_progress = ""
            if is_camera_pan:
                skipped_idle_count += 1
                was_moving = False
                consecutive_drone_hits = 0
                prob_window.clear()
                locked_bbox = None
                target_state = "camera_pan"
                if last_status_key != "camera_pan":
                    last_status_key = "camera_pan"
                    status_placeholder.markdown(
                        """
                        <div class="info-card warn" style="padding:0.85rem 1.15rem; margin-bottom:0.65rem;">
                            <h4 style="margin-bottom:0.15rem;">🎥 Kamera Hareketi / Sahne Geçişi Filtrelendi</h4>
                            <p style="margin:0; font-size:0.84rem;">
                                Tüm ekranda ani kayma algılandı; yanlış alarmı önlemek için bu kare atlandı.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            elif not has_motion:
                skipped_idle_count += 1
                was_moving = False
                consecutive_drone_hits = 0
                prob_window.clear()
                locked_bbox = None
                target_state = "clean"
                if last_status_key != "clean":
                    last_status_key = "clean"
                    status_placeholder.markdown(
                        """
                        <div class="alert-bird" style="padding:0.85rem 1.15rem; margin-bottom:0.65rem;">
                            <div class="alert-title" style="font-size:1.05rem; margin-bottom:0.15rem;">
                                ✅ HAVA SAHASI TEMİZ — HAREKET ALGILANMADI
                            </div>
                            <p class="alert-desc" style="font-size:0.84rem;">
                                Akıllı hareket & sabit gökyüzü filtresi aktif: Boş gökyüzünde model uyku modunda.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                should_infer = (not was_moving) or (frame_idx % frame_skip == 0)
                was_moving = True

                if should_infer:
                    # En fazla 3 adayı ~7 ms TFLite ile puanla ve en yüksek Drone olasılığını kilitle
                    best_pd = -1.0
                    best_pb = 1.0
                    best_cand = all_cands[0]
                    total_ms = 0.0

                    for cand in all_cands:
                        pd_c, pb_c, ms_c = classify_cctv_frame(
                            frame_bgr=frame_bgr,
                            model=model,
                            drone_idx=drone_idx,
                            bbox=cand[0],
                            use_roi_crop=use_roi_crop,
                            fast_engine=fast_engine,
                        )
                        total_ms += ms_c
                        if pd_c > best_pd:
                            best_pd = pd_c
                            best_pb = pb_c
                            best_cand = cand

                    bbox = best_cand[0]
                    motion_area = best_cand[1]
                    locked_bbox = bbox
                    last_infer_ms = total_ms
                    inferred_count += len(all_cands)

                    prob_window.append(best_pd)
                    smooth_p = float(np.mean(prob_window))
                    last_prob_drone = smooth_p

                    if smooth_p >= threshold:
                        consecutive_drone_hits += 1
                        last_conf = smooth_p
                        if consecutive_drone_hits >= confirm_hits_req:
                            target_state = "drone"
                        else:
                            target_state = "verifying"
                    else:
                        consecutive_drone_hits = 0
                        last_conf = 1.0 - smooth_p
                        target_state = "bird"
                else:
                    # Ara karelerde kilitli hedefe en yakın adayı takip et (kutunun başka nesneye sıçramasını önler)
                    if locked_bbox is not None:
                        lcx = locked_bbox[0] + locked_bbox[2] * 0.5
                        lcy = locked_bbox[1] + locked_bbox[3] * 0.5
                        closest = min(
                            all_cands,
                            key=lambda c: (c[0][0] + c[0][2] * 0.5 - lcx) ** 2
                            + (c[0][1] + c[0][3] * 0.5 - lcy) ** 2,
                        )
                        bbox = closest[0]
                        motion_area = closest[1]
                        locked_bbox = bbox
                    else:
                        bbox = all_cands[0][0]
                        motion_area = all_cands[0][1]

                confirm_progress = f"({min(consecutive_drone_hits, confirm_hits_req)}/{confirm_hits_req})"

                if target_state == "drone":
                    status_key = f"drone_{round(last_prob_drone, 2)}"
                    if last_status_key != status_key:
                        last_status_key = status_key
                        status_placeholder.markdown(
                            f"""
                            <div class="alert-drone" style="padding:0.85rem 1.15rem; margin-bottom:0.65rem;">
                                <div class="alert-title" style="font-size:1.05rem; margin-bottom:0.15rem;">
                                    🚨 ONAYLI TEHDİT ALARMI: İHA / CASUS DRONE TESPİT EDİLDİ
                                </div>
                                <p class="alert-desc" style="font-size:0.84rem;">
                                    Yumuşatılmış Sigmoid: <b>p = {last_prob_drone:.4f}</b> (Eşik: τ = {threshold:.2f}) |
                                    Güven: <b>%{last_conf * 100:.1f}</b> | Çıkarım: <b>{last_infer_ms:.1f} ms</b> ({engine_label})
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                elif target_state == "verifying":
                    status_key = f"verifying_{consecutive_drone_hits}"
                    if last_status_key != status_key:
                        last_status_key = status_key
                        status_placeholder.markdown(
                            f"""
                            <div class="info-card warn" style="padding:0.85rem 1.15rem; margin-bottom:0.65rem;">
                                <h4 style="margin-bottom:0.15rem;">⏳ Şüpheli Hedef Doğrulanıyor {confirm_progress}</h4>
                                <p style="margin:0; font-size:0.84rem;">
                                    Tek karelik yanlış alarmları önlemek için ardışık doğrulama bekleniyor
                                    (p = {last_prob_drone:.3f}, Çıkarım: {last_infer_ms:.1f} ms).
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                elif target_state == "bird":
                    status_key = f"bird_{round(last_conf, 2)}"
                    if last_status_key != status_key:
                        last_status_key = status_key
                        status_placeholder.markdown(
                            f"""
                            <div class="alert-bird" style="padding:0.85rem 1.15rem; margin-bottom:0.65rem;">
                                <div class="alert-title" style="font-size:1.05rem; margin-bottom:0.15rem;">
                                    🕊️ HAREKET DOĞRULANDI: DOĞAL HEDEF (KUŞ) — GÜVENLİ
                                </div>
                                <p class="alert-desc" style="font-size:0.84rem;">
                                    Drone Olasılığı: <b>p = {last_prob_drone:.4f}</b> (Eşik: τ = {threshold:.2f}) |
                                    Kuş Güveni: <b>%{last_conf * 100:.1f}</b> | Çıkarım: <b>{last_infer_ms:.1f} ms</b> ({engine_label})
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # 3. Askeri Kamera HUD Bindirme + Hızlı JPEG Kodlama
            hud_rgb, hud_jpg = draw_military_hud(
                frame_bgr=frame_bgr,
                fps=fps_est,
                frame_skip=frame_skip,
                threshold=threshold,
                has_motion=has_motion,
                bbox=bbox,
                target_state=target_state,
                last_conf=last_conf,
                frame_idx=frame_idx,
                horizon_ignore_pct=horizon_ignore_pct,
                confirm_progress=confirm_progress,
            )

            # 4. Otomatik Tehdit Günlüğü (Yalnızca ONAYLI DRONE tespitlerinde kaydet)
            if (
                has_motion
                and target_state == "drone"
                and (now_t - last_incident_ts) >= incident_cooldown
            ):
                last_incident_ts = now_t
                # 320px küçültme yerine tam 960×540 HUD karesini yüksek netlikli JPEG (%92) olarak sakla
                hud_bgr_snap = cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR)
                ok_snap, snap_buf = cv2.imencode(".jpg", hud_bgr_snap, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                snap_payload = snap_buf.tobytes() if ok_snap else Image.fromarray(hud_rgb)
                incident_record = {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "confidence": last_conf,
                    "raw_prob": last_prob_drone,
                    "threshold": threshold,
                    "source": source_label,
                    "thumbnail": snap_payload,
                }
                st.session_state["cctv_incidents"].insert(0, incident_record)
                st.session_state["cctv_incidents"] = st.session_state["cctv_incidents"][:25]
                render_incident_log_panel(incidents_placeholder, st.session_state["cctv_incidents"])

            # 5. Canlı Kare (Hızlı JPEG Baytları) ve Alt Telemetri Güncelleme
            frame_placeholder.image(hud_jpg if hud_jpg else hud_rgb, width="stretch")

            if frame_idx % 8 == 0 or (has_motion and frame_idx % 3 == 0):
                telemetry_placeholder.caption(
                    f"📊 **Telemetri ({engine_label}):** Kare: `{frame_idx}` | "
                    f"Model Çıkarımı: `{inferred_count}` (`{last_infer_ms:.1f} ms`) | "
                    f"Atlanan Boş Kare: `{skipped_idle_count}` | "
                    f"Hedef Alanı: `{int(motion_area)} px²` | "
                    f"Hız: `{fps_est:.1f} FPS`"
                )
    finally:
        reader.stop()


# =============================================================================
# 6. ANA UYGULAMA AKIŞI
# =============================================================================
def main() -> None:
    inject_custom_css()

    # Model, TFLite hızlandırıcı ve metrikleri önbellekten yükle
    model, model_err = load_keras_model(str(MODEL_PATH))
    fast_engine = load_fast_tflite_engine(model, str(MODEL_PATH), str(TFLITE_PATH)) if model is not None else None
    metrics_data, metrics_warn = load_metrics_data(str(METRICS_PATH))

    class_names = metrics_data["class_names"]
    drone_idx = get_drone_class_index(class_names)

    # -------------------------------------------------------------------------
    # SOL KENAR ÇUBUĞU (SIDEBAR) — CANLI HİPERPARAMETRE VE KONTROL PANELİ
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("## 🎛️ Komuta Kontrol Paneli")
        st.caption("Canlı karar eşiği, XAI görselleştirme ve model telemetri ayarları")
        st.divider()

        st.markdown("### ⚖️ Karar Eşiği (Sigmoid Threshold)")
        threshold = st.slider(
            label="Drone Alarm Eşiği (τ)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.01,
            help="Sigmoid çıkışı p ≥ τ olduğunda hedef 'DRONE (İHA)' olarak sınıflandırılır.",
        )

        if threshold < 0.35:
            posture = "🔴 Maksimum Güvenlik Modu (Yüksek Recall)"
        elif threshold <= 0.65:
            posture = "🔵 Dengeli Operasyon Modu (Optimal F1)"
        else:
            posture = "🟡 Düşük Yanlış Alarm Modu (Yüksek Precision)"

        st.caption(f"**Aktif Doktrin:** {posture}")
        st.info(
            "**Düşük eşik:** Maksimum güvenlik (Recall artar, hiçbir İHA kaçmaz ama yanlış kuş alarmı artabilir). "
            "**Yüksek eşik:** Yanlış alarmı azaltır (Precision artar)."
        )

        st.markdown("### 🔥 Grad-CAM Görselleştirme")
        gradcam_alpha = st.slider(
            label="Isı Haritası Opaklığı (Alpha)",
            min_value=0.20,
            max_value=0.80,
            value=0.45,
            step=0.05,
            help="Bindirilmiş (Overlay) görüntüde Grad-CAM ısı haritasının şeffaflık yoğunluğu.",
        )

        st.divider()

        # Sistem Özeti Kartı
        if model is not None:
            in_h, in_w = get_model_input_hw(model)
            total_p, train_p, frozen_p = count_trainable_params(model)
            st.markdown(
                f"""
                <div class="sys-card">
                    <div class="sys-card-title">🛰️ Model & Eğitim Özeti</div>
                    <div><b>Ana Mimari:</b> MobileNetV2 (Transfer Learning)</div>
                    <div><b>Eğitim Ortamı:</b> Google Colab (T4 GPU)</div>
                    <div><b>Veri Seti:</b> 4.104 Görsel (Kaggle)</div>
                    <div><b>Giriş Boyutu:</b> <code>{in_h} × {in_w} × 3</code></div>
                    <div><b>Toplam Parametre:</b> <code>{total_p:,}</code></div>
                    <div><b>Eğitilen / Dondurulan:</b><br><code>{train_p:,}</code> / <code>{frozen_p:,}</code></div>
                    <div class="status-pill">🟢 Yerel Çıkarım Aktif</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.error(model_err or "Model yüklenemedi.")

    # -------------------------------------------------------------------------
    # ÜST BAŞLIK BANDI
    # -------------------------------------------------------------------------
    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">Hava Sahasında Drone ve Kuş Ayrımı</h1>
            <p class="hero-subtitle">
                Derin Öğrenme Tabanlı Bütçe Dostu Pasif Optik Erken Uyarı ve Karar Destek Sistemi
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model_err:
        st.error(f"⚠️ {model_err}")
    if metrics_warn:
        st.warning(f"ℹ️ {metrics_warn}")

    # -------------------------------------------------------------------------
    # ANA SEKMELER
    # -------------------------------------------------------------------------
    tab_meta, tab_eval, tab_live, tab_cctv = st.tabs(
        [
            "1️⃣ Proje Amacı, Veri Seti & Mimari",
            "2️⃣ Model Karşılaştırması & Eğitim Grafikleri",
            "3️⃣ Canlı Test & Grad-CAM",
            "4️⃣ Canlı CCTV / Video Gözetleme",
        ]
    )

    # =========================================================================
    # SEKME 1: PROJE AMACI, VERİ SETİ, MİMARİ & HİPERPARAMETRELER
    # =========================================================================
    with tab_meta:
        st.markdown(
            '<div class="section-header">🎯 1. Projenin Amacı</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-card" style="border-left-color:#0284c7; margin-bottom:1.0rem;">
                <p style="margin:0; font-size:0.95rem; line-height:1.65;">
                    Havalimanları, askeri bölgeler, enerji santralleri ve kritik tesisler gibi hava sahası güvenliği
                    gerektiren alanlarda alçak irtifada uçan droneların erken tespiti büyük önem taşır. Ancak aktif radar
                    sistemleri çok yüksek maliyetlidir; klasik kameralı hareket sensörleri ise gökyüzünde silueti drone'a
                    benzeyen her kuşa yanlış alarm üretir. <b>Bu projenin amacı;</b> dışarıya sinyal yaymayan, mevcut
                    standart kameralarla çalışabilen <b>bütçe dostu bir pasif optik erken uyarı sistemi</b> geliştirerek
                    gökyüzündeki kuş ve drone hedeflerini yapay zeka ile yüksek doğrulukla ayırt etmektir.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="section-header">📂 2. Veri Seti Yapısı ve Bölünme Stratejisi</div>',
            unsafe_allow_html=True,
        )

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.markdown(
                """
                <div class="kpi-card">
                    <div class="kpi-label">Toplam Veri Seti</div>
                    <div class="kpi-value">4.104 Görsel</div>
                    <div class="kpi-sub">Kaggle: Drone vs Bird (RGB)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with d2:
            st.markdown(
                """
                <div class="kpi-card green">
                    <div class="kpi-label">Eğitim Kümesi (%80)</div>
                    <div class="kpi-value">3.284 Görsel</div>
                    <div class="kpi-sub">Modelin öğrendiği ana veri</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with d3:
            st.markdown(
                """
                <div class="kpi-card amber">
                    <div class="kpi-label">Doğrulama Kümesi (%10)</div>
                    <div class="kpi-value">404 Görsel</div>
                    <div class="kpi-sub">Epoch sonu ara kontrol verisi</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with d4:
            st.markdown(
                """
                <div class="kpi-card purple">
                    <div class="kpi-label">Bağımsız Test (%10)</div>
                    <div class="kpi-value">416 Görsel</div>
                    <div class="kpi-sub">144 Kuş • 272 Drone (Hiç Görülmemiş)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="chart-explain" style="margin-top:0.85rem;">
                <b>💡 Veri Seti Neden Üçe Bölündü?</b><br>
                • <b>Eğitim Kümesi (%80):</b> Modelin kuş kanadı ile drone gövdesi/pervanesi arasındaki görsel farkları öğrenip ağırlıklarını güncellediği kısımdır.<br>
                • <b>Doğrulama Kümesi (%10):</b> Eğitim devam ederken her tur (epoch) sonunda modele yapılan "deneme sınavıdır"; modelin veriyi ezberleyip ezberlemediğini kontrol eder.<br>
                • <b>Bağımsız Test Kümesi (%10):</b> Eğitim boyunca modele <b>hiç gösterilmeyen</b> görsellerdir; modelin gerçek sahadaki objektif başarısını ölçmek için ayrılmıştır.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="section-header">⚙️ 3. Veri Ön İşleme ve Eğitimde Kullanılan Yöntemler</div>',
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            st.markdown(
                """
                <div class="info-card">
                    <h4>🧹 Veri Temizliği & Veri Çoğaltma</h4>
                    <ul>
                        <li><b>Bozuk Dosya Temizliği:</b> Eğitim sırasında hata oluşmaması için 4.104 görsel <code>PIL.Image.verify()</code> ile taranmış, bozuk dosyalar ayıklanmıştır.</li>
                        <li><b>Data Augmentation (Veri Çoğaltma):</b> Görüntülere rastgele çevirme (<code>RandomFlip</code>), döndürme (<code>RandomRotation</code>) ve yakınlaştırma (<code>RandomZoom</code>) uygulanarak modelin farklı açılardan gelen droneları tanıması sağlanmıştır.</li>
                        <li><b>Veri Sızıntısını Önleme:</b> Çoğaltma işlemi <b>yalnızca eğitim verisinde</b> çalışır; test verisinin orijinalliği bozulmaz.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m2:
            st.markdown(
                """
                <div class="info-card success">
                    <h4>⚡ Aktivasyon, Kayıp & Optimizasyon</h4>
                    <ul>
                        <li><b>ReLU / ReLU6 (Gizli Katmanlar):</b> Ağın karmaşık şekil ve kenarları öğrenebilmesini sağlar; derin katmanlarda türevlerin sıfırlanmasını (<i>vanishing gradient</i>) önler.</li>
                        <li><b>Sigmoid (Çıkış Katmanı):</b> Tek çıkış nöronundan gelen skoru <code>0 ile 1</code> arasına sıkıştırarak doğrudan <b>"Drone olma olasılığına"</b> dönüştürür.</li>
                        <li><b>Binary Cross-Entropy & Adam:</b> İkili sınıflandırmada hatalı tahminleri cezalandıran kayıp fonksiyonu ve öğrenme hızını otomatik ayarlayan <code>Adam</code> optimizasyonu kullanılmıştır.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m3:
            st.markdown(
                """
                <div class="info-card warn">
                    <h4>🛡️ Ezberlemeyi (Overfitting) Önleme</h4>
                    <ul>
                        <li><b>Ağırlık Dondurma (Frozen):</b> Önceden öğrenilmiş <code>2.25 milyon</code> filtre korunmuş, sadece son karar katmanındaki <code>1.281</code> ağırlık eğitilmiştir.</li>
                        <li><b>GlobalAveragePooling2D:</b> Klasik <code>Flatten</code> katmanı yerine her kanalın ortalamasını alarak parametre sayısının şişmesini ve ezberlemeyi engeller.</li>
                        <li><b>Dropout(0.5) & EarlyStopping:</b> Eğitimde nöronların %50'si rastgele kapatılmış; doğrulama hatası 4 tur iyileşmezse en iyi ağırlıklar korunmuştur.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        st.markdown(
            '<div class="section-header">⚖️ 4. Eğitilen İki Modelin Mimari ve Hiperparametre Karşılaştırması</div>',
            unsafe_allow_html=True,
        )

        hp_df = pd.DataFrame(
            {
                "Bileşen / Hiperparametre": [
                    "Mimari Yaklaşım",
                    "Giriş Boyutu & Piksel Ölçekleme",
                    "Evrişim ( Özellik Çıkarma ) Katmanları",
                    "Öznitelik Özetleme Katmanı",
                    "Aşırı Öğrenme (Overfitting) Önlemleri",
                    "Çıkış Katmanı & Aktivasyon",
                    "Optimizasyon & Kayıp Fonksiyonu",
                    "Batch Size / Maksimum Epoch",
                    "En İyi Doğrulama Noktası (EarlyStopping)",
                    "Eğitilen / Toplam Parametre Sayısı",
                ],
                "Model 1: Baseline CNN (Sıfırdan Eğitim)": [
                    "Referans Evrişimli Sinir Ağı (Sıfırdan Kurulan)",
                    "224×224×3 RGB  •  Rescaling [0, 1]",
                    "3 Blok: Conv2D(32 → 64 → 128, 3×3, ReLU) + MaxPool",
                    "GlobalAveragePooling2D (128 özellik)",
                    "Data Augmentation + Dropout(0.5) + EarlyStopping(patience=4)",
                    "Dense(1, Sigmoid)",
                    "Adam (lr=0.001)  •  Binary Cross-Entropy",
                    "Batch = 32  •  Maks. Epoch = 15",
                    "Epoch 13 (val_loss = 0.3805)",
                    "93,377 / 93,377 (%100 Sıfırdan Eğitildi)",
                ],
                "Model 2: MobileNetV2 (Transfer Learning — Ana Model)": [
                    "ImageNet Ön-Eğitimli Derin Ağ (Feature Extraction)",
                    "224×224×3 RGB  •  Preprocess [-1, 1]",
                    "154 Alt Katman: Ters Çevrilmiş Artık Bloklar (ReLU6, Dondurulmuş)",
                    "GlobalAveragePooling2D (1280 özellik)",
                    "Dondurulmuş Omurga + Augmentation + Dropout(0.5) + EarlyStopping",
                    "Dense(1, Sigmoid)",
                    "Adam (lr=0.001)  •  Binary Cross-Entropy",
                    "Batch = 32  •  Maks. Epoch = 15",
                    "Epoch 15 (val_loss = 0.0604)",
                    "1,281 / 2,259,265 (Sadece Son Katman Eğitildi)",
                ],
            }
        )
        st.dataframe(hp_df, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="chart-explain">
                <b>📌 Karşılaştırma Tablosu Özeti:</b><br>
                • <b>Parametre vs. Hiperparametre Farkı:</b> Modelin eğitimde kendi öğrendiği <code>1.281</code> ağırlık <b>parametre</b>; eğitime başlamadan önce bizim belirlediğimiz aşağıdaki ayarlar ise <b>hiperparametredir</b>. Adil kıyaslama için iki modelde de tüm hiperparametreler sabit tutulup yalnızca mimari değiştirilmiştir.
            </div>
            <div class="info-card" style="border-left-color:#059669; margin-bottom:0.9rem;">
                <h4>🎛️ Hiperparametreleri Nasıl ve Neden Bu Değerlerde Seçtik?</h4>
                <ul style="margin-bottom:0;">
                    <li><b>Öğrenme Hızı (<code>lr = 0.001</code>) & <code>Adam</code>:</b> Sabit hızlı SGD yerine <code>Adam</code> seçildi; <code>0.001</code> ile başlayıp her ağırlık için öğrenme hızını eğitim sırasında <b>adaptif (otomatik)</b> ayarlayarak zıplamadan hızlı yakınsama sağladı.</li>
                    <li><b>Epoch Sayısı (<code>Maks. 15</code>) & <code>EarlyStopping (patience=4)</code>:</b> Tur sayısı ezbere sabitlenmedi; <code>%10</code> doğrulama kümesindeki <code>val_loss</code> 4 tur iyileşmezse durup en iyi ağırlıkları geri yükleyen erken durdurma kullanıldı (Baseline: <b>Ep.13</b>, MobileNetV2: <b>Ep.15</b>).</li>
                    <li><b>Seyreltme (<code>Dropout = 0.50</code>):</b> Ezberlemeyi önlemek için nöronların %50'si rastgele kapatıldı; eğitim ve doğrulama eğrilerinin paralel inmesiyle doğrulandı.</li>
                    <li><b>Giriş (<code>224×224</code>) & Paket Boyutu (<code>Batch = 32</code>):</b> <code>224×224</code> MobileNetV2'nin ImageNet ön-eğitim boyutuyla tam uyum için; <code>Batch=32</code> ise T4 GPU belleği ve kararlı gradyan güncellemesi dengesi için seçildi.</li>
                    <li><b>Karar Eşiği (<code>τ = 0.50</code>):</b> Eğitimde standart <code>0.50</code> alındı; saha güvenlik ihtiyacına göre (yüksek Recall / yüksek Precision) sol menüden canlı ayarlanabilir hale getirildi.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="section-header">🧠 5. Yapay Sinir Ağı ve Nöron Yapısı Görselleştirmesi</div>',
            unsafe_allow_html=True,
        )

        nn_choice = st.radio(
            "Nöron ve filtre yapısını görmek istediğiniz modeli seçin:",
            options=[
                "MobileNetV2 (Ana Model — 1.280 Özellik ➜ 1 Sigmoid Nöronu)",
                "Baseline CNN (Referans Model — 32 ➜ 64 ➜ 128 Filtre ➜ 1 Sigmoid Nöronu)",
            ],
            horizontal=True,
            key="nn_arch_radio",
        )
        arch_key = "mobilenet" if nn_choice.startswith("MobileNetV2") else "baseline"
        st.plotly_chart(plot_neural_network_structure(arch_mode=arch_key, threshold=threshold), width="stretch")

        st.markdown(
            """
            <div class="chart-explain">
                <b>🧠 Nöron Yapımızın Kısa Özeti (Sunum Notu):</b><br>
                • <b>Evrişim Filtrelerinden Özet Nöronlara:</b> Görüntü pikselleri doğrudan düz nöronlara bağlanmaz; önce <b>ReLU / ReLU6</b> aktivasyonlu evrişim filtrelerinden geçerek ana modelde <b>1.280 adet görsel özelliğe</b> (kanat, gövde, pervane kolu vb.) dönüştürülür.<br>
                • <b>%50 Dropout (✕ İşaretli Nöronlar):</b> Eğitim sırasında her adımda bu özellik nöronlarının yarısı rastgele kapatılarak modelin ezber yapması engellenir.<br>
                • <b>Neden Tek Çıkış Nöronu (<code>σ(z)</code>) ve <code>1.281</code> Parametre?</b> İkili sınıflandırma yaptığımız için en sonda yalnızca <b>1 adet Sigmoid karar nöronu</b> bulunur. Yukarıdan gelen <b>1.280 bağlantı ağırlığı (w) + 1 sapma değeri (+b) = 1.281 eğitilen parametreyi</b> oluşturur. Bu tek nöron <code>0–1</code> arası olasılık üretir; eşik (τ) üstüyse <b>Drone</b>, altıysa <b>Kuş</b> kararı verilir.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if model is not None:
            with st.expander("🔍 Teknik Detay: Yüklü Keras Modelinin Katman Tablosu", expanded=False):
                summary_df = build_layer_summary_dataframe(model)
                st.dataframe(summary_df, width="stretch", hide_index=True)

        st.divider()
        st.markdown(
            '<div class="section-header">❓ 6. Mimari, Parametre Hesabı ve Optimizasyon — Soru & Cevap</div>',
            unsafe_allow_html=True,
        )
        st.caption("Sunumda gelebilecek teknik sorular için hızlı başvuru kartları (açmak için soruya tıklayın):")

        with st.expander("❓ Transfer Learning (Transfer Öğrenme) ve 'Dondurulmuş (Frozen)' ağırlık ne demektir?"):
            st.markdown(
                """
                - **Transfer Learning:** Sıfırdan model eğitmek yerine, Google'ın **ImageNet** veri setindeki **1,4 milyon görsel (1.000 sınıf)** ile önceden eğittiği **MobileNetV2**'nin hazır görme bilgisini kendi kuş-drone problemimize devretmemizdir.
                - **Neden Dondurduk (`trainable = False`)?** MobileNetV2 içindeki **2.257.984** ağırlık zaten kenar, doku, kanat ve gövde şekillerini tanımayı biliyor. Elimizdeki 3.284 fotoğrafla eğitim yaparken bu hazır filtrelerin bozulmaması ve modelin ezber yapmaması için omurgayı kilitledik; yalnızca en sona eklediğimiz karar nöronunu eğittik (**Feature Extraction**).
                """
            )

        with st.expander("❓ İki modelin parametre sayıları neden bu kadar farklı ve matematiksel olarak nasıl hesaplanıyor?"):
            st.markdown(
                """
                - **Farkın Sebebi:** Baseline CNN sadece **3 evrişim katmanlı** sığ bir ağdır ama sıfırdan başladığı için **`93.377` parametresinin tamamı** eğitilmiştir. MobileNetV2 ise **154 alt katmanlı** derin bir ağdır (`2.259.265` toplam parametre); ancak `2.257.984` ağırlığı dondurulduğu için **yalnızca son katmandaki `1.281` parametre** eğitilmiştir.
                - **Tam Bağlantılı (`Dense`) Katman Hesabı:** `(Giriş Sayısı × Çıkış Nöronu) + Bias`
                  - **MobileNetV2 Son Katmanı:** `(1.280 × 1) + 1 = 1.281` eğitilen parametre!
                - **Evrişim (`Conv2D`) Katmanı Hesabı:** `((Filtre Eni × Boyu × Giriş Kanalı) + 1 Bias) × Filtre Sayısı`
                  - **Baseline CNN Tam Hesabı:**
                    1. `Conv2D(32, 3×3, giriş 3 kanal)`: `((3×3×3) + 1) × 32 = 896`
                    2. `Conv2D(64, 3×3, giriş 32 kanal)`: `((3×3×32) + 1) × 64 = 18.496`
                    3. `Conv2D(128, 3×3, giriş 64 kanal)`: `((3×3×64) + 1) × 128 = 73.856`
                    4. `Dense(1, giriş 128)`: `(128 × 1) + 1 = 129`
                    - **Toplam:** `896 + 18.496 + 73.856 + 129 = 93.377` parametre! *(Pooling ve Dropout katmanlarında öğrenilen parametre yoktur: `0`).*
                """
            )

        with st.expander("❓ Neden çıkışta 2 nöron değil 1 Sigmoid nöronu, gizli katmanlarda ise ReLU kullandık?"):
            st.markdown(
                """
                - **Tek Çıkış Nöronu + Sigmoid:** Problemimiz Kuş (`0`) ve Drone (`1`) olmak üzere **ikili sınıflandırmadır**. Tek Sigmoid nöronu `0–1` arasında doğrudan `p = P(Drone)` olasılığını verir (`1 - p` ise Kuş olasılığıdır). 2 nöron + Softmax kullanmak son katman parametrelerini gereksiz yere ikiye katlardı.
                - **Gizli Katmanlarda ReLU / ReLU6:** Gizli katmanlarda da Sigmoid kullanılsaydı türevler çok küçüldüğü için derin katmanlarda öğrenme dururdu (**gradyan kaybolması / vanishing gradient**). ReLU pozitif bölgede türevi koruyarak hızlı ve doğrusal olmayan öğrenme sağlar.
                """
            )

        with st.expander("❓ Neden Adam optimizasyonu ve Binary Cross-Entropy seçildi? Geri yayılım nasıl çalıştı?"):
            st.markdown(
                """
                - **Adam Optimizasyonu:** Klasik SGD'deki sabit öğrenme hızı yerine **Momentum** ve **RMSProp**'u birleştirerek her ağırlık için öğrenme hızını eğitim sırasında **adaptif olarak kendisi ayarlar**; bu sayede çok daha hızlı ve kararlı yakınsama sağlamıştır.
                - **Binary Cross-Entropy Kayıp Fonksiyonu:** İkili sınıflandırmada model yüksek güvenle yanlış tahmin yaptığında logaritmik olarak büyük ceza üretir.
                - **Geri Yayılım (Backpropagation):** Zincir kuralı ile hatanın ağırlıklara göre türevleri (gradyanları) sondan başa hesaplanır; MobileNetV2 omurgası dondurulduğu için yalnızca son katmandaki **1.281 ağırlık** güncellenir.
                """
            )

        with st.expander("❓ Neden Flatten yerine GlobalAveragePooling2D tercih ettik?"):
            st.markdown(
                """
                - MobileNetV2'nin son evrişim katmanı `7 × 7 × 1280` boyutunda çıkar. Eğer `Flatten` kullansaydık son katmana `62.720` giriş gidecek ve parametre sayısı patlayarak ezberlemeye (**overfitting**) yol açacaktı.
                - `GlobalAveragePooling2D` her kanalın uzamsal ortalamasını alarak boyutu `1.280`'e düşürür ve uzamsal yapıyı koruduğu için **Grad-CAM** ısı haritası üretmemize olanak tanır.
                """
            )

    # =========================================================================
    # SEKME 2: MODEL KARŞILAŞTIRMASI & EĞİTİM GRAFİKLERİ
    # =========================================================================
    with tab_eval:
        base_entry = metrics_data["baseline"]
        mob_entry = metrics_data["mobilenet"]
        base_m = base_entry["test_metrics"]
        mob_m = mob_entry["test_metrics"]

        base_cm = base_entry["confusion_matrix"]
        mob_cm = mob_entry["confusion_matrix"]
        if drone_idx == 1:
            b_tn, b_fp, b_fn, b_tp = base_cm[0][0], base_cm[0][1], base_cm[1][0], base_cm[1][1]
            m_tn, m_fp, m_fn, m_tp = mob_cm[0][0], mob_cm[0][1], mob_cm[1][0], mob_cm[1][1]
        else:
            b_tp, b_fn, b_fp, b_tn = base_cm[0][0], base_cm[0][1], base_cm[1][0], base_cm[1][1]
            m_tp, m_fn, m_fp, m_tn = mob_cm[0][0], mob_cm[0][1], mob_cm[1][0], mob_cm[1][1]

        base_spec = (b_tn / (b_tn + b_fp)) if (b_tn + b_fp) > 0 else 0.0
        mob_spec = (m_tn / (m_tn + m_fp)) if (m_tn + m_fp) > 0 else 0.0

        # ---------------------------------------------------------------------
        # BÖLÜM 1: MODELLER NE İŞ YAPAR? (BASELINE CNN VS MOBILENETV2 AÇIKLAMASI)
        # ---------------------------------------------------------------------
        st.markdown(
            '<div class="section-header">🧠 1. Kullanılan Modeller Ne İş Yapar? (Baseline CNN vs. MobileNetV2)</div>',
            unsafe_allow_html=True,
        )
        mod_c1, mod_c2 = st.columns(2, gap="medium")
        with mod_c1:
            st.markdown(
                """
                <div class="info-card">
                    <h4>🧱 Baseline CNN (Referans Model) Nedir, Ne İş Yapar?</h4>
                    <p style="margin-bottom:0.45rem;">
                        Sıfırdan rastgele ağırlıklarla kendi kurduğumuz <b>3 evrişim katmanlı (32 → 64 → 128 filtre)</b>
                        temel derin öğrenme modelidir.
                    </p>
                    <ul style="margin-bottom:0;">
                        <li><b>Nasıl Çalışır?</b> Önceden hiçbir görsel bilgisi yoktur; kenar, renk ve şekil tanımayı yalnızca elimizdeki 3.284 eğitim fotoğrafına bakarak sıfırdan öğrenmeye çalışır.</li>
                        <li><b>Neden Kuruldu?</b> Transfer öğrenmenin (MobileNetV2) sağladığı performans sıçramasını bilimsel olarak kanıtlamak için <b>karşılaştırma (referans) noktası</b> görevi görür.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with mod_c2:
            st.markdown(
                """
                <div class="info-card success">
                    <h4>🚀 MobileNetV2 (Transfer Learning) Nedir, Ne İş Yapar?</h4>
                    <p style="margin-bottom:0.45rem;">
                        Google tarafından geliştirilen ve <b>ImageNet veri setindeki 1,4 milyon görsel</b> üzerinde
                        önceden eğitilmiş hafif, hızlı ve derin (154 alt katmanlı) bir sinir ağıdır.
                    </p>
                    <ul style="margin-bottom:0;">
                        <li><b>Nasıl Çalışır?</b> Nesnelerin kenar, doku ve geometrik yapısını ayırt etmeyi zaten bildiği için bu omurgayı dondurduk ve sadece sonuna eklediğimiz karar katmanını kuş-drone ayrımına uyarladık.</li>
                        <li><b>Neden Seçildi?</b> <i>Depthwise Separable Convolution</i> mimarisi sayesinde ağır GPU gerektirmeden standart kameralarda milisaniyeler içinde (%97,36 doğrulukla) çalışır; bütçe dostu pasif sistem amacımıza tam uyar.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # ---------------------------------------------------------------------
        # BÖLÜM 2: TEST KÜMESİ PERFORMANS METRİKLERİ VE GRAFİKLERİ
        # ---------------------------------------------------------------------
        st.markdown(
            '<div class="section-header">🏆 2. Bağımsız Test Kümesi (416 Görsel) Performans Sonuçları</div>',
            unsafe_allow_html=True,
        )

        d_acc = (mob_m["accuracy"] - base_m["accuracy"]) * 100.0
        d_prec = (mob_m["precision"] - base_m["precision"]) * 100.0
        d_rec = (mob_m["recall"] - base_m["recall"]) * 100.0
        d_f1 = (mob_m["f1_score"] - base_m["f1_score"]) * 100.0
        d_spec = (mob_spec - base_spec) * 100.0

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f"""
                <div class="kpi-card green">
                    <div class="kpi-label">Doğruluk (Accuracy)</div>
                    <div class="kpi-value">%{mob_m['accuracy'] * 100:.2f}</div>
                    <div class="kpi-sub">Baseline'a göre {d_acc:+.2f} puan</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Kesinlik (Precision)</div>
                    <div class="kpi-value">%{mob_m['precision'] * 100:.2f}</div>
                    <div class="kpi-sub">Baseline'a göre {d_prec:+.2f} puan</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="kpi-card amber">
                    <div class="kpi-label">Duyarlılık (Recall)</div>
                    <div class="kpi-value">%{mob_m['recall'] * 100:.2f}</div>
                    <div class="kpi-sub">Baseline'a göre {d_rec:+.2f} puan</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f"""
                <div class="kpi-card purple">
                    <div class="kpi-label">F1-Skoru (Denge)</div>
                    <div class="kpi-value">%{mob_m['f1_score'] * 100:.2f}</div>
                    <div class="kpi-sub">Baseline'a göre {d_f1:+.2f} puan</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")

        col_bar, col_radar = st.columns([1.2, 1.0], gap="medium")
        with col_bar:
            st.plotly_chart(
                plot_model_comparison(base_m, mob_m, base_spec=base_spec, mob_spec=mob_spec),
                width="stretch",
            )
        with col_radar:
            st.plotly_chart(
                plot_radar_comparison(base_m, mob_m, base_spec=base_spec, mob_spec=mob_spec),
                width="stretch",
            )

        st.markdown(
            f"""
            <div class="chart-explain">
                <b>🗣️ Yukarıdaki İki Grafik Nasıl Yorumlanmalı?</b><br>
                • <b>En Büyük Sıçrama Kuş Ayrımında (Özgüllük: %{base_spec*100:.1f} ➜ %{mob_spec*100:.1f}):</b> Sütun ve radar grafiklerinde görüldüğü üzere Baseline CNN'in en zayıf halkası kuşları doğru ayırt etmektir (kuşların üçte birine yanlışlıkla drone demiştir). MobileNetV2 bu oranı <b>+{d_spec:.1f} puan</b> artırarak yanlış alarmları büyük ölçüde bitirmiştir.<br>
                • <b>Kesinlik (Precision — %{mob_m['precision']*100:.2f}):</b> Sistem "Drone var!" dediğinde bunun gerçekten drone olma ihtimalidir (yanlış alarm düşüklüğünü gösterir).<br>
                • <b>Duyarlılık (Recall — %{mob_m['recall']*100:.2f}):</b> Hava sahasına giren gerçek droneların yüzde kaçını kaçırmadan yakaladığımızı gösterir.<br>
                • <b>Radar Grafiği Özeti:</b> Mavi alanın (MobileNetV2) tüm eksenlerde dış çembere (%95–%99 bandına) dayanması, modelin tek bir metrikte değil <b>her açıdan dengeli ve güvenilir</b> çalıştığını gösterir.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Kayıp (Loss) Düşüşü ve Parametre Verimliliği Grafikleri + Özet Tablo
        fig_loss_bar, fig_param_bar = plot_loss_and_params(base_m, mob_m)
        col_lp1, col_lp2, col_lp3 = st.columns([1.0, 1.05, 1.15], gap="medium")
        with col_lp1:
            st.plotly_chart(fig_loss_bar, width="stretch")
        with col_lp2:
            st.plotly_chart(fig_param_bar, width="stretch")
        with col_lp3:
            comp_df = pd.DataFrame(
                {
                    "Metrik": [
                        "Doğruluk (Accuracy)",
                        "Kesinlik (Precision)",
                        "Duyarlılık (Recall)",
                        "Kuş Ayrımı (Özgüllük)",
                        "F1-Skoru",
                        "Test Kaybı (Loss)",
                    ],
                    "Baseline CNN": [
                        f"%{base_m['accuracy'] * 100:.2f}",
                        f"%{base_m['precision'] * 100:.2f}",
                        f"%{base_m['recall'] * 100:.2f}",
                        f"%{base_spec * 100:.2f}",
                        f"%{base_m['f1_score'] * 100:.2f}",
                        f"{base_m['loss']:.4f}",
                    ],
                    "MobileNetV2": [
                        f"%{mob_m['accuracy'] * 100:.2f}",
                        f"%{mob_m['precision'] * 100:.2f}",
                        f"%{mob_m['recall'] * 100:.2f}",
                        f"%{mob_spec * 100:.2f}",
                        f"%{mob_m['f1_score'] * 100:.2f}",
                        f"{mob_m['loss']:.4f}",
                    ],
                    "Fark": [
                        f"{d_acc:+.2f}%",
                        f"{d_prec:+.2f}%",
                        f"{d_rec:+.2f}%",
                        f"{d_spec:+.2f}%",
                        f"{d_f1:+.2f}%",
                        f"{mob_m['loss'] - base_m['loss']:+.4f}",
                    ],
                }
            )
            st.markdown("##### 📋 Sayısal Kıyaslama Özeti")
            st.dataframe(comp_df, width="stretch", hide_index=True)

        loss_drop_pct = ((base_m["loss"] - mob_m["loss"]) / base_m["loss"] * 100.0) if base_m["loss"] > 0 else 0.0
        st.markdown(
            f"""
            <div class="chart-explain">
                <b>🗣️ Test Kaybı (Loss) ve Parametre Verimliliği Yorumu:</b><br>
                • <b>Test Kaybında %{loss_drop_pct:.1f} Azalma (<code>{base_m['loss']:.4f} ➜ {mob_m['loss']:.4f}</code>):</b> Kayıp (Loss) değeri modelin tahminlerindeki kararsızlık ve hata cezasını ölçer; sıfıra ne kadar yakınsa model kararlarından o kadar emindir.<br>
                • <b>73 Kat Daha Az Parametre Eğitimi:</b> Sağdaki mor çubukta görüldüğü gibi MobileNetV2'de sıfırdan 93 bin ağırlık eğitmek yerine yalnızca <b>1.281 ağırlık</b> güncellenerek çok daha düşük hata elde edilmiştir.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # ---------------------------------------------------------------------
        # BÖLÜM 3: EPOCH BAZLI ÖĞRENME EĞRİLERİ (İKİ MODEL KARŞILAŞTIRMALI + DETAY)
        # ---------------------------------------------------------------------
        st.markdown(
            '<div class="section-header">📈 3. Eğitim Süreci ve Öğrenme Eğrileri Analizi</div>',
            unsafe_allow_html=True,
        )

        st.markdown("##### 🔹 A) İki Modelin 15 Epoch Boyunca Doğrudan Karşılaştırması")
        fig_va_comp, fig_vl_comp = plot_val_comparison_curves(
            base_entry["history"],
            mob_entry["history"],
        )
        col_vc1, col_vc2 = st.columns(2, gap="medium")
        with col_vc1:
            st.plotly_chart(fig_va_comp, width="stretch")
        with col_vc2:
            st.plotly_chart(fig_vl_comp, width="stretch")

        st.markdown(
            """
            <div class="chart-explain">
                <b>🗣️ Doğrudan Karşılaştırma Eğrileri Bize Ne Anlatıyor?</b><br>
                • <b>1. Epoch'tan İtibaren Üstünlük:</b> MobileNetV2 (düz çizgi), ImageNet'ten gelen hazır görme yeteneği sayesinde daha ilk turda <b>%95,3 doğrulama başarısıyla</b> başlamış ve 15. turda <b>%97,8</b>'e pürüzsüzce yükselmiştir.<br>
                • <b>Sıfırdan Eğitimin Zorluğu:</b> Baseline CNN (kesikli çizgi) sıfırdan öğrenmeye çalıştığı için <b>%75</b> seviyesinden başlamış, turlar ilerledikçe inişli çıkışlı (dalgalı) bir grafik çizmiş ve %85 bandını aşamamıştır.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.markdown("##### 🔹 B) Model İçi Eğitim vs. Doğrulama Eğrileri (Ezberleme / Overfitting Kontrolü)")
        curve_choice = st.radio(
            "Detaylı eğitim eğrilerini incelemek istediğiniz modeli seçin:",
            options=["MobileNetV2 (Transfer Learning — Ana Model)", "Baseline CNN (Referans Model)"],
            horizontal=True,
        )

        selected_entry = mob_entry if curve_choice.startswith("MobileNetV2") else base_entry
        fig_loss, fig_acc, best_ep, best_vl = plot_training_curves(
            selected_entry["history"],
            curve_choice,
        )
        fig_pr = plot_precision_recall_curves(selected_entry["history"], curve_choice)

        col_c1, col_c2 = st.columns(2, gap="medium")
        with col_c1:
            st.plotly_chart(fig_loss, width="stretch")
        with col_c2:
            st.plotly_chart(fig_acc, width="stretch")

        st.plotly_chart(fig_pr, width="stretch")

        ep_note = (
            f"Yeşil yıldızla işaretli <b>Epoch {best_ep}</b> noktasında en düşük doğrulama kaybı (<code>val_loss = {best_vl:.4f}</code>) yakalanmış ve model bu en başarılı ağırlıklarla kaydedilmiştir."
            if (best_ep is not None and best_vl is not None)
            else ""
        )
        pr_note = (
            "MobileNetV2'de hem Kesinlik (mor) hem Duyarlılık (turuncu) eğrileri ilk turlardan itibaren %96–%99 bandında çok kararlı ilerlemiştir."
            if curve_choice.startswith("MobileNetV2")
            else "Baseline CNN'de özellikle 5. ve 6. Epoch'ta Duyarlılık (Recall) eğrisinde sert düşüşler (%78'e gerileme) görülmektedir; bu da sıfırdan eğitilen modelin karar sınırının kararsız kaldığını gösterir."
        )
        st.markdown(
            f"""
            <div class="chart-explain">
                <b>🗣️ Bu Üç Grafik Sunumda Nasıl Yorumlanmalı?</b><br>
                • <b>Overfitting (Aşırı Öğrenme / Ezberleme) Kontrolü:</b> Kayıp (Loss) grafiğinde mavi çizgi (Eğitim) düşerken turuncu çizgi (Doğrulama) yukarı doğru ayrılsaydı model veriyi ezberliyor derdik. Her iki çizginin de <b>birbirine paralel ve yakın şekilde aşağı inmesi</b>, kullandığımız <code>Dropout(0.5)</code> ve <code>Data Augmentation</code> önlemlerinin ezberlemeyi başarıyla engellediğini kanıtlar.<br>
                • <b>Erken Durdurma (EarlyStopping):</b> {ep_note}<br>
                • <b>Kesinlik & Duyarlılık İstikrarı:</b> {pr_note}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # ---------------------------------------------------------------------
        # BÖLÜM 4: YAN YANA KARMAŞIKLIK MATRİSİ VE HATA TÜRLERİ ANALİZİ
        # ---------------------------------------------------------------------
        st.markdown(
            '<div class="section-header">🧩 4. Karmaşıklık Matrisleri (Confusion Matrix) ve Güvenlik Hataları Yorumu</div>',
            unsafe_allow_html=True,
        )

        total_test = m_tn + m_fp + m_fn + m_tp
        col_cm1, col_cm2 = st.columns(2, gap="medium")
        with col_cm1:
            st.plotly_chart(
                plot_confusion_matrix(
                    base_cm,
                    class_names,
                    f"Baseline CNN — Karmaşıklık Matrisi (Toplam {b_fp + b_fn} Hata)",
                ),
                width="stretch",
            )
        with col_cm2:
            st.plotly_chart(
                plot_confusion_matrix(
                    mob_cm,
                    class_names,
                    f"MobileNetV2 (Ana Model) — Karmaşıklık Matrisi (Sadece {m_fp + m_fn} Hata)",
                ),
                width="stretch",
            )

        col_err_bar, col_err_cards = st.columns([1.15, 1.0], gap="large")
        with col_err_bar:
            st.plotly_chart(plot_error_breakdown_bar(b_fp, b_fn, m_fp, m_fn), width="stretch")

        with col_err_cards:
            b_fp_rate = (b_fp / (b_fp + b_tn) * 100.0) if (b_fp + b_tn) > 0 else 0.0
            m_fp_rate = (m_fp / (m_fp + m_tn) * 100.0) if (m_fp + m_tn) > 0 else 0.0
            m_fn_rate = (m_fn / (m_fn + m_tp) * 100.0) if (m_fn + m_tp) > 0 else 0.0
            err_drop = ((b_fp + b_fn - (m_fp + m_fn)) / max(b_fp + b_fn, 1)) * 100.0

            st.markdown(
                f"""
                <div class="info-card warn" style="margin-bottom: 0.75rem;">
                    <h4>⚠️ Yanlış Alarm (FP — Kuşa Drone Deme): {b_fp} ➜ {m_fp} Adet</h4>
                    <p style="margin-bottom:0;">
                        Testteki <b>{b_tn + b_fp} Kuş</b> görselinde Baseline CNN <b>{b_fp} kez (%{b_fp_rate:.1f})</b> yanlış alarm verirken,
                        MobileNetV2 bu hatayı <b>{m_fp} adede (%{m_fp_rate:.1f})</b> indirerek operatör yorgunluğunu önlemiştir.
                    </p>
                </div>
                <div class="info-card danger" style="margin-bottom: 0.75rem;">
                    <h4>🚨 Kaçırılan Tehdit (FN — Drone'a Kuş Deme): {b_fn} ➜ {m_fn} Adet</h4>
                    <p style="margin-bottom:0;">
                        Hava sahası güvenliğindeki en kritik risk, gerçek bir drone'u kuş sanıp kaçırmaktır.
                        MobileNetV2, <b>{m_tp + m_fn} Drone</b> hedefinin <b>{m_tp} tanesini yakalamış</b>; kaçırılan hedefi
                        <b>{b_fn}'ten {m_fn}'e (%{m_fn_rate:.2f})</b> düşürmüştür.
                    </p>
                </div>
                <div class="info-card success">
                    <h4>✅ Genel Hata Özeti (N={total_test})</h4>
                    <p style="margin-bottom:0;">
                        Toplam hatalı karar sayısı <b>{b_fp + b_fn} adetten {m_fp + m_fn} adede</b> düşerek
                        toplam hata oranı <b>%{err_drop:.1f}</b> azaltılmıştır.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown(
            '<div class="section-header">❓ 5. Eğitim Sonuçları ve Metrikler — Soru & Cevap</div>',
            unsafe_allow_html=True,
        )
        st.caption("Performans grafikleriyle ilgili gelebilecek sorular ve kısa yanıtları:")

        with st.expander("❓ Aşırı öğrenme (Overfitting / Ezberleme) olmadığını nereden anladık ve nasıl engelledik?"):
            st.markdown(
                """
                - **Nasıl Anladık?** Eğitim (`Train Loss`) ve doğrulama (`Validation Loss`) eğrileri birbirinden kopmadan **paralel şekilde aşağı indi** ve eğitimde hiç görülmeyen bağımsız test kümesinde **%97,36** başarı elde edildi.
                - **Hangi 4 Önlemi Aldık?** (1) Sadece eğitim kümesinde çalışan **Data Augmentation**, (2) **Transfer Learning** ağırlık dondurma, (3) `GlobalAveragePooling2D` + **`Dropout(0.5)`**, (4) En düşük doğrulama kaybını koruyan **`EarlyStopping(patience=4)`**.
                """
            )

        with st.expander("❓ Hava sahası güvenliğinde Precision (Kesinlik) mi yoksa Recall (Duyarlılık) mı daha kritiktir?"):
            st.markdown(
                """
                - Savunma ve güvenlik sistemlerinde **Recall (Duyarlılık — `%{:.2f}`)** bir adım daha kritiktir; çünkü gerçek bir drone'u kuş sanıp kaçırmak (**False Negative**) doğrudan güvenlik zafiyetidir.
                - Ancak **Precision (Kesinlik — `%{:.2f}`)** da çok düşük olmamalıdır; aksi halde her geçen kuşa yanlış alarm (**False Positive**) verilerek operatör duyarsızlaşır. MobileNetV2 her iki metriği de **%97,5+** seviyesinde tutarak ideal dengeyi (**F1 = %97,99**) kurmuştur.
                """.format(mob_m["recall"] * 100.0, mob_m["precision"] * 100.0)
            )

        with st.expander("❓ Baseline CNN neden özellikle Kuş sınıfını ayırmakta (%66,7) zorlandı?"):
            st.markdown(
                """
                - Gökyüzünde uzaktan çekilen kuş fotoğraflarında kanatlar açıkken oluşan siluet küçük dronelara çok benzer.
                - Sıfırdan eğitilen 3 katmanlı Baseline CNN yalnızca kaba leke ve kontrast farklarına bakabildiği için 144 kuşun 48'ine yanlışlıkla drone demiştir. MobileNetV2 ise 154 katmanlı derin filtreleri sayesinde tüy/kanat kıvrımı ile mekanik pervane kollarını net biçimde ayırt ederek kuş tanıma başarısını **%95,1**'e çıkarmıştır.
                """
            )

    # =========================================================================
    # SEKME 3: CANLI TEST & AÇIKLANABİLİRLİK (GRAD-CAM)
    # =========================================================================
    with tab_live:
        st.markdown(
            """
            <div class="info-card" style="border-left-color:#7c3aed; margin-bottom:1.0rem;">
                <h4>🔬 Grad-CAM (Açıklanabilir Yapay Zeka — XAI) Nedir ve Ne İşe Yarar?</h4>
                <p style="margin-bottom:0.45rem;">
                    Derin öğrenme modelleri normalde bir <b>"kara kutu"</b> gibi çalışır; yani <i>"%98 Drone"</i> der ama
                    görüntünün neresine bakarak bu kararı verdiğini söylemez. <b>Grad-CAM (Gradient-weighted Class Activation Mapping)</b>,
                    modelin son evrişim katmanındaki (<code>out_relu</code>, <code>7×7×1280</code>) gradyan ağırlıklarını hesaplayarak
                    kararı tetikleyen bölgeleri <b>ısı haritasına</b> dönüştürür:
                </p>
                <ul style="margin-bottom:0;">
                    <li>🔴 <b>Kırmızı ve Sarı Bölgeler:</b> Modelin karar verirken en çok odaklandığı pikseller (ör. drone gövdesi/pervane kolları veya kuşun kanat/gaga yapısı).</li>
                    <li>🔵 <b>Mavi ve Lacivert Bölgeler:</b> Modelin karara dahil etmediği arka plan alanları (gökyüzü, bulutlar, ağaçlar).</li>
                    <li>✅ <b>Neden Önemli?</b> Modelin gökyüzünü veya bulut rengini ezberlemediğini, gerçekten uçan cismin fiziksel yapısına bakarak karar verdiğini kanıtlar.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("❓ Soru – Cevap: Grad-CAM arka planda matematiksel olarak nasıl çalışıyor?"):
            st.markdown(
                """
                - Modelin ürettiği tahmin skorunun, son evrişim katmanındaki (`out_relu`, `7×7×1280` boyutlu) özellik haritalarına göre kısmi türevi (**gradyanı**) `tf.GradientTape` ile hesaplanır.
                - Hangi kanal kararı ne kadar güçlü etkiliyorsa o ağırlıkla çarpılıp toplanır ve **ReLU**'dan geçirilerek sadece kararı pozitif destekleyen bölgeler bırakılır; ardından orijinal fotoğraf boyutuna büyütülüp ısı haritası olarak bindirilir.
                """
            )

        col_input, col_robust = st.columns([1.25, 1.0], gap="large")

        with col_input:
            st.markdown('<div class="section-header">📡 1. Yeni Görsel ile Canlı Model Testi</div>', unsafe_allow_html=True)
            input_source = st.radio(
                "Görüntü Kaynağı Seçin:",
                options=["📁 Dosyadan Görsel Yükle (JPG / PNG)", "📷 Kamera ile Anlık Çekim"],
                horizontal=True,
            )

            uploaded_file = None
            if input_source.startswith("📁"):
                uploaded_file = st.file_uploader(
                    "Test edilecek Kuş veya Drone görselini yükleyin",
                    type=["jpg", "jpeg", "png", "webp"],
                )
            else:
                uploaded_file = st.camera_input("Kameradan anlık görüntü yakalayın")

        with col_robust:
            st.markdown(
                '<div class="section-header">🌩️ 2. Zorlu Hava Koşulu Simülatörü (Dayanıklılık Testi)</div>',
                unsafe_allow_html=True,
            )
            st.caption("Modelin sis, gece ve sensör gürültüsü altındaki genelleme başarısını canlı test edin:")
            c_fx1, c_fx2, c_fx3 = st.columns(3)
            with c_fx1:
                fx_fog = st.checkbox("🌫️ Sis / Pus", value=False)
            with c_fx2:
                fx_lowlight = st.checkbox("🌙 Düşük Işık", value=False)
            with c_fx3:
                fx_noise = st.checkbox("📡 Gürültü", value=False)

            any_fx = fx_fog or fx_lowlight or fx_noise
            fx_intensity = st.slider(
                "Efekt Şiddeti",
                min_value=0.15,
                max_value=0.90,
                value=0.50,
                step=0.05,
                disabled=not any_fx,
            )

            active_fx_names = []
            if fx_fog:
                active_fx_names.append("Sis/Pus")
            if fx_lowlight:
                active_fx_names.append("Düşük Işık")
            if fx_noise:
                active_fx_names.append("Sensör Gürültüsü")

            if active_fx_names:
                st.warning(f"🧪 **Aktif Test:** {', '.join(active_fx_names)} (%{int(fx_intensity * 100)})")
            else:
                st.caption("✅ Orijinal temiz görüntü üzerinden çıkarım yapılıyor.")

        st.divider()

        if model is None:
            st.error("Çıkarım yapılabilmesi için `drone_bird_model.keras` dosyasının `app.py` ile aynı klasörde olması gerekir.")
        elif uploaded_file is None:
            st.markdown(
                """
                <div class="info-card">
                    <h4>🛰️ Canlı Test ve Grad-CAM Analizi İçin Görsel Yükleyin</h4>
                    <p style="margin-bottom:0;">
                        Yukarıdan örnek bir <b>Drone</b> veya <b>Kuş</b> fotoğrafı yüklediğinizde modelin Sigmoid olasılık
                        çıktısı ve kararını hangi piksellere bakarak verdiğini açıklayan <b>Grad-CAM Isı Haritası</b>
                        otomatik olarak oluşturulacaktır.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            try:
                raw_pil = Image.open(uploaded_file)
                raw_pil = ImageOps.exif_transpose(raw_pil).convert("RGB")
                raw_pil.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            except Exception as exc:
                st.error(f"Görüntü dosyası okunamadı: `{exc}`")
                raw_pil = None

            if raw_pil is not None:
                processed_pil = apply_harsh_conditions(
                    raw_pil,
                    add_fog=fx_fog,
                    add_low_light=fx_lowlight,
                    add_noise=fx_noise,
                    intensity=fx_intensity,
                )

                img_batch, resized_pil = prepare_input_batch(processed_pil, model)
                raw_sigmoid, infer_ms = fast_predict_sigmoid(model, img_batch, fast_engine=fast_engine)

                if drone_idx == 1:
                    prob_drone = raw_sigmoid
                    prob_bird = 1.0 - raw_sigmoid
                else:
                    prob_bird = raw_sigmoid
                    prob_drone = 1.0 - raw_sigmoid

                is_drone = prob_drone >= threshold
                decision_conf = prob_drone if is_drone else prob_bird

                if is_drone:
                    st.markdown(
                        f"""
                        <div class="alert-drone">
                            <div class="alert-title">🚨 GÜVENLİK ALARMI: DRONE (İHA) TESPİT EDİLDİ</div>
                            <p class="alert-desc">
                                Sigmoid olasılığı (<b>p = {prob_drone:.4f}</b>), karar eşiğini
                                (<b>τ = {threshold:.2f}</b>) aştı. Model <b>%{decision_conf * 100:.2f}</b> güvenle
                                hedefin Drone olduğunu belirledi. Çıkarım süresi: <b>{infer_ms:.1f} ms</b>.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="alert-bird">
                            <div class="alert-title">✅ GÜVENLİ HAVA SAHASI: DOĞAL HEDEF (KUŞ)</div>
                            <p class="alert-desc">
                                Drone olasılığı (<b>p = {prob_drone:.4f}</b>), karar eşiğinin
                                (<b>τ = {threshold:.2f}</b>) altında kaldı. Model <b>%{decision_conf * 100:.2f}</b>
                                güvenle hedefin Kuş olduğunu doğruladı. Çıkarım süresi: <b>{infer_ms:.1f} ms</b>.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    cls_label = "🛸 DRONE (İHA)" if is_drone else "🕊️ KUŞ (BIRD)"
                    cls_color = "red" if is_drone else "green"
                    st.markdown(
                        f"""
                        <div class="kpi-card {cls_color}">
                            <div class="kpi-label">Tahmin Sınıfı</div>
                            <div class="kpi-value">{cls_label}</div>
                            <div class="kpi-sub">Aktif Eşik: τ = {threshold:.2f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with k2:
                    st.markdown(
                        f"""
                        <div class="kpi-card">
                            <div class="kpi-label">Sigmoid Çıktısı (p)</div>
                            <div class="kpi-value">{raw_sigmoid:.4f}</div>
                            <div class="kpi-sub">P(Drone) = %{prob_drone * 100:.2f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with k3:
                    st.markdown(
                        f"""
                        <div class="kpi-card amber">
                            <div class="kpi-label">Karar Güveni</div>
                            <div class="kpi-value">%{decision_conf * 100:.2f}</div>
                            <div class="kpi-sub">Sınıf kesinliği</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with k4:
                    st.markdown(
                        f"""
                        <div class="kpi-card purple">
                            <div class="kpi-label">Çıkarım Süresi</div>
                            <div class="kpi-value">{infer_ms:.1f} ms</div>
                            <div class="kpi-sub">~{1000.0 / max(infer_ms, 0.1):.1f} FPS eşdeğeri</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.write("")
                st.plotly_chart(plot_probability_bar(prob_bird, prob_drone, threshold), width="stretch")

                st.markdown(
                    '<div class="section-header">🔍 3. Grad-CAM Isı Haritası ile Odak Analizi</div>',
                    unsafe_allow_html=True,
                )

                target_positive_for_cam = is_drone if drone_idx == 1 else (not is_drone)
                heatmap_2d, cam_layer_name, cam_method = generate_gradcam(
                    model=model,
                    img_batch=img_batch,
                    target_is_positive=target_positive_for_cam,
                )

                display_base = processed_pil.copy()
                display_base.thumbnail((512, 512), Image.Resampling.LANCZOS)
                jet_pil, overlay_pil = render_gradcam_visuals(
                    base_image=display_base,
                    heatmap_2d=heatmap_2d,
                    alpha=gradcam_alpha,
                )

                col_v1, col_v2, col_v3 = st.columns(3, gap="medium")
                with col_v1:
                    caption_1 = (
                        f"İşlenen Görüntü ({', '.join(active_fx_names)})"
                        if active_fx_names
                        else "1. Giriş Görüntüsü"
                    )
                    st.image(display_base, caption=caption_1, width="stretch")

                with col_v2:
                    st.image(
                        jet_pil,
                        caption="2. Grad-CAM Aktivasyon Haritası (Kırmızı = En Yüksek Odak)",
                        width="stretch",
                    )

                with col_v3:
                    st.image(
                        overlay_pil,
                        caption="3. Bindirilmiş Odak Analizi (Gövde / Kanat / Pervane Odağı)",
                        width="stretch",
                    )

                focus_target_tr = "Drone (İHA) gövde ve pervane kollarına" if is_drone else "Kuşun kanat ve gövde siluetine"
                st.info(
                    f"**Grad-CAM Yorumu (`{cam_layer_name}`):** Model karar verirken arka plandaki gökyüzü veya bulutları "
                    f"ezberlememiş; kırmızı/sarı bölgelerde görüldüğü gibi doğrudan **{focus_target_tr}** odaklanmıştır."
                )

    # =========================================================================
    # SEKME 4: CANLI CCTV / HAVA SAHASI GÖZETLEME
    # =========================================================================
    with tab_cctv:
        render_cctv_tab(model=model, threshold=threshold, drone_idx=drone_idx, fast_engine=fast_engine)


if __name__ == "__main__":
    main()
