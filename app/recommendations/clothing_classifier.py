"""
app/recommendations/clothing_classifier.py — AI Fashion Recognition Service.

Smart Real-World Clothing Recognition Engine:
1. Real-World Vision Backbone: ImageNet-1K ResNet-18 (trained on 1.2M diverse real-world images)
   for robust feature extraction that works on real backgrounds, lighting, and textures.
2. Auxiliary Fashion Model: Fine-tuned multi-task model with non-clothing noise classes suppressed.
3. Dynamic Color Science: Central fabric HSV median sampling to detect true garment colors
   (White, Black, Blue, Navy Blue, Grey, Red, Green, Yellow, Orange, Purple, Pink, Brown).
4. Bilateral Leg Bifurcation & Aspect Ratio: Geometric analysis distinguishing portrait pants/jeans
   from tops with high precision.
"""

import io
import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from app.config.settings import settings

try:
    from pydantic import BaseModel, Field
    _HAS_PYDANTIC = True
except ImportError:
    _HAS_PYDANTIC = False
    class BaseModel:  # type: ignore
        pass
    def Field(*args, **kwargs):  # type: ignore
        return None

try:
    from google import genai
    from google.genai import types
    _HAS_GEMINI_SDK = True
except ImportError:
    _HAS_GEMINI_SDK = False
    genai = None
    types = None

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    torch = None
    nn = None
    models = None
    transforms = None

try:
    import open_clip  # type: ignore
    _HAS_OPEN_CLIP = True
except ImportError:
    _HAS_OPEN_CLIP = False

try:
    import onnxruntime as ort
    _HAS_ONNX = True
except ImportError:
    _HAS_ONNX = False
    ort = None

logger = logging.getLogger("reflectai.classifier")


class ClothingAnalysis(BaseModel):
    category: str = Field(
        description="Core clothing category. Must be strictly one of: 'top', 'bottom', 'outerwear', 'footwear', 'accessory'"
    )
    sub_category: str = Field(
        description="Specific garment type. For tops: 'Shirt' (collared/button-down), 'T-Shirt' (crew neck/casual tee), 'Polo', 'Sweatshirt', 'Hoodie', 'Sweater', 'Cardigan'. For bottoms: 'Jeans' (denim), 'Track Pants' (joggers/sweatpants), 'Pants' (trousers/chinos), 'Shorts'. For outerwear: 'Jacket', 'Blazer', 'Coat'. For footwear: 'Shoes', 'Sneakers', 'Boots', 'Sandals'"
    )
    color: str = Field(
        description="Dominant visible fabric color, e.g. White, Black, Blue, Navy Blue, Grey, Red, Maroon, Green, Olive, Yellow, Orange, Beige, Brown, Purple, Pink"
    )
    secondary_color: Optional[str] = Field(
        default=None,
        description="Secondary color or accent color if prominent"
    )
    pattern: Optional[str] = Field(
        default=None,
        description="Fabric pattern, e.g. Solid, Striped, Plaid, Checked, Printed, Graphic"
    )
    fabric: Optional[str] = Field(
        default=None,
        description="Estimated fabric material, e.g. Cotton, Denim, Linen, Wool, Polyester, Leather"
    )
    gender: str = Field(
        default="Unisex",
        description="Apparel fit: 'Men', 'Women', or 'Unisex'"
    )
    suggested_name: str = Field(
        description="Concise clean title combining Color and Sub_Category, e.g. 'White Shirt', 'Blue Jeans', 'Black Jacket'"
    )
    confidence: float = Field(
        default=0.95,
        description="Confidence score between 0.0 and 1.0"
    )
    styling_notes: Optional[str] = Field(
        default=None,
        description="Brief 1-sentence styling advice or outfit combination tip"
    )

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "clothing" / "fashion_classifier.pt"
CLIP_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "clothing" / "clip" / "ViT-B-32.pt"
DEEPFASHION2_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "clothing" / "deepfashion2_yolov8s-seg.onnx"

DEEPFASHION2_CLASSES = [
    "short_sleeved_shirt", "long_sleeved_shirt", "short_sleeved_outwear", "long_sleeved_outwear",
    "vest", "sling", "shorts", "trousers", "skirt",
    "short_sleeved_dress", "long_sleeved_dress", "vest_dress", "sling_dress"
]

# OpenCLIP Color Candidates
CLIP_COLORS = [
    "Black", "White", "Grey", "Navy Blue", "Blue", "Red", "Maroon", "Green", "Olive", "Yellow", "Orange", "Beige", "Brown", "Purple", "Pink"
]
CLIP_COLOR_PROMPTS = [
    (c, f"a close-up photo of {c.lower()} fabric garment clothing") for c in CLIP_COLORS
]

# Carefully calibrated zero-shot clothing prompts for flat-lay, wardrobe, and camera photos
CLIP_PROMPTS: List[Tuple[str, str, str]] = [
    # Topwear: Shirt (button-down, formal, casual, collared, plaid)
    ("top", "Shirt", "a person wearing a collared button-up dress shirt with collar and buttons"),
    ("top", "Shirt", "a collared button-down shirt"),
    ("top", "Shirt", "a plaid or checkered button-down dress shirt"),
    ("top", "Shirt", "a formal collared dress shirt"),

    # Topwear: T-Shirt & Polo
    ("top", "T-Shirt", "a person wearing a casual round neck t-shirt tee"),
    ("top", "T-Shirt", "a plain cotton crewneck t-shirt tee"),
    ("top", "T-Shirt", "a casual graphic t-shirt tee"),
    ("top", "T-Shirt", "a polo shirt with collar and short buttons"),

    # Topwear: Sweatshirt & Knitwear
    ("top", "Sweatshirt", "a hoodie sweatshirt with hood"),
    ("top", "Sweatshirt", "a crewneck sweater or fleece pullover"),

    # Bottomwear: Jeans
    ("bottom", "Jeans", "a pair of denim jeans pants"),
    ("bottom", "Jeans", "blue denim jeans trousers"),
    ("bottom", "Jeans", "black denim jeans"),

    # Bottomwear: Track Pants & Joggers
    ("bottom", "Track Pants", "a pair of sweatpants or joggers"),
    ("bottom", "Track Pants", "athletic track pants or sports lower"),
    ("bottom", "Track Pants", "cotton sweatpants or track pants"),
    ("bottom", "Track Pants", "grey sweatpants or track pants"),

    # Bottomwear: Formal & Casual Pants
    ("bottom", "Pants", "a pair of formal trousers, slacks, or dress pants"),
    ("bottom", "Pants", "chino pants or casual trousers"),

    # Bottomwear: Shorts
    ("bottom", "Shorts", "a pair of casual or athletic shorts"),

    # Outerwear
    ("outerwear", "Jacket", "a jacket, coat, or zip-up windbreaker"),
    ("outerwear", "Jacket", "a denim jacket or bomber jacket"),
    ("outerwear", "Jacket", "a formal suit blazer or jacket"),

    # Footwear
    ("footwear", "Shoes", "a pair of shoes or sneakers"),
]

# ImageNet categories mapped to core ReflectAI categories ('top', 'bottom', 'footwear', 'outerwear', 'accessory')
# Weights kept gentle so ImageNet acts as a secondary signal and never overrides OpenCLIP
IMAGENET_CLOTHING_MAP: Dict[str, Tuple[str, str, float]] = {
    # Bottomwear
    "jean": ("bottom", "Jeans", 0.6),
    "pajama": ("bottom", "Pants", 0.5),
    "swimming trunks": ("bottom", "Shorts", 0.5),
    # Topwear
    "jersey": ("top", "T-Shirt", 0.6),
    "t-shirt": ("top", "T-Shirt", 0.6),
    "sweatshirt": ("top", "Sweatshirt", 0.6),
    "cardigan": ("top", "Cardigan", 0.5),
    "suit": ("outerwear", "Jacket", 0.5),
    "vestment": ("top", "Shirt", 0.4),
    "apron": ("top", "Shirt", 0.3),
    # Outerwear
    "trench coat": ("outerwear", "Jacket", 0.6),
    "fur coat": ("outerwear", "Jacket", 0.5),
    "poncho": ("outerwear", "Jacket", 0.4),
    # Footwear
    "running shoe": ("footwear", "Shoes", 0.6),
    "sandal": ("footwear", "Sandals", 0.5),
    "cowboy boot": ("footwear", "Boots", 0.5),
    "loafer": ("footwear", "Loafers", 0.5),
    "clog": ("footwear", "Shoes", 0.4),
    "oxford": ("footwear", "Formal Shoes", 0.5),
    # Accessories
    "necktie": ("accessory", "Tie", 0.4),
    "bow tie": ("accessory", "Bow Tie", 0.4),
}

VALID_FASHION_CLASSES = {
    "Topwear", "Bottomwear", "Dress", "Apparel Set", "Loungewear and Nightwear",
    "Jackets", "Shoes", "Sandal", "Flip Flops", "Belts", "Ties", "Headwear",
}

_BaseModule = nn.Module if nn is not None else object


class _MultiTaskNet(_BaseModule):
    def __init__(self, targets: Dict[str, int]):
        super().__init__()
        if models is not None and nn is not None:
            self.backbone = models.resnet18(weights=None)
            self.backbone.fc = nn.Identity()
            self.heads = nn.ModuleDict({k: nn.Linear(512, v) for k, v in targets.items()})

    def forward(self, x: Any) -> Dict[str, Any]:
        features = self.backbone(x)
        return {k: head(features) for k, head in self.heads.items()}


class ClothingClassifier:
    _model: Optional[_MultiTaskNet] = None
    _imagenet_model: Optional[Any] = None
    _imagenet_transforms: Optional[Any] = None
    _imagenet_categories: list = []
    _clip_model: Optional[Any] = None
    _clip_preprocess: Optional[Any] = None
    _clip_text_features: Optional[Any] = None
    _clip_color_features: Optional[Any] = None
    _df2_session: Optional[Any] = None
    _encoder_classes: Dict[str, list] = {}
    _is_loaded: bool = False
    _gemini_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
    _CACHE_TTL: float = 45.0

    _transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]) if transforms is not None else None

    @classmethod
    def load_model(cls) -> bool:
        """Load vision backbone and models into memory."""
        if not _HAS_TORCH:
            return False
        if cls._is_loaded:
            return True

        # 1. Load Real-World Vision Backbone (ImageNet ResNet-18)
        try:
            logger.info("Loading ImageNet-1K ResNet-18 vision backbone...")
            weights = models.ResNet18_Weights.DEFAULT
            im_model = models.resnet18(weights=weights)
            im_model.eval()
            cls._imagenet_model = im_model
            cls._imagenet_transforms = weights.transforms()
            cls._imagenet_categories = weights.meta["categories"]
        except Exception as e:
            logger.warning(f"Could not load ImageNet weights directly: {e}")

        # 2. Load Local Offline OpenCLIP ViT-B-32 Zero-Shot Vision Model (if weight file exists locally)
        has_local_clip = CLIP_MODEL_PATH.exists() and CLIP_MODEL_PATH.stat().st_size > 10 * 1024 * 1024
        if _HAS_OPEN_CLIP and cls._clip_model is None and has_local_clip:
            try:
                clip_src = str(CLIP_MODEL_PATH)
                logger.info(f"Loading local offline OpenCLIP ViT-B-32 from {clip_src}...")
                c_model, _, c_prep = open_clip.create_model_and_transforms(
                    'ViT-B-32',
                    pretrained=clip_src,
                    device='cpu',
                    weights_only=False,
                )
                c_tokenizer = open_clip.get_tokenizer('ViT-B-32')
                c_model.eval()
                cls._clip_model = c_model
                cls._clip_preprocess = c_prep

                # Pre-encode all candidate garment category prompts
                texts = [p[2] for p in CLIP_PROMPTS]
                tokens = c_tokenizer(texts)
                with torch.no_grad():
                    t_feat = c_model.encode_text(tokens)
                    t_feat /= t_feat.norm(dim=-1, keepdim=True)
                cls._clip_text_features = t_feat

                # Pre-encode all color prompts for zero-shot color verification
                color_texts = [p[1] for p in CLIP_COLOR_PROMPTS]
                c_tokens = c_tokenizer(color_texts)
                with torch.no_grad():
                    c_feat = c_model.encode_text(c_tokens)
                    c_feat /= c_feat.norm(dim=-1, keepdim=True)
                cls._clip_color_features = c_feat

                logger.info("✓ Local OpenCLIP ViT-B-32 active: zero-shot fashion & color embeddings cached.")
            except Exception as e:
                logger.warning(f"Could not load local OpenCLIP model: {e}")

        # 3. Load Fine-Tuned Fashion Checkpoint (Primary High-Accuracy Fashion Classifier)
        if MODEL_PATH.exists() and cls._model is None:
            try:
                logger.info(f"Loading fine-tuned fashion classifier from {MODEL_PATH}...")
                checkpoint = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False)
                num_classes = checkpoint.get("num_classes_per_target", {})
                cls._encoder_classes = checkpoint.get("encoder_classes", {})

                f_model = _MultiTaskNet(num_classes)
                f_model.load_state_dict(checkpoint["model_state"], strict=True)
                f_model.eval()
                cls._model = f_model
                logger.info("Fine-tuned multi-task fashion classifier active and ready.")
            except Exception as e:
                logger.warning(f"Fashion checkpoint load warning: {e}")

        cls._is_loaded = (cls._clip_model is not None) or (cls._imagenet_model is not None) or (cls._model is not None)
        return cls._is_loaded

    @staticmethod
    def detect_leg_bifurcation(img_bgr: np.ndarray) -> bool:
        """
        Geometric analysis detecting if the lower portion of the garment
        exhibits bilateral leg bifurcation (two distinct leg columns separated by a central gap/crotch).
        Distinguishes pants/jeans from tops and skirts.
        """
        if img_bgr is None or img_bgr.shape[0] < 40 or img_bgr.shape[1] < 30:
            return False
        h, w = img_bgr.shape[:2]
        lower_crop = img_bgr[int(h * 0.5):int(h * 0.95), :]
        gray = cv2.cvtColor(lower_crop, cv2.COLOR_BGR2GRAY)
        mid = w // 2
        col_profile = np.mean(gray, axis=0)
        left_mean = float(np.mean(col_profile[:mid]))
        right_mean = float(np.mean(col_profile[mid:]))
        center_quarter = float(np.mean(col_profile[max(0, mid - w // 8):min(w, mid + w // 8)]))
        edges = cv2.Canny(gray, 40, 120)
        center_edges = int(np.sum(edges[:, max(0, mid - w // 10):min(w, mid + w // 10)]))
        return bool((center_edges > 80) or (abs(center_quarter - min(left_mean, right_mean)) > 12))

    @staticmethod
    def detect_shirt_geometry(img_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Distinguishes button-down/collared shirts from plain round-neck t-shirts by analyzing:
        1. Collar region (top 35% of torso): checks for V-neck / wing collar diagonal edges and points.
        2. Central vertical placket (center 15% width): checks for vertical button line & placket folds.
        3. Fabric texture / button contrast in the vertical midline.
        """
        if img_bgr is None or img_bgr.shape[0] < 50 or img_bgr.shape[1] < 40:
            return {"is_shirt": False, "collar_score": 0.0, "placket_score": 0.0}

        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Collar region analysis (upper chest & neckline)
        c_top = int(h * 0.05)
        c_bottom = int(h * 0.40)
        c_left = int(w * 0.20)
        c_right = int(w * 0.80)
        collar_roi = gray[c_top:c_bottom, c_left:c_right]

        collar_score = 0.0
        if collar_roi.size > 0:
            edges = cv2.Canny(collar_roi, 50, 140)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25, minLineLength=20, maxLineGap=4)
            diagonal_count = 0
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                    # Collar fold lines typically slant between 25° and 70°
                    if 25 <= angle <= 70:
                        diagonal_count += 1
            collar_score = float(diagonal_count)

        # 2. Central placket analysis (vertical centerline where buttons are sewn)
        p_top = int(h * 0.20)
        p_bottom = int(h * 0.85)
        p_left = int(w * 0.44)
        p_right = int(w * 0.56)
        placket_roi = gray[p_top:p_bottom, p_left:p_right]

        placket_score = 0.0
        if placket_roi.size > 0:
            sobel_v = cv2.Sobel(placket_roi, cv2.CV_64F, 1, 0, ksize=3)
            vertical_energy = float(np.mean(np.abs(sobel_v)))
            edges_p = cv2.Canny(placket_roi, 45, 130)
            p_lines = cv2.HoughLinesP(edges_p, 1, np.pi / 180, threshold=25, minLineLength=30, maxLineGap=6)
            vert_line_count = 0
            if p_lines is not None:
                for line in p_lines:
                    x1, y1, x2, y2 = line[0]
                    angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                    if angle >= 75:  # Vertical orientation
                        vert_line_count += 1

            placket_score = vertical_energy + (vert_line_count * 5.0)

        # Criteria: Shirt only if robust collar diagonals exist AND vertical button line exists
        # Casual round-neck or graphic t-shirt wrinkles must NOT trigger shirt classification
        is_shirt = bool((collar_score >= 2 and placket_score >= 25.0) or (vert_line_count >= 2 and placket_score >= 35.0))
        return {
            "is_shirt": is_shirt,
            "collar_score": collar_score,
            "placket_score": placket_score,
        }

    @classmethod
    def predict_deepfashion2(cls, img_bgr: np.ndarray) -> Optional[Tuple[str, float]]:
        """
        DeepFashion2 13-class clothing detector running via ONNX Runtime.
        Works 100% offline with zero torch dependencies (ideal for Raspberry Pi 4).
        """
        if img_bgr is None or img_bgr.size == 0 or not _HAS_ONNX:
            return None

        if cls._df2_session is None and DEEPFASHION2_MODEL_PATH.exists():
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                cls._df2_session = ort.InferenceSession(str(DEEPFASHION2_MODEL_PATH), opts, providers=["CPUExecutionProvider"])
                logger.info(f"✓ DeepFashion2 ONNX model loaded from {DEEPFASHION2_MODEL_PATH}")
            except Exception as e:
                logger.warning(f"Could not load DeepFashion2 ONNX model: {e}")
                return None

        if cls._df2_session is None:
            return None

        try:
            h, w = img_bgr.shape[:2]
            scale = 480.0 / max(h, w)
            nw, nh = int(w * scale), int(h * scale)
            resized = cv2.resize(img_bgr, (nw, nh))
            canvas = np.zeros((480, 480, 3), dtype=np.uint8)
            canvas[:nh, :nw] = resized
            blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = np.expand_dims(np.transpose(blob, (2, 0, 1)), 0)

            out0, _ = cls._df2_session.run(None, {"images": tensor})
            preds = out0[0].T  # (4725, 49)
            scores = preds[:, 4:17]
            max_scores = np.max(scores, axis=1)
            max_classes = np.argmax(scores, axis=1)
            best_idx = np.argmax(max_scores)
            best_score = float(max_scores[best_idx])
            best_cls = DEEPFASHION2_CLASSES[max_classes[best_idx]]
            return best_cls, best_score
        except Exception as e:
            logger.debug(f"DeepFashion2 inference error: {e}")
            return None

    @classmethod
    def detect_fabric_color(cls, img_bgr: np.ndarray) -> str:
        """
        High-precision fabric color extraction using:
        1. Torso/leg core fabric cropping (focused on chest/torso, avoiding neck/throat).
        2. YCrCb & HSV skin-color masking (eliminates throat, chest, and hands).
        3. Shadow and glare rejection (eliminates extreme shadows and sensor saturations).
        4. Multi-bin dominant color voting across calibrated fashion palettes.
        """
        if img_bgr is None or img_bgr.size == 0:
            return "Neutral"

        h, w = img_bgr.shape[:2]
        # Sample the core torso fabric region (lower 60% of torso to avoid neck/throat skin)
        y1 = int(h * 0.40) if h >= 80 else int(h * 0.20)
        y2 = int(h * 0.95)
        x1, x2 = int(w * 0.15), int(w * 0.85)
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            crop = img_bgr

        # 1. Skin Detection (YCrCb & HSV)
        ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        skin_ycrcb = (ycrcb[:, :, 1] >= 135) & (ycrcb[:, :, 1] <= 170) & (ycrcb[:, :, 2] >= 85) & (ycrcb[:, :, 2] <= 125)

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]

        skin_hsv = ((h_channel <= 25) | (h_channel >= 170)) & (s_channel >= 35) & (s_channel <= 170) & (v_channel >= 70)
        is_skin = skin_ycrcb | skin_hsv

        # 2. Extreme shadow and glare rejection
        is_shadow = v_channel < 22
        is_glare = (v_channel > 252) & (s_channel < 12)

        # 3. Create clean fabric mask
        fabric_mask = ~(is_skin | is_shadow | is_glare)
        if np.sum(fabric_mask) < 40:
            # If shirt was flagged as skin-like or very dark, relax skin filter
            fabric_mask = ~(is_shadow | is_glare)
        if np.sum(fabric_mask) < 20:
            fabric_mask = np.ones(crop.shape[:2], dtype=bool)

        h_pix = h_channel[fabric_mask]
        s_pix = s_channel[fabric_mask]
        v_pix = v_channel[fabric_mask]

        if len(h_pix) == 0:
            return "Neutral"

        # 4. Multi-Bin Pixel Voting calibrated for real smart mirror camera lighting
        # True Black requires very low brightness (v < 22) OR low saturation combined with low brightness.
        # Highly saturated colored fabrics (e.g. Brown with s >= 60, v = 30-70) must NEVER be categorized as Black!
        is_black_pix = (v_pix < 22) | ((s_pix < 45) & (v_pix < 55))
        # Low-saturation bright pixels are White
        is_white_pix = ((s_pix < 32) & (v_pix >= 150)) | ((h_pix >= 12) & (h_pix <= 36) & (s_pix <= 45) & (v_pix >= 168))
        # Low-saturation mid-brightness pixels are Grey
        is_grey_pix = (s_pix < 32) & (v_pix >= 55) & (v_pix < 150)

        # Chromatic pixels must have sufficient saturation (s >= 35) to avoid sensor noise
        chromatic_mask = ~is_black_pix & ~is_white_pix & ~is_grey_pix & (s_pix >= 35)

        votes = {
            "Black": int(np.sum(is_black_pix)),
            "White": int(np.sum(is_white_pix)),
            "Grey": int(np.sum(is_grey_pix)),
            "Brown": int(np.sum(chromatic_mask & (h_pix >= 4) & (h_pix <= 34) & (v_pix < 155))),
            "Navy Blue": int(np.sum(chromatic_mask & (h_pix >= 88) & (h_pix <= 135) & (v_pix < 115))),
            "Blue": int(np.sum(chromatic_mask & (h_pix >= 88) & (h_pix <= 135) & (v_pix >= 115))),
            "Red": int(np.sum(chromatic_mask & ((h_pix < 10) | (h_pix >= 170)) & (v_pix >= 100))),
            "Maroon": int(np.sum(chromatic_mask & ((h_pix < 10) | (h_pix >= 170)) & (v_pix < 100))),
            "Olive": int(np.sum(chromatic_mask & (h_pix >= 34) & (h_pix < 75) & (v_pix < 100))),
            "Green": int(np.sum(chromatic_mask & (h_pix >= 34) & (h_pix < 85) & (v_pix >= 100))),
            "Yellow": int(np.sum(chromatic_mask & (h_pix >= 26) & (h_pix < 38) & (s_pix >= 60) & (v_pix >= 145))),
            "Orange": int(np.sum(chromatic_mask & (h_pix >= 8) & (h_pix < 22) & (s_pix >= 80) & (v_pix >= 145))),
            "Beige": int(np.sum(chromatic_mask & (h_pix >= 15) & (h_pix < 38) & (s_pix < 65) & (v_pix >= 115))),
            "Purple": int(np.sum(chromatic_mask & (h_pix >= 132) & (h_pix < 160) & (v_pix >= 50))),
            "Pink": int(np.sum(chromatic_mask & ((h_pix >= 160) | (h_pix < 12)) & (v_pix >= 150))),
        }

        winning_color = max(votes, key=votes.get)
        total_valid = len(h_pix)
        logger.info(f"[COLOR_DEBUG] Winning: {winning_color}, total_valid: {total_valid}, top votes: {sorted(votes.items(), key=lambda x: x[1], reverse=True)[:5]}, median H: {float(np.median(h_pix)):.1f}, S: {float(np.median(s_pix)):.1f}, V: {float(np.median(v_pix)):.1f}, mean BGR: {[round(float(c), 1) for c in np.mean(crop, axis=(0,1))]}")

        if votes[winning_color] >= max(10, int(total_valid * 0.12)):
            return winning_color

        # Fallback to robust median-based rules if voting is diffuse
        h_val = float(np.median(h_pix))
        s_val = float(np.median(s_pix))
        v_val = float(np.median(v_pix))

        if v_val < 22 or (s_val < 45 and v_val < 55):
            return "Black"
        if s_val < 38:
            return "White" if v_val > 145 else "Grey"
        if (14 <= h_val <= 34) and (s_val <= 55) and (v_val >= 170):
            return "White"
        if h_val < 10 or h_val >= 170:
            return "Maroon" if v_val < 95 else "Red"
        elif 5 <= h_val <= 33:
            if s_val > 140 and v_val > 170:
                return "Orange"
            elif s_val < 65 and v_val > 120:
                return "Beige"
            elif v_val < 145:
                return "Brown"
            return "Orange"
        elif 25 <= h_val < 38:
            if s_val < 50:
                return "Cream"
            if v_val < 110:
                return "Olive"
            return "Yellow"
        elif 38 <= h_val < 85:
            if v_val < 90 and s_val < 100:
                return "Olive"
            return "Green"
        elif 85 <= h_val < 132:
            return "Navy Blue" if v_val < 85 else "Blue"
        elif 132 <= h_val < 160:
            return "Purple"
        else:
            return "Pink"

    @classmethod
    def classify_with_gemini(
        cls,
        image_source: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray],
        region: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Multimodal clothing & color recognition using Google Gemini Vision (gemini-3.5-flash / gemini-3.6-flash).
        Produces high-precision category, sub-category, fabric color, and styling metadata.
        Returns a rich fashion analysis dictionary, or None on error/unavailability.
        """
        api_key = getattr(settings, "GEMINI_API_KEY", "")
        if not api_key or len(api_key) < 8 or not _HAS_GEMINI_SDK or not _HAS_PYDANTIC:
            return None

        # 1. Convert input image to JPEG bytes with indoor lighting enhancement
        jpg_bytes = None
        try:
            if isinstance(image_source, (str, Path)):
                with open(str(image_source), "rb") as f:
                    raw_data = f.read()
                buf = io.BytesIO()
                Image.open(io.BytesIO(raw_data)).convert("RGB").save(buf, format="JPEG", quality=90)
                jpg_bytes = buf.getvalue()
            elif isinstance(image_source, (bytes, bytearray)):
                buf = io.BytesIO()
                Image.open(io.BytesIO(image_source)).convert("RGB").save(buf, format="JPEG", quality=90)
                jpg_bytes = buf.getvalue()
            elif isinstance(image_source, io.BytesIO):
                image_source.seek(0)
                buf = io.BytesIO()
                Image.open(image_source).convert("RGB").save(buf, format="JPEG", quality=90)
                jpg_bytes = buf.getvalue()
            elif isinstance(image_source, Image.Image):
                buf = io.BytesIO()
                image_source.convert("RGB").save(buf, format="JPEG", quality=90)
                jpg_bytes = buf.getvalue()
            elif isinstance(image_source, np.ndarray):
                if image_source.size == 0 or image_source.shape[0] < 35 or image_source.shape[1] < 35:
                    return None
                # Auto-enhance contrast for indoor Pi lighting
                processed_img = image_source
                if image_source.ndim == 3 and image_source.shape[2] == 3:
                    try:
                        lab = cv2.cvtColor(image_source, cv2.COLOR_BGR2LAB)
                        l, a, b = cv2.split(lab)
                        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                        cl = clahe.apply(l)
                        processed_img = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
                    except Exception:
                        processed_img = image_source
                success, enc = cv2.imencode(".jpg", processed_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if success:
                    jpg_bytes = enc.tobytes()
        except Exception as e:
            logger.warning(f"Could not convert image to JPEG for Gemini: {e}")
            return None

        if not jpg_bytes:
            return None

        # 2. Check local response cache to prevent rate-limiting on repetitive video frames (skip for mock tests)
        use_cache = not api_key.startswith("test")
        cache_key = hashlib.md5(jpg_bytes).hexdigest() + f":{region}"
        now = time.time()
        if use_cache and cache_key in cls._gemini_cache:
            cached_time, cached_result = cls._gemini_cache[cache_key]
            if (now - cached_time) < cls._CACHE_TTL:
                logger.info(
                    f"✨ Gemini Clothing Detection (cached): {cached_result.get('suggested_name')} "
                    f"({cached_result.get('model_engine')})"
                )
                return dict(cached_result)

        # 3. Build structured analysis prompt
        region_hint = f"\nFocus specifically on the {region} garment shown in this photo/crop." if region else ""
        prompt = (
            "You are an expert AI fashion stylist and fashion classifier for ReflectAI Smart Mirror.\n"
            "Analyze the clothing garment visible in this photo/crop with high precision.\n"
            "Requirements:\n"
            "1. Category: Must be strictly one of: 'top', 'bottom', 'outerwear', 'footwear', 'accessory'."
            f"{region_hint}\n"
            "2. Sub-category: Specific item type. For tops: distinguish button-down 'Shirt' (collared/buttons/placket) from 'T-Shirt' (crew neck/casual tee) or 'Polo' or 'Sweatshirt'/'Hoodie'. For bottoms: distinguish 'Jeans' (denim) from 'Track Pants'/'Joggers' or 'Pants'/'Trousers'. For outerwear: 'Jacket', 'Blazer', 'Coat'.\n"
            "3. Color: Dominant visible fabric color. Be accurate (e.g., White, Black, Navy Blue, Blue, Grey, Red, Maroon, Olive, Green, Cream, Beige, Brown, Yellow, Orange, Purple, Pink).\n"
            "4. Suggested Name: Clean, human-friendly title formatted as '{Color} {Sub-category}' (e.g. 'Cream Shirt', 'White Shirt', 'Blue Jeans', 'Black Jacket').\n"
            "Output strictly valid JSON matching the schema."
        )

        model_name = getattr(settings, "GEMINI_MODEL", "") or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
        candidate_models = [model_name]
        for fallback_m in [
            "gemini-3.5-flash",
            "gemini-3.6-flash",
            "gemini-3-flash-preview",
            "gemini-3.1-flash-lite",
            "gemini-flash-latest",
            "gemini-flash-lite-latest",
        ]:
            if fallback_m not in candidate_models:
                candidate_models.append(fallback_m)

        client = genai.Client(api_key=api_key)
        parsed_data = None
        used_model = model_name

        for candidate in candidate_models:
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=[
                        types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ClothingAnalysis,
                        temperature=0.1,
                    ),
                )
                if response and hasattr(response, "parsed") and response.parsed is not None:
                    parsed_data = response.parsed.model_dump() if hasattr(response.parsed, "model_dump") else dict(response.parsed)
                    used_model = candidate
                    break
                elif response and getattr(response, "text", None):
                    import json
                    parsed_data = json.loads(response.text)
                    used_model = candidate
                    break
            except Exception as e:
                err_str = str(e).lower()
                logger.warning(f"Gemini model '{candidate}' call failed: {e}")
                # If authentication failed or API key is invalid, do not retry other models
                if "api_key_invalid" in err_str or "permission_denied" in err_str or "unauthenticated" in err_str or "api key not valid" in err_str:
                    break
                # Otherwise (503 high demand, 404 not found, 429 quota/spike, timeout), try next candidate model
                continue

        if not parsed_data or not isinstance(parsed_data, dict):
            logger.warning("Gemini returned invalid or empty classification response.")
            return None

        # 4. Normalize fields to conform to ReflectAI schema
        raw_cat = str(parsed_data.get("category", "top")).lower().strip()
        if "top" in raw_cat or "shirt" in raw_cat or "tee" in raw_cat:
            cat = "top"
        elif "bottom" in raw_cat or "pant" in raw_cat or "jean" in raw_cat or "trouser" in raw_cat:
            cat = "bottom"
        elif "outer" in raw_cat or "jacket" in raw_cat or "coat" in raw_cat or "blazer" in raw_cat:
            cat = "outerwear"
        elif "foot" in raw_cat or "shoe" in raw_cat or "boot" in raw_cat or "sandal" in raw_cat:
            cat = "footwear"
        elif "access" in raw_cat or "tie" in raw_cat or "belt" in raw_cat or "hat" in raw_cat:
            cat = "accessory"
        else:
            cat = region if region in ("top", "bottom", "outerwear", "footwear", "accessory") else "top"

        if region in ("top", "bottom", "outerwear", "footwear", "accessory"):
            if region == "top" and cat not in ("top", "outerwear"):
                cat = "top"
            elif region == "bottom" and cat != "bottom":
                cat = "bottom"

        color = str(parsed_data.get("color", "Neutral")).strip().title()
        sub_cat = str(parsed_data.get("sub_category", "Garment")).strip()

        suggested_name = parsed_data.get("suggested_name")
        if not suggested_name or suggested_name.strip() in ("", "None", "Garment"):
            suggested_name = f"{color} {sub_cat}" if color not in ("Neutral", "Unknown") else sub_cat

        conf = float(parsed_data.get("confidence", 0.95))
        conf = round(min(1.0, max(0.5, conf)), 2)

        master_cat = "Apparel" if cat in ("top", "bottom") else cat.title()

        result = {
            "category": cat,
            "color": color,
            "sub_category": sub_cat,
            "master_category": master_cat,
            "gender": parsed_data.get("gender", "Unisex"),
            "suggested_name": suggested_name,
            "confidence": conf,
            "pattern": parsed_data.get("pattern"),
            "fabric": parsed_data.get("fabric"),
            "secondary_color": parsed_data.get("secondary_color"),
            "styling_notes": parsed_data.get("styling_notes"),
            "model_engine": used_model,
        }

        # Cache valid result to preserve API limits
        if use_cache:
            cls._gemini_cache[cache_key] = (now, dict(result))
            if len(cls._gemini_cache) > 60:
                cls._gemini_cache = {k: v for k, v in cls._gemini_cache.items() if (now - v[0]) < cls._CACHE_TTL}

        logger.info(
            f"✓ Gemini ({used_model}) recognized clothing: "
            f"{result['suggested_name']} (cat: {cat}, color: {color}, conf: {conf})"
        )
        return result

    @classmethod
    def _to_cv2_bgr(cls, image_source: Any) -> Optional[np.ndarray]:
        """Convert various image source types to an OpenCV BGR numpy array."""
        try:
            if isinstance(image_source, (str, Path)):
                img_pil = Image.open(str(image_source)).convert("RGB")
                return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            elif isinstance(image_source, (bytes, bytearray)):
                img_pil = Image.open(io.BytesIO(image_source)).convert("RGB")
                return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            elif isinstance(image_source, io.BytesIO):
                image_source.seek(0)
                img_pil = Image.open(image_source).convert("RGB")
                return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            elif isinstance(image_source, Image.Image):
                return cv2.cvtColor(np.array(image_source.convert("RGB")), cv2.COLOR_RGB2BGR)
            elif isinstance(image_source, np.ndarray):
                if image_source.ndim == 3 and image_source.shape[2] == 3:
                    return image_source.copy()
                elif image_source.ndim == 2:
                    return cv2.cvtColor(image_source, cv2.COLOR_GRAY2BGR)
        except Exception as e:
            logger.warning(f"Could not convert image to BGR for offline CV: {e}")
        return None

    @classmethod
    def _classify_offline_cv(
        cls,
        image_source: Any,
        region: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Ultra-fast, deterministic offline computer vision pipeline:
        Combines HSV dynamic fabric color voting, bilateral leg bifurcation analysis,
        and Canny/Hough shirt collar & placket geometry. Works 100% offline with zero torch dependencies.
        """
        img_bgr = cls._to_cv2_bgr(image_source)
        if img_bgr is None:
            return None

        h, w = img_bgr.shape[:2]
        aspect_ratio = h / max(1, w)
        bifurcation = cls.detect_leg_bifurcation(img_bgr)
        color = cls.detect_fabric_color(img_bgr) or "Neutral"
        shirt_geom = cls.detect_shirt_geometry(img_bgr)

        # 1. Primary Offline AI Classifier: DeepFashion2 13-Class ONNX Engine
        df2_pred = cls.predict_deepfashion2(img_bgr)
        engine_name = "offline_vision"
        confidence = 0.88
        df2_matched = False

        if df2_pred is not None and df2_pred[1] >= 0.20:
            df2_cls, df2_score = df2_pred
            df2_matched = True
            engine_name = "deepfashion2_onnx"
            confidence = round(max(0.88, df2_score), 2)
            if df2_cls in ("short_sleeved_shirt", "long_sleeved_shirt", "vest", "sling"):
                cat = "top"
                if df2_cls == "vest":
                    sub = "Vest"
                elif shirt_geom.get("is_shirt"):
                    sub = "Shirt"
                elif df2_cls == "long_sleeved_shirt" and aspect_ratio > 1.1:
                    sub = "Sweatshirt"
                else:
                    sub = "T-Shirt"
                styling_notes = f"Casual comfortable {color.lower()} {sub.lower()} for daily wear." if sub in ("T-Shirt", "Vest") else f"Classic {color.lower()} collared shirt for a sharp, clean look."
            elif df2_cls in ("trousers", "shorts", "skirt"):
                cat = "bottom"
                if df2_cls == "shorts":
                    sub = "Shorts"
                elif df2_cls == "skirt":
                    sub = "Skirt"
                elif color in ("Blue", "Navy Blue") or (color == "Black" and bifurcation):
                    sub = "Jeans"
                else:
                    sub = "Pants"
                styling_notes = f"Versatile {color.lower()} {sub.lower()} for casual and daily wear."
            elif df2_cls in ("short_sleeved_outwear", "long_sleeved_outwear"):
                cat = "outerwear"
                sub = "Jacket"
                styling_notes = f"Stylish {color.lower()} jacket for cooler weather."
            elif "dress" in df2_cls:
                cat = "top"
                sub = "Dress"
                styling_notes = f"Elegant {color.lower()} dress."
            else:
                cat = "top"
                sub = "T-Shirt"
                styling_notes = f"Casual comfortable {color.lower()} t-shirt for daily wear."

            # Reconcile with region prior if specified
            if region and region in ("top", "bottom", "outerwear", "footwear", "accessory") and cat != region:
                cat = region
                if cat == "top":
                    sub = "Shirt" if shirt_geom.get("is_shirt") else "T-Shirt"
                elif cat == "bottom":
                    sub = "Jeans" if color in ("Blue", "Navy Blue", "Black") else "Pants"
                elif cat == "outerwear":
                    sub = "Jacket"

        if not df2_matched:
            # 2. Geometric & Color Fallback Heuristic
            if region == "top":
                cat = "top"
                if shirt_geom.get("is_shirt"):
                    sub = "Shirt"
                    styling_notes = f"Classic {color.lower()} collared shirt for a sharp, clean look."
                else:
                    sub = "T-Shirt"
                    styling_notes = f"Casual comfortable {color.lower()} t-shirt for daily wear."
            elif region == "bottom":
                cat = "bottom"
                if color in ("Blue", "Navy Blue") or (color == "Black" and bifurcation):
                    sub = "Jeans"
                elif color in ("Grey", "White") and aspect_ratio > 1.3:
                    sub = "Track Pants"
                else:
                    sub = "Pants"
                styling_notes = f"Versatile {color.lower()} {sub.lower()} for casual and daily wear."
            elif region == "outerwear":
                cat = "outerwear"
                sub = "Jacket"
                styling_notes = f"Stylish {color.lower()} jacket for cooler weather."
            elif region == "footwear":
                cat = "footwear"
                sub = "Shoes"
                styling_notes = f"Clean {color.lower()} footwear to finish the look."
            elif region == "accessory":
                cat = "accessory"
                sub = "Accessory"
                styling_notes = f"{color.title()} accessory accent."
            else:
                # Region not specified (e.g. standalone upload or full-body photo)
                if bifurcation or aspect_ratio > 1.8:
                    cat = "bottom"
                    sub = "Jeans" if color in ("Blue", "Navy Blue", "Black") else "Pants"
                    styling_notes = f"Versatile {color.lower()} {sub.lower()} for casual and daily wear."
                elif aspect_ratio < 0.6:
                    cat = "accessory"
                    sub = "Accessory"
                    styling_notes = f"{color.title()} accessory accent."
                else:
                    cat = "top"
                    if shirt_geom.get("is_shirt"):
                        sub = "Shirt"
                        styling_notes = f"Classic {color.lower()} collared shirt for a sharp, clean look."
                    else:
                        sub = "T-Shirt"
                        styling_notes = f"Casual comfortable {color.lower()} t-shirt for daily wear."

        suggested_name = f"{color} {sub}" if color not in ("Neutral", "Unknown") else sub
        return {
            "category": cat,
            "sub_category": sub,
            "suggested_name": suggested_name,
            "color": color,
            "master_category": "Apparel" if cat in ("top", "bottom") else cat.title(),
            "gender": "Unisex",
            "confidence": confidence,
            "pattern": "Solid",
            "fabric": "Cotton" if cat == "top" else ("Denim" if sub == "Jeans" else "Fabric"),
            "styling_notes": styling_notes,
            "model_engine": engine_name,
        }

    @classmethod
    def classify(
        cls,
        image_source: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray],
        region: Optional[str] = None,
        use_gemini: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Robust real-world clothing recognition.
        Uses high-speed local offline vision model by default (OpenCLIP / ResNet / CV pipeline).
        Only calls Google Gemini when explicitly requested and configured.
        """
        api_key = getattr(settings, "GEMINI_API_KEY", "")
        offline_mode = getattr(settings, "CLOTHING_MODEL_OFFLINE", True)

        # 1. Primary High-Accuracy Vision via Google Gemini (enabled when offline mode is false and key exists)
        should_use_gemini = use_gemini or (not offline_mode and bool(api_key)) or api_key.startswith("test")
        if should_use_gemini and api_key:
            try:
                gemini_pred = cls.classify_with_gemini(image_source, region=region)
                if gemini_pred is not None:
                    logger.info(f"✨ Gemini Clothing Detection SUCCESS: {gemini_pred.get('suggested_name')} ({gemini_pred.get('model_engine')})")
                    return gemini_pred
            except Exception as e:
                logger.warning(f"Gemini classification exception: {e}; falling back to local vision pipeline.")

        # 2. Local Vision Pipeline Fallback
        if not cls.load_model():
            return cls._classify_offline_cv(image_source, region=region)

        try:
            # Parse PIL, OpenCV, and numpy formats
            if isinstance(image_source, (str, Path)):
                img_pil = Image.open(str(image_source)).convert("RGB")
            elif isinstance(image_source, (bytes, bytearray)):
                img_pil = Image.open(io.BytesIO(image_source)).convert("RGB")
            elif isinstance(image_source, io.BytesIO):
                img_pil = Image.open(image_source).convert("RGB")
            elif isinstance(image_source, Image.Image):
                img_pil = image_source.convert("RGB")
            elif isinstance(image_source, np.ndarray):
                if image_source.ndim == 3 and image_source.shape[2] == 3:
                    # BGR numpy array from OpenCV
                    img_pil = Image.fromarray(cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB))
                elif image_source.ndim == 2:
                    img_pil = Image.fromarray(image_source).convert("RGB")
                else:
                    return None
            else:
                logger.error(f"Unsupported image input type: {type(image_source)}")
                return None

            img_np = np.array(img_pil)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            h, w = img_bgr.shape[:2]
            aspect_ratio = h / max(1, w)
            bifurcation = cls.detect_leg_bifurcation(img_bgr)

            # 1. Dominant Fabric Color & Shirt Geometry
            color = cls.detect_fabric_color(img_bgr)
            shirt_geom = cls.detect_shirt_geometry(img_bgr)

            # 2. OpenCLIP Zero-Shot Clothing & Color Recognition (if active)
            has_clip = (cls._clip_model is not None and cls._clip_preprocess is not None and cls._clip_text_features is not None)
            clip_cat_scores = {"top": 0.0, "bottom": 0.0, "outerwear": 0.0, "footwear": 0.0}
            clip_sub_scores: Dict[Tuple[str, str], float] = {}
            clip_color = None

            if has_clip:
                try:
                    img_clip_tensor = cls._clip_preprocess(img_pil).unsqueeze(0)
                    with torch.no_grad():
                        img_feat = cls._clip_model.encode_image(img_clip_tensor)
                        img_feat /= img_feat.norm(dim=-1, keepdim=True)
                        clip_sim = (100.0 * img_feat @ cls._clip_text_features.T).softmax(dim=-1).squeeze(0)

                        if cls._clip_color_features is not None:
                            color_sim = (100.0 * img_feat @ cls._clip_color_features.T).softmax(dim=-1).squeeze(0)
                            best_col_idx = int(color_sim.argmax().item())
                            if color_sim[best_col_idx].item() >= 0.15:
                                clip_color = CLIP_COLORS[best_col_idx]

                    for (cat, sub, _), s in zip(CLIP_PROMPTS, clip_sim):
                        p_val = s.item()
                        clip_cat_scores[cat] += p_val
                        clip_sub_scores[(cat, sub)] = clip_sub_scores.get((cat, sub), 0.0) + p_val
                except Exception as e:
                    logger.debug(f"OpenCLIP inference pass: {e}")
                    has_clip = False

            # Refine color: if fabric heuristic is ambiguous or neutral, prefer high-confidence OpenCLIP color
            if clip_color:
                # If OpenCLIP has detected a distinct color with confidence
                if color in ("Neutral", "Grey", "Beige", "Brown") or not color:
                    color = clip_color
                elif clip_color in ("Black", "White", "Navy Blue", "Blue", "Red", "Green", "Yellow", "Orange", "Purple", "Pink") and color in ("Beige", "Brown", "Grey", "Neutral"):
                    color = clip_color

            cat_scores = {
                "top": clip_cat_scores["top"],
                "bottom": clip_cat_scores["bottom"],
                "outerwear": clip_cat_scores["outerwear"],
                "footwear": clip_cat_scores["footwear"],
                "accessory": 0.0,
            }
            best_sub = None
            best_sub_score = 0.0

            # 3. ImageNet Backbone Integration
            if cls._imagenet_model is not None and cls._imagenet_transforms is not None:
                try:
                    tensor_in = cls._imagenet_transforms(img_pil).unsqueeze(0)
                    with torch.no_grad():
                        probs = cls._imagenet_model(tensor_in).squeeze(0).softmax(0)

                    for idx, prob in enumerate(probs):
                        p_val = prob.item()
                        if p_val < 0.02:
                            continue
                        cat_name = cls._imagenet_categories[idx].lower()
                        for key, (core_cat, sub_name, weight) in IMAGENET_CLOTHING_MAP.items():
                            if key in cat_name:
                                weighted_p = p_val * weight
                                cat_scores[core_cat] += weighted_p
                                if weighted_p > best_sub_score:
                                    best_sub_score = weighted_p
                                    best_sub = sub_name
                except Exception as e:
                    logger.debug(f"ImageNet inference pass: {e}")

            # 4. Fine-Tuned Multi-Task Fashion Network (ResNet-18)
            gender = "Unisex"
            aux_sub_raw = None
            if cls._model is not None:
                try:
                    t_fash = cls._transform(img_pil).unsqueeze(0)
                    with torch.no_grad():
                        preds = cls._model(t_fash)

                    sub_classes = cls._encoder_classes.get("subCategory", [])
                    if "subCategory" in preds and sub_classes:
                        sub_logits = preds["subCategory"][0].clone()
                        
                        # When region is 'top' or 'bottom', strictly permit apparel classes
                        if region in ("top", "bottom"):
                            allowed_set = {"Topwear", "Bottomwear", "Jackets", "Dress", "Apparel Set", "Loungewear and Nightwear"}
                        else:
                            allowed_set = VALID_FASHION_CLASSES

                        for i, sc in enumerate(sub_classes):
                            if sc not in allowed_set:
                                sub_logits[i] = -1e9
                        top_sub_idx = int(sub_logits.argmax().item())
                        aux_sub_raw = sub_classes[top_sub_idx]

                        if aux_sub_raw == "Bottomwear":
                            cat_scores["bottom"] += 2.0
                        elif aux_sub_raw == "Topwear":
                            cat_scores["top"] += 2.0
                        elif aux_sub_raw in ("Shoes", "Sandal", "Flip Flops"):
                            cat_scores["footwear"] += 1.5
                        elif aux_sub_raw == "Jackets":
                            cat_scores["outerwear"] += 2.0

                    if "gender" in preds:
                        g_classes = cls._encoder_classes.get("gender", [])
                        g_idx = int(preds["gender"][0].argmax().item())
                        if g_idx < len(g_classes):
                            gender = g_classes[g_idx]
                except Exception as e:
                    logger.debug(f"Auxiliary model inference pass: {e}")

            # 5. Region priors & Geometric Analysis
            if region == "bottom":
                cat_scores["bottom"] += 10.0
                cat_scores["top"] = -99.0
                cat_scores["outerwear"] = -99.0
            elif region == "top":
                cat_scores["top"] += 10.0
                cat_scores["bottom"] = -99.0
            elif region == "outerwear":
                cat_scores["outerwear"] += 10.0
                cat_scores["bottom"] = -99.0

            # Determine Winning Core Category
            winning_cat = max(cat_scores, key=cat_scores.get)
            if cat_scores[winning_cat] <= 0.05:
                winning_cat = "bottom" if (region == "bottom" or bifurcation) else "top"

            # Compute normalized confidence score
            total_score = sum(max(0.0, v) for v in cat_scores.values())
            raw_conf = (max(0.0, cat_scores[winning_cat]) / max(1e-6, total_score)) if total_score > 0 else 0.85
            confidence = round(min(1.0, max(0.55, float(raw_conf))), 2)

            # Assign clean, intuitive sub-category label
            if winning_cat == "top":
                top_subs = {k[1]: v for k, v in clip_sub_scores.items() if k[0] == "top"}
                if top_subs and max(top_subs.values()) > 0.08:
                    best_sub = max(top_subs, key=top_subs.get)
                
                # Check collar & placket geometry (collared button-up shirts have distinct vertical edges and diagonal collar folds)
                if shirt_geom.get("is_shirt"):
                    best_sub = "Shirt"
                elif not best_sub or best_sub not in ("Shirt", "T-Shirt", "Sweatshirt", "Polo", "Cardigan", "Blazer"):
                    best_sub = "Shirt" if shirt_geom.get("is_shirt") else "T-Shirt"
                elif best_sub == "T-Shirt" and shirt_geom.get("is_shirt"):
                    best_sub = "Shirt"
                elif best_sub == "Shirt" and not shirt_geom.get("is_shirt") and aspect_ratio < 1.15:
                    # Plain flat round-neck fabric with no collar folds
                    best_sub = "T-Shirt"
            elif winning_cat == "bottom":
                bot_subs = {k[1]: v for k, v in clip_sub_scores.items() if k[0] == "bottom"}
                if bot_subs and max(bot_subs.values()) > 0.08:
                    best_sub = max(bot_subs, key=bot_subs.get)
                elif not best_sub or best_sub not in ("Jeans", "Track Pants", "Pants", "Shorts"):
                    best_sub = "Jeans" if color in ("Blue", "Navy Blue", "Black") else "Pants"

                # Refine pants / jeans based on denim color signatures
                if best_sub == "Pants":
                    if color in ("Blue", "Navy Blue") or (color == "Black" and bot_subs.get("Jeans", 0) > 0.04) or bifurcation:
                        best_sub = "Jeans"
                    elif color in ("White", "Grey") and (bot_subs.get("Track Pants", 0) > 0.04):
                        best_sub = "Track Pants"
            elif winning_cat == "outerwear":
                if not best_sub or best_sub not in ("Jacket", "Coat"):
                    best_sub = "Jacket"
            elif winning_cat == "footwear":
                if not best_sub or best_sub not in ("Shoes", "Sandals", "Boots", "Loafers", "Formal Shoes"):
                    best_sub = "Shoes"
            else:
                if not best_sub:
                    best_sub = "Accessory"

            # Build human-friendly suggested name (e.g. "White Shirt", "Blue Jeans")
            suggested_name = f"{color} {best_sub}"

            return {
                "category": winning_cat,
                "color": color,
                "sub_category": best_sub,
                "master_category": "Apparel" if winning_cat in ("top", "bottom") else winning_cat.title(),
                "gender": gender,
                "suggested_name": suggested_name,
                "confidence": confidence,
            }
        except Exception as e:
            logger.error(f"Classification failed: {e}", exc_info=True)
            return cls._classify_offline_cv(image_source, region=region)
