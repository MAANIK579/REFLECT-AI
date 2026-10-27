import io
import json
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image

from app.config.settings import settings
from app.recommendations.clothing_classifier import ClothingClassifier, ClothingAnalysis


class TestGeminiClothingClassifier(unittest.TestCase):
    def setUp(self):
        # Create a sample test image
        img = Image.new("RGB", (224, 224), color=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        self.sample_bytes = buf.getvalue()

    def test_gemini_clothing_analysis_success(self):
        """Test successful clothing and color recognition via Gemini structured output."""
        mock_parsed = ClothingAnalysis(
            category="top",
            sub_category="Shirt",
            color="White",
            secondary_color="Blue",
            pattern="Solid",
            fabric="Cotton",
            gender="Men",
            suggested_name="White Shirt",
            confidence=0.98,
            styling_notes="Pairs elegantly with dark navy trousers or blue jeans.",
        )

        mock_response = MagicMock()
        mock_response.parsed = mock_parsed
        mock_response.text = json.dumps(mock_parsed.model_dump())

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch.object(settings, "GEMINI_API_KEY", "test-valid-key"), \
             patch.object(settings, "GEMINI_MODEL", "gemini-2.5-flash"), \
             patch("app.recommendations.clothing_classifier.genai.Client", return_value=mock_client):

            result = ClothingClassifier.classify(self.sample_bytes)

            self.assertIsNotNone(result)
            self.assertEqual(result["category"], "top")
            self.assertEqual(result["sub_category"], "Shirt")
            self.assertEqual(result["color"], "White")
            self.assertEqual(result["suggested_name"], "White Shirt")
            self.assertEqual(result["master_category"], "Apparel")
            self.assertEqual(result["gender"], "Men")
            self.assertEqual(result["pattern"], "Solid")
            self.assertEqual(result["fabric"], "Cotton")
            self.assertEqual(result["model_engine"], "gemini-2.5-flash")
            self.assertEqual(result["confidence"], 0.98)
            self.assertIn("Pairs elegantly", result["styling_notes"])

    def test_gemini_json_text_parsing_fallback(self):
        """Test parsing when response.parsed is None but response.text has JSON string."""
        raw_json = json.dumps({
            "category": "bottom",
            "sub_category": "Jeans",
            "color": "Dark Blue",
            "suggested_name": "Dark Blue Jeans",
            "confidence": 0.95,
            "styling_notes": "Great casual look with white sneakers.",
        })

        mock_response = MagicMock()
        mock_response.parsed = None
        mock_response.text = raw_json

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch.object(settings, "GEMINI_API_KEY", "test-valid-key"), \
             patch("app.recommendations.clothing_classifier.genai.Client", return_value=mock_client):

            result = ClothingClassifier.classify(self.sample_bytes, region="bottom")

            self.assertIsNotNone(result)
            self.assertEqual(result["category"], "bottom")
            self.assertEqual(result["sub_category"], "Jeans")
            self.assertEqual(result["color"], "Dark Blue")
            self.assertEqual(result["suggested_name"], "Dark Blue Jeans")

    def test_gemini_region_override(self):
        """Ensure region priors (e.g. region='bottom') normalize categories properly."""
        mock_parsed = ClothingAnalysis(
            category="bottomwear",
            sub_category="Track Pants",
            color="Grey",
            suggested_name="Grey Track Pants",
            confidence=0.92,
        )

        mock_response = MagicMock()
        mock_response.parsed = mock_parsed

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch.object(settings, "GEMINI_API_KEY", "test-valid-key"), \
             patch("app.recommendations.clothing_classifier.genai.Client", return_value=mock_client):

            result = ClothingClassifier.classify(self.sample_bytes, region="bottom")

            self.assertIsNotNone(result)
            self.assertEqual(result["category"], "bottom")
            self.assertEqual(result["sub_category"], "Track Pants")
            self.assertEqual(result["color"], "Grey")

    def test_gemini_fallback_to_candidate_models(self):
        """Test that if the primary model fails with not found, it tries next candidate model."""
        mock_parsed = ClothingAnalysis(
            category="outerwear",
            sub_category="Jacket",
            color="Black",
            suggested_name="Black Jacket",
            confidence=0.96,
        )
        success_response = MagicMock()
        success_response.parsed = mock_parsed

        mock_client = MagicMock()
        # First call fails (model not found), second call (fallback model) succeeds
        mock_client.models.generate_content.side_effect = [
            Exception("Model gemini-2.5-flash not found or deprecated"),
            success_response,
        ]

        with patch.object(settings, "GEMINI_API_KEY", "test-valid-key"), \
             patch.object(settings, "GEMINI_MODEL", "gemini-2.5-flash"), \
             patch("app.recommendations.clothing_classifier.genai.Client", return_value=mock_client):

            result = ClothingClassifier.classify(self.sample_bytes)

            self.assertIsNotNone(result)
            self.assertEqual(result["category"], "outerwear")
            self.assertEqual(result["sub_category"], "Jacket")
            self.assertEqual(result["color"], "Black")
            self.assertEqual(result["model_engine"], "gemini-3.5-flash-lite")

    def test_gemini_missing_api_key_falls_back_to_local(self):
        """When no API key is set, classification must seamlessly use local vision model."""
        with patch.object(settings, "GEMINI_API_KEY", ""):
            result = ClothingClassifier.classify(self.sample_bytes)
            self.assertIsNotNone(result)
            self.assertIn("category", result)
            self.assertIn("color", result)
            self.assertIn("suggested_name", result)
            # Local classifier output does not have model_engine starting with gemini
            self.assertNotEqual(result.get("model_engine", "").startswith("gemini"), True)

    def test_gemini_api_error_graceful_fallback_to_local(self):
        """When Gemini API call encounters a network/timeout error, it falls back to local pipeline."""
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("503 Service Unavailable / Timeout")

        with patch.object(settings, "GEMINI_API_KEY", "test-key"), \
             patch("app.recommendations.clothing_classifier.genai.Client", return_value=mock_client):

            result = ClothingClassifier.classify(self.sample_bytes)
            # Must not crash, but return local classifier result
            self.assertIsNotNone(result)
            self.assertIn("category", result)
            self.assertIn("color", result)

    def test_api_wardrobe_classify_endpoint_with_gemini(self):
        """Test Flask /api/wardrobe/classify endpoint with Gemini integration."""
        from app.dashboard.dashboard import app

        mock_parsed = ClothingAnalysis(
            category="top",
            sub_category="T-Shirt",
            color="Navy Blue",
            suggested_name="Navy Blue T-Shirt",
            confidence=0.97,
        )
        mock_response = MagicMock()
        mock_response.parsed = mock_parsed

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        client = app.test_client()

        with patch.object(settings, "GEMINI_API_KEY", "test-valid-key"), \
             patch("app.recommendations.clothing_classifier.genai.Client", return_value=mock_client):

            res = client.post(
                "/api/wardrobe/classify",
                data={"image": (io.BytesIO(self.sample_bytes), "tee.jpg")}
            )
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data.get("status"), "ok")
            pred = data.get("prediction", {})
            self.assertEqual(pred.get("category"), "top")
            self.assertEqual(pred.get("color"), "Navy Blue")
            self.assertEqual(pred.get("sub_category"), "T-Shirt")
            self.assertEqual(pred.get("suggested_name"), "Navy Blue T-Shirt")


if __name__ == "__main__":
    unittest.main()
