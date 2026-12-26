"""Small local smoke tests for the scratch model and API health contract.

Run: python test.py
These checks do not train the network and do not claim recognition accuracy.
"""
import unittest

import torch

from backend.model import FaceEmbeddingNet


class ScratchModelTests(unittest.TestCase):
    def test_embedding_shape_and_unit_norm(self):
        torch.manual_seed(42)
        model = FaceEmbeddingNet(embedding_dim=128, num_classes=5).eval()
        x = torch.randn(3, 1, 62, 47)
        with torch.inference_mode():
            z = model(x)
        self.assertEqual(tuple(z.shape), (3, 128))
        self.assertTrue(torch.allclose(z.norm(dim=1), torch.ones(3), atol=1e-5))

    def test_training_backward_is_finite(self):
        model = FaceEmbeddingNet(embedding_dim=128, num_classes=5).train()
        x = torch.randn(8, 1, 62, 47)
        z = model(x)
        loss = z.square().mean() + model.classifier(z).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_api_health_contract(self):
        try:
            from backend.app import health
        except ModuleNotFoundError as exc:
            if exc.name in {"cv2", "fastapi", "multipart"}:
                self.skipTest(f"API dependency not installed in this environment: {exc.name}")
            raise
        result = health()
        self.assertIn(result["status"], {"ok", "model_unavailable"})
        self.assertIn("device", result)
        self.assertIn("gallery_people", result)
        # A trained checkpoint is intentionally not included in this repository.
        if result["status"] == "model_unavailable":
            print("NOTE: API model check skipped until a Colab checkpoint is copied to models/.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
