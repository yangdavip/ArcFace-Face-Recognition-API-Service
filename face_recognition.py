"""Thin local demo wrapper around ``face_service.FaceService``.

Previously this script duplicated provider selection, embedding normalization and
threshold math with subtly different behaviour (hard-coded 0.5 cutoff, ``>`` instead
of ``>=``). All inference and similarity semantics now live in ``FaceService`` so
the CLI demo and the HTTP service cannot drift apart.
"""
from pathlib import Path

import numpy as np

from config_loader import cosine_to_percent, resolve_cosine_threshold
from face_service import FaceService, normalize_embedding


class FaceRecognizer:
    def __init__(self, model_name=None, providers=None, det_size=None, allowed_modules=None):
        self._service = FaceService(
            model_name=model_name,
            providers=providers,
            det_size=det_size,
            allowed_modules=allowed_modules,
        )

    @property
    def app(self):
        """Expose the underlying InsightFace app for backwards compatibility."""
        return self._service.app

    def get_face_embedding(self, image_path):
        embedding, _ = self._service.extract_embedding(str(image_path))
        return embedding

    @staticmethod
    def similarity_to_percent(cosine_sim):
        return cosine_to_percent(cosine_sim)

    def compare_faces(self, img1_path, img2_path, threshold=None, threshold_percent=None):
        return self._service.compare_faces(
            str(img1_path),
            str(img2_path),
            threshold=threshold,
            threshold_percent=threshold_percent,
        )


def demo_single_comparison():
    recognizer = FaceRecognizer()
    test_images = Path('test_images')
    img1 = test_images / 'person1.jpg'
    img2 = test_images / 'person2.jpg'

    if not img1.exists() or not img2.exists():
        print("Please put test images in test_images folder")
        print("Required: person1.jpg, person2.jpg")
        return

    result = recognizer.compare_faces(img1, img2)
    print(f"Cosine Similarity: {result['cosine_similarity']:.4f}")
    print(f"Similarity: {result['similarity_percent']:.2f}%")
    print(f"Euclidean Distance: {result['euclidean_distance']:.4f}")
    print(f"Threshold: {result['threshold']:.4f}")
    print(f"Same Person: {result['is_same']}")


def demo_batch_comparison():
    recognizer = FaceRecognizer()
    test_images = Path('test_images')

    gallery = {}
    for ext in ('*.jpg', '*.jpeg', '*.png'):
        for img_path in test_images.glob(ext):
            if img_path.stem.startswith('person'):
                gallery[img_path.stem] = recognizer.get_face_embedding(img_path)

    print("\nGallery faces:", list(gallery.keys()))

    target = test_images / 'target.jpg'
    if not target.exists():
        print("Please put target.jpg in test_images folder")
        return
    if not gallery:
        print("No gallery faces found (expected person*.jpg / *.png)")
        return

    target_emb = recognizer.get_face_embedding(target)
    threshold = resolve_cosine_threshold()

    print("\nComparison results:")
    for name, emb in sorted(gallery.items()):
        sim = float(np.dot(normalize_embedding(target_emb), normalize_embedding(emb)))
        verdict = "MATCH" if sim >= threshold else "no match"
        print(f"  {name}: {sim:.4f} ({cosine_to_percent(sim):.2f}%, {verdict})")


if __name__ == '__main__':
    print("ArcFace Face Recognition Demo")
    print("=" * 40)
    demo_single_comparison()
