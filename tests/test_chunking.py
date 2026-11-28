
import unittest

from retrieval.chunking import (
    chunk_pages,
    remove_reference_section,
    remove_administrative_statements
)


class TestReferenceRemoval(unittest.TestCase):

    def test_removes_reference_section(self):
        text = (
            "Cognitive load estimation uses multimodal signals.\n\n"
            "References\n"
            "Smith (2024). Cognitive load estimation."
        )

        cleaned, found = remove_reference_section(text)

        self.assertTrue(found)
        self.assertIn("Cognitive load estimation", cleaned)
        self.assertNotIn("Smith (2024)", cleaned)

    def test_detects_numbered_reference_heading(self):
        text = (
            "Research findings are presented here.\n\n"
            "7. References\n"
            "Smith (2024). Research paper."
        )

        cleaned, found = remove_reference_section(text)

        self.assertTrue(found)
        self.assertNotIn("Smith (2024)", cleaned)


class TestAdministrativeRemoval(unittest.TestCase):

    def test_removes_funding_and_conflict_declarations(self):
        text = (
            "The proposed model combines facial and physiological "
            "signals. No funding was received for this manuscript. "
            "The authors declare no conflicts of interest."
        )

        cleaned = remove_administrative_statements(text)

        self.assertIn("proposed model", cleaned)
        self.assertNotIn("No funding was received", cleaned)
        self.assertNotIn("conflicts of interest", cleaned)

    def test_preserves_dataset_availability_information(self):
        text = (
            "The dataset contains 120 synchronized video streams. "
            "Data Availability Statement: The dataset is available "
            "on Kaggle."
        )

        cleaned = remove_administrative_statements(text)

        self.assertIn("120 synchronized video streams", cleaned)
        self.assertIn("available on Kaggle", cleaned)


class TestChunkPages(unittest.TestCase):

    def test_preserves_source_page_and_chunk_id(self):
        pages = [{
            "source": "study.pdf",
            "page": 3,
            "text": (
                "The proposed approach combines facial expressions "
                "and physiological signals to estimate cognitive load."
            )
        }]

        chunks = chunk_pages(pages, chunk_size=900, overlap=100)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["source"], "study.pdf")
        self.assertEqual(chunks[0]["page"], 3)
        self.assertTrue(chunks[0]["chunk_id"])
        self.assertIn("physiological signals", chunks[0]["text"])

    def test_ignores_pages_after_references_begin(self):
        pages = [
            {
                "source": "study.pdf",
                "page": 5,
                "text": (
                    "The model uses facial expressions and heart rate.\n\n"
                    "References\n"
                    "Smith (2024). Cognitive load estimation."
                )
            },
            {
                "source": "study.pdf",
                "page": 6,
                "text": "Jones (2025). Another reference."
            }
        ]

        chunks = chunk_pages(pages)

        combined = " ".join(chunk["text"] for chunk in chunks)

        self.assertIn("facial expressions", combined)
        self.assertNotIn("Smith (2024)", combined)
        self.assertNotIn("Jones (2025)", combined)
def test_removes_inline_singular_reference_heading(self):
    text = (
        "The study introduces a multimodal emotion detection system. "
        "ACKNOWLEDGEMENT Our Appreciation goes to the university. "
        "REFERENCE 1) Author A. Research title. 2023."
    )

    result = remove_reference_section(text)

    self.assertIn("multimodal emotion detection system", result)
    self.assertIn("ACKNOWLEDGEMENT", result)
    self.assertNotIn("REFERENCE 1)", result)
    self.assertNotIn("Author A", result)


def test_preserves_reference_word_in_normal_prose(self):
    text = (
        "The reference signal was extracted from the webcam video. "
        "The proposed model uses physiological features."
    )

    result = remove_reference_section(text)

    self.assertIn("reference signal", result)
    self.assertIn("physiological features", result)

if __name__ == "__main__":
    unittest.main()
