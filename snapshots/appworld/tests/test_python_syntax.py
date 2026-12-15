"""Scripts not imported by unit tests must still pass syntax validation."""
from pathlib import Path
import unittest


class PythonSyntaxTests(unittest.TestCase):
    def test_all_project_python_sources_compile_without_execution(self):
        root=Path(__file__).resolve().parents[1]
        for folder in ['src','scripts','tests']:
            for path in (root/folder).rglob('*.py'):
                if '__pycache__' not in path.parts:
                    with self.subTest(path=str(path.relative_to(root))):
                        compile(path.read_text(encoding='utf-8-sig'),str(path),'exec')
