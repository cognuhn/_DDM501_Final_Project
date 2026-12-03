import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient


class ApiTests(unittest.TestCase):
    def test_missing_model_has_explicit_readiness_and_validates_empty_text(self):
        from reuters_system.api import create_app
        with tempfile.TemporaryDirectory() as d:
            with TestClient(create_app(str(Path(d)/'missing'),str(Path(d)/'events.db'))) as client:
                self.assertEqual(client.get('/health').status_code,200)
                self.assertEqual(client.get('/ready').status_code,503)
                self.assertEqual(client.post('/v1/classify',json={'text':'  '}).status_code,422)
                self.assertEqual(client.post('/v1/classify',json={'text':'oil news'}).status_code,503)
                self.assertEqual(client.post('/v1/classify',json={'text':'x'*100001}).status_code,422)
    def test_home_serves_the_local_routing_demo(self):
        from reuters_system.api import create_app
        with tempfile.TemporaryDirectory() as d:
            with TestClient(create_app(str(Path(d)/'missing'),str(Path(d)/'events.db'))) as client:
                response = client.get('/')
                self.assertEqual(response.status_code,200)
                self.assertIn('Document Classification System',response.text)
                self.assertIn('/v1/classify',response.text)


if __name__=='__main__':
    unittest.main()
